"""
DAPO-style clipped policy gradient loss for prime-rl.

Key differences from the standard GRPO loss (loss.py):
1. Uses PPO's clipped surrogate objective instead of REINFORCE-style policy gradient
2. Asymmetric clipping (clip-higher): eps_high > eps_low to counteract entropy decline
   by allowing the policy to increase token probabilities more than it can decrease them
3. Gradient flows through the ratio (ratio = exp(trainer_logprobs - inference_logprobs))
   rather than only through trainer_logprobs
"""

from typing import Any

import torch
from torch import Tensor

from prime_rl.trainer.rl.config import LossConfig


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of values over a boolean mask; returns 0 when mask is empty."""
    denom = torch.clamp_min(mask.sum(), 1)
    return values[mask].sum() / denom


def compute_dapo_loss(
    trainer_logprobs: Any,  # list of Float[Tensor, "seq_i"]
    inference_logprobs: Any,  # list of Float[Tensor, "seq_i"]
    teacher_logprobs: Any | None,  # list of Float[Tensor, "seq_i"] or None
    advantages: Any,  # list of Float[Tensor, "seq_i"]
    loss_mask: Any,  # list of Bool[Tensor, "seq_i"]
    loss_config: LossConfig,
    loss_scale: int,
    entropy: Any | None = None,  # list of Float[Tensor, "seq_i"] or None (with gradients for entropy bonus)
) -> tuple[Tensor, dict[str, Any]]:
    """
    DAPO-style clipped surrogate loss for packed sequences.

    Uses asymmetric clipping: the importance ratio is clamped to
    [1 - eps_low, 1 + eps_high] where eps_high > eps_low, allowing the
    policy to increase token probabilities more freely than decrease them.
    This counteracts entropy collapse common in GRPO/PPO training.

    The loss is: -min(ratio * adv, clamp(ratio, 1-eps_low, 1+eps_high) * adv)
    """

    eps_low = loss_config.eps_low
    eps_high = loss_config.eps_high

    total_loss = 0.0
    total_mismatch_kl = []
    total_masked_mismatch_kl = []
    total_unmasked_mismatch_kl = []
    total_is_masked = []
    total_is_masked_low = []
    total_is_masked_high = []
    total_sequence_masked_low = []
    total_sequence_masked_high = []
    total_geo_masked_low = []
    total_geo_masked_high = []
    total_geo_seq_ratio = []
    total_teacher_kl = []
    total_clip_fraction_low = []
    total_clip_fraction_high = []
    total_entropy_bonus = []

    if teacher_logprobs is None:
        teacher_logprobs = [None] * len(trainer_logprobs)
    if entropy is None:
        entropy = [None] * len(trainer_logprobs)

    for trainer_logprobs, inference_logprobs, teacher_logprobs, advantages, loss_mask, entropy in zip(
        trainer_logprobs, inference_logprobs, teacher_logprobs, advantages, loss_mask, entropy
    ):
        log_importance_ratio = trainer_logprobs - inference_logprobs
        teacher_kl = teacher_logprobs - trainer_logprobs if teacher_logprobs is not None else None

        # Token-level importance ratio
        token_importance_ratio = torch.exp(log_importance_ratio)
        geo_seq_ratio = torch.exp(_safe_mean(log_importance_ratio, loss_mask))
        token_mismatch_kl = token_importance_ratio - log_importance_ratio - 1

        # Sequence-level ratio (for masking checks)
        seq_log_importance_ratio = torch.clamp(log_importance_ratio[loss_mask].sum().detach(), max=10.0)
        seq_importance_ratio = torch.clamp(torch.exp(seq_log_importance_ratio), max=loss_config.sequence_clip_high)

        seq_min_ratio = torch.where(loss_mask, token_importance_ratio, torch.inf).min()
        seq_max_ratio = torch.where(loss_mask, token_importance_ratio, -torch.inf).max()
        seq_mask_low = seq_min_ratio < loss_config.sequence_mask_low
        seq_mask_high = seq_max_ratio > loss_config.sequence_mask_high

        token_mask_low = token_importance_ratio < loss_config.token_mask_low
        token_mask_high = token_importance_ratio > loss_config.token_mask_high

        geo_mask_low = geo_seq_ratio < loss_config.geo_mask_low
        geo_mask_high = geo_seq_ratio > loss_config.geo_mask_high

        is_masked = token_mask_low | token_mask_high | geo_mask_low | geo_mask_high | seq_mask_low | seq_mask_high
        keep_mask = loss_mask & ~is_masked

        # Scale advantages (and optionally add teacher signal)
        advantages = loss_config.adv_tau * advantages
        if teacher_logprobs is not None:
            advantages = advantages + loss_config.teacher_tau * teacher_kl.detach()

        # DAPO clipped surrogate objective (asymmetric clipping)
        ratio = token_importance_ratio
        clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

        surr1 = ratio * advantages
        surr2 = clipped_ratio * advantages
        clipped_objective = torch.min(surr1, surr2)

        loss = -clipped_objective[keep_mask].sum()

        if loss_config.ratio_type == "sequence":
            loss = loss / torch.clamp_min(loss_mask.sum(), 1)

        # Entropy bonus: maximize entropy by subtracting from loss
        if loss_config.entropy_tau > 0.0 and entropy is not None:
            mean_entropy = _safe_mean(entropy, keep_mask)
            loss = loss - loss_config.entropy_tau * mean_entropy
            total_entropy_bonus.append(mean_entropy.detach())

        total_loss = total_loss + loss

        # Clip fraction metrics
        denom = torch.clamp_min(keep_mask.sum(), 1)
        clipped_low = (ratio < (1.0 - eps_low)) & keep_mask
        clipped_high = (ratio > (1.0 + eps_high)) & keep_mask

        # Aggregate metrics (same structure as GRPO for compatibility)
        total_mismatch_kl.append(_safe_mean(token_mismatch_kl, loss_mask))
        total_masked_mismatch_kl.append(_safe_mean(token_mismatch_kl, loss_mask & is_masked))
        total_unmasked_mismatch_kl.append(_safe_mean(token_mismatch_kl, keep_mask))
        total_is_masked.append(is_masked[loss_mask].float())
        total_is_masked_low.append(token_mask_low[loss_mask].float())
        total_is_masked_high.append(token_mask_high[loss_mask].float())
        total_sequence_masked_low.append(seq_mask_low.float())
        total_sequence_masked_high.append(seq_mask_high.float())
        total_geo_masked_low.append(geo_mask_low.float())
        total_geo_masked_high.append(geo_mask_high.float())
        total_geo_seq_ratio.append(geo_seq_ratio)
        total_clip_fraction_low.append(clipped_low.sum().float() / denom)
        total_clip_fraction_high.append(clipped_high.sum().float() / denom)
        if teacher_logprobs is not None:
            total_teacher_kl.append(_safe_mean(teacher_kl, loss_mask))

    scaled_loss = total_loss / loss_scale

    result = {
        "mismatch_kl": torch.stack(total_mismatch_kl),
        "masked_mismatch_kl": torch.stack(total_masked_mismatch_kl),
        "unmasked_mismatch_kl": torch.stack(total_unmasked_mismatch_kl),
        "is_masked": torch.cat(total_is_masked),
        "is_masked_low": torch.cat(total_is_masked_low),
        "is_masked_high": torch.cat(total_is_masked_high),
        "sequence_masked_low": torch.stack(total_sequence_masked_low),
        "sequence_masked_high": torch.stack(total_sequence_masked_high),
        "geo_masked_low": torch.stack(total_geo_masked_low),
        "geo_masked_high": torch.stack(total_geo_masked_high),
        "geo_seq_ratio": torch.stack(total_geo_seq_ratio),
        "clip_fraction_low": torch.stack(total_clip_fraction_low),
        "clip_fraction_high": torch.stack(total_clip_fraction_high),
    }
    if total_teacher_kl:
        result["teacher_kl"] = torch.stack(total_teacher_kl)
    if total_entropy_bonus:
        result["entropy_bonus"] = torch.stack(total_entropy_bonus)
    return scaled_loss, result

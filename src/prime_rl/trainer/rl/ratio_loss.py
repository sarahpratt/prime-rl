"""
Ratio-based REINFORCE loss with multi-level masking.

This is the loss function from the original dial-rl fork of prime-rl.
Key differences from the current default IPO loss:
1. Uses importance RATIO thresholds for masking (not probability differences)
2. Three levels of masking: per-token ratio, geometric-mean sequence ratio, sequence min/max
3. Gradient only flows through trainer_logprobs (coefficient is detached)
4. KL penalty is applied inside the coefficient, not as a separate term

Use via CustomLossConfig:
    [trainer.loss]
    type = "custom"
    import_path = "prime_rl.trainer.rl.ratio_loss.ratio_loss_fn"
    [trainer.loss.kwargs]
    token_mask_low = 0.25
    token_mask_high = 4.0
"""

import torch
from torch import Tensor

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of values over a boolean mask; returns 0 when mask is empty."""
    denom = torch.clamp_min(mask.sum(), 1)
    return values[mask].sum() / denom


def ratio_loss_fn(
    inputs: LossInputs,
    # Token-level ratio masking
    token_mask_low: float = 0.125,
    token_mask_high: float = 8.0,
    # Sequence-level masking (based on min/max token ratio in sequence)
    sequence_mask_low: float = 0.0,
    sequence_mask_high: float = 100.0,
    # Geometric-mean sequence ratio masking
    geo_mask_low: float = 0.1,
    geo_mask_high: float = 10.0,
    # Sequence-level ratio clipping (for sequence ratio_type)
    sequence_clip_high: float = 10.0,
    # Which importance ratio to use for the policy gradient
    ratio_type: str = "token",
    # Scaling
    adv_tau: float = 1.0,
    teacher_tau: float = 0.0,
    kl_tau: float = 0.0,
) -> LossOutputs:
    """
    Ratio-based REINFORCE loss with multi-level masking.

    Uses importance ratio thresholds (not probability differences) for masking,
    with three levels: per-token, geometric-mean, and sequence min/max.
    The gradient coefficient is detached — gradient only flows through trainer_logprobs.
    """
    trainer_logprobs = inputs.trainer_logprobs
    inference_logprobs = inputs.inference_logprobs
    teacher_logprobs = inputs.teacher_logprobs
    advantages = inputs.advantages
    loss_mask = inputs.loss_mask

    log_importance_ratio = trainer_logprobs - inference_logprobs
    teacher_kl = teacher_logprobs - trainer_logprobs if teacher_logprobs is not None else None

    # Token-level importance ratio
    token_importance_ratio = torch.exp(log_importance_ratio)
    geo_seq_ratio = torch.exp(_safe_mean(log_importance_ratio, loss_mask))
    token_mismatch_kl = token_importance_ratio - log_importance_ratio - 1

    # Sequence-level ratio (for masking checks)
    seq_log_importance_ratio = torch.clamp(log_importance_ratio[loss_mask].sum().detach(), max=10.0)
    seq_importance_ratio = torch.clamp(torch.exp(seq_log_importance_ratio), max=sequence_clip_high)

    # Multi-level masking
    seq_min_ratio = torch.where(loss_mask, token_importance_ratio, torch.inf).min()
    seq_max_ratio = torch.where(loss_mask, token_importance_ratio, -torch.inf).max()
    seq_mask_low_flag = seq_min_ratio < sequence_mask_low
    seq_mask_high_flag = seq_max_ratio > sequence_mask_high

    token_mask_low_flag = token_importance_ratio < token_mask_low
    token_mask_high_flag = token_importance_ratio > token_mask_high

    geo_mask_low_flag = geo_seq_ratio < geo_mask_low
    geo_mask_high_flag = geo_seq_ratio > geo_mask_high

    is_masked = (
        token_mask_low_flag | token_mask_high_flag
        | geo_mask_low_flag | geo_mask_high_flag
        | seq_mask_low_flag | seq_mask_high_flag
    )
    keep_mask = loss_mask & ~is_masked

    # Choose importance ratio type
    importance_ratio = seq_importance_ratio if ratio_type == "sequence" else token_importance_ratio

    # Build detached coefficient
    scaled_advantages = adv_tau * advantages
    if teacher_logprobs is not None:
        scaled_advantages = scaled_advantages + teacher_tau * teacher_kl.detach()
    coeff = importance_ratio * (scaled_advantages - kl_tau * log_importance_ratio)
    loss = -(coeff.detach() * trainer_logprobs)[keep_mask].sum()

    if ratio_type == "sequence":
        loss = loss / torch.clamp_min(loss_mask.sum(), 1)

    metrics = {
        "mismatch_kl": _safe_mean(token_mismatch_kl, loss_mask),
        "masked_mismatch_kl": _safe_mean(token_mismatch_kl, loss_mask & is_masked),
        "unmasked_mismatch_kl": _safe_mean(token_mismatch_kl, keep_mask),
        "is_masked": _safe_mean(is_masked, loss_mask),
        "is_masked_low": _safe_mean(token_mask_low_flag, loss_mask),
        "is_masked_high": _safe_mean(token_mask_high_flag, loss_mask),
    }
    if teacher_kl is not None:
        metrics["teacher_kl"] = _safe_mean(teacher_kl, loss_mask)

    return LossOutputs(loss=loss, metrics=metrics)

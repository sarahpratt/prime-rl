"""
Standard GRPO-style loss with PPO-clipped surrogate and k3 KL penalty.

Differences from the dial-rl ratio_loss:
- PPO-style asymmetric clipping: min(r*A, clip(r, 1-eps_low, 1+eps_high)*A)
  with gradient flowing through the ratio (not a detached REINFORCE coefficient).
- KL penalty is a SEPARATE additive term using the k3 unbiased estimator
  (r - log r - 1), so its gradient actually pulls the policy back toward the
  inference distribution instead of just shaping the advantage.
- No geo-mean / sequence-min/max masks — just PPO clip.

Note: the KL is computed against the INFERENCE policy (π_old), not a frozen
reference model. This stabilizes per-step drift (mismatch_kl) but does not
anchor to the pretrained base.

Use via CustomLossConfig:
    [trainer.loss]
    type = "custom"
    import_path = "prime_rl.trainer.rl.grpo_clip_kl_loss.grpo_clip_kl_loss_fn"
    [trainer.loss.kwargs]
    eps_low = 0.2
    eps_high = 0.2
    kl_tau = 0.01
"""

import torch
from torch import Tensor

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    denom = torch.clamp_min(mask.sum(), 1)
    return values[mask].sum() / denom


def grpo_clip_kl_loss_fn(
    inputs: LossInputs,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    kl_tau: float = 0.0,
    adv_tau: float = 1.0,
    normalize_per_sequence: bool = False,
) -> LossOutputs:
    trainer_logprobs = inputs.trainer_logprobs
    inference_logprobs = inputs.inference_logprobs
    advantages = inputs.advantages
    loss_mask = inputs.loss_mask

    log_r = trainer_logprobs - inference_logprobs
    r = torch.exp(log_r)
    k3_kl = r - log_r - 1  # unbiased KL(π_old || π_θ), always ≥ 0

    scaled_adv = adv_tau * advantages

    # PPO-style clipped surrogate. Gradient flows through r.
    clipped_r = torch.clamp(r, 1.0 - eps_low, 1.0 + eps_high)
    surr1 = r * scaled_adv
    surr2 = clipped_r * scaled_adv
    clipped_objective = torch.min(surr1, surr2)
    policy_loss = -clipped_objective[loss_mask].sum()

    # KL penalty as separate additive term. Gradient flows through log_r.
    kl_loss = kl_tau * k3_kl[loss_mask].sum()

    total_loss = policy_loss + kl_loss

    # Per-sequence normalization: divide this sequence's loss by its valid token
    # count so that longer sequences don't dominate the batch-level gradient.
    # When disabled (Dr. GRPO style), total_loss is the raw sum, and prime-rl's
    # loss_scale handles batch-level normalization across micro-batches.
    if normalize_per_sequence:
        total_loss = total_loss / torch.clamp_min(loss_mask.sum(), 1)

    denom = torch.clamp_min(loss_mask.sum(), 1)
    clip_low_flag = (r < 1.0 - eps_low) & loss_mask
    clip_high_flag = (r > 1.0 + eps_high) & loss_mask

    metrics = {
        "mismatch_kl": _safe_mean(k3_kl, loss_mask),
        "clip_fraction_low": clip_low_flag.sum().float() / denom,
        "clip_fraction_high": clip_high_flag.sum().float() / denom,
        "kl_penalty_loss": kl_tau * _safe_mean(k3_kl, loss_mask),
    }

    return LossOutputs(loss=total_loss, metrics=metrics)

"""
GRPO loss with PPO-style asymmetric clipping but detached importance ratio
(CISPO-like formulation).

Rationale: PPO's clip mechanism correctly identifies "harmful" updates (pushing
further past the bound in the wrong direction), but routing the gradient through
the ratio itself causes gradient magnitudes to scale with r. For noisy-reward
LLM RL this can amplify mistakes on extreme-ratio tokens.

This loss keeps PPO's asymmetric clip DECISION (which tokens to train on) but
uses REINFORCE-style gradient where the importance ratio is part of the
(detached) coefficient — gradient flows only through trainer_logprobs, giving
per-token gradient magnitude ∝ |A * r| without the ratio-amplification through r.

Mask rule:
    token_clipped = (r > 1+eps_high AND A > 0) OR (r < 1-eps_low AND A < 0)
    (same as PPO's clip — the "harmful direction" cases)

Use via CustomLossConfig:
    [trainer.loss]
    type = "custom"
    import_path = "prime_rl.trainer.rl.grpo_clip_detached_loss.grpo_clip_detached_loss_fn"
    [trainer.loss.kwargs]
    eps_low = 0.2
    eps_high = 0.2
    kl_tau = 0.0
"""

import torch
from torch import Tensor

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    denom = torch.clamp_min(mask.sum(), 1)
    return values[mask].sum() / denom


def grpo_clip_detached_loss_fn(
    inputs: LossInputs,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    kl_tau: float = 0.0,
    adv_tau: float = 1.0,
) -> LossOutputs:
    trainer_logprobs = inputs.trainer_logprobs
    inference_logprobs = inputs.inference_logprobs
    advantages = inputs.advantages
    loss_mask = inputs.loss_mask

    log_r = trainer_logprobs - inference_logprobs
    r = torch.exp(log_r)
    k3_kl = r - log_r - 1

    scaled_adv = adv_tau * advantages

    # PPO asymmetric clip: zero-gradient only in harmful-direction cases.
    clip_high_flag = (r > 1.0 + eps_high) & (scaled_adv > 0)
    clip_low_flag = (r < 1.0 - eps_low) & (scaled_adv < 0)
    is_clipped = clip_high_flag | clip_low_flag
    keep_mask = loss_mask & ~is_clipped

    # Detached REINFORCE-with-IS coefficient. Gradient only flows through
    # trainer_logprobs (i.e. log π_θ), not through r, so gradient magnitude is
    # |r * A| but the ratio itself doesn't amplify updates.
    coeff = r * scaled_adv
    policy_loss = -(coeff.detach() * trainer_logprobs)[keep_mask].sum()

    # Optional k3 KL penalty as separate term. Gradient flows through log_r.
    kl_loss = kl_tau * k3_kl[loss_mask].sum()

    total_loss = policy_loss + kl_loss

    denom = torch.clamp_min(loss_mask.sum(), 1)

    metrics = {
        "mismatch_kl": _safe_mean(k3_kl, loss_mask),
        "clip_fraction_low": (clip_low_flag & loss_mask).sum().float() / denom,
        "clip_fraction_high": (clip_high_flag & loss_mask).sum().float() / denom,
        "kl_penalty_loss": kl_tau * _safe_mean(k3_kl, loss_mask),
    }

    return LossOutputs(loss=total_loss, metrics=metrics)

"""
GRPO-style loss combining PPO clip with hard masking on extreme ratios.

Motivation: pure PPO-clip lets tokens with large absolute ratio (e.g. r > 2)
contribute strong "corrective" gradients when the advantage has the right sign.
For noisy-reward LLM RL this can destabilize training. The old ratio_loss
masked these tokens entirely, acting as an implicit trust region.

This loss keeps PPO's clip mechanics for typical tokens but ALSO hard-masks
tokens with ratios outside [token_mask_low, token_mask_high] — regardless of
advantage sign. k3 KL estimator is available as an optional separate term.

Use via CustomLossConfig:
    [trainer.loss]
    type = "custom"
    import_path = "prime_rl.trainer.rl.grpo_clip_mask_loss.grpo_clip_mask_loss_fn"
    [trainer.loss.kwargs]
    eps_low = 0.2
    eps_high = 0.2
    token_mask_low = 0.33
    token_mask_high = 3.0
    kl_tau = 0.0
"""

import torch
from torch import Tensor

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    denom = torch.clamp_min(mask.sum(), 1)
    return values[mask].sum() / denom


def grpo_clip_mask_loss_fn(
    inputs: LossInputs,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    token_mask_low: float = 0.33,
    token_mask_high: float = 3.0,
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

    # Hard trust-region mask: any token whose ratio is outside [low, high] is
    # dropped from the policy gradient entirely, regardless of advantage sign.
    # This prevents strong "corrective" gradients on tokens that have already
    # drifted far from the inference policy.
    hard_mask_low_flag = r < token_mask_low
    hard_mask_high_flag = r > token_mask_high
    hard_mask = hard_mask_low_flag | hard_mask_high_flag
    keep_mask = loss_mask & ~hard_mask

    scaled_adv = adv_tau * advantages

    # PPO clip on the kept tokens.
    clipped_r = torch.clamp(r, 1.0 - eps_low, 1.0 + eps_high)
    surr1 = r * scaled_adv
    surr2 = clipped_r * scaled_adv
    clipped_objective = torch.min(surr1, surr2)
    policy_loss = -clipped_objective[keep_mask].sum()

    # KL penalty as separate additive term. Applied over loss_mask (not just
    # keep_mask) so the KL pressure still pulls on hard-masked tokens.
    kl_loss = kl_tau * k3_kl[loss_mask].sum()

    total_loss = policy_loss + kl_loss

    denom = torch.clamp_min(loss_mask.sum(), 1)
    clip_low_flag = (r < 1.0 - eps_low) & keep_mask
    clip_high_flag = (r > 1.0 + eps_high) & keep_mask

    metrics = {
        "mismatch_kl": _safe_mean(k3_kl, loss_mask),
        "clip_fraction_low": clip_low_flag.sum().float() / denom,
        "clip_fraction_high": clip_high_flag.sum().float() / denom,
        "hard_mask_fraction": hard_mask[loss_mask].float().mean(),
        "hard_mask_fraction_low": hard_mask_low_flag[loss_mask].float().mean(),
        "hard_mask_fraction_high": hard_mask_high_flag[loss_mask].float().mean(),
        "kl_penalty_loss": kl_tau * _safe_mean(k3_kl, loss_mask),
    }

    return LossOutputs(loss=total_loss, metrics=metrics)

from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.scheduler import flow_matching_loss


def flow_loss(prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return flow_matching_loss(prediction, target, weight)


def evaluator_loss(logits: torch.Tensor, labels: torch.Tensor, *, weight: torch.Tensor | None = None) -> torch.Tensor:

    if weight is None:
        return F.binary_cross_entropy_with_logits(logits.float(), labels.float())
    rows = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none").mean(dim=1)
    weight = weight.to(rows)
    return (rows * weight).sum() / weight.sum().clamp(min=1.0)


GRPO_EPS = 1e-8


def grpo_advantages(rewards: torch.Tensor, eps: float = GRPO_EPS) -> tuple[torch.Tensor, torch.Tensor]:

    rewards = rewards.float()
    std = rewards.std(dim=1, correction=0, keepdim=True)
    advantages = (rewards - rewards.mean(dim=1, keepdim=True)) / (std + eps)
    return advantages.flatten(), (std > eps).float().expand_as(rewards).flatten()


def evaluator_veto(
    advantages: torch.Tensor, evaluator_rewards: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    evaluator_advantages, separated = grpo_advantages(evaluator_rewards, eps)
    veto = (evaluator_advantages <= 0) & (separated > 0) & (advantages > 0)
    return advantages.masked_fill(veto, 0.0), veto, separated


def grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    mean: torch.Tensor,
    mean_ref: torch.Tensor,
    *,
    clip: float,
    beta: float,
    adv_clip: float,
    dim_weights: tuple[float, ...],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    weighted = advantages.clamp(-adv_clip, adv_clip)[:, None]
    ratio = torch.exp(logp - old_logp)
    per_step = torch.max(-weighted * ratio, -weighted * ratio.clamp(1.0 - clip, 1.0 + clip))
    policy = (per_step * mask[:, None]).sum() / (mask.sum().clamp(min=1.0) * logp.shape[1])
    weights = mean.new_tensor(dim_weights)
    squared = (mean - mean_ref).pow(2)
    anchor = (squared * weights).sum(dim=(2, 3)).mean() / (weights.sum() * mean.shape[2])
    with torch.no_grad():
        stats = {
            "policy": policy.detach(), "anchor": anchor.detach(), "anchor_per_dim": squared.mean(dim=(0, 1, 2)),
            "ratio": ratio.mean(), "clipfrac": ((ratio - 1.0).abs() > clip).float().mean(),
            "approx_kl": (old_logp - logp).mean(),
        }
    return policy + beta * anchor, stats

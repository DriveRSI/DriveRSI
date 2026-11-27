from __future__ import annotations

import random
import re
from pathlib import Path

import torch

from modules.lora import apply_lora_to_module, lora_disabled
from src.navsim.labels import pdm_score_from_metrics, pdms_utility
from src.navsim.stages import action_chain_terms, repeat_batch, sample_action_chain, sample_future_video, score_trajectory
from training import build_acwm_batch, evaluator_veto, flow_loss, grpo_advantages, grpo_loss, evaluator_loss
from utils.navsim_actions import actions_to_trajectory

GRPO_CANDIDATES = 8
GRPO_SDE_STEPS = 7
GRPO_UPDATES = 4
GRPO_CLIP = 0.005
GRPO_ADV_CLIP = 5.0
GRPO_ANCHOR_WEIGHTS = (1.0, 1.0, 1.0)
GRPO_PROGRESS_WEIGHT = 10.0
GRPO_ROLES = ("policy", "evaluator", "simulator")
_ROLE = "|".join(GRPO_ROLES)
_ROLES_NAME = re.compile(rf"^sample_((?:{_ROLE})(?:-(?:{_ROLE}))*)_\d+\.pkl$")
GRPO_LORA_RANK, GRPO_LORA_ALPHA = 16, 32.0
GRPO_LR, GRPO_BETAS, GRPO_WEIGHT_DECAY, GRPO_WARMUP_STEPS = 5e-5, (0.9, 0.95), 0.01, 100
SIMULATOR_LORA_FUTURE, SIMULATOR_LORA_FUTURE_KEY = frozenset({"future"}), "simulator_lora_future_only"


def apply_lora(model, expert: str = "policy", streams: frozenset[str] | None = None) -> int:

    layers = range(len(model.blocks))
    targets = [f"blocks.{i}.{name}.{expert}" for i in layers for name in ("q", "k", "v", "joint_out")]
    targets += [f"blocks.{i}.{branch}.{expert}.{name}" for i in layers for branch in ("text", "ego", "scene") for name in ("q", "k", "v", "out")]
    wrapped = apply_lora_to_module(model, targets, r=GRPO_LORA_RANK, alpha=GRPO_LORA_ALPHA)
    if wrapped != len(targets):
        raise ValueError(f"LoRA wrapped {wrapped} of the {len(targets)} {expert} attention projections")
    if streams is not None:
        for path in targets:
            model.get_submodule(path).streams = streams
        for block in model.blocks:
            block.lora_streams[expert] = streams
    return wrapped


def simulator_adapter_key(key: str) -> bool:

    parts = key.split(".")
    return parts[0] == "blocks" and parts[3] == "simulator"


def sample_roles(sample_paths) -> torch.Tensor:

    names = [_ROLES_NAME.match(Path(path).name) for path in sample_paths]
    if not all(names):
        bad = [Path(path).name for path, name in zip(sample_paths, names) if not name]
        raise ValueError(
            f"--grpo-routed needs samples named sample_<roles>_<n>.pkl with roles from {GRPO_ROLES} joined by '-', found e.g. {bad[:3]}"
        )
    return torch.tensor([[float(role in name[1].split("-")) for role in GRPO_ROLES] for name in names])


def rollout_noise(eta: float, beta: float, eta_mix: list[float] | None, step: int, rank: int) -> tuple[float, float]:

    if eta_mix is None or random.Random(f"{step}-{rank}").random() >= eta_mix[1]:
        return eta, beta
    return eta_mix[0], beta * eta / eta_mix[0]


@torch.no_grad()
def grpo_rollout(
    model, observation, conditions, scheduler, *, steps: int, num_sde_steps: int, eta: float, shared_noise: bool,
    progress_weight: float, adv_eps: float, pdm_pool, scene_tokens, consensus: bool = False,
    train_evaluator: bool = False, video_scheduler=None, video_steps: int = 0, video_shape: tuple | None = None,
    action_mask: torch.Tensor | None = None,
) -> dict:

    sde_steps = tuple(range(steps - num_sde_steps, steps))
    observation_n, conditions_n = repeat_batch(observation, GRPO_CANDIDATES), repeat_batch(conditions, GRPO_CANDIDATES)
    init = repeat_batch(torch.randn((observation.shape[0], 8, 3), device=observation.device), GRPO_CANDIDATES) if shared_noise else None
    chain, sigmas, cache = sample_action_chain(
        model, observation_n, conditions_n, scheduler, steps=steps, sde_steps=sde_steps, eta=eta, init_actions=init,
    )
    trajectories = actions_to_trajectory(chain[:, -1], model.config.action_q01, model.config.action_q99)
    pdm_metrics = pdm_pool.submit([token for token in scene_tokens for _ in range(GRPO_CANDIDATES)], trajectories)
    old_logp, _ = action_chain_terms(model, chain, sigmas, cache, sde_steps=sde_steps, eta=eta)
    with lora_disabled(model):
        _, mean_ref = action_chain_terms(model, chain, sigmas, cache, sde_steps=sde_steps, eta=eta)
    future = logits = None
    if consensus or train_evaluator:
        future = sample_future_video(model, observation_n, chain[:, -1], conditions_n, video_scheduler, steps=video_steps, video_shape=video_shape)
        logits = score_trajectory(model, observation_n, chain[:, -1], future, conditions_n)
    metrics = pdm_metrics().to(observation.device)
    metrics = torch.where(torch.isfinite(metrics).all(dim=1, keepdim=True), metrics, torch.zeros_like(metrics))
    rewards = pdm_score_from_metrics(metrics, progress_weight).view(-1, GRPO_CANDIDATES)
    advantages, mask = grpo_advantages(rewards, adv_eps)
    evaluator_logs = {}
    if consensus:
        evaluator_rewards = pdm_score_from_metrics(torch.sigmoid(logits.float()), progress_weight).view(-1, GRPO_CANDIDATES)
        positive = advantages.clamp(min=0.0) * mask
        advantages, veto, separated = evaluator_veto(advantages, evaluator_rewards, adv_eps)
        evaluator_logs = {"adv_pos": positive.mean(), "veto": (positive * veto).mean(), "abstain": (positive * (1.0 - separated)).mean()}
    if logits is not None:
        pick = pdms_utility(logits).view(-1, GRPO_CANDIDATES).argmax(dim=1, keepdim=True)
        evaluator_logs["pdms_pick"] = pdm_score_from_metrics(metrics).view(-1, GRPO_CANDIDATES).gather(1, pick).mean()
    nc, dac, ttc, ep, _, c = metrics.mean(0).unbind()
    logged = {
        "reward": rewards.mean(), "reward_std": rewards.std(dim=1, correction=0).mean(),
        "pdms": pdm_score_from_metrics(metrics).mean(),
        "nc": nc, "dac": dac, "ep": ep, "ttc": ttc, "c": c,
        "tied": 1.0 - mask.mean(), "pdm_fail": (metrics == 0).all(dim=1).float().mean(),
        "ep_weight": torch.as_tensor(progress_weight, device=observation.device).float(),
        "adv_abs": (advantages.abs() * mask).mean(), **evaluator_logs,
    }
    return {
        "chain": chain, "sigmas": sigmas, "cache": cache, "sde_steps": sde_steps, "eta": eta, "old_logp": old_logp,
        "mean_ref": mean_ref, "advantages": advantages, "logged": logged,
        "mask": mask if action_mask is None else mask * repeat_batch(action_mask.to(mask), GRPO_CANDIDATES),
        "evaluator_batch": (observation_n, chain[:, -1], future, conditions_n, metrics) if train_evaluator else None,
    }


def grpo_step(model, rollout: dict, *, beta: float, anchor_weights: tuple[float, float, float]) -> dict[str, torch.Tensor]:

    logp, mean = action_chain_terms(
        model, rollout["chain"], rollout["sigmas"], rollout["cache"], sde_steps=rollout["sde_steps"], eta=rollout["eta"]
    )
    loss, stats = grpo_loss(
        logp, rollout["old_logp"], rollout["advantages"], rollout["mask"], mean, rollout["mean_ref"],
        clip=GRPO_CLIP, beta=beta, adv_clip=GRPO_ADV_CLIP, dim_weights=tuple(anchor_weights),
    )
    anchor_dx, anchor_dy, anchor_dh = stats.pop("anchor_per_dim").unbind()
    return {"loss_grpo": loss, **stats, "anchor_dx": anchor_dx, "anchor_dy": anchor_dy, "anchor_dh": anchor_dh, **rollout["logged"]}


def grpo_evaluator_step(model, rollout: dict, *, scene_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:

    observation, action, future, conditions, metrics = rollout["evaluator_batch"]
    logits = model.forward_score(observation, action, future, torch.zeros(observation.shape[0], device=observation.device), conditions)
    weight = None if scene_mask is None else repeat_batch(scene_mask.to(logits.device), GRPO_CANDIDATES)
    return {"loss_evaluator": evaluator_loss(logits, metrics, weight=weight)}


def grpo_simulator_step(model, observation, action_gt, future_gt, conditions, video_scheduler, *, video_shift: float,
                    scene_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:

    batch = build_acwm_batch(action_gt, future_gt, video_scheduler=video_scheduler, video_shift=video_shift)
    zeros = torch.zeros(observation.shape[0], device=observation.device)
    pred_future = model.forward_raw(
        {"observation": observation, "action": batch.action_condition, "future": batch.video.noisy},
        {"observation": zeros, "action": zeros, "future": batch.video.sigma},
        conditions, "future",
    )
    weight = batch.video.weight
    if scene_mask is not None:
        scene_mask = scene_mask.to(weight)
        weight = weight * scene_mask * scene_mask.numel() / scene_mask.sum().clamp(min=1.0)
    return {"loss_simulator": flow_loss(pred_future, batch.video.target, weight)}

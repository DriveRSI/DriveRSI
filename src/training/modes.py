from __future__ import annotations

from dataclasses import dataclass

import torch

from utils.scheduler import FlowMatchScheduler, sample_flow_training_batch


@dataclass
class FlowTarget:
    noisy: torch.Tensor
    target: torch.Tensor
    sigma: torch.Tensor
    weight: torch.Tensor


@dataclass
class ModeBatch:
    action: FlowTarget | None
    video: FlowTarget | None
    action_condition: torch.Tensor
    video_condition: torch.Tensor | None
    video_condition_sigma: torch.Tensor | None = None


def _flow(
    clean: torch.Tensor,
    *,
    shift: float,
    scheduler: FlowMatchScheduler,
    min_index: int = 0,
    max_index: int | None = None,
) -> FlowTarget:
    return FlowTarget(
        *sample_flow_training_batch(
            clean,
            scheduler,
            shift=shift,
            min_index=min_index,
            max_index=max_index,
        )
    )


def build_wam_batch(
    action_gt: torch.Tensor,
    video_gt: torch.Tensor,
    *,
    action_scheduler: FlowMatchScheduler,
    video_scheduler: FlowMatchScheduler,
    action_shift: float = 1.0,
    video_shift: float = 5.0,
) -> ModeBatch:

    return ModeBatch(
        action=_flow(action_gt, shift=action_shift, scheduler=action_scheduler),
        video=_flow(video_gt, shift=video_shift, scheduler=video_scheduler),
        action_condition=action_gt,
        video_condition=None,
    )


def build_acwm_batch(
    action_gt: torch.Tensor,
    video_gt: torch.Tensor,
    *,
    video_scheduler: FlowMatchScheduler,
    video_shift: float = 5.0,
) -> ModeBatch:

    return ModeBatch(
        action=None,
        video=_flow(video_gt, shift=video_shift, scheduler=video_scheduler),
        action_condition=action_gt,
        video_condition=None,
    )


def build_vm_batch(
    action_condition: torch.Tensor,
    video_gt: torch.Tensor,
    *,
    video_scheduler: FlowMatchScheduler,
    noisy_video_probability: float = 0.5,
    video_shift: float = 5.0,
) -> ModeBatch:

    noisy = _flow(
        video_gt,
        shift=video_shift,
        scheduler=video_scheduler,
        min_index=500,
        max_index=video_scheduler.num_train_timesteps,
    )
    selector = torch.rand(action_condition.shape[0], device=action_condition.device) < noisy_video_probability
    clean_or_noisy = torch.where(
        selector.view(-1, *([1] * (video_gt.ndim - 1))), noisy.noisy, video_gt
    )
    condition_sigma = torch.where(selector, noisy.sigma, torch.zeros_like(noisy.sigma))
    return ModeBatch(
        action=None,
        video=None,
        action_condition=action_condition,
        video_condition=clean_or_noisy,
        video_condition_sigma=condition_sigma,
    )

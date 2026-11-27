from __future__ import annotations

from dataclasses import replace

import torch

from modules.cache import StageCache
from src.navsim.labels import pdms_utility
from utils.scheduler import FlowMatchScheduler, gaussian_logprob, sde_step

SDE_NOISE_CLIP = 5.0


def _sigma(value: torch.Tensor, batch: int) -> torch.Tensor:
    return value.reshape(1).expand(batch)


def _gaussian(shape: tuple[int, ...], like: torch.Tensor, generators=None) -> torch.Tensor:

    if generators is None:
        return torch.randn((like.shape[0], *shape), device=like.device, dtype=like.dtype)
    return torch.cat([torch.randn((1, *shape), generator=g, device=like.device, dtype=like.dtype) for g in generators])


def repeat_batch(value, repeats: int):

    if isinstance(value, dict):
        return {key: repeat_batch(item, repeats) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(repeat_batch(item, repeats) for item in value)
    return value.repeat_interleave(repeats, dim=0)


@torch.no_grad()
def sample_action(
    model,
    observation: torch.Tensor,
    conditions: dict,
    scheduler: FlowMatchScheduler,
    *,
    steps: int = 10,
    action_shape: tuple[int, int] = (8, 3),
    generators=None,
) -> torch.Tensor:

    scheduler.set_timesteps(steps)
    action = _gaussian(action_shape, observation, generators)
    zeros = torch.zeros(observation.shape[0], device=observation.device)
    cache = model.prefill_stage(
        {"observation": observation, "action": action},
        {"observation": zeros, "action": torch.ones_like(zeros)},
        conditions,
        stage="action",
        static_streams=("observation",),
        active_stream="action",
    )
    for step_id, (sigma, timestep) in enumerate(zip(scheduler.sigmas, scheduler.timesteps, strict=True)):
        sigma_action = _sigma(sigma.to(observation.device), observation.shape[0])
        action_velocity = model.cached_velocity(action, sigma_action, cache, stage="action")
        action = scheduler.step(
            action_velocity, timestep.to(observation.device), action,
            to_final=step_id + 1 == steps,
        )
    return action


@torch.no_grad()
def sample_future_video(
    model,
    observation: torch.Tensor,
    action: torch.Tensor,
    conditions: dict,
    scheduler: FlowMatchScheduler,
    *,
    steps: int = 5,
    video_shape: tuple[int, int, int, int],
    generators=None,
) -> torch.Tensor:

    scheduler.set_timesteps(steps)
    future = _gaussian(video_shape, observation, generators)
    zeros = torch.zeros(observation.shape[0], device=observation.device)
    cache = model.prefill_stage(
        {"observation": observation, "action": action, "future": future},
        {"observation": zeros, "action": zeros, "future": torch.ones_like(zeros)},
        conditions,
        stage="video",
        static_streams=("observation", "action"),
        active_stream="future",
    )
    for step_id, (sigma, timestep) in enumerate(zip(scheduler.sigmas, scheduler.timesteps, strict=True)):
        sigma_future = _sigma(sigma.to(observation.device), observation.shape[0])
        video_velocity = model.cached_velocity(future, sigma_future, cache, stage="video")
        future = scheduler.step(
            video_velocity, timestep.to(observation.device), future,
            to_final=step_id + 1 == steps,
        )
    return future


@torch.no_grad()
def score_trajectory(model, observation, action, future, conditions):

    zeros = torch.zeros(observation.shape[0], device=observation.device)
    return model.forward_score(observation, action, future, zeros, conditions)


@torch.no_grad()
def run_action_then_video(
    model,
    observation,
    conditions,
    action_scheduler,
    video_scheduler,
    *,
    action_steps: int = 10,
    video_steps: int = 5,
    action_shape=(8, 3),
    video_shape: tuple[int, int, int, int] | None = None,
    mode: str = "vm",
    generators=None,
):

    if mode not in {"wam", "acwm", "vm"}:
        raise ValueError(f"unknown rollout mode: {mode!r}")
    if video_shape is None and mode != "wam":
        raise ValueError("run_action_then_video requires the raw future-video shape")
    action = sample_action(
        model, observation, conditions, action_scheduler,
        steps=action_steps, action_shape=action_shape, generators=generators,
    )
    result = {"action": action}
    if mode == "wam":
        return result
    future = sample_future_video(
        model, observation, action, conditions, video_scheduler,
        steps=video_steps, video_shape=video_shape, generators=generators,
    )
    result["future_video"] = future
    if mode == "vm":
        result["scores"] = score_trajectory(model, observation, action, future, conditions)
    return result


@torch.no_grad()
def rollout_candidates(
    model,
    observation,
    conditions,
    num_candidates: int,
    action_scheduler,
    video_scheduler,
    *,
    action_steps: int = 10,
    video_steps: int = 5,
    action_shape=(8, 3),
    video_shape: tuple[int, int, int, int],
    seed: int | None = None,
    mode: str = "vm",
    sde: tuple[int, float] | None = None,
    noise_future: bool = False,
):

    batch = observation.shape[0]
    if sde is not None:
        observation_n, conditions_n = repeat_batch(observation, num_candidates), repeat_batch(conditions, num_candidates)
        action = sde_candidates(
            model, observation, conditions, action_scheduler, num_candidates=num_candidates, steps=action_steps,
            num_sde_steps=sde[0], eta=sde[1], action_shape=action_shape,
        ).flatten(0, 1)
        result = {"action": action}
        if mode != "wam":
            result["future_video"] = _gaussian(video_shape, observation_n) if noise_future else sample_future_video(
                model, observation_n, action, conditions_n, video_scheduler, steps=video_steps, video_shape=video_shape,
            )
        if mode == "vm":
            result["scores"] = score_trajectory(model, observation_n, action, result["future_video"], conditions_n)
    else:
        generators = None
        if seed is not None:
            generators = [
                torch.Generator(device=observation.device).manual_seed(seed + k) for _ in range(batch) for k in range(num_candidates)
            ]
        observation_n, conditions_n = repeat_batch(observation, num_candidates), repeat_batch(conditions, num_candidates)
        result = run_action_then_video(
            model, observation_n, conditions_n, action_scheduler,
            video_scheduler, action_steps=action_steps, video_steps=video_steps, action_shape=action_shape,
            video_shape=video_shape, mode="wam" if noise_future else mode, generators=generators,
        )
        if noise_future and mode != "wam":
            result["future_video"] = _gaussian(video_shape, observation_n, generators)
            if mode == "vm":
                result["scores"] = score_trajectory(model, observation_n, result["action"], result["future_video"], conditions_n)
    result = {name: value.unflatten(0, (batch, num_candidates)) for name, value in result.items()}
    if "scores" in result:
        result["utility"] = pdms_utility(result["scores"])
    return result


@torch.no_grad()
def sample_action_chain(
    model,
    observation: torch.Tensor,
    conditions: dict,
    scheduler: FlowMatchScheduler,
    *,
    steps: int,
    sde_steps: tuple[int, ...],
    eta: float,
    action_shape: tuple[int, int] = (8, 3),
    init_actions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[float], StageCache]:

    scheduler.set_timesteps(steps)
    sigmas = scheduler.sigmas.tolist() + [0.0]
    action = torch.randn((observation.shape[0], *action_shape), device=observation.device) if init_actions is None else init_actions.float()
    zeros = torch.zeros(observation.shape[0], device=observation.device)
    cache = model.prefill_stage(
        {"observation": observation, "action": action},
        {"observation": zeros, "action": torch.ones_like(zeros)},
        conditions,
        stage="action",
        static_streams=("observation",),
        active_stream="action",
    )
    chain = [action]
    for k in range(steps):
        velocity = model.cached_velocity(action, zeros + sigmas[k], cache, stage="action")
        delta = sigmas[k + 1] - sigmas[k]
        if k in sde_steps:
            mean, std = sde_step(action, velocity, sigmas[k], delta, eta)
            action = mean + std * torch.randn_like(mean).clamp(-SDE_NOISE_CLIP, SDE_NOISE_CLIP)
        else:
            action = action + velocity.float() * delta
        chain.append(action)
    return torch.stack(chain, dim=1), sigmas, replace(cache, condition_kv=(None,) * len(cache.condition_kv))


def action_chain_terms(model, chain: torch.Tensor, sigmas: list[float], cache, *, sde_steps: tuple[int, ...], eta: float):

    zeros = torch.zeros(chain.shape[0], device=chain.device)
    logps, means = [], []
    for k in sde_steps:
        velocity = model.cached_velocity(chain[:, k], zeros + sigmas[k], cache, stage="action", fresh_conditions=True)
        mean, std = sde_step(chain[:, k], velocity, sigmas[k], sigmas[k + 1] - sigmas[k], eta)
        logps.append(gaussian_logprob(chain[:, k + 1], mean, std))
        means.append(mean)
    return torch.stack(logps, dim=1), torch.stack(means, dim=1)


@torch.no_grad()
def sde_candidates(
    model, observation: torch.Tensor, conditions: dict, scheduler: FlowMatchScheduler, *, num_candidates: int, steps: int,
    num_sde_steps: int, eta: float, action_shape: tuple[int, int] = (8, 3),
) -> torch.Tensor:

    batch, others = observation.shape[0], num_candidates - 1
    init = torch.randn((batch, *action_shape), device=observation.device)
    euler, _, _ = sample_action_chain(model, observation, conditions, scheduler, steps=steps, sde_steps=(), eta=eta, init_actions=init)
    stochastic, _, _ = sample_action_chain(
        model, repeat_batch(observation, others), repeat_batch(conditions, others), scheduler, steps=steps,
        sde_steps=tuple(range(steps - num_sde_steps, steps)), eta=eta, init_actions=repeat_batch(init, others),
    )
    return torch.cat((euler[:, -1:], stochastic[:, -1].unflatten(0, (batch, others))), dim=1)

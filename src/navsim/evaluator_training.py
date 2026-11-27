from __future__ import annotations

import torch

from src.navsim.labels import pdm_score_from_metrics, pdms_utility
from src.navsim.stages import repeat_batch, sample_future_video, sde_candidates
from training import evaluator_loss
from utils.navsim_actions import actions_to_trajectory

EVALUATOR_CANDIDATES = 8
EVALUATOR_LR, EVALUATOR_WARMUP_STEPS = 1e-5, 100


def evaluator_step(
    model, observation, conditions, action_scheduler, video_scheduler, *, action_steps: int, video_steps: int,
    video_shape: tuple[int, int, int, int], num_candidates: int, num_sde_steps: int, eta: float, pdm_pool, scene_tokens,
) -> dict[str, torch.Tensor]:

    batch = observation.shape[0]
    observation_n, conditions_n = repeat_batch(observation, num_candidates), repeat_batch(conditions, num_candidates)
    with torch.no_grad():
        action = sde_candidates(
            model, observation, conditions, action_scheduler, num_candidates=num_candidates, steps=action_steps,
            num_sde_steps=num_sde_steps, eta=eta,
        ).flatten(0, 1)
        trajectories = actions_to_trajectory(action, model.config.action_q01, model.config.action_q99)
        pdm_metrics = pdm_pool.submit([token for token in scene_tokens for _ in range(num_candidates)], trajectories)
        future = sample_future_video(model, observation_n, action, conditions_n, video_scheduler, steps=video_steps, video_shape=video_shape)
    metrics = pdm_metrics().to(observation.device)
    metrics = torch.where(torch.isfinite(metrics).all(dim=1, keepdim=True), metrics, torch.zeros_like(metrics))
    logits = model.forward_score(observation_n, action, future, torch.zeros(batch * num_candidates, device=observation.device), conditions_n)
    loss = evaluator_loss(logits, metrics)
    with torch.no_grad():
        pdms = pdm_score_from_metrics(metrics).view(batch, num_candidates)
        pick = pdms.gather(1, pdms_utility(logits).view(batch, num_candidates).argmax(dim=1, keepdim=True))
        return {
            "loss_evaluator": loss, "pdms_euler": pdms[:, 0].mean(), "pdms_mean": pdms.mean(), "pdms_oracle": pdms.amax(dim=1).mean(),
            "pdms_pick": pick.mean(), "pdms_spread": pdms.std(dim=1, correction=0).mean(),
            "nc_fail": (metrics[:, 0] < 1).float().mean(), "dac_fail": (metrics[:, 1] < 1).float().mean(),
            "ttc_fail": (metrics[:, 2] == 0).float().mean(),
        }

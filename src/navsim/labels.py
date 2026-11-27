from __future__ import annotations

import functools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch


def pdms_utility(logits: torch.Tensor) -> torch.Tensor:

    probability = torch.sigmoid(logits.float())
    noc, dac, ttc, progress, direction, comfort = probability.unbind(-1)
    weighted = (5.0 * ttc + 5.0 * progress + 2.0 * comfort + 0.0 * direction) / 12.0
    return noc * dac * weighted


def pdm_score_from_metrics(metrics: torch.Tensor, progress_weight: float | torch.Tensor = 5.0) -> torch.Tensor:

    values = metrics.float()
    noc, dac, ttc, progress, direction, comfort = values.unbind(-1)
    del direction
    weighted = (5.0 * ttc + progress_weight * progress + 2.0 * comfort) / (7.0 + progress_weight)
    return noc * dac * weighted


class PDMLabelProvider:

    def __init__(self, metric_cache_path: str) -> None:
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from navsim.common.dataloader import MetricCacheLoader
        from navsim.evaluate.pdm_score import pdm_score
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer

        self._pdm_score = pdm_score
        self.trajectory_sampling = TrajectorySampling(num_poses=8, interval_length=0.5)
        self.proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        self.metric_cache = MetricCacheLoader(Path(metric_cache_path))
        self.simulator = PDMSimulator(proposal_sampling=self.proposal_sampling)
        self.scorer = PDMScorer(proposal_sampling=self.proposal_sampling)

    def __call__(self, scene_token: str, trajectory: torch.Tensor) -> torch.Tensor:

        from navsim.common.dataclasses import Trajectory

        poses = trajectory.detach().float().cpu().numpy().astype(np.float32)
        result = self._pdm_score(
            metric_cache=self.metric_cache.get_from_token(scene_token),
            model_trajectory=Trajectory(poses=poses, trajectory_sampling=self.trajectory_sampling),
            future_sampling=self.proposal_sampling,
            simulator=self.simulator,
            scorer=self.scorer,
        )
        values = [
            result.no_at_fault_collisions,
            result.drivable_area_compliance,
            result.time_to_collision_within_bound,
            result.ego_progress,
            result.driving_direction_compliance,
            result.comfort,
        ]
        return torch.tensor(values, dtype=torch.float32)


_WORKER_PROVIDER = None


def _start_worker(metric_cache_path: str) -> None:
    global _WORKER_PROVIDER
    _WORKER_PROVIDER = PDMLabelProvider(metric_cache_path)
    cache = _WORKER_PROVIDER.metric_cache
    cache.get_from_token = functools.lru_cache(maxsize=1)(cache.get_from_token)


def _worker_metrics(token: str, poses: np.ndarray) -> np.ndarray:
    try:
        return _WORKER_PROVIDER(token, torch.from_numpy(poses)).numpy()
    except Exception as error:
        print(f"[driversi-pdm] scoring failed for scene {token}: {type(error).__name__}: {error}; metrics set to 0", flush=True)
        return np.zeros(6, dtype=np.float32)


class PDMLabelPool:

    def __init__(self, metric_cache_path: str, workers: int) -> None:
        PDMLabelProvider(metric_cache_path)
        self.workers = workers
        self.executor = ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start_worker, initargs=(metric_cache_path,)
        )

    def submit(self, tokens, trajectories: torch.Tensor):

        poses = trajectories.detach().float().cpu().numpy()
        chunk = max(1, -(-len(poses) // self.workers))
        results = self.executor.map(_worker_metrics, tokens, poses, chunksize=chunk)
        return lambda: torch.from_numpy(np.stack(list(results)))

    def __call__(self, tokens, trajectories: torch.Tensor) -> torch.Tensor:
        return self.submit(tokens, trajectories)()

    def close(self) -> None:
        self.executor.shutdown()

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


def normalize_action_deltas(
    deltas: torch.Tensor,
    q01: Sequence[float],
    q99: Sequence[float],
) -> torch.Tensor:

    q01_t = torch.as_tensor(q01, device=deltas.device, dtype=deltas.dtype)
    q99_t = torch.as_tensor(q99, device=deltas.device, dtype=deltas.dtype)
    return (deltas - q01_t) / (q99_t - q01_t + 1e-6) * 2.0 - 1.0


def denormalize_action_deltas(
    actions: torch.Tensor,
    q01: Sequence[float],
    q99: Sequence[float],
) -> torch.Tensor:

    q01_t = torch.as_tensor(q01, device=actions.device, dtype=actions.dtype)
    q99_t = torch.as_tensor(q99, device=actions.device, dtype=actions.dtype)
    return (actions + 1.0) / 2.0 * (q99_t - q01_t) + q01_t


def future_trajectory_to_actions(
    future_trajectory: Sequence[Mapping[str, object]],
    q01: Sequence[float],
    q99: Sequence[float],
) -> torch.Tensor:

    poses = [torch.as_tensor(step["pose"], dtype=torch.float32) for step in future_trajectory]
    if len(poses) < 8:
        raise ValueError(f"Expected at least 8 future poses, got {len(poses)}")

    poses_t = torch.stack(poses[:8], dim=0)
    previous = torch.cat([poses_t.new_zeros(1, 3), poses_t[:-1]], dim=0)
    return normalize_action_deltas(poses_t - previous, q01, q99)


def actions_to_trajectory(
    actions: torch.Tensor,
    q01: Sequence[float],
    q99: Sequence[float],
) -> torch.Tensor:

    if actions.ndim == 2:
        actions = actions.unsqueeze(0)
    if actions.ndim != 3 or actions.shape[-1] != 3:
        raise ValueError(f"Expected actions with shape [B,8,3], got {tuple(actions.shape)}")

    deltas = denormalize_action_deltas(actions.float(), q01, q99)
    return torch.cumsum(deltas, dim=1)

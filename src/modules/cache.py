from __future__ import annotations

from dataclasses import dataclass

import torch

from .streams import VISIBLE_STREAMS


def validate_static_streams(static_streams: tuple[str, ...], active_stream: str) -> None:

    static = set(static_streams)
    if active_stream in static:
        raise ValueError("The active stream cannot also be static")
    for stream in static_streams:
        visible = set(VISIBLE_STREAMS.get(stream, (stream,)))
        if active_stream in visible:
            raise ValueError(
                f"Cannot cache {stream}: it directly depends on the active stream {active_stream}"
            )
        missing = visible - static - {stream}
        if missing:
            raise ValueError(
                f"Static stream {stream} has uncached dependencies: {sorted(missing)}"
            )


@dataclass
class StageCache:

    stage: str
    active_stream: str
    static_streams: tuple[str, ...]
    static_kv: tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], ...]
    condition_kv: tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], ...]
    active_rotary: torch.Tensor
    batch_size: int
    active_conditions: dict | None = None

    def validate(self, *, stage: str | None = None, active_stream: str | None = None, batch_size: int) -> None:

        if stage is not None and self.stage != stage:
            raise ValueError("Stage cache belongs to a different denoising stage")
        if active_stream is not None and self.active_stream != active_stream:
            raise ValueError("Stage cache belongs to a different active stream")
        if self.batch_size != batch_size:
            raise ValueError("Stage cache batch size does not match active stream")
        if len(self.static_kv) != len(self.condition_kv):
            raise ValueError("Stage cache layer state is incomplete")

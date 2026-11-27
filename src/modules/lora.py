from __future__ import annotations

import math
import threading
from contextlib import contextmanager
from typing import Callable, Iterable, Set

import torch
import torch.nn as nn

_STATE = threading.local()


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank `r` must be > 0, got {r}")
        self.base = base
        self.base.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.enabled = True
        self.streams: frozenset[str] | None = None
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        if self.streams is not None:
            stream = getattr(_STATE, "stream", None)
            if stream is None:
                raise RuntimeError("a stream-gated LoRA was called outside lora_stream(); wrap the call in lora_stream(<stream>)")
            if stream not in self.streams:
                return out
        lora = (self.lora_dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return out + self.scaling * lora


def apply_lora_to_module(
    module: nn.Module,
    target_names: Iterable[str] = ("q", "k", "v", "o"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> int:

    targets: Set[str] = set(target_names)

    def wrap(parent: nn.Module, prefix: str = "") -> int:
        replaced = 0
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and (name in targets or path in targets):
                setattr(parent, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
            else:
                replaced += wrap(child, path)
        return replaced

    return wrap(module)


@contextmanager
def lora_disabled(module: nn.Module):

    layers = [(layer, layer.enabled) for layer in module.modules() if isinstance(layer, LoRALinear)]
    for layer, _ in layers:
        layer.enabled = False
    try:
        yield
    finally:
        for layer, enabled in layers:
            layer.enabled = enabled


@contextmanager
def lora_stream(stream: str):

    previous, _STATE.stream = getattr(_STATE, "stream", None), stream
    try:
        yield
    finally:
        _STATE.stream = previous


def merge_lora_state_dict(
    state: dict[str, torch.Tensor], scaling: float, keep: Callable[[str], bool] | None = None
) -> dict[str, torch.Tensor]:

    merged = {}
    for key, value in state.items():
        if keep is not None and key.endswith((".lora_A", ".lora_B", ".base.weight", ".base.bias")) and keep(key):
            merged[key] = value
            continue
        if key.endswith((".lora_A", ".lora_B")):
            continue
        if key.endswith(".base.weight"):
            path = key[: -len(".base.weight")]
            delta = state[f"{path}.lora_B"].float() @ state[f"{path}.lora_A"].float()
            merged[f"{path}.weight"] = (value.float() + scaling * delta).to(value.dtype)
        elif key.endswith(".base.bias"):
            merged[f"{key[: -len('.base.bias')]}.bias"] = value
        else:
            merged[key] = value
    return merged

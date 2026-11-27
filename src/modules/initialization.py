from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def _load_state(checkpoint: str | Path) -> dict[str, torch.Tensor]:

    path = Path(checkpoint)
    if path.is_dir():
        candidates = (
            path / "transformer" / "diffusion_pytorch_model.safetensors",
            path / "diffusion_pytorch_model.safetensors",
            path / "transformer" / "diffusion_pytorch_model.bin",
            path / "pytorch_model.bin",
            path / "model.pt",
        )
        path = next((candidate for candidate in candidates if candidate.exists()), path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        raise TypeError(f"Unsupported checkpoint object: {type(state)!r}")
    return state


def _interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    if tensor.shape[-1] == new_size:
        return tensor
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).to(torch.float32)
    flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return flat.reshape(*tensor.shape[:-1], new_size)


def _resize_tensor_to_shape(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:

    if tuple(src.shape) == tuple(target_shape):
        return src
    out = src.to(torch.float32)
    while out.ndim < len(target_shape):
        out = out.unsqueeze(0)
    while out.ndim > len(target_shape):
        if out.shape[0] != 1:
            raise ValueError(f"Cannot reduce tensor rank for resize: src shape={tuple(src.shape)}, target={target_shape}.")
        out = out.squeeze(0)
    for dim, new_size in enumerate(target_shape):
        if out.shape[dim] == new_size:
            continue
        perm = [index for index in range(out.ndim) if index != dim] + [dim]
        inv_perm = [0] * out.ndim
        for index, value in enumerate(perm):
            inv_perm[value] = index
        out_perm = out.permute(*perm).contiguous()
        prefix_shape = out_perm.shape[:-1]
        out_perm = _interpolate_last_dim(out_perm, new_size).reshape(*prefix_shape, new_size)
        out = out_perm.permute(*inv_perm).contiguous()
    if tuple(out.shape) != tuple(target_shape):
        raise ValueError(f"Resize produced wrong shape: src={tuple(src.shape)}, target={target_shape}, got={tuple(out.shape)}.")
    return out.to(dtype=src.dtype)


def _resized_value(src: torch.Tensor, target: torch.Tensor, key: str, *, alpha: bool = True) -> torch.Tensor:

    shape = tuple(target.shape)
    if tuple(src.shape) == shape:
        value = src.detach().clone()
    elif ".time_proj." in key:
        grouped = src.detach().float().reshape(6, src.shape[0] // 6, *src.shape[1:])
        value = _resize_tensor_to_shape(grouped, (6, shape[0] // 6, *shape[1:])).reshape(shape)
    else:
        value = _resize_tensor_to_shape(src.detach().float(), shape)
    if alpha and src.ndim >= 2 and src.shape[-1] != shape[-1]:
        value = value.float() * (float(src.shape[-1]) / float(shape[-1])) ** 0.5
    return value.to(device=target.device, dtype=target.dtype)


_UNUSED_SOURCE_PREFIXES = ("action_embedder.", "action_proj_out.", "condition_embedder_action.text_embedder.")
_TOP_LEVEL_MAP = {
    "patch_embedding_mlp.": "video_in.",
    "proj_out.": "video_out.",
    "condition_embedder.text_embedder.": "text_proj.simulator.",
    "condition_embedder.time_embedder.": "time.simulator.time_embedder.",
    "condition_embedder.time_proj.": "time.simulator.time_proj.",
    "condition_embedder_action.time_embedder.": "time.policy.time_embedder.",
    "condition_embedder_action.time_proj.": "time.policy.time_proj.",
    "ego_velocity_acc_mlp.": "ego_encoder.simulator.velocity_acc_mlp.",
    "ego_history_mlp.": "ego_encoder.simulator.history_mlp.",
    "ego_command_embed.": "ego_encoder.simulator.command_embed.",
}
_BLOCK_MAP = {
    "norm2.": "norm2.simulator.",
    "norm4.": "norm3.simulator.",
    "attn1.to_q.": "q.simulator.",
    "attn1.to_k.": "k.simulator.",
    "attn1.to_v.": "v.simulator.",
    "attn1.to_out.0.": "joint_out.simulator.",
    "attn1.norm_q.": "norm_q.simulator.",
    "attn1.norm_k.": "norm_k.simulator.",
    "attn2.to_q.": "text.simulator.q.",
    "attn2.to_k.": "text.simulator.k.",
    "attn2.to_v.": "text.simulator.v.",
    "attn2.to_out.0.": "text.simulator.out.",
    "attn2.norm_q.": "text.simulator.norm_q.",
    "attn2.norm_k.": "text.simulator.norm_k.",
    "attn3.to_q.": "ego.simulator.q.",
    "attn3.to_k.": "ego.simulator.k.",
    "attn3.to_v.": "ego.simulator.v.",
    "attn3.to_out.0.": "ego.simulator.out.",
    "attn3.norm_q.": "ego.simulator.norm_q.",
    "attn3.norm_k.": "ego.simulator.norm_k.",
    "ffn.": "ffn.simulator.",
}


def _simulator_target_key(key: str) -> str | None:

    if key == "scale_shift_table":
        return "final_scale_shift_table.simulator"
    for source, target in _TOP_LEVEL_MAP.items():
        if key.startswith(source):
            return target + key[len(source):]
    parts = key.split(".", 2)
    if len(parts) == 3 and parts[0] == "blocks" and parts[1].isdigit():
        block, suffix = parts[1], parts[2]
        if suffix == "scale_shift_table":
            return f"blocks.{block}.scale_shift_table.simulator"
        for source, target in _BLOCK_MAP.items():
            if suffix.startswith(source):
                return f"blocks.{block}.{target}{suffix[len(source):]}"
    return None


@torch.no_grad()
def load_simulator_checkpoint(model: nn.Module, checkpoint: str | Path) -> bool:

    source = _load_state(checkpoint)
    target = model.state_dict()
    merged = dict(target)
    action_time_loaded = False
    unmapped = []
    for raw_key, value in source.items():
        key = raw_key.removeprefix("module.").removeprefix("transformer.").removeprefix("model.")
        target_key = _simulator_target_key(key)
        if target_key is None:
            if not key.startswith(_UNUSED_SOURCE_PREFIXES):
                unmapped.append(key)
            continue
        merged[target_key] = _resized_value(value, target[target_key], target_key)
        action_time_loaded |= target_key.startswith("time.policy.")
    if unmapped:
        raise KeyError(f"video model keys without a DriveRSI target ({len(unmapped)}): {unmapped[:8]}")
    model.load_state_dict(merged, strict=True)
    print(f"[driversi-init] simulator tensors loaded={len(source)} action_time_loaded={action_time_loaded}")
    return action_time_loaded


SCENE_BRANCH = ("scene", "scene_gate", "norm4")


@torch.no_grad()
def initialize_from_simulator(model: nn.Module, *, action_time_loaded: bool = False) -> None:

    target = model.state_dict()
    merged = dict(target)

    def derive(target_key: str, source_key: str, *, alpha: bool = True) -> None:
        merged[target_key] = _resized_value(merged[source_key], target[target_key], target_key, alpha=alpha)

    for key in target:
        parts = key.split(".")
        if parts[0] == "blocks" and parts[3] in ("policy", "evaluator") and parts[2] not in SCENE_BRANCH:
            derive(key, ".".join(parts[:3] + ["simulator"] + parts[4:]))
        elif parts[0] in ("text_proj", "ego_encoder") and parts[1] in ("policy", "evaluator"):
            derive(key, ".".join([parts[0], "simulator"] + parts[2:]), alpha=parts[2] != "command_embed")
        elif parts[0] == "time" and (parts[1] == "evaluator" or (parts[1] == "policy" and not action_time_loaded)):
            derive(key, ".".join(["time", "simulator"] + parts[2:]))
    derive("final_scale_shift_table.policy", "final_scale_shift_table.simulator", alpha=False)
    model.load_state_dict(merged, strict=True)
    print(f"[driversi-init] simulator -> policy/evaluator derived (action_time_loaded={action_time_loaded})")


def save_initialization_payload(model: nn.Module, path: str | Path) -> None:

    config = getattr(model, "config", None)
    payload = {
        "format": "driversi-init-v1",
        "meta": {
            "model_class": model.__class__.__name__,
            "config": dict(vars(config)) if config is not None else {},
        },
        "model": {
            key: value.detach().to(device="cpu", dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
            for key, value in model.state_dict().items()
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_initialization_payload(model: nn.Module, path: str | Path) -> None:

    payload = torch.load(path, map_location="cpu", mmap=True)
    if not isinstance(payload, dict) or payload.get("format") != "driversi-init-v1":
        raise ValueError(f"Unsupported DriveRSI initialization payload (rebuild with scripts/build_init_payload.py): {path}")
    meta = payload.get("meta", {})
    if meta.get("model_class") not in (None, model.__class__.__name__):
        raise ValueError(
            f"Initialization payload model class {meta.get('model_class')!r} "
            f"does not match {model.__class__.__name__!r}"
        )
    payload_config = meta.get("config", {})
    model_config_obj = getattr(model, "config", None)
    model_config = vars(model_config_obj) if model_config_obj is not None else {}
    for name in ("layers", "simulator_dim", "policy_dim", "evaluator_dim", "joint_dim"):
        if name in payload_config and name in model_config and payload_config[name] != model_config[name]:
            raise ValueError(
                f"Initialization payload config mismatch for {name}: "
                f"{payload_config[name]!r} != {model_config[name]!r}"
            )
    state = payload.get("model")
    if not isinstance(state, dict):
        raise ValueError("Initialization payload does not contain a model state dict")
    model.load_state_dict(state, strict=True)

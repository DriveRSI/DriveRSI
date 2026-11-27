from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import PixArtAlphaTextProjection, Timesteps, TimestepEmbedding
from diffusers.models.normalization import FP32LayerNorm
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from utils.utils import data_seq_to_patch

from .cache import StageCache, validate_static_streams
from .lora import lora_stream
from .streams import STREAM_ORDER, expert_of, visible_key_streams


class _WanRotaryPosEmbed(nn.Module):

    def __init__(self, attention_head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        f_dim = attention_head_dim - 2 * (attention_head_dim // 3)
        h_dim = attention_head_dim // 3
        w_dim = attention_head_dim // 3
        self.f_freqs_base = 1.0 / (theta ** (torch.arange(0, f_dim, 2)[: f_dim // 2].double() / f_dim))
        self.h_freqs_base = 1.0 / (theta ** (torch.arange(0, h_dim, 2)[: h_dim // 2].double() / h_dim))
        self.w_freqs_base = 1.0 / (theta ** (torch.arange(0, w_dim, 2)[: w_dim // 2].double() / w_dim))

    def forward(self, grid_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            f = grid_ids[:, 0, :, None] * self.f_freqs_base.to(grid_ids.device)
            h = grid_ids[:, 1, :, None] * self.h_freqs_base.to(grid_ids.device)
            w = grid_ids[:, 2, :, None] * self.w_freqs_base.to(grid_ids.device)
            freqs = torch.cat((f, h, w), dim=-1).float()
            return torch.polar(torch.ones_like(freqs), freqs)


_SDPA_BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:

    with sdpa_kernel(_SDPA_BACKENDS):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:

    x_complex = torch.view_as_complex(
        x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)
    )
    x_complex = x_complex * freqs_cis[:, None]
    return torch.view_as_real(x_complex).flatten(-2).to(x.dtype)


@dataclass
class ModelConfig:
    video_input_dim: int = 48
    video_patch_size: tuple[int, int, int] = (1, 2, 2)
    action_input_dim: int = 3
    simulator_dim: int = 3072
    policy_dim: int = 1024
    evaluator_dim: int = 512
    joint_dim: int = 3072
    layers: int = 30
    heads: int = 24
    simulator_ffn_dim: int = 14336
    policy_ffn_dim: int = 4096
    evaluator_ffn_dim: int = 2048
    text_dim: int = 4096
    ego_velocity_acc_dim: int = 4
    ego_history_pose_dim: int = 12
    ego_command_classes: int = 4
    scene_dim: int = 256
    action_chunk_index: int = 0
    eps: float = 1e-6
    action_q01: tuple[float, ...] | None = None
    action_q99: tuple[float, ...] | None = None

    def expert_dims(self) -> dict[str, int]:

        return {"simulator": self.simulator_dim, "policy": self.policy_dim, "evaluator": self.evaluator_dim}

    def expert_ffn_dims(self) -> dict[str, int]:

        return {"simulator": self.simulator_ffn_dim, "policy": self.policy_ffn_dim, "evaluator": self.evaluator_ffn_dim}


class _ConditionAttention(nn.Module):

    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.heads = heads
        inner = heads * head_dim
        self.q = nn.Linear(dim, inner)
        self.k = nn.Linear(dim, inner)
        self.v = nn.Linear(dim, inner)
        self.out = nn.Linear(inner, dim)
        self.norm_q = nn.RMSNorm(inner, eps=eps, elementwise_affine=True)
        self.norm_k = nn.RMSNorm(inner, eps=eps, elementwise_affine=True)

    def project_condition(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        condition = condition.to(dtype=self.k.weight.dtype)
        b, length, _ = condition.shape
        k = self.norm_k(self.k(condition)).view(b, length, self.heads, -1).transpose(1, 2)
        v = self.v(condition).view(b, length, self.heads, -1).transpose(1, 2)
        return k, v

    def forward_with_kv(self, x: torch.Tensor, condition_k: torch.Tensor, condition_v: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=self.q.weight.dtype)
        b, length, _ = x.shape
        q = self.norm_q(self.q(x)).view(b, length, self.heads, -1).transpose(1, 2)
        out = _attention(q, condition_k, condition_v)
        return self.out(out.transpose(1, 2).reshape(b, length, -1))


class _EgoEncoder(nn.Module):

    def __init__(self, config: ModelConfig, dim: int) -> None:
        super().__init__()
        self.velocity_acc_mlp = nn.Sequential(
            nn.Linear(config.ego_velocity_acc_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.history_mlp = nn.Sequential(
            nn.Linear(config.ego_history_pose_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.command_embed = nn.Embedding(config.ego_command_classes, dim)

    def forward(
        self,
        velocity_acc: torch.Tensor,
        history_poses: torch.Tensor,
        command_ids: torch.Tensor,
    ) -> torch.Tensor:

        velocity_acc = velocity_acc.flatten(1)
        history_poses = history_poses.flatten(1)
        target_history_dim = self.history_mlp[0].in_features
        if history_poses.shape[-1] < target_history_dim:
            history_poses = F.pad(history_poses, (0, target_history_dim - history_poses.shape[-1]))
        elif history_poses.shape[-1] > target_history_dim:
            history_poses = history_poses[..., -target_history_dim:]
        velocity_token = self.velocity_acc_mlp(velocity_acc.to(dtype=self.velocity_acc_mlp[0].weight.dtype))
        history_token = self.history_mlp(history_poses.to(dtype=self.history_mlp[0].weight.dtype))
        command_ids = command_ids.flatten().long().clamp(0, self.command_embed.num_embeddings - 1)
        command_token = self.command_embed(command_ids)
        return torch.stack((velocity_token, history_token, command_token), dim=1)


def _evaluator_head(dim: int, out: int) -> nn.Sequential:

    return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, out))


class _ExpertTimeEmbedding(nn.Module):

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.timesteps = Timesteps(256, True, 0)
        self.time_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=dim)
        self.time_proj = nn.Linear(dim, dim * 6)
        self.act = nn.SiLU()

    def embed(self, timestep: torch.Tensor) -> torch.Tensor:
        freq = self.timesteps(timestep.reshape(-1))
        time_dtype = next(self.time_embedder.parameters()).dtype
        return self.time_embedder(freq.to(dtype=time_dtype))

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        temb = self.embed(timestep)
        return self.time_proj(self.act(temb)).view(-1, 6, self.dim)


class MoTBlock(nn.Module):

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        dims = config.expert_dims()
        ffn_dims = config.expert_ffn_dims()
        head_dim = config.joint_dim // config.heads
        self.norm1 = nn.ModuleDict({e: FP32LayerNorm(d, config.eps, elementwise_affine=False) for e, d in dims.items()})
        self.q = nn.ModuleDict({e: nn.Linear(d, config.joint_dim) for e, d in dims.items()})
        self.k = nn.ModuleDict({e: nn.Linear(d, config.joint_dim) for e, d in dims.items()})
        self.v = nn.ModuleDict({e: nn.Linear(d, config.joint_dim) for e, d in dims.items()})
        self.norm_q = nn.ModuleDict({e: nn.RMSNorm(config.joint_dim, eps=config.eps, elementwise_affine=True) for e in dims})
        self.norm_k = nn.ModuleDict({e: nn.RMSNorm(config.joint_dim, eps=config.eps, elementwise_affine=True) for e in dims})
        self.joint_out = nn.ModuleDict({e: nn.Linear(config.joint_dim, d) for e, d in dims.items()})
        self.scale_shift_table = nn.ParameterDict({e: nn.Parameter(torch.randn(6, d) / d**0.5) for e, d in dims.items()})
        self.text = nn.ModuleDict({e: _ConditionAttention(d, config.heads, head_dim, config.eps) for e, d in dims.items()})
        self.ego = nn.ModuleDict({e: _ConditionAttention(d, config.heads, head_dim, config.eps) for e, d in dims.items()})
        self.scene = nn.ModuleDict({e: _ConditionAttention(d, config.heads, head_dim, config.eps) for e, d in dims.items()})
        self.scene_gate = nn.ParameterDict({e: nn.Parameter(torch.ones(1, 1, d)) for e, d in dims.items()})
        self.norm2 = nn.ModuleDict({e: FP32LayerNorm(d, config.eps, elementwise_affine=True) for e, d in dims.items()})
        self.norm3 = nn.ModuleDict({e: FP32LayerNorm(d, config.eps, elementwise_affine=True) for e, d in dims.items()})
        self.norm4 = nn.ModuleDict({e: FP32LayerNorm(d, config.eps, elementwise_affine=True) for e, d in dims.items()})
        self.ffn_norm = nn.ModuleDict({e: FP32LayerNorm(d, config.eps, elementwise_affine=False) for e, d in dims.items()})
        self.ffn = nn.ModuleDict({e: FeedForward(d, inner_dim=ffn_dims[e], activation_fn="gelu-approximate") for e, d in dims.items()})
        for e in dims:
            nn.init.zeros_(self.scene[e].out.weight)
            nn.init.zeros_(self.scene[e].out.bias)
        self.lora_streams: dict[str, frozenset[str]] = {}

    def forward(self, mode: str, *args, **kwargs):

        if mode == "joint":
            return self._joint(*args, **kwargs)
        if mode == "prefill":
            return self._prefill(*args, **kwargs)
        if mode == "decode":
            return self._decode(*args, **kwargs)
        raise ValueError(f"Unknown block mode: {mode!r}")

    def _project(self, stream: str, x: torch.Tensor, temb: torch.Tensor, rotary: torch.Tensor):

        e = expert_of(stream)
        params = self.scale_shift_table[e][None] + temb
        shift, scale, gate, c_shift, c_scale, c_gate = params.unbind(1)
        y = (self.norm1[e](x.float()) * (1.0 + scale[:, None]) + shift[:, None]).to(x.dtype)
        b, length, _ = y.shape
        heads = self.config.heads
        with lora_stream(stream):
            q = self.norm_q[e](self.q[e](y)).view(b, length, heads, -1).transpose(1, 2)
            k = self.norm_k[e](self.k[e](y)).view(b, length, heads, -1).transpose(1, 2)
            v = self.v[e](y).view(b, length, heads, -1).transpose(1, 2)
        q = _apply_rotary_emb(q, rotary)
        k = _apply_rotary_emb(k, rotary)
        return q, k, v, (gate[:, None], c_shift[:, None], c_scale[:, None], c_gate[:, None])

    def _condition_owner(self, stream: str) -> tuple:

        e = expert_of(stream)
        return (e, stream in self.lora_streams[e]) if e in self.lora_streams else (e,)

    def _condition_kv(self, stream: str, conditions: dict[str, dict[str, torch.Tensor]]):

        e = expert_of(stream)
        with lora_stream(stream):
            return {
                name: getattr(self, name)[e].project_condition(conditions[name][e])
                for name in ("text", "ego", "scene")
            }

    def _finish(self, stream, x, q, kv, condition_kv, modulation):

        e = expert_of(stream)
        visible = visible_key_streams(stream, tuple(kv))
        key = torch.cat([kv[s][0] for s in visible], dim=2)
        value = torch.cat([kv[s][1] for s in visible], dim=2)
        attended = _attention(q, key, value)
        attended = attended.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.config.joint_dim)
        gate, c_shift, c_scale, c_gate = modulation
        with lora_stream(stream):
            x = x + self.joint_out[e](attended) * gate
            for name, norm in (("text", self.norm2), ("ego", self.norm3), ("scene", self.norm4)):
                condition_k, condition_v = condition_kv[name]
                branch_out = getattr(self, name)[e].forward_with_kv(norm[e](x.float()).type_as(x), condition_k, condition_v)
                if name == "scene":
                    branch_out = branch_out * self.scene_gate[e].to(dtype=x.dtype)
                x = x + branch_out
        y = self.ffn_norm[e](x.float()) * (1.0 + c_scale.float()) + c_shift.float()
        ffn_dtype = next(self.ffn[e].parameters()).dtype
        delta = self.ffn[e](y.to(dtype=ffn_dtype)).to(dtype=x.dtype)
        return x + delta * c_gate.to(dtype=x.dtype)

    def _joint(self, streams, temb, conditions, rotary, detach_streams=None):

        detach_streams = detach_streams or set()
        names = [name for name in STREAM_ORDER if name in streams]
        projected = {}
        for name in names:
            with torch.no_grad() if name in detach_streams else nullcontext():
                projected[name] = self._project(name, streams[name], temb[name], rotary[name])
        kv = {name: projected[name][1:3] for name in names}
        condition_kv = {}
        outputs = {}
        for name in names:
            detached = name in detach_streams
            owner = (*self._condition_owner(name), detached)
            with torch.no_grad() if detached else nullcontext():
                if owner not in condition_kv:
                    condition_kv[owner] = self._condition_kv(name, conditions)
                q, _, _, modulation = projected[name]
                outputs[name] = self._finish(name, streams[name], q, kv, condition_kv[owner], modulation)
        return outputs

    @torch.no_grad()
    def _prefill(self, streams, temb, conditions, rotary, static_streams, active_stream):

        projected = {name: self._project(name, streams[name], temb[name], rotary[name]) for name in static_streams}
        static_kv = {name: projected[name][1:3] for name in static_streams}
        condition_kv = {}
        outputs = {}
        for name in static_streams:
            owner = self._condition_owner(name)
            if owner not in condition_kv:
                condition_kv[owner] = self._condition_kv(name, conditions)
            q, _, _, modulation = projected[name]
            outputs[name] = self._finish(name, streams[name], q, static_kv, condition_kv[owner], modulation)
        active_owner = self._condition_owner(active_stream)
        if active_owner not in condition_kv:
            condition_kv[active_owner] = self._condition_kv(active_stream, conditions)
        return outputs, static_kv, condition_kv[active_owner]

    def _decode(self, x, temb, static_kv, static_streams, active_stream, rotary, condition_kv, conditions=None):

        if condition_kv is None:
            condition_kv = self._condition_kv(active_stream, conditions)
        q, k, v, modulation = self._project(active_stream, x, temb, rotary)
        kv = {**{name: static_kv[name] for name in static_streams}, active_stream: (k, v)}
        return self._finish(active_stream, x, q, kv, condition_kv, modulation)


class WorldActionModel(nn.Module):

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        dims = self.config.expert_dims()
        video_patch_width = self.config.video_input_dim * math.prod(self.config.video_patch_size)
        self.video_in = nn.Linear(video_patch_width, self.config.simulator_dim)
        self.video_out = nn.Linear(self.config.simulator_dim, video_patch_width)
        self.action_in = nn.Linear(self.config.action_input_dim, self.config.policy_dim)
        self.action_out = nn.Linear(self.config.policy_dim, self.config.action_input_dim)
        self.text_proj = nn.ModuleDict(
            {e: PixArtAlphaTextProjection(self.config.text_dim, d, act_fn="gelu_tanh") for e, d in dims.items()}
        )
        self.ego_encoder = nn.ModuleDict({e: _EgoEncoder(self.config, d) for e, d in dims.items()})
        self.scene_proj = nn.ModuleDict(
            {e: PixArtAlphaTextProjection(self.config.scene_dim, d, act_fn="gelu_tanh") for e, d in dims.items()}
        )
        self.final_norm = nn.ModuleDict(
            {
                "simulator": FP32LayerNorm(self.config.simulator_dim, 1e-6, elementwise_affine=False),
                "policy": FP32LayerNorm(self.config.policy_dim, 1e-6, elementwise_affine=False),
            }
        )
        self.final_scale_shift_table = nn.ParameterDict(
            {
                "simulator": nn.Parameter(torch.randn(1, 2, self.config.simulator_dim) / self.config.simulator_dim**0.5),
                "policy": nn.Parameter(torch.randn(1, 2, self.config.policy_dim) / self.config.policy_dim**0.5),
            }
        )
        self.rope = _WanRotaryPosEmbed(self.config.joint_dim // self.config.heads)
        self.blocks = nn.ModuleList([MoTBlock(self.config) for _ in range(self.config.layers)])
        self.time = nn.ModuleDict({e: _ExpertTimeEmbedding(d) for e, d in dims.items()})
        self.evaluator_input = nn.Sequential(
            nn.Linear(24, 1024), nn.ReLU(), nn.Linear(1024, self.config.evaluator_dim)
        )
        self.evaluator_norm = nn.LayerNorm(self.config.evaluator_dim)
        self.evaluator_heads = nn.ModuleList([_evaluator_head(self.config.evaluator_dim, 1) for _ in range(6)])


    def forward(self, mode: str, *args, **kwargs):
        if mode == "atv_packed":
            return self._atv_packed(*args, **kwargs)
        if mode == "raw":
            return self._raw(*args, **kwargs)
        if mode == "score":
            return self._score(*args, **kwargs)
        if mode == "prefill_stage":
            return self._prefill_stage(*args, **kwargs)
        if mode == "cached_velocity":
            return self._cached_velocity(*args, **kwargs)
        raise ValueError(f"Unknown WorldActionModel mode: {mode!r}")

    def forward_atv_packed(self, *args, **kwargs) -> dict[str, torch.Tensor]:
        return self("atv_packed", *args, **kwargs)

    def forward_raw(self, *args, **kwargs) -> torch.Tensor:
        return self("raw", *args, **kwargs)

    def forward_score(self, *args, **kwargs) -> torch.Tensor:
        return self("score", *args, **kwargs)

    def prefill_stage(self, *args, **kwargs) -> StageCache:
        return self("prefill_stage", *args, **kwargs)

    def cached_velocity(self, *args, **kwargs) -> torch.Tensor:
        return self("cached_velocity", *args, **kwargs)


    def value_token(self, action: torch.Tensor) -> torch.Tensor:
        flat = action.detach().flatten(1)
        if flat.shape[1] != 24:
            raise ValueError(f"DriveRSI evaluator expects [B,8,3] action, got {tuple(action.shape)}")
        return self.evaluator_input(flat.to(dtype=self.evaluator_input[0].weight.dtype)).unsqueeze(1)

    def _patch_video(self, latent: torch.Tensor) -> torch.Tensor:

        b, c, f, h, w = latent.shape
        p1, p2, p3 = self.config.video_patch_size
        latent = latent.reshape(b, c, f // p1, p1, h // p2, p2, w // p3, p3)
        return latent.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(
            b, (f // p1) * (h // p2) * (w // p3), c * p1 * p2 * p3
        )

    def _unpatch_video(self, tokens: torch.Tensor, shape: torch.Size) -> torch.Tensor:

        b, _, f, h, w = shape
        return data_seq_to_patch(self.config.video_patch_size, tokens, f, h, w, batch_size=b)

    def _video_grid(self, latent: torch.Tensor, frame_offset: int = 0) -> torch.Tensor:
        _, _, f, h, w = latent.shape
        p1, p2, p3 = self.config.video_patch_size
        f_ids = torch.arange(f // p1, device=latent.device, dtype=torch.float32)
        h_ids = torch.arange(h // p2, device=latent.device, dtype=torch.float32)
        w_ids = torch.arange(w // p3, device=latent.device, dtype=torch.float32)
        grid = torch.stack(torch.meshgrid(f_ids, h_ids, w_ids, indexing="ij"), dim=0)
        grid[0] = grid[0] + frame_offset
        return grid.reshape(3, -1).unsqueeze(0).expand(latent.shape[0], -1, -1)

    def _action_grid(self, action: torch.Tensor) -> torch.Tensor:
        grid = torch.zeros((action.shape[0], 3, action.shape[1]), device=action.device)
        fractions = torch.arange(
            1, action.shape[1] + 1, device=action.device, dtype=grid.dtype
        ) / (action.shape[1] + 1)
        grid[:, 0] = self.config.action_chunk_index + fractions
        grid[:, 1:] = -1.0
        return grid

    def _stream_rotary(self, raw_streams: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:

        rotary = {}
        for name, value in raw_streams.items():
            if name == "observation":
                grid = self._video_grid(value, frame_offset=0)
            elif name == "future":
                grid = self._video_grid(value, frame_offset=1)
            elif expert_of(name) == "policy":
                grid = self._action_grid(value)
            else:
                grid = torch.zeros((value.shape[0], 3, value.shape[1]), device=value.device)
            rotary[name] = self.rope(grid)
        return rotary

    def _build_temb(self, sigma: dict[str, torch.Tensor], streams) -> dict[str, torch.Tensor]:

        return {name: self.time[expert_of(name)](sigma[name].float().reshape(-1) * 1000.0) for name in streams}

    def _encode_streams(self, raw_streams: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        encoded = {}
        for name, value in raw_streams.items():
            if expert_of(name) == "simulator":
                encoded[name] = self.video_in(self._patch_video(value).to(dtype=self.video_in.weight.dtype))
            else:
                encoded[name] = self.action_in(value.to(dtype=self.action_in.weight.dtype))
        return encoded

    def _prepare_conditions(self, conditions: dict, experts) -> dict:

        def embed(projection: PixArtAlphaTextProjection, value: torch.Tensor) -> torch.Tensor:
            return projection(value.to(dtype=projection.linear_1.weight.dtype))

        return {
            "text": {e: embed(self.text_proj[e], conditions["text"]) for e in experts},
            "ego": {e: self.ego_encoder[e](*conditions["ego_raw"]) for e in experts},
            "scene": {e: embed(self.scene_proj[e], conditions["scene"]) for e in experts},
        }


    def _final_readout(self, stream: str, hidden: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:

        e = expert_of(stream)
        temb = self.time[e].embed(sigma.float().reshape(-1) * 1000.0)
        params = self.final_scale_shift_table[e] + temb[:, None, :]
        shift, scale = params.unbind(1)
        normalized = self.final_norm[e](hidden.float())
        return (normalized * (1.0 + scale[:, None]) + shift[:, None]).type_as(hidden)

    def _action_velocity(self, hidden: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.action_out(self._final_readout("action", hidden, sigma))

    def _video_velocity(self, hidden: torch.Tensor, sigma: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        return self._unpatch_video(self.video_out(self._final_readout("future", hidden, sigma)), shape)

    def _run_blocks(self, streams, temb, conditions, rotary, detach_streams=None):
        for block in self.blocks:
            streams = block("joint", streams, temb, conditions, rotary, detach_streams=detach_streams)
        return streams


    def _atv_packed(
        self,
        observation: torch.Tensor,
        noisy_action: torch.Tensor,
        clean_action: torch.Tensor,
        noisy_video: torch.Tensor,
        sigma_action: torch.Tensor,
        sigma_video: torch.Tensor,
        conditions: dict,
    ) -> dict[str, torch.Tensor]:

        if noisy_action.shape != clean_action.shape:
            raise ValueError("ATV packed action copies must have identical shapes")
        if noisy_action.ndim != 3 or noisy_action.shape[-1] != self.config.action_input_dim:
            raise ValueError(f"Expected packed actions [B,8,{self.config.action_input_dim}]")
        if observation.ndim != 5 or noisy_video.ndim != 5:
            raise ValueError("ATV packed video inputs must be [B,C,F,H,W]")
        raw_streams = {"observation": observation, "action_noisy": noisy_action, "action_clean": clean_action, "future": noisy_video}
        zeros = torch.zeros_like(sigma_action)
        sigma = {"observation": zeros, "action_noisy": sigma_action, "action_clean": zeros, "future": sigma_video}
        hidden = self._run_blocks(
            self._encode_streams(raw_streams),
            self._build_temb(sigma, raw_streams),
            self._prepare_conditions(conditions, ("simulator", "policy")),
            self._stream_rotary(raw_streams),
        )
        return {
            "action_velocity": self._action_velocity(hidden["action_noisy"], sigma_action),
            "future_velocity": self._video_velocity(hidden["future"], sigma_video, noisy_video.shape),
        }

    def _raw(
        self,
        raw_streams: dict[str, torch.Tensor],
        sigma: dict[str, torch.Tensor],
        conditions: dict,
        output_stream: str,
    ) -> torch.Tensor:

        hidden = self._run_blocks(
            self._encode_streams(raw_streams),
            self._build_temb(sigma, raw_streams),
            self._prepare_conditions(conditions, {expert_of(name) for name in raw_streams}),
            self._stream_rotary(raw_streams),
        )
        if output_stream == "action":
            return self._action_velocity(hidden["action"], sigma["action"])
        if output_stream == "future":
            return self._video_velocity(hidden["future"], sigma["future"], raw_streams["future"].shape)
        raise ValueError(f"Unsupported output stream: {output_stream!r}")

    def _score(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        future_sigma: torch.Tensor,
        conditions: dict,
    ) -> torch.Tensor:

        raw_streams = {"observation": observation.detach(), "action": action.detach(), "future": future.detach()}
        zeros = torch.zeros(observation.shape[0], device=observation.device)
        sigma = {"observation": zeros, "action": zeros, "future": future_sigma, "value": zeros}
        with torch.no_grad():
            frozen = self._prepare_conditions(conditions, ("simulator", "policy"))
            streams = self._encode_streams(raw_streams)
        own = self._prepare_conditions(conditions, ("evaluator",))
        prepared = {name: {**frozen[name], **own[name]} for name in own}
        streams["value"] = self.value_token(action)
        rotary = self._stream_rotary({**raw_streams, "value": streams["value"]})
        hidden = self._run_blocks(
            streams, self._build_temb(sigma, streams), prepared, rotary, detach_streams={"observation", "action", "future"}
        )
        token = self.evaluator_norm(hidden["value"][:, 0].to(dtype=self.evaluator_norm.weight.dtype))
        return torch.cat([head(token).float() for head in self.evaluator_heads], dim=-1)

    @torch.no_grad()
    def _prefill_stage(
        self,
        raw_streams: dict[str, torch.Tensor],
        sigma: dict[str, torch.Tensor],
        conditions: dict,
        *,
        stage: str,
        static_streams: tuple[str, ...],
        active_stream: str,
    ) -> StageCache:

        if not static_streams or active_stream in static_streams:
            raise ValueError("A stage needs distinct static and active streams")
        validate_static_streams(static_streams, active_stream)
        if any(name not in raw_streams for name in (*static_streams, active_stream)):
            raise ValueError("Stage cache streams do not match raw inputs")
        prepared = self._prepare_conditions(conditions, {expert_of(name) for name in (*static_streams, active_stream)})
        rotary = self._stream_rotary(raw_streams)
        streams = self._encode_streams({name: raw_streams[name] for name in static_streams})
        temb = self._build_temb(sigma, static_streams)
        layer_static, layer_conditions = [], []
        for block in self.blocks:
            streams, static_kv, condition_kv = block("prefill", streams, temb, prepared, rotary, static_streams, active_stream)
            layer_static.append(static_kv)
            layer_conditions.append(condition_kv)
        active_expert = expert_of(active_stream)
        return StageCache(
            stage=stage,
            active_stream=active_stream,
            static_streams=tuple(static_streams),
            static_kv=tuple(layer_static),
            condition_kv=tuple(layer_conditions),
            active_rotary=rotary[active_stream],
            batch_size=raw_streams[active_stream].shape[0],
            active_conditions={name: {active_expert: embedded[active_expert]} for name, embedded in prepared.items()},
        )

    def _cached_velocity(
        self,
        raw_active: torch.Tensor,
        sigma_active: torch.Tensor,
        cache: StageCache,
        *,
        stage: str | None = None,
        fresh_conditions: bool = False,
    ) -> torch.Tensor:

        with nullcontext() if fresh_conditions else torch.no_grad():
            cache.validate(stage=stage, batch_size=raw_active.shape[0])
            if len(self.blocks) != len(cache.static_kv):
                raise ValueError("Stage cache layer count does not match the model")
            active = self._encode_streams({cache.active_stream: raw_active})[cache.active_stream]
            if active.shape[1] != cache.active_rotary.shape[1]:
                raise ValueError("Stage cache active token count does not match the input")
            temb = self._build_temb({cache.active_stream: sigma_active}, (cache.active_stream,))[cache.active_stream]
            for block, static_kv, condition_kv in zip(self.blocks, cache.static_kv, cache.condition_kv, strict=True):
                active = block(
                    "decode", active, temb, static_kv, cache.static_streams, cache.active_stream, cache.active_rotary,
                    None if fresh_conditions else condition_kv, cache.active_conditions,
                )
            if expert_of(cache.active_stream) == "policy":
                return self._action_velocity(active, sigma_active)
            return self._video_velocity(active, sigma_active, raw_active.shape)

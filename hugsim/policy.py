from __future__ import annotations

import logging
import os

import numpy as np
import torch

from configs import VA_CONFIGS
from modules.scene import SceneConditionEncoder
from modules.world_action_model import _WanRotaryPosEmbed
from modules.utils import PromptEncoder, encode_video_latents, load_text_encoder, load_tokenizer, load_vae
from src.navsim.stages import run_action_then_video
from src.navsim.train_model import build_conditions, build_model
from utils.navsim_actions import actions_to_trajectory
from utils.scheduler import FlowMatchScheduler

LOGGER = logging.getLogger(__name__)
SEED = 0


class HugsimPolicy:
    def __init__(
        self,
        checkpoint: str,
        device: str | torch.device = "cuda",
        scene_weights: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.config = config = VA_CONFIGS["navsim_cfg"]

        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        with torch.device("meta"):
            model = build_model(config)
        model.rope = _WanRotaryPosEmbed(model.config.joint_dim // model.config.heads)
        model.load_state_dict(state["model"], strict=True, assign=True)
        self.model = model.to(device=self.device, dtype=config.param_dtype).eval().requires_grad_(False)
        self.scene_encoder = SceneConditionEncoder(scene_weights or config.scene_weights, output_dim=self.model.config.scene_dim)
        self.scene_encoder.load_state_dict(state["scene_encoder"], strict=True)
        self.scene_encoder = self.scene_encoder.to(self.device).eval()
        del state

        root = config.wan22_pretrained_model_name_or_path
        self.vae = load_vae(os.path.join(root, "vae"), torch_dtype=config.param_dtype, torch_device="cpu")
        self.vae.decoder = self.vae.post_quant_conv = None
        self.vae = self.vae.to(self.device).eval()
        text_encoder = load_text_encoder(
            os.path.join(root, "text_encoder"), torch_dtype=config.param_dtype, torch_device=self.device
        ).eval()
        self.prompt_encoder = PromptEncoder(
            load_tokenizer(os.path.join(root, "tokenizer")), text_encoder, config.text_max_length, config.param_dtype, self.device
        )
        self.prompt_encoder(list(config.command_prompts))
        self.prompt_encoder.text_encoder = None
        del text_encoder
        torch.cuda.empty_cache()

        self.action_scheduler = FlowMatchScheduler(
            num_inference_steps=config.action_num_inference_steps, shift=config.action_snr_shift, sigma_min=0.0, extra_one_step=True
        )
        self.video_scheduler = FlowMatchScheduler(
            num_inference_steps=config.video_num_inference_steps, shift=config.snr_shift, sigma_min=0.0, extra_one_step=True
        )
        LOGGER.info("Loaded %s (%.2f GiB allocated)", checkpoint, self._memory_gib(torch.cuda.memory_allocated))

    def _memory_gib(self, statistic) -> float:
        return statistic(self.device) / 2**30 if self.device.type == "cuda" else 0.0

    @torch.no_grad()
    def predict_batch(self, requests: list[dict]) -> np.ndarray:

        observation, conditions = self._encode(requests)
        action = run_action_then_video(
            self.model, observation, conditions, self.action_scheduler, self.video_scheduler, mode="wam",
            generators=[torch.Generator(device=self.device).manual_seed(SEED) for _ in requests],
            action_steps=self.config.action_num_inference_steps, video_steps=self.config.video_num_inference_steps,
        )["action"]
        return self._trajectories(action[:, None], (len(requests), 1, 8, 3))[:, 0]

    def _encode(self, requests: list[dict]) -> tuple:

        batch = self._batch(requests)
        observation, _ = encode_video_latents(self.vae, batch["images"].to(self.device), self.config.height, self.config.width)
        return observation, build_conditions(batch, self.prompt_encoder, self.scene_encoder, self.device)

    def _trajectories(self, actions: torch.Tensor, expected_shape: tuple) -> np.ndarray:

        norm = self.config.norm_stat
        trajectory = actions_to_trajectory(actions.flatten(0, 1), norm["q01"], norm["q99"]).unflatten(0, actions.shape[:2])
        trajectory = trajectory.cpu().numpy()
        if trajectory.shape != expected_shape:
            raise ValueError(f"model trajectories must have shape {expected_shape}; got {trajectory.shape}")
        if not np.isfinite(trajectory).all():
            raise ValueError("model trajectory contains non-finite values")
        return trajectory

    def _batch(self, requests: list[dict]) -> dict:

        def stack(key: str) -> torch.Tensor:
            return torch.from_numpy(np.stack([request[key] for request in requests]))

        command_ids = [request["command_id"] for request in requests]
        return {
            "images": stack("front").permute(0, 3, 1, 2)[:, None],
            "scene_images": stack("scene").permute(0, 1, 4, 2, 3),
            "prompt": [self.config.command_prompts[command_id] for command_id in command_ids],
            "command_id": torch.tensor(command_ids, dtype=torch.long),
            "ego_velocity_acc": stack("ego_velocity_acc"),
            "history_poses": stack("history_poses"),
        }

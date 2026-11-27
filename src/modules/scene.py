from __future__ import annotations

import torch
from torch import nn

from .scene_encoder.dinov2 import DinoV2SceneEncoder
from .scene_encoder.preprocess import SCENE_IMAGE_HW, SCENE_IMAGE_WH, normalize_scene_images


class SceneConditionEncoder(nn.Module):

    num_cams = 4
    num_scene_tokens = 16

    def __init__(self, model_weights: str, output_dim: int = 256, lora_rank: int = 32) -> None:
        super().__init__()
        if not model_weights:
            raise ValueError("SceneConditionEncoder needs the DINOv2 weights file (--scene-weights)")
        self.encoder = DinoV2SceneEncoder(model_weights, SCENE_IMAGE_WH, self.num_scene_tokens, output_dim, lora_rank)
        self.scene_tokens = nn.Parameter(
            torch.randn(1, self.num_cams, self.num_scene_tokens, self.encoder.num_features) * 1e-6
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:

        if images.ndim != 5 or tuple(images.shape[1:]) != (self.num_cams, 3, *SCENE_IMAGE_HW):
            raise ValueError(f"Scene encoder expects [B,4,3,{SCENE_IMAGE_HW[0]},{SCENE_IMAGE_HW[1]}], got {tuple(images.shape)}")
        images = normalize_scene_images(images)
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16):
            return self.encoder(images, self.scene_tokens.expand(images.shape[0], -1, -1, -1))

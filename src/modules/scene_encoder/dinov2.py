import math

import numpy as np
import timm
import torch
from einops import rearrange
from timm.models.vision_transformer import VisionTransformer
from torch import nn

from .grid_mask import GridMask

MODEL_NAME = "timm/vit_small_patch14_reg4_dinov2.lvd142m"


class _SceneTokenViT(VisionTransformer):

    def forward_features(self, x: torch.Tensor, scene_tokens: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), self.reg_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = torch.cat([scene_tokens, x], dim=1)
        x = self.pos_drop(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)
        x = self.blocks(x)
        return self.norm(x)


class _LoRAQKV(nn.Module):

    def __init__(self, qkv: nn.Linear, linear_a_q: nn.Linear, linear_b_q: nn.Linear, linear_a_v: nn.Linear,
                 linear_b_v: nn.Linear) -> None:
        super().__init__()
        self.qkv = qkv
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.dim = qkv.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))
        qkv[:, :, : self.dim] += new_q
        qkv[:, :, -self.dim :] += new_v
        return qkv


class _LoRAViT(nn.Module):

    def __init__(self, vit: _SceneTokenViT, r: int) -> None:
        super().__init__()
        self.w_As = nn.ModuleList()
        self.w_Bs = nn.ModuleList()
        for param in vit.parameters():
            param.requires_grad = False
        for block in vit.blocks:
            qkv = block.attn.qkv
            dim = qkv.in_features
            a_q, b_q = nn.Linear(dim, r, bias=False), nn.Linear(r, dim, bias=False)
            a_v, b_v = nn.Linear(dim, r, bias=False), nn.Linear(r, dim, bias=False)
            self.w_As.extend([a_q, a_v])
            self.w_Bs.extend([b_q, b_v])
            block.attn.qkv = _LoRAQKV(qkv, a_q, b_q, a_v, b_v)
        for w_a in self.w_As:
            nn.init.kaiming_uniform_(w_a.weight, a=math.sqrt(5))
        for w_b in self.w_Bs:
            nn.init.zeros_(w_b.weight)
        self.lora_vit = vit

    def forward(self, x: torch.Tensor, scene_tokens: torch.Tensor) -> torch.Tensor:
        return self.lora_vit.forward_features(x, scene_tokens)


class DinoV2SceneEncoder(nn.Module):

    def __init__(self, model_weights: str, image_wh: tuple[int, int], num_scene_tokens: int, output_dim: int,
                 lora_rank: int) -> None:
        super().__init__()
        self.num_scene_tokens = num_scene_tokens
        np_load = np.load
        np.load = lambda *a, **k: np_load(*a, allow_pickle=True, **k)
        try:
            options = dict(pretrained=True, img_size=(image_wh[1], image_wh[0]), num_classes=0, in_chans=3)
            try:
                self.model = timm.create_model(MODEL_NAME, pretrained_cfg_overlay={"file": model_weights}, **options)
            except Exception:
                self.model = timm.create_model(MODEL_NAME, **options)
        finally:
            np.load = np_load
        self.model.__class__ = _SceneTokenViT
        self.num_features = self.model.num_features
        self.neck = nn.Linear(self.model.num_features, output_dim)
        self.model = _LoRAViT(self.model, r=lora_rank)
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)

    def forward(self, images: torch.Tensor, scene_tokens: torch.Tensor) -> torch.Tensor:
        b, n = images.shape[:2]
        images = self.grid_mask(rearrange(images, "b n c h w -> (b n) c h w"))
        tokens = self.model(images, rearrange(scene_tokens, "b n t c -> (b n) t c"))
        tokens = self.neck(tokens[:, : self.num_scene_tokens])
        return rearrange(tokens, "(b n) t c -> b (n t) c", b=b, n=n)

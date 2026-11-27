import os
from pathlib import Path

import torch
from easydict import EasyDict

_CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"

navsim_cfg = EasyDict(__name__="Config: DriveRSI on NAVSIM")

navsim_cfg.param_dtype = torch.bfloat16
navsim_cfg.patch_size = (1, 2, 2)

navsim_cfg.wan22_pretrained_model_name_or_path = os.environ.get("DRIVERSI_WAN22", str(_CHECKPOINTS / "wan22_navsim"))
navsim_cfg.transformer_pretrained_model_name_or_path = os.environ.get("DRIVERSI_VIDEO_INIT", str(_CHECKPOINTS / "video_init"))
navsim_cfg.scene_weights = os.environ.get(
    "DRIVERSI_DINOV2", str(_CHECKPOINTS / "vit_small_patch14_reg4_dinov2.lvd142m" / "model.safetensors")
)

navsim_cfg.load_worker = 16
navsim_cfg.save_interval = 5000

navsim_cfg.learning_rate = 1e-4
navsim_cfg.simulator_learning_rate = 5e-6
navsim_cfg.policy_evaluator_learning_rate = 5e-5
navsim_cfg.beta1 = 0.9
navsim_cfg.beta2 = 0.95
navsim_cfg.weight_decay = 0.1
navsim_cfg.warmup_steps = 500
navsim_cfg.seed = 0
navsim_cfg.batch_size = 16
navsim_cfg.lr_decay_milestones = [15000]
navsim_cfg.lr_decay_gamma = 0.5

navsim_cfg.height = 256
navsim_cfg.width = 448
navsim_cfg.text_max_length = 512

navsim_cfg.action_dim = 3
navsim_cfg.future_action_steps = 8
navsim_cfg.future_image_indices = [1, 3, 5, 7]
navsim_cfg.history_num_frames = 4

navsim_cfg.snr_shift = 5.0
navsim_cfg.action_snr_shift = 1.0

navsim_cfg.command_prompts = [
    "autonomous driving scene, the intended route is to the left.",
    "autonomous driving scene, the intended route is straight.",
    "autonomous driving scene, the intended route is to the right.",
    "autonomous driving scene, the driving command is unknown.",
]

navsim_cfg.used_action_channel_ids = [0, 1, 2]

navsim_cfg.norm_stat = {
    "q01": [-0.01582209, -1.76743735, -0.18790549],
    "q99": [6.15755262, 2.46998216, 0.18174374],
}

navsim_cfg.stage = 1
navsim_cfg.wam_ratio = 0.85
navsim_cfg.acwm_ratio = 0.10
navsim_cfg.vm_ratio = 0.05
navsim_cfg.stage2_wam_ratio = 0.25
navsim_cfg.stage2_acwm_ratio = 0.15
navsim_cfg.stage2_vm_ratio = 0.60
navsim_cfg.action_num_inference_steps = 10
navsim_cfg.video_num_inference_steps = 5
navsim_cfg.vm_noisy_video_condition_prob = 0.5

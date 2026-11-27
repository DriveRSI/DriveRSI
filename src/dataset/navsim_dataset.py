import logging
import os
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from modules.scene_encoder.preprocess import SCENE_IMAGE_HW, resize_scene_image
from utils.navsim_actions import future_trajectory_to_actions
from utils.navsim_images import downsample_front_image, read_camera_image

logger = logging.getLogger(__name__)

class NavSimEpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, config, *, require_future_trajectory: bool = True, require_future_images: bool = True):
        self.config = config
        self.data_root = Path(config.dataset_path)
        self.sample_files = sorted(self.data_root.glob("sample_*.pkl"))
        if len(self.sample_files) == 0:
            raise FileNotFoundError(f"No NavSim samples found under {self.data_root}")

        self.image_future_indices = list(config.future_image_indices)
        self.require_future_trajectory = bool(require_future_trajectory)
        self.require_future_images = bool(require_future_images)
        self.action_future_steps = int(config.future_action_steps)
        self.command_prompts = list(config.command_prompts)
        norm_stat = config.norm_stat
        self.actions_q01 = torch.tensor(norm_stat["q01"], dtype=torch.float32)
        self.actions_q99 = torch.tensor(norm_stat["q99"], dtype=torch.float32)
        self.action_channel_ids = list(config.used_action_channel_ids)
        self.history_dim = int(config.history_num_frames)

        if self.action_future_steps != 8:
            raise ValueError("DriveRSI NAVSIM uses one 8-waypoint action chunk")
        if int(config.action_dim) != 3:
            raise ValueError("DriveRSI NAVSIM actions must have [dx, dy, dheading]")

    def __len__(self):
        return len(self.sample_files)

    def _driving_command_to_index(self, driving_command: torch.Tensor) -> int:
        return int(torch.argmax(driving_command).item())

    def _build_prompt(self, command_index: int) -> str:
        command_index = max(0, min(command_index, len(self.command_prompts) - 1))
        return self.command_prompts[command_index]

    def _build_action_tensor(self, sample):
        future_traj = sample.get("future_trajectory")
        if future_traj is None:
            if self.require_future_trajectory:
                raise KeyError("sample is missing future_trajectory required for training")
            actions = torch.zeros((self.action_future_steps, self.config.action_dim), dtype=torch.float32)
            return actions, torch.zeros_like(actions, dtype=torch.bool)
        if len(future_traj) < self.action_future_steps:
            raise ValueError(
                f"Sample only has {len(future_traj)} future steps, expected at least {self.action_future_steps}"
            )

        actions = future_trajectory_to_actions(future_traj, self.actions_q01, self.actions_q99)
        actions_mask = torch.ones_like(actions, dtype=torch.bool)
        return actions, actions_mask

    def _front_and_scene_images(self, sample, image_indices):

        online = "image_paths" in sample
        frames = sample["image_paths"] if online else sample["images"]
        if max(image_indices) >= len(frames):
            if self.require_future_images:
                raise ValueError(f"Sample only has {len(frames)} RGB frames, expected index {max(image_indices)}")
            image_indices = [0] * len(image_indices)
        if not online:
            if "scene_images" not in sample:
                raise KeyError("sample is missing scene_images; rerun navsim/process_data.py")
            return np.asarray(frames)[image_indices], sample["scene_images"]
        root = Path(sample["sensor_blobs_path"])
        front = np.stack([downsample_front_image(read_camera_image(root / frames[i])) for i in image_indices])
        scene = np.stack([resize_scene_image(read_camera_image(root / path)) for path in sample["scene_image_paths"]])
        return front, scene

    def _load_sample(self, sample_path, max_retries=3, retry_delay=1.0):
        for attempt in range(max_retries):
            try:
                with open(sample_path, "rb") as f:
                    sample = pickle.load(f)
                return sample
            except (OSError, IOError) as e:
                file_size = sample_path.stat().st_size if sample_path.exists() else "FILE_NOT_FOUND"
                logger.warning(
                    f"[Retry {attempt + 1}/{max_retries}] Failed to load sample: {sample_path}\n"
                    f"  Error: {type(e).__name__}: {e}\n"
                    f"  File exists: {sample_path.exists()}, Size: {file_size} bytes\n"
                    f"  PID: {os.getpid()}"
                )
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
        raise OSError(
            f"Failed to load sample after {max_retries} retries: {sample_path} "
            f"(size={file_size})"
        )

    def __getitem__(self, idx):
        sample_path = self.sample_files[idx]
        try:
            sample = self._load_sample(sample_path)
        except Exception as e:
            logger.error(
                f"[NavSimDataset] Unrecoverable error loading sample.\n"
                f"  Index: {idx}, Total samples: {len(self.sample_files)}\n"
                f"  Path: {sample_path}\n"
                f"  File exists: {sample_path.exists()}\n"
                f"  File size: {sample_path.stat().st_size if sample_path.exists() else 'N/A'} bytes\n"
                f"  PID: {os.getpid()}\n"
                f"  Error: {type(e).__name__}: {e}\n"
                f"  Traceback:\n{traceback.format_exc()}"
            )
            raise

        try:
            image_indices = [0] + [future_idx + 1 for future_idx in self.image_future_indices]
            front, scene = self._front_and_scene_images(sample, image_indices)
            selected_images = torch.as_tensor(front, dtype=torch.uint8).permute(0, 3, 1, 2).contiguous()
            scene_images = torch.as_tensor(scene, dtype=torch.uint8).permute(0, 3, 1, 2).contiguous()
            if tuple(scene_images.shape) != (4, 3, *SCENE_IMAGE_HW):
                raise ValueError(
                    f"Expected scene_images [4,3,{SCENE_IMAGE_HW[0]},{SCENE_IMAGE_HW[1]}], got {tuple(scene_images.shape)}; "
                    "samples from the old half-resolution format must be regenerated with navsim/process_data.py"
                )
            history_poses = torch.as_tensor(sample["history_poses"], dtype=torch.float32)
            ego_status = sample["ego_status"]
            velocity = torch.as_tensor(ego_status["velocity"], dtype=torch.float32)
            acceleration = torch.as_tensor(ego_status["acceleration"], dtype=torch.float32)
            driving_command = torch.as_tensor(ego_status["driving_command"], dtype=torch.float32)
            command_id = self._driving_command_to_index(driving_command)
            sample_stem = sample_path.stem
            prompt = self._build_prompt(command_id)

            history_poses = history_poses[-self.history_dim :]
            if history_poses.shape[0] < self.history_dim:
                history_pad = torch.zeros(self.history_dim - history_poses.shape[0], history_poses.shape[1], dtype=history_poses.dtype)
                history_poses = torch.cat([history_pad, history_poses], dim=0)

            actions, actions_mask = self._build_action_tensor(sample)

            scene_token = str(sample.get("metadata", {}).get("scene_token", ""))
            log_name = str(sample.get("metadata", {}).get("log_name", ""))
        except Exception as e:
            logger.error(
                f"[NavSimDataset] Error processing sample data.\n"
                f"  Index: {idx}, Path: {sample_path}\n"
                f"  Sample keys: {list(sample.keys()) if isinstance(sample, dict) else type(sample)}\n"
                f"  Error: {type(e).__name__}: {e}\n"
                f"  Traceback:\n{traceback.format_exc()}"
            )
            raise

        return {
            "images": selected_images,
            "scene_images": scene_images,
            "prompt": prompt,
            "command_id": torch.tensor(command_id, dtype=torch.long),
            "ego_velocity_acc": torch.cat([velocity, acceleration], dim=0),
            "history_poses": history_poses,
            "actions": actions,
            "actions_mask": actions_mask,
            "scene_token": scene_token,
            "log_name": log_name,
            "sample_path": str(sample_path),
        }

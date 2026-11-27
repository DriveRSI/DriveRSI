from __future__ import annotations

import cv2
import numpy as np
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import convert_absolute_to_relative_se2_array
from nuplan.common.actor_state.state_representation import StateSE2

from modules.scene_encoder.preprocess import CAMERA_ORDER, resize_scene_image
from utils.navsim_images import downsample_front_image

from .wire import CAMERAS

NAVSIM_IMAGE_WH = (1920, 1080)
WHEELBASE_M = 2.7
STEP_S = 0.25
HISTORY_OFFSETS_S = (1.5, 1.0, 0.5, 0.0)
COMMAND_INDEX = {0: 2, 1: 0, 2: 1}
EGO_INPUTS = ("real", "acc0")


class Episode:

    def __init__(self, ego_inputs: str = "real") -> None:
        if ego_inputs not in EGO_INPUTS:
            raise ValueError(f"ego_inputs must be one of {EGO_INPUTS}; got {ego_inputs!r}")
        self.zero_accel = ego_inputs == "acc0"
        self.times: list[float] = []
        self.poses: list[tuple[float, float, float]] = []

    def request(self, rgb: dict, info: dict) -> dict:
        x, y, _, _, _, _, yaw = info["ego_box"]
        self.times.append(float(info["timestamp"]))
        self.poses.append((float(x), float(y), float(yaw)))
        velocity, steer = float(info["ego_velo"]), float(info["ego_steer"])
        accel = 0.0 if self.zero_accel else float(info["accelerate"])
        images = {camera: cv2.resize(rgb[name], NAVSIM_IMAGE_WH) for camera, name in CAMERAS.items()}
        return {
            "front": downsample_front_image(images["cam_f0"]),
            "scene": np.stack([resize_scene_image(images[camera]) for camera in CAMERA_ORDER]),
            "ego_velocity_acc": np.array(
                [velocity, 0.0, accel, velocity**2 * np.tan(-steer) / WHEELBASE_M], dtype=np.float32
            ),
            "history_poses": self.history(velocity),
            "command_id": COMMAND_INDEX[int(info["command"])],
        }

    def history(self, velocity: float) -> np.ndarray:

        times = np.asarray(self.times)
        targets = times[-1] - np.asarray(HISTORY_OFFSETS_S)
        nearest = [self.poses[int(np.argmin(np.abs(times - target)))] for target in targets]
        history = convert_absolute_to_relative_se2_array(StateSE2(*self.poses[-1]), np.asarray(nearest, dtype=np.float64))
        missing = times[0] - targets
        early = missing > STEP_S / 2
        history[early, 0] -= velocity * missing[early]
        return history.astype(np.float32)


def to_plan(trajectory: np.ndarray) -> np.ndarray:

    return np.stack([-trajectory[:, 1], trajectory[:, 0]], axis=1).astype(np.float64)

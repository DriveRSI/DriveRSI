import numpy as np
import torch
from PIL import Image


CAMERA_ORDER = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")

_IMAGE_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
)
_IMAGE_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
)


SCENE_IMAGE_WH = (1148, 672)
SCENE_IMAGE_HW = (SCENE_IMAGE_WH[1], SCENE_IMAGE_WH[0])


def resize_scene_image(image: np.ndarray) -> np.ndarray:

    return np.asarray(Image.fromarray(image).resize(SCENE_IMAGE_WH))


def normalize_scene_images(images: torch.Tensor) -> torch.Tensor:

    mean = torch.as_tensor(_IMAGE_MEAN, device=images.device).view(3, 1, 1)
    std = torch.as_tensor(_IMAGE_STD, device=images.device).view(3, 1, 1)
    return (images.float() / 255.0 - mean) / std

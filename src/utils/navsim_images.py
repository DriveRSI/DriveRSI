from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def read_camera_image(path) -> np.ndarray:

    return np.array(Image.open(path))


def downsample_front_image(image: np.ndarray) -> np.ndarray:

    h, w = image.shape[:2]
    return cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA)

"""
Preprocessing utilities for Traffic Light Detection.

Step-by-step image & frame preparation before running YOLO inference:
1. Convert any input (file path, PIL Image, or NumPy array) into an OpenCV BGR array.
2. Resize large images/frames while preserving aspect ratio for high FPS.
3. Optionally apply CLAHE lighting enhancement for night/shadow dashcam footage.
"""

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image


ImageInput = Union[str, Path, Image.Image, np.ndarray]


def to_bgr_array(image_input: ImageInput) -> np.ndarray:
    """
    Convert an image path, PIL Image, or NumPy array into a BGR NumPy array.

    Args:
        image_input: Path to an image, a PIL Image, or an RGB/BGR NumPy array.

    Returns:
        np.ndarray: Image in OpenCV BGR uint8 format.
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
        if img is None:
            raise FileNotFoundError(f"Could not read image from path: {image_input}")
        return img

    if isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        if image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_RGBA2BGR)
        return image_input.copy()

    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def resize_keep_aspect(frame: np.ndarray, max_width: int = 1280) -> np.ndarray:
    """
    Resize a frame so its width does not exceed `max_width`, preserving aspect ratio.
    This keeps inference fast on 4K/1080p dashcam videos without distorting traffic lights.
    """
    height, width = frame.shape[:2]
    if width <= max_width or max_width <= 0:
        return frame

    scale = max_width / float(width)
    new_size = (max_width, max(1, int(height * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def enhance_lighting(frame: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """
    Improve contrast in dark or high-glare dashcam frames using CLAHE
    on the L-channel (LAB color space) so traffic light hues remain accurate.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)

    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_frame(
    image_input: ImageInput,
    max_width: int = 1280,
    apply_clahe: bool = False,
    input_is_rgb: bool = False,
) -> np.ndarray:
    """
    Full preprocessing pipeline for a single image or video frame.

    Args:
        image_input: Image path, PIL Image, or NumPy array.
        max_width: Maximum width after resizing (default 1280px for speed + detail).
        apply_clahe: Whether to apply CLAHE contrast enhancement.
        input_is_rgb: Set True if passing an RGB NumPy array (e.g., from PIL/Streamlit).

    Returns:
        np.ndarray: Preprocessed BGR frame ready for YOLO inference.
    """
    frame = to_bgr_array(image_input)
    if input_is_rgb and isinstance(image_input, np.ndarray):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    frame = resize_keep_aspect(frame, max_width=max_width)

    if apply_clahe:
        frame = enhance_lighting(frame)

    return frame


def crop_traffic_light(
    frame: np.ndarray,
    bbox: list[int],
    pad_ratio: float = 0.0,
) -> np.ndarray:
    """
    Safely crop a bounding box [x1, y1, x2, y2] from a frame.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    if pad_ratio > 0:
        box_w = x2 - x1
        box_h = y2 - y1
        x1 -= int(box_w * pad_ratio)
        y1 -= int(box_h * pad_ratio)
        x2 += int(box_w * pad_ratio)
        y2 += int(box_h * pad_ratio)

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))

    return frame[y1:y2, x1:x2]

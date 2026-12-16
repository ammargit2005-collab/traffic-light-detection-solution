"""
Traffic Light Detection & State Classification Package.

Provides preprocessing utilities and YOLO + HSV/Spatial inference
for detecting traffic lights and classifying their state (Red, Yellow, Green).
"""

from model.predict import TrafficLightDetector, inference
from model.preprocess import enhance_lighting, preprocess_frame, resize_keep_aspect

__all__ = [
    "TrafficLightDetector",
    "inference",
    "enhance_lighting",
    "preprocess_frame",
    "resize_keep_aspect",
]

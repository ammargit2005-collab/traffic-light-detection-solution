"""
Traffic Light Detection & State Classification Inference Module.

Architecture (2-Stage Pipeline for High Accuracy & Real-Time Speed):
  Stage 1 (Detection): YOLOv8 locates all traffic lights in the frame.
  Stage 2 (State Classification): HSV color masking + spatial zone weighting
                                  classifies each detected light as RED, YELLOW, or GREEN.
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from model.preprocess import ImageInput, crop_traffic_light, preprocess_frame


COCO_TRAFFIC_LIGHT_ID = 9

STATE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "RED": (0, 0, 255),
    "YELLOW": (0, 215, 255),
    "GREEN": (0, 200, 0),
    "UNKNOWN": (180, 180, 180),
}

HSV_RANGES = {
    "RED_LOW": (np.array([0, 70, 70]), np.array([10, 255, 255])),
    "RED_HIGH": (np.array([160, 70, 70]), np.array([179, 255, 255])),
    "YELLOW": (np.array([15, 70, 70]), np.array([35, 255, 255])),
    "GREEN": (np.array([40, 50, 60]), np.array([95, 255, 255])),
}


def classify_light_state(crop_bgr: np.ndarray) -> Tuple[str, float]:
    """
    Classify a cropped traffic light image into RED, YELLOW, GREEN, or UNKNOWN.

    Combines HSV color thresholding with vertical spatial weighting
    (Red is typically at the top, Yellow in the middle, Green at the bottom).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return "UNKNOWN", 0.0

    h, w = crop_bgr.shape[:2]
    if h < 6 or w < 4:
        return "UNKNOWN", 0.0

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, *HSV_RANGES["RED_LOW"]),
        cv2.inRange(hsv, *HSV_RANGES["RED_HIGH"]),
    )
    yellow_mask = cv2.inRange(hsv, *HSV_RANGES["YELLOW"])
    green_mask = cv2.inRange(hsv, *HSV_RANGES["GREEN"])

    if h > w * 1.2:
        top_end = max(1, int(h * 0.38))
        mid_start = max(0, int(h * 0.30))
        mid_end = max(mid_start + 1, int(h * 0.70))
        bot_start = max(0, int(h * 0.62))

        red_score = float(np.sum(red_mask > 0)) + 0.5 * float(np.sum(red_mask[:top_end, :] > 0))
        yellow_score = float(np.sum(yellow_mask > 0)) + 0.5 * float(np.sum(yellow_mask[mid_start:mid_end, :] > 0))
        green_score = float(np.sum(green_mask > 0)) + 0.5 * float(np.sum(green_mask[bot_start:, :] > 0))
    else:
        red_score = float(np.sum(red_mask > 0))
        yellow_score = float(np.sum(yellow_mask > 0))
        green_score = float(np.sum(green_mask > 0))

    scores = {
        "RED": red_score,
        "YELLOW": yellow_score,
        "GREEN": green_score,
    }
    best_state = max(scores, key=scores.get)
    total_score = sum(scores.values())

    min_pixels = max(4.0, (h * w) * 0.015)
    if scores[best_state] < min_pixels or total_score == 0:
        return "UNKNOWN", 0.0

    confidence = round(min(0.99, scores[best_state] / total_score), 3)
    return best_state, confidence


def _recommended_action(counts: Dict[str, int]) -> str:
    """Determine driving action priority: STOP > CAUTION > GO > NONE."""
    if counts["RED"] > 0:
        return "STOP"
    if counts["YELLOW"] > 0:
        return "CAUTION"
    if counts["GREEN"] > 0:
        return "GO"
    return "NONE"


def _draw_detection(
    frame: np.ndarray,
    bbox: List[int],
    state: str,
    confidence: float,
) -> None:
    """Draw a clean color-coded bounding box and readable label on the frame."""
    x1, y1, x2, y2 = bbox
    color = STATE_COLORS.get(state, STATE_COLORS["UNKNOWN"])

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"{state} {confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    label_y = max(y1 - 8, text_h + 8)
    cv2.rectangle(
        frame,
        (x1, label_y - text_h - 6),
        (x1 + text_w + 8, label_y + baseline - 2),
        color,
        -1,
    )
    text_color = (0, 0, 0) if state == "YELLOW" else (255, 255, 255)
    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y - 2),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


class TrafficLightDetector:
    """
    High-performance Traffic Light Detector & State Classifier.
    Supports both pretrained COCO YOLO weights and custom fine-tuned YOLO weights.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: Optional[str] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(self.model_path)
        self.model.to(self.device)

        names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        self.is_custom_state_model = any(
            state in name for name in names.values() for state in ("red", "yellow", "green")
        )
        self.class_names = names

    def predict_frame(
        self,
        image_input: ImageInput,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        apply_clahe: bool = False,
        max_width: int = 1280,
        input_is_rgb: bool = False,
    ) -> Dict[str, Any]:
        """
        Run detection and state classification on a single image or video frame.
        """
        start_time = time.perf_counter()

        frame = preprocess_frame(
            image_input=image_input,
            max_width=max_width,
            apply_clahe=apply_clahe,
            input_is_rgb=input_is_rgb,
        )
        annotated = frame.copy()

        classes_filter = None if self.is_custom_state_model else [COCO_TRAFFIC_LIGHT_ID]

        results = self.model.predict(
            source=frame,
            conf=conf_threshold,
            imgsz=imgsz,
            classes=classes_filter,
            verbose=False,
            device=self.device,
        )

        detections: List[Dict[str, Any]] = []
        counts = {"RED": 0, "YELLOW": 0, "GREEN": 0, "UNKNOWN": 0}

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().numpy().astype(int).tolist()
            conf_list = boxes.conf.cpu().numpy().tolist()
            cls_list = boxes.cls.cpu().numpy().astype(int).tolist()

            for bbox, det_conf, cls_id in zip(xyxy_list, conf_list, cls_list):
                if self.is_custom_state_model:
                    raw_name = self.class_names.get(cls_id, "unknown").upper()
                    if "RED" in raw_name:
                        state = "RED"
                    elif "YELLOW" in raw_name or "AMBER" in raw_name:
                        state = "YELLOW"
                    elif "GREEN" in raw_name:
                        state = "GREEN"
                    else:
                        crop = crop_traffic_light(frame, bbox)
                        state, _ = classify_light_state(crop)
                    state_conf = round(float(det_conf), 3)
                else:
                    crop = crop_traffic_light(frame, bbox)
                    state, state_conf = classify_light_state(crop)

                combined_conf = round(
                    float(det_conf) * (0.5 + 0.5 * state_conf) if state != "UNKNOWN" else float(det_conf),
                    3,
                )

                counts[state] += 1
                detections.append(
                    {
                        "bbox": bbox,
                        "state": state,
                        "det_confidence": round(float(det_conf), 3),
                        "state_confidence": state_conf,
                        "combined_confidence": combined_conf,
                    }
                )
                _draw_detection(annotated, bbox, state, combined_conf)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return {
            "annotated_image": annotated,
            "detections": detections,
            "counts": counts,
            "recommended_action": _recommended_action(counts),
            "inference_time_ms": elapsed_ms,
        }


_DEFAULT_DETECTOR: Optional[TrafficLightDetector] = None


def get_detector(model_path: str = "yolov8n.pt") -> TrafficLightDetector:
    """Return a cached TrafficLightDetector instance."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None or _DEFAULT_DETECTOR.model_path != str(model_path):
        _DEFAULT_DETECTOR = TrafficLightDetector(model_path=model_path)
    return _DEFAULT_DETECTOR


def inference(
    data: ImageInput,
    model_path: str = "yolov8n.pt",
    conf_threshold: float = 0.25,
    apply_clahe: bool = False,
    input_is_rgb: bool = False,
) -> Dict[str, Any]:
    """
    Standard inference entrypoint required by the project specification.

    Args:
        data: Image path, PIL Image, or NumPy array.
        model_path: Path or name of YOLO weights (.pt or .onnx).
        conf_threshold: Minimum detection confidence (0.0 - 1.0).
        apply_clahe: Enhance low-light/glare frames before detection.
        input_is_rgb: True if `data` is an RGB NumPy array.

    Returns:
        Dict containing annotated_image (BGR), detections, counts,
        recommended_action, and inference_time_ms.
    """
    detector = get_detector(model_path=model_path)
    return detector.predict_frame(
        image_input=data,
        conf_threshold=conf_threshold,
        apply_clahe=apply_clahe,
        input_is_rgb=input_is_rgb,
    )

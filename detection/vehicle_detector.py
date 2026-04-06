"""Vehicle detector module using YOLOv8 (Ultralytics).

This module detects only road vehicles needed by the pipeline:
- car
- motorcycle
- bus
- truck
"""

from __future__ import annotations

from typing import Any

import torch
from ultralytics import YOLO

from config.settings import (
    PREFERRED_DEVICE,
    VEHICLE_CLASSES,
    VEHICLE_CONFIDENCE_THRESHOLD,
    VEHICLE_IOU_THRESHOLD,
    VEHICLE_MODEL_PATH,
)


class VehicleDetector:
    """YOLOv8-based vehicle detector with class filtering and confidence gating."""

    def __init__(
        self,
        model_path: str = VEHICLE_MODEL_PATH,
        conf_threshold: float = VEHICLE_CONFIDENCE_THRESHOLD,
        iou_threshold: float = VEHICLE_IOU_THRESHOLD,
        device: str = PREFERRED_DEVICE,
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = self._resolve_device(device)

        # Resolve YOLO class IDs for target vehicle classes only.
        self.target_class_ids = self._resolve_target_class_ids()

    @staticmethod
    def _resolve_device(preferred: str) -> str:
        """Return a valid inference device based on availability."""
        if preferred == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _resolve_target_class_ids(self) -> set[int]:
        """Map desired class names (car/truck/etc.) to model class IDs."""
        names = self.model.names
        # Ultralytics may expose names as list[str] or dict[int, str]
        if isinstance(names, dict):
            id_to_name = names
        else:
            id_to_name = {idx: name for idx, name in enumerate(names)}

        target_ids = {
            class_id
            for class_id, class_name in id_to_name.items()
            if class_name in VEHICLE_CLASSES
        }

        if not target_ids:
            raise ValueError(
                "No target vehicle classes found in model labels. "
                f"Expected one of: {sorted(VEHICLE_CLASSES)}"
            )

        return target_ids

    def detect(self, frame: Any) -> list[dict[str, Any]]:
        """Run inference and return filtered detections.

        Args:
            frame: OpenCV image (BGR NumPy array).

        Returns:
            List of detections, each as:
            {
                "bbox": [x1, y1, x2, y2],
                "confidence": float,
                "class_id": int,
                "class_name": str
            }
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
            device=self.device,
        )

        detections: list[dict[str, Any]] = []
        if not results:
            return detections

        result = results[0]
        boxes = result.boxes
        if boxes is None:
            return detections

        for box in boxes:
            conf = float(box.conf[0].item())
            class_id = int(box.cls[0].item())

            # Extra guard (even though conf filtering already applied in YOLO call)
            if conf < self.conf_threshold:
                continue
            if class_id not in self.target_class_ids:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_name = self.model.names[class_id]

            detections.append(
                {
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": conf,
                    "class_id": class_id,
                    "class_name": class_name,
                }
            )

        return detections

    def detect_for_tracker(self, frame: Any) -> list[tuple[list[float], float, str]]:
        """Return detections in DeepSORT-friendly format.

        Returns:
            [([left, top, width, height], confidence, class_name), ...]
        """
        raw = self.detect(frame)
        tracker_ready: list[tuple[list[float], float, str]] = []

        for det in raw:
            x1, y1, x2, y2 = det["bbox"]
            w = float(x2 - x1)
            h = float(y2 - y1)
            tracker_ready.append(
                ([float(x1), float(y1), w, h], float(det["confidence"]), str(det["class_name"]))
            )

        return tracker_ready

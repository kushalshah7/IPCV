"""License plate detector using YOLOv8.

Runs detection on a vehicle crop (not the full frame) and returns plate boxes.
"""

from __future__ import annotations

from typing import Any

from ultralytics import YOLO

from config.settings import (
    PLATE_CONFIDENCE_THRESHOLD,
    PLATE_IOU_THRESHOLD,
    PLATE_MODEL_PATH,
    PREFERRED_DEVICE,
)


class PlateDetector:
    """Detect license plates inside a vehicle ROI using a YOLO model."""

    def __init__(
        self,
        model_path: str = PLATE_MODEL_PATH,
        conf_threshold: float = PLATE_CONFIDENCE_THRESHOLD,
        iou_threshold: float = PLATE_IOU_THRESHOLD,
        device: str = PREFERRED_DEVICE,
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

    def detect_in_vehicle_crop(self, vehicle_crop: Any) -> list[dict[str, Any]]:
        """Detect plates in a vehicle crop.

        Args:
            vehicle_crop: NumPy image array (BGR) of one tracked vehicle.

        Returns:
            List of detections, each as:
            {
                "bbox": [x1, y1, x2, y2],
                "confidence": float
            }
            Coordinates are relative to `vehicle_crop`.
        """
        if vehicle_crop is None or getattr(vehicle_crop, "size", 0) == 0:
            return []

        results = self.model.predict(
            source=vehicle_crop,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
            device=self.device,
        )

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None:
            return []

        detections: list[dict[str, Any]] = []
        for box in boxes:
            conf = float(box.conf[0].item())
            if conf < self.conf_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": conf,
                }
            )

        return detections

    @staticmethod
    def get_best_plate(plate_detections: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Return highest-confidence plate detection, if any."""
        if not plate_detections:
            return None
        return max(plate_detections, key=lambda det: float(det["confidence"]))

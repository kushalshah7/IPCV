"""Vehicle tracker module using DeepSORT.

Consumes YOLO detections and returns stable track identities per frame.
"""

from __future__ import annotations

from typing import Any

from config.settings import (
    TRACK_EMBEDDER,
    TRACK_EMBEDDER_GPU,
    TRACK_MAX_AGE,
    TRACK_MAX_IOU_DISTANCE,
    TRACK_N_INIT,
    TRACK_NMS_MAX_OVERLAP,
)

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "deep-sort-realtime is required for tracking. "
        "Install it with: pip install deep-sort-realtime"
    ) from exc


class VehicleTracker:
    """Wrapper around DeepSORT for robust multi-object vehicle tracking."""

    def __init__(
        self,
        max_age: int = TRACK_MAX_AGE,
        n_init: int = TRACK_N_INIT,
        nms_max_overlap: float = TRACK_NMS_MAX_OVERLAP,
        max_iou_distance: float = TRACK_MAX_IOU_DISTANCE,
        embedder: str = TRACK_EMBEDDER,
        embedder_gpu: bool = TRACK_EMBEDDER_GPU,
    ) -> None:
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=nms_max_overlap,
            max_iou_distance=max_iou_distance,
            embedder=embedder,
            embedder_gpu=embedder_gpu,
        )

    def update(
        self,
        detections: list[tuple[list[float], float, str]],
        frame: Any,
    ) -> list[dict[str, Any]]:
        """Update tracks from current frame detections.

        Args:
            detections:
                DeepSORT input format:
                [([left, top, width, height], confidence, class_name), ...]
            frame: Current BGR frame for appearance embedding extraction.

        Returns:
            A list of active confirmed tracks:
            {
                "track_id": int,
                "bbox": [x1, y1, x2, y2],
                "class_name": str,
                "confidence": float
            }
        """
        if detections is None:
            detections = []

        tracks = self.tracker.update_tracks(detections, frame=frame)

        active_tracks: list[dict[str, Any]] = []
        for track in tracks:
            # Keep only reliable tracks.
            if not track.is_confirmed():
                continue

            x1, y1, x2, y2 = track.to_ltrb()

            det_conf = getattr(track, "det_conf", None)
            det_class = None
            if hasattr(track, "get_det_class"):
                det_class = track.get_det_class()

            active_tracks.append(
                {
                    "track_id": int(track.track_id),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "class_name": str(det_class) if det_class is not None else "vehicle",
                    "confidence": float(det_conf) if det_conf is not None else 0.0,
                }
            )

        return active_tracks

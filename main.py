"""Main entry point for real-time traffic monitoring.

Pipeline:
1) Vehicle detection (YOLOv8)
2) Multi-object tracking (DeepSORT)
3) Speed estimation (line crossing)
4) License plate detection + OCR for overspeeding vehicles
5) Violation logging + optional snapshots
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import datetime
from typing import Any

import cv2

from config.settings import (
    DEFAULT_VIDEO_SOURCE,
    DISPLAY_WINDOW_NAME,
    MIN_SPEED_DELTA_SEC,
    QUIT_KEY,
    REAL_DISTANCE_METERS,
    SAVE_VIOLATION_SNAPSHOTS,
    SPEED_LIMIT_KMH,
    SPEED_LINE_Y1,
    SPEED_LINE_Y2,
    VIOLATION_SNAPSHOT_DIR,
)
from detection.plate_detector import PlateDetector
from detection.vehicle_detector import VehicleDetector
from ocr.ocr_reader import OCRReader
from speed.speed_estimator import SpeedEstimator
from tracking.tracker import VehicleTracker


logger = logging.getLogger("traffic_monitor")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for runtime control."""
    parser = argparse.ArgumentParser(description="Real-time vehicle detection and tracking")
    parser.add_argument(
        "--source",
        type=str,
        default=str(DEFAULT_VIDEO_SOURCE),
        help="Video source: webcam index (e.g., 0) or video file path",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=True,
        help="Display annotated frames",
    )
    parser.add_argument(
        "--speed-limit",
        type=float,
        default=SPEED_LIMIT_KMH,
        help="Overspeed threshold in km/h",
    )
    return parser.parse_args()


def resolve_video_source(source: str) -> int | str:
    """Convert numeric source values to webcam index; keep paths as strings."""
    if source.isdigit():
        return int(source)
    return source


def _clip_bbox_to_frame(bbox: list[int], frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Clip [x1,y1,x2,y2] to valid frame bounds."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return x1, y1, x2, y2


def _draw_speed_lines(frame: Any, y1: int, y2: int) -> None:
    """Draw virtual speed measurement lines."""
    width = frame.shape[1]
    cv2.line(frame, (0, y1), (width, y1), (255, 100, 0), 2)
    cv2.line(frame, (0, y2), (width, y2), (255, 100, 0), 2)
    cv2.putText(frame, "L1", (10, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
    cv2.putText(frame, "L2", (10, max(20, y2 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)


def draw_tracks(
    frame: Any,
    tracks: list[dict[str, Any]],
    speed_by_id: dict[int, float],
    plate_by_id: dict[int, str],
    fps: float,
    speed_limit_kmh: float,
) -> Any:
    """Overlay track metadata on frame."""
    _draw_speed_lines(frame, SPEED_LINE_Y1, SPEED_LINE_Y2)

    for track in tracks:
        x1, y1, x2, y2 = track["bbox"]
        track_id = track["track_id"]
        class_name = track.get("class_name", "vehicle")
        conf = track.get("confidence", 0.0)
        speed = speed_by_id.get(track_id)
        plate = plate_by_id.get(track_id, "")

        color = (0, 0, 255) if (speed is not None and speed > speed_limit_kmh) else (20, 200, 20)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        speed_text = f" | {speed:.1f} km/h" if speed is not None else ""
        plate_text = f" | {plate}" if plate else ""
        label = f"ID {track_id} | {class_name} | {conf:.2f}{speed_text}{plate_text}"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | LIMIT: {speed_limit_kmh:.1f} km/h",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def _setup_logging() -> None:
    """Initialize app logging format/level."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _save_violation_snapshot(track_id: int, speed_kmh: float, frame: Any) -> str | None:
    """Save a violation frame snapshot and return file path."""
    if not SAVE_VIOLATION_SNAPSHOTS:
        return None

    os.makedirs(VIOLATION_SNAPSHOT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_name = f"vehicle_{track_id}_speed_{speed_kmh:.1f}_{timestamp}.jpg"
    file_path = os.path.join(VIOLATION_SNAPSHOT_DIR, file_name)
    cv2.imwrite(file_path, frame)
    return file_path


def _extract_plate_from_track(
    frame: Any,
    track_bbox: list[int],
    plate_detector: PlateDetector,
    ocr_reader: OCRReader,
) -> str:
    """Crop vehicle -> detect plate -> OCR plate text."""
    x1, y1, x2, y2 = _clip_bbox_to_frame(track_bbox, frame.shape)
    if x2 <= x1 or y2 <= y1:
        return ""

    vehicle_crop = frame[y1:y2, x1:x2]
    if vehicle_crop.size == 0:
        return ""

    plate_detections = plate_detector.detect_in_vehicle_crop(vehicle_crop)
    best_plate = plate_detector.get_best_plate(plate_detections)
    if best_plate is None:
        return ""

    px1, py1, px2, py2 = _clip_bbox_to_frame(best_plate["bbox"], vehicle_crop.shape)
    if px2 <= px1 or py2 <= py1:
        return ""

    plate_crop = vehicle_crop[py1:py2, px1:px2]
    if plate_crop.size == 0:
        return ""

    return ocr_reader.read_plate(plate_crop)


def run_pipeline(source: int | str, show: bool = True, speed_limit_kmh: float = SPEED_LIMIT_KMH) -> None:
    """Run end-to-end traffic monitoring pipeline."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    _setup_logging()

    detector = VehicleDetector()
    tracker = VehicleTracker()
    speed_estimator = SpeedEstimator(
        line_y1=SPEED_LINE_Y1,
        line_y2=SPEED_LINE_Y2,
        real_distance_meters=REAL_DISTANCE_METERS,
        min_time_delta_sec=MIN_SPEED_DELTA_SEC,
    )
    plate_detector = PlateDetector()
    ocr_reader = OCRReader()

    # Prevent repeated OCR/logging for already handled overspeed vehicles.
    processed_violation_ids: set[int] = set()
    # Cache recognized plate text for visualization.
    plate_by_id: dict[int, str] = {}

    prev_time = time.perf_counter()
    smoothed_fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 1) Detect vehicles from frame
            detections = detector.detect_for_tracker(frame)

            # 2) Track vehicles with stable IDs
            tracks = tracker.update(detections, frame)

            # 3) Estimate speed per track using line crossing
            frame_timestamp = time.time()
            speed_estimator.update_tracks(tracks, timestamp=frame_timestamp)
            speed_by_id = speed_estimator.get_all_speeds()

            # 4) Overspeed handling: plate detection + OCR + violation logging
            for track in tracks:
                track_id = int(track["track_id"])
                speed = speed_by_id.get(track_id)
                if speed is None or speed <= speed_limit_kmh:
                    continue
                if track_id in processed_violation_ids:
                    continue

                plate_text = _extract_plate_from_track(
                    frame=frame,
                    track_bbox=list(track["bbox"]),
                    plate_detector=plate_detector,
                    ocr_reader=ocr_reader,
                )
                if not plate_text:
                    plate_text = "UNKNOWN"

                plate_by_id[track_id] = plate_text
                processed_violation_ids.add(track_id)

                violation = {
                    "vehicle_id": track_id,
                    "speed": round(float(speed), 2),
                    "plate_number": plate_text,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }

                snapshot_path = _save_violation_snapshot(track_id=track_id, speed_kmh=float(speed), frame=frame)
                if snapshot_path:
                    logger.info("Violation snapshot saved: %s", snapshot_path)

                logger.warning("OVERSPEED VIOLATION: %s", violation)
                print(violation)

            # FPS (EMA smoothing for stable display)
            current_time = time.perf_counter()
            dt = max(current_time - prev_time, 1e-6)
            instant_fps = 1.0 / dt
            smoothed_fps = instant_fps if smoothed_fps == 0.0 else (0.9 * smoothed_fps + 0.1 * instant_fps)
            prev_time = current_time

            if show:
                annotated = draw_tracks(
                    frame=frame,
                    tracks=tracks,
                    speed_by_id=speed_by_id,
                    plate_by_id=plate_by_id,
                    fps=smoothed_fps,
                    speed_limit_kmh=speed_limit_kmh,
                )
                cv2.imshow(DISPLAY_WINDOW_NAME, annotated)

                if cv2.waitKey(1) & 0xFF == ord(QUIT_KEY):
                    break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    source = resolve_video_source(args.source)
    run_pipeline(source=source, show=args.show, speed_limit_kmh=args.speed_limit)


if __name__ == "__main__":
    main()

"""Global configuration for the vehicle speed + ANPR system."""

from __future__ import annotations

# Detection
VEHICLE_MODEL_PATH = "yolov8n.pt"  # Replace with larger model (e.g., yolov8m.pt) for better accuracy
VEHICLE_CONFIDENCE_THRESHOLD = 0.5
VEHICLE_IOU_THRESHOLD = 0.45
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}

# License plate detection
PLATE_MODEL_PATH = "plate_model.pt"
PLATE_CONFIDENCE_THRESHOLD = 0.5
PLATE_IOU_THRESHOLD = 0.45

# OCR
OCR_LANGUAGES = ["en"]
OCR_GPU = True
OCR_MIN_CONFIDENCE = 0.3
OCR_MIN_TEXT_LENGTH = 4
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Speed estimation
SPEED_LINE_Y1 = 250
SPEED_LINE_Y2 = 400
REAL_DISTANCE_METERS = 10.0
SPEED_LIMIT_KMH = 60.0
MIN_SPEED_DELTA_SEC = 0.05

# Violations
SAVE_VIOLATION_SNAPSHOTS = True
VIOLATION_SNAPSHOT_DIR = "violations"

# Runtime
PREFERRED_DEVICE = "cuda"  # Falls back to CPU if CUDA is unavailable

# Tracking (DeepSORT)
TRACK_MAX_AGE = 30
TRACK_N_INIT = 3
TRACK_NMS_MAX_OVERLAP = 1.0
TRACK_MAX_IOU_DISTANCE = 0.7
TRACK_EMBEDDER = "mobilenet"  # "mobilenet" is lighter/faster for real-time pipelines
TRACK_EMBEDDER_GPU = True

# Debug / visualization
SHOW_DEBUG = True

# Main pipeline defaults
DEFAULT_VIDEO_SOURCE = 0  # webcam index or file path passed via CLI
DISPLAY_WINDOW_NAME = "Vehicle Detection + Tracking"
QUIT_KEY = "q"

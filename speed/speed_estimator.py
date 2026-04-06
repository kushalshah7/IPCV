"""Speed estimation module using a two-line crossing method.

Logic:
1) Track each object's centroid (from tracked bounding box).
2) Detect crossing of line A and line B using previous/current centroid y-position.
3) Measure elapsed time between crossings.
4) Convert speed to km/h and store by track ID.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CrossingEvent:
    """Represents the first crossing event for a track."""

    line_name: str
    timestamp: float


class SpeedEstimator:
    """Estimate per-vehicle speed from two horizontal virtual lines."""

    def __init__(
        self,
        line_y1: int = 250,
        line_y2: int = 400,
        real_distance_meters: float = 10.0,
        min_time_delta_sec: float = 0.05,
    ) -> None:
        """Initialize estimator.

        Args:
            line_y1: Y-coordinate of first horizontal line.
            line_y2: Y-coordinate of second horizontal line.
            real_distance_meters: Real-world distance between the two lines.
            min_time_delta_sec: Safety clamp to avoid unrealistic spikes.
        """
        if real_distance_meters <= 0:
            raise ValueError("real_distance_meters must be positive")
        if line_y1 == line_y2:
            raise ValueError("line_y1 and line_y2 must be different")

        self.line_y1 = int(line_y1)
        self.line_y2 = int(line_y2)
        self.real_distance_meters = float(real_distance_meters)
        self.min_time_delta_sec = float(min_time_delta_sec)

        # Last centroid y per track for crossing detection.
        self._last_centroid_y: dict[int, float] = {}

        # First crossing info (line + timestamp) per track.
        self._first_crossing: dict[int, CrossingEvent] = {}

        # Final computed speeds (km/h) per track.
        self._speed_by_track_id: dict[int, float] = {}

        # Tracks already finalized to avoid repeated computation.
        self._finalized_track_ids: set[int] = set()

    @staticmethod
    def _centroid_y_from_bbox(bbox: list[int]) -> float:
        """Compute centroid y from [x1, y1, x2, y2]."""
        _, y1, _, y2 = bbox
        return (float(y1) + float(y2)) / 2.0

    @staticmethod
    def _crossed_line(prev_y: float, curr_y: float, line_y: int) -> bool:
        """Check whether trajectory segment crossed the horizontal line."""
        return (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y)

    def update(self, track_id: int, bbox: list[int], timestamp: float) -> float | None:
        """Update speed state for one tracked object.

        Args:
            track_id: Unique tracker ID.
            bbox: Current tracked box as [x1, y1, x2, y2].
            timestamp: Frame timestamp in seconds (e.g., time.time()).

        Returns:
            Computed speed in km/h when first available, otherwise None.
        """
        if track_id in self._finalized_track_ids:
            return self._speed_by_track_id.get(track_id)

        curr_y = self._centroid_y_from_bbox(bbox)
        prev_y = self._last_centroid_y.get(track_id)
        self._last_centroid_y[track_id] = curr_y

        # Need at least two points to evaluate crossing.
        if prev_y is None:
            return None

        crossed_line_1 = self._crossed_line(prev_y, curr_y, self.line_y1)
        crossed_line_2 = self._crossed_line(prev_y, curr_y, self.line_y2)

        if not crossed_line_1 and not crossed_line_2:
            return None

        crossed_line_name = "line1" if crossed_line_1 else "line2"

        # First crossing: store and wait for the second line.
        first = self._first_crossing.get(track_id)
        if first is None:
            self._first_crossing[track_id] = CrossingEvent(
                line_name=crossed_line_name,
                timestamp=timestamp,
            )
            return None

        # If crossing same line repeatedly due to jitter, ignore.
        if first.line_name == crossed_line_name:
            return None

        # Second line crossed -> compute speed.
        delta_t = max(timestamp - first.timestamp, self.min_time_delta_sec)
        speed_mps = self.real_distance_meters / delta_t
        speed_kmh = speed_mps * 3.6

        self._speed_by_track_id[track_id] = speed_kmh
        self._finalized_track_ids.add(track_id)

        return speed_kmh

    def update_tracks(
        self,
        tracks: list[dict[str, object]],
        timestamp: float,
    ) -> dict[int, float]:
        """Convenience method to update all tracks for a frame.

        Args:
            tracks: List of track dictionaries containing `track_id` and `bbox`.
            timestamp: Frame timestamp in seconds.

        Returns:
            Newly computed speeds for this update call: {track_id: speed_kmh}
        """
        new_speeds: dict[int, float] = {}

        for track in tracks:
            track_id = int(track["track_id"])
            bbox = list(track["bbox"])
            speed = self.update(track_id=track_id, bbox=bbox, timestamp=timestamp)
            if speed is not None and track_id not in new_speeds:
                new_speeds[track_id] = speed

        return new_speeds

    def get_speed(self, track_id: int) -> float | None:
        """Return computed speed (km/h) for a track if available."""
        return self._speed_by_track_id.get(track_id)

    def get_all_speeds(self) -> dict[int, float]:
        """Return all computed speeds as {track_id: speed_kmh}."""
        return dict(self._speed_by_track_id)

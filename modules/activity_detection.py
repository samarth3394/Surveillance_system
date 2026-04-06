# === modules/activity_detection.py ===
"""
Activity Detection Module
--------------------------
Three detectors:
  1. Loitering Detector   — flags persons dwelling in a zone > N seconds
  2. Restricted Zone Violation — polygon-based intrusion detection
  3. Motion Anomaly        — optical-flow magnitude analysis
"""

import cv2
import time
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOITERING DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class LoiteringDetector:
    """
    Tracks how long each (person_id, zone) pair has been active.
    Triggers a MEDIUM alert when the dwell time exceeds the configured timeout.
    """

    def __init__(self, timeout_seconds: int = 60):
        """
        Parameters
        ----------
        timeout_seconds : int
            Seconds after which a stationary unknown person is flagged.
        """
        self.timeout       = timeout_seconds
        # {(person_id, zone_name): entry_timestamp}
        self._entry_times: Dict[Tuple, float] = {}

    def check(
        self,
        person_id: int,
        zone_name: str,
        timestamp: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Update dwell record and return an alert dict if threshold exceeded.

        Parameters
        ----------
        person_id : int
            Unique tracker ID.
        zone_name : str
            Name of the zone the person is currently in.
        timestamp : float, optional
            Unix timestamp; defaults to time.time().

        Returns
        -------
        dict or None
            Alert dict if loitering detected, else None.
        """
        now = timestamp or time.time()
        key = (person_id, zone_name)

        if key not in self._entry_times:
            self._entry_times[key] = now
            return None

        dwell = now - self._entry_times[key]

        if dwell >= self.timeout:
            return {
                "alert_level": "MEDIUM",
                "reason":      f"Loitering detected in {zone_name} for {dwell:.0f}s",
                "person_id":   person_id,
                "dwell_time":  dwell,
                "timestamp":   now,
            }
        return None

    def clear(self, person_id: int, zone_name: str) -> None:
        """Remove the tracking record when a person leaves a zone."""
        self._entry_times.pop((person_id, zone_name), None)

    def clear_person(self, person_id: int) -> None:
        """Remove ALL zone records for a person (e.g. track dropped)."""
        stale = [k for k in self._entry_times if k[0] == person_id]
        for k in stale:
            del self._entry_times[k]


# ─────────────────────────────────────────────────────────────────────────────
# 2. RESTRICTED ZONE VIOLATION DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class ZoneViolationDetector:
    """
    Checks whether person/object centres fall inside any restricted polygon.
    Draws a semi-transparent red overlay for each zone on every frame.
    """

    def __init__(self, zones: List[Dict[str, Any]]):
        """
        Parameters
        ----------
        zones : list of dict
            Each dict: {"name": str, "polygon": [[x,y], …]}
            (loaded from config.json → restricted_zones)
        """
        self.zones = zones
        # Pre-convert polygons to numpy int32 arrays for OpenCV
        self._polygons: List[Tuple[str, np.ndarray]] = []
        for z in zones:
            pts = np.array(z["polygon"], dtype=np.int32)
            self._polygons.append((z["name"], pts))

    # ─────────────────────────────────────────────────────────────────────────
    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw semi-transparent red polygons for all restricted zones.

        Parameters
        ----------
        frame : np.ndarray
            BGR frame (will be modified).

        Returns
        -------
        np.ndarray
            Frame with zone overlays.
        """
        overlay = frame.copy()
        for name, pts in self._polygons:
            cv2.fillPoly(overlay, [pts], (0, 0, 180))   # dark-red fill
            cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
            # Label the zone
            centroid = pts.mean(axis=0).astype(int)
            cv2.putText(
                frame,
                f"⚠ {name}",
                (centroid[0] - 30, centroid[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        # Blend overlay at 40 % opacity
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
        return frame

    # ─────────────────────────────────────────────────────────────────────────
    def check_violations(
        self,
        detections: List[Dict[str, Any]],
        tracks: Dict[int, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Test each detection centre against every restricted polygon.

        Parameters
        ----------
        detections : list
            From object_detection.detect_objects().
        tracks : dict
            Current tracker dict {id: {...}}.

        Returns
        -------
        list of dict
            Alert dicts for every intrusion detected.
        """
        alerts = []

        for det in detections:
            x, y, w, h = det["bbox"]
            centre = (x + w // 2, y + h // 2)

            for zone_name, pts in self._polygons:
                dist = cv2.pointPolygonTest(pts, centre, False)
                # dist >= 0 → point is inside or on the polygon boundary
                if dist >= 0:
                    # Try to find the associated track ID
                    pid = _nearest_track_id(tracks, centre)
                    alerts.append({
                        "alert_level": "HIGH",
                        "reason":      f"{det['label']} inside restricted zone: {zone_name}",
                        "person_id":   pid,
                        "zone":        zone_name,
                        "timestamp":   time.time(),
                    })

        return alerts


# ─────────────────────────────────────────────────────────────────────────────
# 3. MOTION ANOMALY DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class MotionAnomalyDetector:
    """
    Computes dense optical flow (Lucas-Kanade) to detect sudden/large motions.
    """

    # Shi-Tomasi corners to track
    _FEATURE_PARAMS = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
    # LK optical flow params
    _LK_PARAMS = dict(winSize=(15, 15), maxLevel=2,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def __init__(self, score_threshold: float = 70.0):
        """
        Parameters
        ----------
        score_threshold : float
            Motion score (0-100) above which a MEDIUM alert is raised.
        """
        self.score_threshold = score_threshold
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts:  Optional[np.ndarray] = None

    def compute_motion_score(self, frame: np.ndarray) -> float:
        """
        Estimate motion magnitude using sparse optical flow.

        Parameters
        ----------
        frame : np.ndarray
            Current BGR frame.

        Returns
        -------
        float
            Motion score in range [0, 100].
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_pts is None or len(self._prev_pts) == 0:
            self._prev_gray = gray
            self._prev_pts  = cv2.goodFeaturesToTrack(gray, mask=None, **self._FEATURE_PARAMS)
            return 0.0

        try:
            new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_pts, None, **self._LK_PARAMS
            )
        except cv2.error as exc:
            logger.debug(f"[MotionDetector] Optical flow error: {exc}")
            self._reset(gray)
            return 0.0

        if new_pts is None or status is None:
            self._reset(gray)
            return 0.0

        # Keep only successfully tracked points
        good_old = self._prev_pts[status == 1]
        good_new = new_pts[status == 1]

        if len(good_old) == 0:
            self._reset(gray)
            return 0.0

        # Compute per-point displacement magnitudes
        diff        = good_new - good_old
        magnitudes  = np.linalg.norm(diff, axis=1)
        mean_mag    = float(np.mean(magnitudes))

        # Normalise to [0, 100] — empirical max ~50 px/frame
        score = min(mean_mag / 50.0 * 100.0, 100.0)

        # Update for next frame
        self._prev_gray = gray
        self._prev_pts  = cv2.goodFeaturesToTrack(gray, mask=None, **self._FEATURE_PARAMS)

        return score

    def check(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Compute motion score and return an alert dict if above threshold.

        Returns
        -------
        dict or None
        """
        score = self.compute_motion_score(frame)
        if score > self.score_threshold:
            return {
                "alert_level":  "MEDIUM",
                "reason":       f"High motion anomaly (score={score:.1f})",
                "person_id":    -1,
                "motion_score": score,
                "timestamp":    time.time(),
            }
        return None

    def _reset(self, gray: np.ndarray) -> None:
        """Reset state when tracking is lost."""
        self._prev_gray = gray
        self._prev_pts  = cv2.goodFeaturesToTrack(gray, mask=None, **self._FEATURE_PARAMS)


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _nearest_track_id(
    tracks: Dict[int, Dict[str, Any]],
    centre: Tuple[int, int],
    max_dist: int = 80,
) -> int:
    """Return the track ID whose bbox centre is closest to *centre*, or -1."""
    best_id   = -1
    best_dist = float("inf")

    for tid, info in tracks.items():
        x, y, w, h = info.get("bbox", (0, 0, 0, 0))
        tx, ty = x + w // 2, y + h // 2
        d = ((tx - centre[0]) ** 2 + (ty - centre[1]) ** 2) ** 0.5
        if d < best_dist:
            best_dist = d
            best_id   = tid

    return best_id if best_dist <= max_dist else -1

# === modules/tracker.py ===
"""
Multi-Object Tracker Module
----------------------------
Assigns a unique integer ID to each detected object and maintains a dwell-time
record across frames.  Uses Intersection-over-Union (IoU) for re-identification
after brief disappearances, falling back to OpenCV CSRT for fine-grained tracking.
"""

import cv2
import time
import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Minimum IoU overlap to consider two bboxes the same object ───────────────
IOU_THRESHOLD = 0.35


def _bbox_iou(box_a: List[int], box_b: List[int]) -> float:
    """
    Compute Intersection-over-Union between two [x, y, w, h] boxes.

    Parameters
    ----------
    box_a, box_b : list[int]
        Bounding boxes in (x, y, w, h) format.

    Returns
    -------
    float
        IoU score in [0, 1].
    """
    ax1, ay1 = box_a[0], box_a[1]
    ax2, ay2 = box_a[0] + box_a[2], box_a[1] + box_a[3]
    bx1, by1 = box_b[0], box_b[1]
    bx2, by2 = box_b[0] + box_b[2], box_b[1] + box_b[3]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter   = inter_w * inter_h

    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union   = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


class MultiObjectTracker:
    """
    Maintains a registry of active tracks and updates them each frame.
    """

    def __init__(self, stale_timeout: float = 5.0):
        """
        Parameters
        ----------
        stale_timeout : float
            Seconds of no-detection after which a track is removed.
        """
        self.stale_timeout   = stale_timeout
        self._next_id: int   = 1
        # {track_id: {bbox, label, first_seen, last_seen, dwell_time, csrt_tracker}}
        self.tracks: Dict[int, Dict[str, Any]] = {}

    # ─────────────────────────────────────────────────────────────────────────
    def update_tracks(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """
        Match incoming detections to existing tracks (via IoU), create new tracks
        for unmatched detections, and remove stale tracks.

        Parameters
        ----------
        frame : np.ndarray
            Current BGR frame — needed to initialise CSRT trackers.
        detections : list
            Output of object_detection.detect_objects().

        Returns
        -------
        dict
            Updated {track_id: track_info} dictionary.
        """
        now = time.time()

        # ── Step 1: Update existing CSRT trackers ────────────────────────────
        for tid, info in list(self.tracks.items()):
            tracker = info.get("csrt_tracker")
            if tracker is not None:
                ok, new_bbox = tracker.update(frame)
                if ok:
                    x, y, w, h = [int(v) for v in new_bbox]
                    info["bbox"]      = [x, y, w, h]
                    info["last_seen"] = now
                    info["dwell_time"] = now - info["first_seen"]

        # ── Step 2: Match detections to tracks via IoU ───────────────────────
        matched_track_ids  = set()
        matched_detect_idx = set()

        for d_idx, det in enumerate(detections):
            best_iou = IOU_THRESHOLD
            best_tid = None

            for tid, info in self.tracks.items():
                iou = _bbox_iou(det["bbox"], info["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None:
                # Update matched track with fresh detection
                self.tracks[best_tid]["bbox"]       = det["bbox"]
                self.tracks[best_tid]["label"]      = det["label"]
                self.tracks[best_tid]["last_seen"]  = now
                self.tracks[best_tid]["dwell_time"] = now - self.tracks[best_tid]["first_seen"]
                matched_track_ids.add(best_tid)
                matched_detect_idx.add(d_idx)

        # ── Step 3: Create new tracks for unmatched detections ───────────────
        for d_idx, det in enumerate(detections):
            if d_idx in matched_detect_idx:
                continue   # already matched

            tid = self._next_id
            self._next_id += 1

            # Initialise a CSRT tracker for this new object
            csrt = self._init_csrt(frame, det["bbox"])

            self.tracks[tid] = {
                "bbox":         det["bbox"],
                "label":        det["label"],
                "category":     det.get("category", "unknown"),
                "first_seen":   now,
                "last_seen":    now,
                "dwell_time":   0.0,
                "csrt_tracker": csrt,
            }
            logger.debug(f"[Tracker] New track #{tid}: {det['label']}")

        # ── Step 4: Remove stale tracks ──────────────────────────────────────
        stale_ids = [
            tid for tid, info in self.tracks.items()
            if now - info["last_seen"] > self.stale_timeout
        ]
        for tid in stale_ids:
            logger.debug(f"[Tracker] Removing stale track #{tid}")
            del self.tracks[tid]

        return self.tracks

    # ─────────────────────────────────────────────────────────────────────────
    def _init_csrt(
        self, frame: np.ndarray, bbox: List[int]
    ):
        """
        Create and initialise an OpenCV tracker on *bbox* within *frame*.
        Tries CSRT first (opencv-contrib), falls back to MIL (always available).

        Returns None on failure (e.g. bbox out-of-frame).
        """
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            return None
        try:
            # CSRT is in opencv-contrib-python; MIL ships with the base package
            if hasattr(cv2, "TrackerCSRT_create"):
                tracker = cv2.TrackerCSRT_create()
            elif hasattr(cv2, "TrackerMIL_create"):
                tracker = cv2.TrackerMIL_create()
            else:
                return None   # No tracker available — IoU-only re-ID
            tracker.init(frame, (x, y, w, h))
            return tracker
        except Exception as exc:
            logger.debug(f"[Tracker] Tracker init error: {exc}")
            return None

    # ─────────────────────────────────────────────────────────────────────────
    def draw_tracks(self, frame: np.ndarray) -> np.ndarray:
        """
        Overlay track IDs and dwell times on the frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR frame (modified in-place).

        Returns
        -------
        np.ndarray
            Annotated frame.
        """
        for tid, info in self.tracks.items():
            x, y, w, h = info["bbox"]
            dwell = info["dwell_time"]
            label = f"#{tid} {info['label']} {dwell:.0f}s"

            cv2.putText(
                frame,
                label,
                (x, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        return frame

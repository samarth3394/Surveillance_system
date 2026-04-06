# === modules/advanced_features.py ===
"""
Advanced Features Module
------------------------
1. Heatmap Generator — accumulates detection hotspots over time and saves
   colour-mapped PNG files at a configurable interval.
2. Night-Vision Enhancer — applies CLAHE + gamma correction when the frame
   is too dark.
"""

import os
import cv2
import logging
import numpy as np
from datetime import datetime
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. HEATMAP GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class HeatmapGenerator:
    """
    Maintains a float32 accumulator that tracks where detections have occurred,
    and periodically saves the normalised heatmap overlaid on a sample frame.
    """

    def __init__(
        self,
        frame_height:       int = 480,
        frame_width:        int = 640,
        save_interval:      int = 100,
        output_folder:      str = "output/heatmaps/",
    ):
        """
        Parameters
        ----------
        frame_height, frame_width : int
            Dimensions of the video frames.
        save_interval : int
            Number of frames between heatmap PNG saves.
        output_folder : str
            Directory where PNG files are written.
        """
        self.frame_height    = frame_height
        self.frame_width     = frame_width
        self.save_interval   = save_interval
        self.output_folder   = output_folder
        self._frame_count    = 0

        # Float32 accumulator — same spatial size as the video frame
        self._accumulator = np.zeros((frame_height, frame_width), dtype=np.float32)

        os.makedirs(output_folder, exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────────

    def update_heatmap(
        self,
        frame:      np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> np.ndarray:
        """
        Add detection centres to the accumulator, then return the frame with
        a semi-transparent JET heatmap overlay.

        Parameters
        ----------
        frame : np.ndarray
            Current BGR frame.
        detections : list
            From object_detection.detect_objects().

        Returns
        -------
        np.ndarray
            Frame with 40 % transparent heatmap overlay.
        """
        self._frame_count += 1

        # ── Accumulate detection hotspots ─────────────────────────────────────
        for det in detections:
            x, y, w, h = det["bbox"]
            cx = min(max(x + w // 2, 0), self.frame_width  - 1)
            cy = min(max(y + h // 2, 0), self.frame_height - 1)

            # Paint a Gaussian blob centred on the detection
            radius = max(w, h) // 3
            for ry in range(max(0, cy - radius), min(self.frame_height, cy + radius + 1)):
                for rx in range(max(0, cx - radius), min(self.frame_width, cx + radius + 1)):
                    dist = ((rx - cx) ** 2 + (ry - cy) ** 2) ** 0.5
                    if dist <= radius:
                        self._accumulator[ry, rx] += 1.0 * (1 - dist / (radius + 1))

        # ── Optionally save full heatmap PNG ─────────────────────────────────
        if self._frame_count % self.save_interval == 0:
            self._save_heatmap(frame)

        # ── Build overlay for this frame ──────────────────────────────────────
        acc = self._accumulator.copy()
        acc_max = acc.max()
        if acc_max > 0:
            normalised = (acc / acc_max * 255).astype(np.uint8)
        else:
            normalised = acc.astype(np.uint8)

        coloured = cv2.applyColorMap(normalised, cv2.COLORMAP_JET)

        # Blend at 40 % opacity
        output = frame.copy()
        cv2.addWeighted(coloured, 0.40, output, 0.60, 0, output)
        return output

    # ─────────────────────────────────────────────────────────────────────────

    def _save_heatmap(self, frame: np.ndarray) -> None:
        """Normalise the accumulator and write a PNG with JET colour map."""
        acc = self._accumulator.copy()
        acc_max = acc.max()
        if acc_max > 0:
            normalised = (acc / acc_max * 255).astype(np.uint8)
        else:
            normalised = acc.astype(np.uint8)

        coloured = cv2.applyColorMap(normalised, cv2.COLORMAP_JET)
        # Overlay heatmap on a 50/50 blend with the reference frame
        blended = cv2.addWeighted(coloured, 0.55, frame, 0.45, 0)

        filename = f"heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        filepath = os.path.join(self.output_folder, filename)
        try:
            cv2.imwrite(filepath, blended)
            logger.info(f"[Heatmap] Saved: {filepath}")
        except Exception as exc:
            logger.error(f"[Heatmap] Save failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. NIGHT VISION ENHANCER
# ─────────────────────────────────────────────────────────────────────────────

def enhance_low_light(
    frame:               np.ndarray,
    brightness_threshold: float = 80.0,
    gamma:               float = 1.5,
) -> np.ndarray:
    """
    Improve visibility of under-exposed frames using CLAHE on the L channel
    and gamma correction.

    Parameters
    ----------
    frame : np.ndarray
        Input BGR frame.
    brightness_threshold : float
        Mean pixel brightness below which enhancement is applied.
    gamma : float
        Gamma value for correction (> 1 brightens the image).

    Returns
    -------
    np.ndarray
        Enhanced BGR frame (original returned if bright enough).
    """
    # ── Check mean brightness ──────────────────────────────────────────────
    mean_brightness = cv2.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[0]

    if mean_brightness >= brightness_threshold:
        return frame   # already bright enough — skip processing

    # ── CLAHE on the L channel of LAB ────────────────────────────────────
    lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq  = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    enhanced = cv2.cvtColor(lab_eq, cv2.COLOR_Lab2BGR)

    # ── Gamma correction ──────────────────────────────────────────────────
    inv_gamma = 1.0 / gamma
    table     = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    enhanced = cv2.LUT(enhanced, table)

    return enhanced

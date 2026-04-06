# === modules/object_detection.py ===
"""
Object Detection Module
-----------------------
Uses YOLOv8 (yolov8n.pt) to detect weapons, vehicles, and persons.
Assigns threat contribution scores and draws annotated bounding boxes.
"""

import cv2
import logging
import numpy as np
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# ── Threat contribution points per category ───────────────────────────────────
THREAT_CONTRIBUTION = {
    "weapon": 60,
    "vehicle": 10,
    "person": 5,
}

# ── YOLO label → our category mapping ────────────────────────────────────────
# COCO label set (yolov8n trained on COCO-2017)
LABEL_CATEGORY = {
    # Weapons (COCO doesn't have gun/knife natively; we keep names for
    # custom-model compatibility and fall back gracefully)
    "gun":     "weapon",
    "pistol":  "weapon",
    "rifle":   "weapon",
    "knife":   "weapon",
    "sword":   "weapon",
    # Vehicles
    "car":     "vehicle",
    "truck":   "vehicle",
    "bus":     "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    # Persons
    "person":  "person",
}

# Box colours per category
BOX_COLORS = {
    "weapon": (0,   0,   255),   # RED
    "vehicle": (255, 200,   0),  # AMBER
    "person":  (0,   255,   0),  # GREEN (overridden to YELLOW for unknowns later)
}


class ObjectDetector:
    """
    Wraps the YOLOv8 model and exposes a simple detect_objects() interface.
    """

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.50):
        """
        Load YOLOv8 model on construction.

        Parameters
        ----------
        model_path : str
            Path to .pt weights file or model name (auto-downloaded if missing).
        confidence : float
            Minimum confidence threshold; detections below this are ignored.
        """
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.confidence = confidence
            logger.info(f"[ObjectDetector] YOLOv8 model loaded: {model_path}")
        except Exception as exc:
            logger.error(f"[ObjectDetector] Failed to load model: {exc}")
            raise

    # ─────────────────────────────────────────────────────────────────────────
    def detect_objects(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run inference on a single frame and return structured detections.

        Parameters
        ----------
        frame : np.ndarray
            BGR frame from OpenCV.

        Returns
        -------
        list of dict
            Each dict: {label, confidence, bbox:[x,y,w,h],
                        category, threat_contribution, color}
        """
        detections: List[Dict[str, Any]] = []

        try:
            results = self.model(frame, conf=self.confidence, verbose=False)
        except Exception as exc:
            logger.error(f"[ObjectDetector] Inference error: {exc}")
            return detections

        for result in results:
            for box in result.boxes:
                label = result.names[int(box.cls[0])].lower()
                conf  = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1

                category = LABEL_CATEGORY.get(label, None)
                if category is None:
                    # Skip labels we don't care about
                    continue

                threat_pts = THREAT_CONTRIBUTION.get(category, 0)
                color      = BOX_COLORS.get(category, (255, 255, 255))

                detections.append({
                    "label":               label,
                    "confidence":          conf,
                    "bbox":                [x1, y1, w, h],
                    "category":            category,
                    "threat_contribution": threat_pts,
                    "color":               color,
                })

        return detections

    # ─────────────────────────────────────────────────────────────────────────
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        face_results: List[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels onto the frame in-place.

        - RED   box → weapon
        - YELLOW box → unknown person (or vehicle)
        - GREEN  box → known person

        Parameters
        ----------
        frame : np.ndarray
            BGR frame (modified in-place).
        detections : list
            Output from detect_objects().
        face_results : list, optional
            Output from face_recognition_module so person boxes can be
            coloured green (known) or yellow (unknown).

        Returns
        -------
        np.ndarray
            Annotated frame.
        """
        # Build a quick lookup: bbox → name (for known persons)
        known_bboxes: Dict[tuple, str] = {}
        if face_results:
            for fr in face_results:
                if fr["status"] == "Known":
                    bx, by, bw, bh = fr["bbox"]
                    known_bboxes[(bx, by, bw, bh)] = fr["name"]

        for det in detections:
            x, y, w, h = det["bbox"]
            label       = det["label"]
            conf        = det["confidence"]
            category    = det["category"]
            color       = det["color"]

            # Override person colour based on face recognition result
            if category == "person":
                # Default to YELLOW (unknown)
                color = (0, 255, 255)
                for (bx, by, bw, bh), name in known_bboxes.items():
                    # Rough IoU check
                    if abs(bx - x) < 40 and abs(by - y) < 40:
                        color = (0, 255, 0)   # GREEN — known
                        label = name
                        break

            # Draw filled rectangle background for text legibility
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{label.upper()} {conf*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x, y - th - 6), (x + tw + 4, y), color, -1)
            cv2.putText(
                frame, text,
                (x + 2, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),   # black text on coloured background
                1,
                cv2.LINE_AA,
            )

        return frame

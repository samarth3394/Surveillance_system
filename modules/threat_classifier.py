# === modules/threat_classifier.py ===
"""
Threat Classifier Module
------------------------
Aggregates signals from detection, face recognition, and activity detection
into a single weighted threat score and maps it to LOW / MEDIUM / HIGH.
"""

import time
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# ── Scoring weights ───────────────────────────────────────────────────────────
SCORE_WEAPON            = 61   # enough alone to guarantee HIGH (≥61)
SCORE_UNKNOWN_FACE      = 31   # enough alone to guarantee MEDIUM (≥31)
SCORE_ZONE_VIOLATION    = 30
SCORE_LOITERING         = 15
SCORE_HIGH_MOTION       = 10
SCORE_VEHICLE_IN_ZONE   = 5

# ── Threat level thresholds ───────────────────────────────────────────────────
LEVEL_HIGH_THRESHOLD   = 61   # score ≥ 61 → HIGH
LEVEL_MEDIUM_THRESHOLD = 31   # score ≥ 31 → MEDIUM


def _map_level(score: int) -> str:
    """Map a numeric score to a threat level string."""
    if score >= LEVEL_HIGH_THRESHOLD:
        return "HIGH"
    if score >= LEVEL_MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


class ThreatClassifier:
    """
    Combines all detection signals into a per-frame threat assessment.
    """

    def classify_threat(
        self,
        detections:       List[Dict[str, Any]],
        face_results:     List[Dict[str, Any]],
        activity_results: List[Dict[str, Any]],
        primary_person_id: int = -1,
    ) -> Dict[str, Any]:
        """
        Compute a threat score from combined surveillance signals.

        Parameters
        ----------
        detections : list
            From object_detection.detect_objects().
        face_results : list
            From face_recognition_module.recognize_faces().
        activity_results : list
            Combined list from loitering / zone / motion detectors.
        primary_person_id : int
            The track ID being assessed (informational, -1 = global frame).

        Returns
        -------
        dict
            {person_id, threat_score, threat_level, reasons, timestamp}
        """
        score   = 0
        reasons: List[str] = []

        # ── Weapon detected ───────────────────────────────────────────────────
        weapon_labels = {"gun", "pistol", "rifle", "knife", "sword"}
        weapons_found = [d for d in detections if d.get("label") in weapon_labels]
        if weapons_found:
            score += SCORE_WEAPON
            reasons.append(f"Weapon detected: {', '.join(d['label'] for d in weapons_found)}")

        # ── Unknown face detected ─────────────────────────────────────────────
        unknown_faces = [f for f in face_results if f.get("status") == "Unknown"]
        if unknown_faces:
            score += SCORE_UNKNOWN_FACE
            reasons.append(f"{len(unknown_faces)} unknown person(s) detected")

        # ── Activity-based signals ────────────────────────────────────────────
        for act in activity_results:
            level = act.get("alert_level", "LOW")
            reason = act.get("reason", "")

            if level == "HIGH":
                # Zone violation — also check if a vehicle caused it
                if "vehicle" in reason.lower() or "car" in reason.lower() or "truck" in reason.lower():
                    score += SCORE_VEHICLE_IN_ZONE
                    reasons.append(f"[VEHICLE IN ZONE] {reason}")
                else:
                    score += SCORE_ZONE_VIOLATION
                    reasons.append(f"[ZONE VIOLATION] {reason}")

            elif level == "MEDIUM":
                if "loiter" in reason.lower():
                    score += SCORE_LOITERING
                    reasons.append(f"[LOITERING] {reason}")
                elif "motion" in reason.lower():
                    score += SCORE_HIGH_MOTION
                    reasons.append(f"[MOTION] {reason}")
                else:
                    # Generic medium activity
                    score += 10
                    reasons.append(f"[ACTIVITY] {reason}")

        # Clamp to [0, 100]
        score = min(max(score, 0), 100)
        level = _map_level(score)

        result = {
            "person_id":    primary_person_id,
            "threat_score": score,
            "threat_level": level,
            "reasons":      reasons,
            "timestamp":    time.time(),
        }

        logger.debug(f"[ThreatClassifier] Score={score} Level={level} Reasons={reasons}")
        return result

    @staticmethod
    def badge_color(level: str) -> tuple:
        """Return BGR colour for OpenCV text overlays."""
        return {
            "HIGH":   (0, 0, 255),    # RED
            "MEDIUM": (0, 200, 255),  # YELLOW
            "LOW":    (0, 255, 0),    # GREEN
        }.get(level, (255, 255, 255))

    def draw_threat_badge(self, frame, threat_result: Dict[str, Any]):
        """
        Render a threat-level badge in the top-right corner of the frame.
        """
        import cv2
        level = threat_result.get("threat_level", "LOW")
        score = threat_result.get("threat_score", 0)
        color = self.badge_color(level)

        h, w = frame.shape[:2]
        text  = f"THREAT: {level}  [{score}/100]"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

        # Background rectangle
        cv2.rectangle(frame, (w - tw - 16, 6), (w - 4, th + 14), (30, 30, 30), -1)
        cv2.putText(
            frame,
            text,
            (w - tw - 10, th + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        return frame

# === main.py ===
"""
Intelligent Defence Surveillance System — Main Entry Point
==========================================================
Academic / simulation project.  Not connected to any real government system.

Startup sequence:
  1. Load config.json
  2. Encode known faces (if encodings.json missing)
  3. Initialise all modules
  4. Start Flask server in a background daemon thread
  5. Run main processing loop until 'Q' is pressed

Processing loop (per frame):
  a. Capture frame → enhance low-light if needed
  b. Run YOLOv8 object detection
  c. Run face recognition
  d. Run activity detectors (loitering, zones, motion)
  e. Update multi-object tracker
  f. Classify threat level
  g. Trigger alert if MEDIUM or HIGH
  h. Update heatmap
  i. Draw all annotations on frame
  j. Push JPEG frame to Flask streaming queue
"""

import cv2
import json
import logging
import os
import queue
import sys
import threading
import time
from datetime import datetime
from typing import Any, Dict, List

# ── Configure logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("main")


# ─────────────────────────────────────────────────────────────────────────────
# Load configuration
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.json") -> Dict[str, Any]:
    """Load and return the JSON config file."""
    if not os.path.isfile(path):
        logger.error(f"Config file not found: {path}")
        sys.exit(1)
    with open(path) as fp:
        cfg = json.load(fp)
    logger.info(f"Config loaded from {path}")
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _encode_frame_to_jpeg(frame) -> bytes:
    """Compress an OpenCV BGR frame to JPEG bytes for MJPEG streaming."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        return b""
    return buf.tobytes()


def _put_frame(fq: queue.Queue, jpeg: bytes) -> None:
    """Non-blocking push to the frame queue — drops oldest frame if full."""
    if fq.full():
        try:
            fq.get_nowait()
        except queue.Empty:
            pass
    try:
        fq.put_nowait(jpeg)
    except queue.Full:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Flask launcher (background thread)
# ─────────────────────────────────────────────────────────────────────────────

def _start_flask(cfg: Dict[str, Any], alert_system) -> None:
    """Import app, inject dependencies, and start the Flask dev server."""
    try:
        import app as flask_app
        flask_app.inject_alert_system(alert_system)

        port = cfg.get("flask_port", 5000)
        logger.info(f"Flask dashboard starting on http://localhost:{port}")
        # use_reloader=False is REQUIRED inside a thread
        flask_app.app.run(
            host="0.0.0.0",
            port=port,
            debug=False,
            use_reloader=False,
            threaded=True,
        )
    except Exception as exc:
        logger.error(f"Flask failed to start: {exc}", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg = load_config()

    # ── Ensure output directories exist ──────────────────────────────────────
    os.makedirs(cfg.get("heatmap_output_folder", "output/heatmaps"), exist_ok=True)
    os.makedirs(os.path.dirname(cfg.get("database_path", "database/surveillance.db")), exist_ok=True)
    os.makedirs(cfg.get("known_persons_folder", "known_persons"), exist_ok=True)

    # ── Initialise modules ────────────────────────────────────────────────────
    logger.info("Initialising modules …")

    # 1. Alert system (first — other modules may use it indirectly)
    from modules.alert_system import AlertSystem
    alert_system = AlertSystem(db_path=cfg["database_path"])

    # 2. Object detector
    from modules.object_detection import ObjectDetector
    detector = ObjectDetector(
        model_path="yolov8n.pt",
        confidence=cfg.get("detection_confidence", 0.50),
    )

    # 3. Face recognition — encode if encodings.json is missing
    from modules.face_recognition_module import (
        encode_known_faces,
        load_encodings,
        FaceRecognizer,
    )
    enc_path = cfg.get("encodings_path", "encodings.json")
    if not os.path.isfile(enc_path):
        logger.info("encodings.json not found — encoding known faces …")
        encode_known_faces(
            folder=cfg.get("known_persons_folder", "known_persons/"),
            encodings_path=enc_path,
        )
    encodings_db = load_encodings(enc_path)
    face_recognizer = FaceRecognizer(
        encodings_db=encodings_db,
        similarity_threshold=cfg.get("face_similarity_threshold", 0.80),
    )

    # 4. Activity detectors
    from modules.activity_detection import (
        LoiteringDetector,
        ZoneViolationDetector,
        MotionAnomalyDetector,
    )
    loitering_detector = LoiteringDetector(
        timeout_seconds=cfg.get("loitering_timeout_seconds", 60)
    )
    zone_detector = ZoneViolationDetector(
        zones=cfg.get("restricted_zones", [])
    )
    motion_detector = MotionAnomalyDetector(
        score_threshold=cfg.get("motion_score_threshold", 70)
    )

    # 5. Tracker
    from modules.tracker import MultiObjectTracker
    tracker = MultiObjectTracker(
        stale_timeout=cfg.get("stale_track_timeout_seconds", 5)
    )

    # 6. Threat classifier
    from modules.threat_classifier import ThreatClassifier
    threat_clf = ThreatClassifier()

    # 7. Advanced features
    from modules.advanced_features import HeatmapGenerator, enhance_low_light
    heatmap_gen = HeatmapGenerator(
        frame_height=cfg.get("frame_height", 480),
        frame_width=cfg.get("frame_width", 640),
        save_interval=cfg.get("heatmap_save_interval_frames", 100),
        output_folder=cfg.get("heatmap_output_folder", "output/heatmaps/"),
    )

    # 8. Video capture generator
    from modules.video_capture import get_frames
    source = cfg.get("camera_source", 0)
    fps    = cfg.get("fps", 10)
    width  = cfg.get("frame_width", 640)
    height = cfg.get("frame_height", 480)

    # ── Shared frame queue (main loop → Flask MJPEG) ──────────────────────────
    import app as flask_app
    fq = flask_app.frame_queue

    # ── Launch Flask in background thread ─────────────────────────────────────
    flask_thread = threading.Thread(
        target=_start_flask,
        args=(cfg, alert_system),
        daemon=True,
        name="FlaskServer",
    )
    flask_thread.start()

    logger.info("=" * 60)
    logger.info("Surveillance system running.  Press Q in the OpenCV window to quit.")
    logger.info(f"Dashboard → http://localhost:{cfg.get('flask_port', 5000)}")
    logger.info("=" * 60)

    # ── Main processing loop ──────────────────────────────────────────────────
    try:
        for frame, current_fps in get_frames(source=source, fps=fps, width=width, height=height):

            # a. Night-vision enhancement
            frame = enhance_low_light(
                frame,
                brightness_threshold=cfg.get("low_light_brightness_threshold", 80),
            )

            # b. Object detection
            detections = detector.detect_objects(frame)

            # c. Face recognition
            face_results = face_recognizer.recognize_faces(frame)

            # d. Activity detection — collect all alerts into one list
            activity_alerts: List[Dict[str, Any]] = []

            # d1. Zone violations
            tracks_snapshot = dict(tracker.tracks)   # snapshot for zone checks
            zone_alerts = zone_detector.check_violations(detections, tracks_snapshot)
            activity_alerts.extend(zone_alerts)

            # d2. Loitering — check person tracks
            for tid, tinfo in tracks_snapshot.items():
                if tinfo.get("category") == "person":
                    for alert in zone_alerts:
                        zone_name = alert.get("zone", "Zone")
                        lo_alert = loitering_detector.check(tid, zone_name)
                        if lo_alert:
                            activity_alerts.append(lo_alert)

            # d3. Motion anomaly
            motion_alert = motion_detector.check(frame)
            if motion_alert:
                activity_alerts.append(motion_alert)

            # e. Update tracker
            tracks = tracker.update_tracks(frame, detections)

            # f. Classify threat
            threat_result = threat_clf.classify_threat(
                detections       = detections,
                face_results     = face_results,
                activity_results = activity_alerts,
            )

            # g. Trigger alert if MEDIUM or HIGH
            if threat_result["threat_level"] in ("MEDIUM", "HIGH"):
                alert_system.trigger_alert(threat_result)

            # h. Heatmap update
            heatmap_gen.update_heatmap(frame, detections)

            # i. Draw annotations
            frame = detector.draw_detections(frame, detections, face_results)
            frame = face_recognizer.draw_face_boxes(frame, face_results)
            frame = tracker.draw_tracks(frame)
            frame = zone_detector.draw_zones(frame)
            frame = threat_clf.draw_threat_badge(frame, threat_result)

            # j. Push to Flask stream
            jpeg = _encode_frame_to_jpeg(frame)
            _put_frame(fq, jpeg)

            # Local display (optional — comment out for headless mode)
            cv2.imshow("Intelligent Defence Surveillance System", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q"):
                logger.info("Q pressed — shutting down.")
                break

    except RuntimeError as exc:
        logger.error(f"Video capture error: {exc}")
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        cv2.destroyAllWindows()
        logger.info("Surveillance system stopped.")


if __name__ == "__main__":
    main()

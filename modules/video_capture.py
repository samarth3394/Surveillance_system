# === modules/video_capture.py ===
"""
Video Capture Module
--------------------
Provides a generator that yields pre-processed frames from a webcam
or a video file at a configurable frame rate.
"""

import cv2
import time
import logging

logger = logging.getLogger(__name__)


def get_frames(source=0, fps: int = 10, width: int = 640, height: int = 480):
    """
    Generator that captures frames from a webcam or video file.

    Parameters
    ----------
    source : int | str
        0 (default) for primary webcam, or a file path string for a video file.
    fps : int
        Target frames per second to yield (throttled by sleep).
    width : int
        Output frame width in pixels.
    height : int
        Output frame height in pixels.

    Yields
    ------
    tuple[numpy.ndarray, float]
        (processed_frame, current_fps_value)

    Raises
    ------
    RuntimeError
        If the camera / video source cannot be opened.
    """

    cap = cv2.VideoCapture(source)

    # Verify the source opened successfully
    if not cap.isOpened():
        raise RuntimeError(
            f"[VideoCapture] Cannot open source: '{source}'. "
            "Check that the webcam is connected or the file path is correct."
        )

    logger.info(f"[VideoCapture] Opened source: {source}  target_fps={fps}")

    frame_interval = 1.0 / fps          # seconds between yielded frames
    prev_time = time.time()
    fps_display = 0.0                   # rolling FPS shown on frame

    try:
        while True:
            ret, frame = cap.read()

            # Handle end-of-file for video files
            if not ret:
                logger.warning("[VideoCapture] No frame received — end of stream or camera lost.")
                break

            # ── Resize to target resolution ──────────────────────────────────
            frame = cv2.resize(frame, (width, height))

            # ── Mild Gaussian blur to reduce sensor noise ─────────────────────
            frame = cv2.GaussianBlur(frame, (3, 3), 0)

            # ── FPS throttling ────────────────────────────────────────────────
            now = time.time()
            elapsed = now - prev_time
            sleep_for = frame_interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

            # Compute actual FPS after the sleep
            fps_display = 1.0 / max(time.time() - prev_time, 1e-9)
            prev_time = time.time()

            # ── Overlay FPS counter (top-left) ────────────────────────────────
            cv2.putText(
                frame,
                f"FPS: {fps_display:.1f}",
                (10, 22),                        # x, y position
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,                             # font scale
                (0, 255, 0),                     # green text
                2,                               # thickness
                cv2.LINE_AA,
            )

            yield frame, fps_display

    except GeneratorExit:
        logger.info("[VideoCapture] Generator closed by caller.")
    except Exception as exc:
        logger.error(f"[VideoCapture] Unexpected error: {exc}", exc_info=True)
    finally:
        cap.release()
        logger.info("[VideoCapture] Camera released.")

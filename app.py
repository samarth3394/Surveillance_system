# === app.py ===
"""
Flask Web Dashboard
-------------------
Serves:
  GET /             — main dark-theme dashboard HTML
  GET /video_feed   — MJPEG live video stream
  GET /api/alerts   — JSON of last 50 alerts
  GET /api/stats    — JSON of today's aggregated stats

Designed to be launched in a background daemon thread from main.py.
The global `frame_queue` queue is shared with the main processing loop.
"""

import queue
import time
import logging
from flask import Flask, Response, render_template, jsonify

logger = logging.getLogger(__name__)

# ── Shared state (populated by main.py) ──────────────────────────────────────
frame_queue:   queue.Queue = queue.Queue(maxsize=4)   # holds JPEG-encoded frames
_alert_system = None    # AlertSystem instance, injected by main.py
_start_time   = time.time()

app = Flask(__name__, template_folder="templates", static_folder="static")


def inject_alert_system(alert_system_instance) -> None:
    """Called by main.py to inject the AlertSystem singleton."""
    global _alert_system
    _alert_system = alert_system_instance


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the main dashboard page."""
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    """
    MJPEG streaming endpoint.
    Each frame is yielded as a multipart HTTP chunk.
    """
    return Response(
        _generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def _generate_mjpeg():
    """Generator: pulls JPEG frames from the shared queue and yields them."""
    while True:
        try:
            jpeg_bytes = frame_queue.get(timeout=2.0)
        except queue.Empty:
            # Yield a placeholder if no frame is available
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg_bytes
            + b"\r\n"
        )


@app.route("/api/alerts")
def api_alerts():
    """Return the last 50 alerts as JSON."""
    if _alert_system is None:
        return jsonify([])
    alerts = _alert_system.get_recent_alerts(limit=50)
    return jsonify(alerts)


@app.route("/api/stats")
def api_stats():
    """Return today's aggregated statistics as JSON."""
    uptime_secs = int(time.time() - _start_time)
    h = uptime_secs // 3600
    m = (uptime_secs % 3600) // 60
    s = uptime_secs % 60

    stats = {}
    if _alert_system:
        stats = _alert_system.get_stats_today()
    stats["uptime"] = f"{h:02d}:{m:02d}:{s:02d}"
    return jsonify(stats)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point (for standalone testing only — main.py launches via thread)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

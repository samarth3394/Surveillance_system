#!/usr/bin/env python3
# === test_modules.py ===
"""
Smoke-test: validates module imports and basic logic WITHOUT requiring
a webcam, YOLOv8 weights, or any AI library to be installed.
Run with:  python test_modules.py
"""

import sys
import os
import json
import time
import numpy as np

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

PASS = "✓"
FAIL = "✗"

def test(name, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except Exception as exc:
        print(f"  {FAIL}  {name}  →  {exc}")
        return False

print("\n╔══════════════════════════════════════════╗")
print("║  Surveillance System — Module Smoke Test ║")
print("╚══════════════════════════════════════════╝\n")

results = []

# ── Config ────────────────────────────────────────────────────────────────────
print("[ config.json ]")
def _config():
    with open("config.json") as fp:
        cfg = json.load(fp)
    assert "camera_source" in cfg
    assert "restricted_zones" in cfg
results.append(test("config.json loads and has required keys", _config))

# ── Activity Detection ────────────────────────────────────────────────────────
print("\n[ activity_detection.py ]")
from modules.activity_detection import LoiteringDetector, ZoneViolationDetector, MotionAnomalyDetector

def _loiter_no_alert():
    ld = LoiteringDetector(timeout_seconds=60)
    assert ld.check(1, "Zone A") is None   # too short — no alert

def _loiter_alert():
    ld = LoiteringDetector(timeout_seconds=1)
    ld._entry_times[(1, "Zone A")] = time.time() - 2   # fake 2-second dwell
    alert = ld.check(1, "Zone A")
    assert alert is not None
    assert alert["alert_level"] == "MEDIUM"

def _zone_detector_init():
    zones = [{"name": "Server Room", "polygon": [[100,100],[200,100],[200,200],[100,200]]}]
    zd = ZoneViolationDetector(zones)
    assert len(zd._polygons) == 1

def _motion_detector_init():
    md = MotionAnomalyDetector(score_threshold=70)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    score = md.compute_motion_score(frame)
    assert isinstance(score, float)

results += [
    test("LoiteringDetector — no alert on fresh check", _loiter_no_alert),
    test("LoiteringDetector — alert after timeout",     _loiter_alert),
    test("ZoneViolationDetector — init from config",    _zone_detector_init),
    test("MotionAnomalyDetector — score returns float", _motion_detector_init),
]

# ── Tracker ───────────────────────────────────────────────────────────────────
print("\n[ tracker.py ]")
from modules.tracker import MultiObjectTracker, _bbox_iou

def _iou_overlap():
    score = _bbox_iou([0,0,100,100], [50,50,100,100])
    assert 0 < score < 1

def _iou_no_overlap():
    score = _bbox_iou([0,0,50,50], [200,200,50,50])
    assert score == 0.0

def _tracker_creates_track():
    mot = MultiObjectTracker(stale_timeout=5)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [{"bbox": [100, 100, 50, 50], "label": "person", "category": "person"}]
    tracks = mot.update_tracks(frame, dets)
    assert len(tracks) == 1

results += [
    test("IoU — overlapping boxes",      _iou_overlap),
    test("IoU — non-overlapping boxes",  _iou_no_overlap),
    test("Tracker — creates new track",  _tracker_creates_track),
]

# ── Threat Classifier ─────────────────────────────────────────────────────────
print("\n[ threat_classifier.py ]")
from modules.threat_classifier import ThreatClassifier

def _low_threat():
    tc = ThreatClassifier()
    r = tc.classify_threat([], [], [])
    assert r["threat_level"] == "LOW"
    assert r["threat_score"] == 0

def _high_threat_weapon():
    tc = ThreatClassifier()
    dets = [{"label": "gun", "category": "weapon"}]
    r = tc.classify_threat(dets, [], [])
    assert r["threat_score"] >= 60
    assert r["threat_level"] == "HIGH"

def _medium_threat_unknown():
    tc = ThreatClassifier()
    faces = [{"status": "Unknown", "name": "Unknown"}]
    r = tc.classify_threat([], faces, [])
    # SCORE_UNKNOWN_FACE = 31 → just crosses MEDIUM threshold
    assert r["threat_score"] >= 31
    assert r["threat_level"] == "MEDIUM"

results += [
    test("ThreatClassifier — empty inputs → LOW",      _low_threat),
    test("ThreatClassifier — weapon → HIGH (≥60pts)",  _high_threat_weapon),
    test("ThreatClassifier — unknown face → MEDIUM",   _medium_threat_unknown),
]

# ── Alert System ──────────────────────────────────────────────────────────────
print("\n[ alert_system.py ]")
from modules.alert_system import AlertSystem

def _alert_db_init():
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        als = AlertSystem(db_path=db)
        assert os.path.isfile(db)

def _alert_save_and_read():
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        db = os.path.join(tmpdir, "test.db")
        als = AlertSystem(db_path=db)
        tr = {"threat_level": "HIGH", "threat_score": 85,
              "person_id": 1, "reasons": ["weapon detected"]}
        als.trigger_alert(tr)
        alerts = als.get_recent_alerts(10)
        assert len(alerts) == 1
        assert alerts[0]["threat_level"] == "HIGH"

results += [
    test("AlertSystem — SQLite DB created on init",       _alert_db_init),
    test("AlertSystem — trigger_alert + get_recent_alerts", _alert_save_and_read),
]

# ── Advanced Features ─────────────────────────────────────────────────────────
print("\n[ advanced_features.py ]")
from modules.advanced_features import enhance_low_light, HeatmapGenerator

def _night_vision_dark():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = enhance_low_light(frame, brightness_threshold=80)
    assert out.shape == frame.shape

def _night_vision_bright():
    frame = np.full((480, 640, 3), 200, dtype=np.uint8)
    out = enhance_low_light(frame, brightness_threshold=80)
    # bright frame should be returned unchanged
    assert np.array_equal(out, frame)

def _heatmap_update():
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        hg = HeatmapGenerator(480, 640, save_interval=9999, output_folder=tmpdir)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dets  = [{"bbox": [100, 100, 50, 50]}]
        out   = hg.update_heatmap(frame, dets)
        assert out.shape == frame.shape

results += [
    test("enhance_low_light — dark frame processed",   _night_vision_dark),
    test("enhance_low_light — bright frame unchanged", _night_vision_bright),
    test("HeatmapGenerator — update returns same size",_heatmap_update),
]

# ── Summary ───────────────────────────────────────────────────────────────────
passed = sum(results)
total  = len(results)
print(f"\n{'='*46}")
print(f"  Result: {passed}/{total} tests passed")
if passed == total:
    print("  All tests PASSED ✓  — safe to run main.py")
else:
    print("  Some tests FAILED ✗  — check errors above")
print("="*46)
sys.exit(0 if passed == total else 1)

# === modules/alert_system.py ===
"""
Alert System Module
-------------------
Handles:
  • Console colour-coded alerts (colorama)
  • Sound alerts via pygame (beep for MEDIUM, alarm for HIGH)
  • Persistent logging to SQLite
  • Query helpers for the Flask dashboard
"""

import os
import json
import sqlite3
import logging
import threading
import time
from datetime import datetime
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# ── Attempt pygame import (non-fatal) ────────────────────────────────────────
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
    _PYGAME_OK = True
except Exception as _pg_err:
    logger.warning(f"[AlertSystem] pygame unavailable — no sound alerts: {_pg_err}")
    _PYGAME_OK = False

# ── Attempt colorama import (non-fatal) ──────────────────────────────────────
try:
    from colorama import Fore, Style, init as _colorama_init
    _colorama_init(autoreset=True)
    _COLORAMA_OK = True
except ImportError:
    _COLORAMA_OK = False

# ── Thread lock for SQLite writes ─────────────────────────────────────────────
_db_lock = threading.Lock()


def _color(text: str, level: str) -> str:
    """Wrap *text* in ANSI colour codes based on threat level."""
    if not _COLORAMA_OK:
        return text
    palette = {
        "HIGH":   Fore.RED,
        "MEDIUM": Fore.YELLOW,
        "LOW":    Fore.GREEN,
    }
    return f"{palette.get(level, '')}{text}{Style.RESET_ALL}"


def _generate_beep(frequency: int = 880, duration_ms: int = 300, volume: float = 0.5):
    """
    Synthesise and play a pure-tone beep via pygame.
    Falls back silently if pygame is not available.
    """
    if not _PYGAME_OK:
        return
    try:
        import numpy as np
        sample_rate = 44100
        n_samples   = int(sample_rate * duration_ms / 1000)
        t           = np.linspace(0, duration_ms / 1000, n_samples, endpoint=False)
        wave        = (np.sin(2 * np.pi * frequency * t) * 32767 * volume).astype(np.int16)
        sound = pygame.sndarray.make_sound(wave)
        sound.play()
    except Exception as exc:
        logger.debug(f"[AlertSystem] Beep failed: {exc}")


class AlertSystem:
    """
    Central alert dispatcher: console + sound + database.
    """

    def __init__(self, db_path: str = "database/surveillance.db"):
        """
        Parameters
        ----------
        db_path : str
            Path to the SQLite database file.
        """
        self.db_path = db_path
        self._init_db()

    # ─────────────────────────────────────────────────────────────────────────
    # Database setup
    # ─────────────────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        """Create the database directory and alerts table if they do not exist."""
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS alerts (
                        id           INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp    TEXT    NOT NULL,
                        threat_level TEXT    NOT NULL,
                        threat_score INTEGER NOT NULL,
                        person_id    INTEGER,
                        reasons      TEXT,
                        frame_path   TEXT
                    )
                """)
                conn.commit()
            logger.info(f"[AlertSystem] SQLite DB ready: {self.db_path}")
        except sqlite3.Error as exc:
            logger.error(f"[AlertSystem] DB initialisation failed: {exc}")

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def trigger_alert(
        self,
        threat_result: Dict[str, Any],
        frame_path: Optional[str] = None,
    ) -> None:
        """
        Dispatch an alert based on threat level.

        Parameters
        ----------
        threat_result : dict
            Output from ThreatClassifier.classify_threat().
        frame_path : str, optional
            File path to a saved screenshot of the frame (for the DB record).
        """
        level    = threat_result.get("threat_level", "LOW")
        score    = threat_result.get("threat_score", 0)
        pid      = threat_result.get("person_id", -1)
        reasons  = threat_result.get("reasons", [])
        ts       = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        reasons_str = " | ".join(reasons) if reasons else "—"

        # ── Console output ────────────────────────────────────────────────────
        header = f"[{ts}] ⚠  ALERT  [{level}]  Score={score}/100  PID={pid}"
        print(_color(header, level))
        print(_color(f"  Reasons: {reasons_str}", level))

        # ── Sound alert ───────────────────────────────────────────────────────
        if level == "HIGH":
            # Loud, repeated beep for HIGH
            _generate_beep(frequency=1200, duration_ms=500, volume=0.9)
            time.sleep(0.1)
            _generate_beep(frequency=1200, duration_ms=500, volume=0.9)
        elif level == "MEDIUM":
            # Short single beep for MEDIUM
            _generate_beep(frequency=880, duration_ms=250, volume=0.6)

        # ── Database log ──────────────────────────────────────────────────────
        self._save_to_db(ts, level, score, pid, reasons_str, frame_path)

    def _save_to_db(
        self,
        timestamp:    str,
        threat_level: str,
        threat_score: int,
        person_id:    int,
        reasons:      str,
        frame_path:   Optional[str],
    ) -> None:
        """Insert an alert record into the SQLite database (thread-safe)."""
        try:
            with _db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute(
                        """
                        INSERT INTO alerts
                            (timestamp, threat_level, threat_score, person_id, reasons, frame_path)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (timestamp, threat_level, threat_score, person_id, reasons, frame_path),
                    )
                    conn.commit()
        except sqlite3.Error as exc:
            logger.error(f"[AlertSystem] DB write failed: {exc}")

    # ─────────────────────────────────────────────────────────────────────────

    def get_recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Retrieve the most recent alerts from the database.

        Parameters
        ----------
        limit : int
            Maximum number of rows to return (most recent first).

        Returns
        -------
        list of dict
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error as exc:
            logger.error(f"[AlertSystem] DB read error: {exc}")
            return []

    def get_stats_today(self) -> Dict[str, int]:
        """
        Return aggregate statistics for the current calendar day.

        Returns
        -------
        dict
            {total, high_count, medium_count, unknown_persons}
        """
        today = datetime.now().strftime("%Y-%m-%d")
        stats = {"total": 0, "high_count": 0, "medium_count": 0, "unknown_persons": 0}
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT threat_level, reasons FROM alerts WHERE timestamp LIKE ?",
                    (f"{today}%",),
                ).fetchall()

            stats["total"] = len(rows)
            for level, reasons in rows:
                if level == "HIGH":
                    stats["high_count"] += 1
                elif level == "MEDIUM":
                    stats["medium_count"] += 1
                if reasons and "unknown" in reasons.lower():
                    stats["unknown_persons"] += 1
        except sqlite3.Error as exc:
            logger.error(f"[AlertSystem] Stats query error: {exc}")

        return stats

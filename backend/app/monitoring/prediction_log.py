"""Append-only prediction log backed by SQLite (stdlib sqlite3, no new deps).

Only the input features needed for drift detection are retained: the raw
sensor values, machine type, and a timestamp. Prediction output and request
metadata are deliberately omitted — prediction rate and label mix are already
tracked by the Prometheus counters. Uses WAL mode so the drift-detection
script can read the log while the API writes to it.
"""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import settings


_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    air_temperature REAL NOT NULL,
    process_temperature REAL NOT NULL,
    rotational_speed REAL NOT NULL,
    torque REAL NOT NULL,
    tool_wear REAL NOT NULL
)
"""


class PredictionLogger:
    """Thread-safe append-only writer for the prediction log."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._conn = None

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Autocommit (isolation_level=None) so every INSERT is committed
        # immediately. The shared connection is reused across the FastAPI
        # threadpool, and the implicit-transaction state is not thread-safe
        # across that reuse — it silently drops writes after the first.
        conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(_SCHEMA)
        return conn

    def log(self, input_data):
        record = input_data.model_dump()
        with self._lock:
            if self._conn is None:
                self._conn = self._connect()
            self._conn.execute(
                """
                INSERT INTO predictions (
                    timestamp, type, air_temperature, process_temperature,
                    rotational_speed, torque, tool_wear
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    record["type"],
                    record["air_temperature"],
                    record["process_temperature"],
                    record["rotational_speed"],
                    record["torque"],
                    record["tool_wear"],
                ),
            )


prediction_logger = PredictionLogger(settings.PREDICTION_LOG_PATH)

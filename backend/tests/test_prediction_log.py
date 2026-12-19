"""Tests for the prediction log."""

import sqlite3
import threading

from app.monitoring.prediction_log import PredictionLogger
from app.schemas import PredictionInput


def _payload():
    return PredictionInput(
        type="M",
        air_temperature=300.0,
        process_temperature=310.0,
        rotational_speed=1500.0,
        torque=40.0,
        tool_wear=10.0,
    )


def test_log_writes_row_with_expected_fields(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(_payload())

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    row = conn.execute(
        "SELECT type, air_temperature, process_temperature, rotational_speed, "
        "torque, tool_wear, timestamp FROM predictions"
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "M"
    assert row[1] == 300.0
    assert row[4] == 40.0
    assert row[5] == 10.0
    assert row[6]  # timestamp is non-empty


def test_log_retains_only_drift_relevant_columns(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(_payload())

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    columns = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
    conn.close()

    assert columns == {
        "id",
        "timestamp",
        "type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
    }


def test_log_appends_multiple_rows(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(_payload())
    logger.log(_payload())

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    conn.close()
    assert count == 2


def test_log_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "predictions.db"
    logger = PredictionLogger(str(path))
    logger.log(_payload())
    assert path.exists()


def test_log_writes_from_multiple_threads(tmp_path):
    # The logger is shared across the FastAPI threadpool; a shared connection
    # must not drop writes across threads (regression for the implicit-
    # transaction commit bug).
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    n_threads = 8
    n_each = 5

    def _write():
        for _ in range(n_each):
            logger.log(_payload())

    threads = [threading.Thread(target=_write) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    conn.close()
    assert count == n_threads * n_each

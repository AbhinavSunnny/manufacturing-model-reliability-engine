
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture(autouse=True)
def _isolate_prediction_log(monkeypatch, tmp_path):
    """Redirect the prediction logger to a per-test temp database so tests
    never write to the real ml/prediction_log/predictions.db."""
    from app.api import predictions as predictions_module
    from app.monitoring.prediction_log import PredictionLogger

    monkeypatch.setattr(
        predictions_module,
        "prediction_logger",
        PredictionLogger(str(tmp_path / "predictions.db")),
    )

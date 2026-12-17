# Concurrency-safe, self-healing artifact bootstrap for local & cloud deployments.
# Ensures synthetic_tickets.csv and trained model artifacts exist and parse cleanly
# using atomic temp-file writes and locking to prevent partial-write race conditions.

import os
import shutil
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from generate_tickets import generate_dataset
from model_sla_risk import RAW_FEATURES, evaluate_model, load_and_prepare, save_artifacts, train_model
from predict import load_model

try:
    import fcntl  # POSIX cross-process file locking (used on Linux/Streamlit Cloud)
except ImportError:
    fcntl = None

_THREAD_LOCK = threading.Lock()
REQUIRED_CSV_COLUMNS = set(RAW_FEATURES + ["sla_breach"])


@contextmanager
def _bootstrap_lock(lock_path: Path):
    """Acquire an in-process thread lock and, on POSIX, a cross-process file lock."""
    with _THREAD_LOCK:
        if fcntl is None:
            yield
            return

        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _is_valid_dataset(csv_path: Path) -> bool:
    """Return True if csv_path exists, parses cleanly, and has required columns."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return False
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return False
    return not df.empty and REQUIRED_CSV_COLUMNS.issubset(df.columns)


def _is_valid_model(model_path: Path, features_path: Path) -> bool:
    """Return True if model and feature columns exist and load cleanly."""
    if not model_path.exists() or not features_path.exists():
        return False
    try:
        model, feature_cols = load_model(model_path=model_path, features_path=features_path)
        return model is not None and len(feature_cols) > 0
    except Exception:
        return False


def ensure_valid_artifacts(data_dir: Path, models_dir: Path) -> None:
    """Ensure dataset CSV and trained model artifacts exist and are valid, atomically."""
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "synthetic_tickets.csv"
    model_path = models_dir / "sla_model.joblib"
    features_path = models_dir / "model_features.txt"

    # Fast path when everything is already healthy
    if _is_valid_dataset(csv_path) and _is_valid_model(model_path, features_path):
        return

    with _bootstrap_lock(data_dir / ".bootstrap.lock"):
        csv_regenerated = False
        if not _is_valid_dataset(csv_path):
            df_gen = generate_dataset()
            tmp_csv = data_dir / f".synthetic_tickets.{uuid.uuid4().hex}.tmp"
            try:
                df_gen.to_csv(tmp_csv, index=False)
                os.replace(tmp_csv, csv_path)
            finally:
                if tmp_csv.exists():
                    tmp_csv.unlink()
            csv_regenerated = True

        if csv_regenerated or not _is_valid_model(model_path, features_path):
            X, y = load_and_prepare(data_dir=str(data_dir))
            trained, X_test, y_test = train_model(X, y)
            metrics = evaluate_model(trained, X_test, y_test)

            staging_data = data_dir / f".staging_{uuid.uuid4().hex}"
            staging_models = models_dir / f".staging_{uuid.uuid4().hex}"
            staging_data.mkdir(parents=True, exist_ok=True)
            staging_models.mkdir(parents=True, exist_ok=True)
            try:
                save_artifacts(
                    trained,
                    X,
                    metrics,
                    data_dir=str(staging_data),
                    model_dir=str(staging_models),
                )
                os.replace(staging_data / "model_metrics.json", data_dir / "model_metrics.json")
                for filename in ("sla_model.joblib", "model_features.txt", "feature_importance.png"):
                    os.replace(staging_models / filename, models_dir / filename)
            finally:
                shutil.rmtree(staging_data, ignore_errors=True)
                shutil.rmtree(staging_models, ignore_errors=True)

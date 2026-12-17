"""
Unit tests for src/bootstrap.py

Tests cover:
- Fresh generation and training into empty data/ and models/ directories
- Automatic recovery when synthetic_tickets.csv is corrupted (ParserError)
- Automatic recovery when model artifacts are corrupted
- Concurrent bootstrap safety across multiple threads
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import bootstrap


class TestEnsureValidArtifacts:
    def test_bootstraps_from_empty_dirs(self, tmp_path):
        data_dir = tmp_path / "data"
        models_dir = tmp_path / "models"

        bootstrap.ensure_valid_artifacts(data_dir, models_dir)

        csv_path = data_dir / "synthetic_tickets.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert len(df) == 15000
        assert (data_dir / "model_metrics.json").exists()
        assert (models_dir / "sla_model.joblib").exists()
        assert (models_dir / "model_features.txt").exists()
        assert (models_dir / "feature_importance.png").exists()

    def test_recovers_from_corrupted_csv(self, tmp_path):
        data_dir = tmp_path / "data"
        models_dir = tmp_path / "models"
        data_dir.mkdir(parents=True)
        models_dir.mkdir(parents=True)

        # Simulate partial/malformed CSV that triggers pandas.errors.ParserError
        csv_path = data_dir / "synthetic_tickets.csv"
        csv_path.write_text('a,b\n1,"unterminated\n1,2,3,4,5\n', encoding="utf-8")

        bootstrap.ensure_valid_artifacts(data_dir, models_dir)

        df = pd.read_csv(csv_path)
        assert len(df) == 15000
        assert (models_dir / "sla_model.joblib").exists()

    def test_recovers_from_corrupted_model(self, tmp_path):
        data_dir = tmp_path / "data"
        models_dir = tmp_path / "models"

        bootstrap.ensure_valid_artifacts(data_dir, models_dir)

        # Corrupt the serialized model file
        (models_dir / "sla_model.joblib").write_bytes(b"corrupted-bytes")

        bootstrap.ensure_valid_artifacts(data_dir, models_dir)
        assert bootstrap._is_valid_model(
            models_dir / "sla_model.joblib",
            models_dir / "model_features.txt",
        )

    def test_concurrent_bootstrap_is_safe(self, tmp_path):
        data_dir = tmp_path / "data"
        models_dir = tmp_path / "models"

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(bootstrap.ensure_valid_artifacts, data_dir, models_dir) for _ in range(4)]
            for future in futures:
                future.result()

        df = pd.read_csv(data_dir / "synthetic_tickets.csv")
        assert len(df) == 15000
        assert bootstrap._is_valid_model(
            models_dir / "sla_model.joblib",
            models_dir / "model_features.txt",
        )

"""
Unit tests for src/model_sla_risk.py

Tests cover:
- Trained model loads and produces valid predictions
- Feature alignment between model and saved feature list
- Training pipeline functions return expected types and shapes
- save_artifacts() creates all expected files
"""

import os
import json

import pandas as pd
import pytest

from model_sla_risk import load_and_prepare, train_model, evaluate_model, save_artifacts


class TestModelLoads:
    """Tests that use the pre-trained model artifacts."""

    def test_model_loads(self, trained_model):
        model, feature_cols = trained_model
        assert model is not None
        assert len(feature_cols) > 0

    def test_predictions_in_range(self, trained_model, dataset):
        """Predictions should be probabilities in [0, 1]."""
        model, feature_cols = trained_model
        sample = dataset.sample(n=100, random_state=42)
        X_raw = sample[["region", "ticket_type", "category", "priority", "aging_days"]]
        X_enc = pd.get_dummies(X_raw, drop_first=True)
        X_enc = X_enc.reindex(columns=feature_cols, fill_value=0)
        proba = model.predict_proba(X_enc)[:, 1]
        assert all(0 <= p <= 1 for p in proba)

    def test_feature_alignment(self, trained_model):
        """Feature list length should match model's expected feature count."""
        model, feature_cols = trained_model
        assert len(feature_cols) == model.n_features_in_

    def test_feature_importance_length(self, trained_model):
        """Feature importances should have one entry per feature."""
        model, feature_cols = trained_model
        assert len(model.feature_importances_) == len(feature_cols)


class TestTrainPipeline:
    """Tests that exercise the training pipeline functions directly."""

    def test_load_and_prepare_shape(self, project_root):
        X, y = load_and_prepare(data_dir=os.path.join(project_root, "data") + "/")
        assert len(X) == len(y)
        assert len(X) > 0
        assert X.shape[1] > 0

    def test_train_model_returns_model(self, project_root):
        X, y = load_and_prepare(data_dir=os.path.join(project_root, "data") + "/")
        model, X_test, y_test = train_model(X, y)
        assert hasattr(model, "predict_proba")
        assert len(X_test) > 0

    def test_evaluate_model_returns_metrics(self, project_root):
        X, y = load_and_prepare(data_dir=os.path.join(project_root, "data") + "/")
        model, X_test, y_test = train_model(X, y)
        metrics = evaluate_model(model, X_test, y_test)
        for key in ("roc_auc", "precision", "recall", "f1"):
            assert key in metrics
            assert 0 <= metrics[key] <= 1

    def test_save_artifacts_creates_files(self, project_root, tmp_path):
        X, y = load_and_prepare(data_dir=os.path.join(project_root, "data") + "/")
        model, X_test, y_test = train_model(X, y)
        metrics = evaluate_model(model, X_test, y_test)

        data_dir = str(tmp_path / "data") + "/"
        model_dir = str(tmp_path / "models") + "/"
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        save_artifacts(model, X, metrics, data_dir=data_dir, model_dir=model_dir)

        assert os.path.exists(f"{model_dir}sla_model.joblib")
        assert os.path.exists(f"{model_dir}model_features.txt")
        assert os.path.exists(f"{data_dir}model_metrics.json")
        assert os.path.exists(f"{model_dir}feature_importance.png")

        with open(f"{data_dir}model_metrics.json") as f:
            saved_metrics = json.load(f)
        assert saved_metrics == metrics

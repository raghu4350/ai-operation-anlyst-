import sys
import os

import pandas as pd
import joblib
import pytest

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def dataset():
    """Load the generated CSV once for the entire test session."""
    csv_path = os.path.join(PROJECT_ROOT, "data", "synthetic_tickets.csv")
    assert os.path.exists(csv_path), f"Dataset not found at {csv_path}. Run generate_tickets.py first."
    return pd.read_csv(csv_path)


@pytest.fixture(scope="session")
def trained_model():
    """Load trained model and feature columns once for the entire test session."""
    model_path = os.path.join(PROJECT_ROOT, "models", "sla_model.joblib")
    features_path = os.path.join(PROJECT_ROOT, "models", "model_features.txt")
    assert os.path.exists(model_path), f"Model not found at {model_path}. Run model_sla_risk.py first."
    assert os.path.exists(features_path), f"Features not found at {features_path}. Run model_sla_risk.py first."
    model = joblib.load(model_path)
    with open(features_path) as f:
        feature_cols = [line.strip() for line in f if line.strip()]
    return model, feature_cols

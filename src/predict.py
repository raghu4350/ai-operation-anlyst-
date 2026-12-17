# Shared prediction module for SLA breach risk scoring.
# Used by dashboard.py and available for any script that needs predictions.

from pathlib import Path
import joblib
import pandas as pd
from model_sla_risk import RAW_FEATURES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_model(
    model_path=MODELS_DIR / "sla_model.joblib",
    features_path=MODELS_DIR / "model_features.txt",
):
    """Load trained model and feature column list."""
    model = joblib.load(model_path)
    with open(features_path, "r") as f:
        feature_cols = [line.strip() for line in f if line.strip()]
    return model, feature_cols


def predict_risk(df_rows, model, feature_cols):
    """Encode raw features and return breach probabilities as a Series."""
    X_raw = df_rows[RAW_FEATURES]
    X_enc = pd.get_dummies(X_raw, drop_first=True)
    # Align columns to match training features — fills missing dummies with 0
    X_enc = X_enc.reindex(columns=feature_cols, fill_value=0)
    probs = model.predict_proba(X_enc)[:, 1]  # P(breach)
    return pd.Series(probs, index=df_rows.index)

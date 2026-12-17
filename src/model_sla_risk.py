# Trains a Random Forest classifier to predict SLA breach risk from ticket
# attributes. Exports the model, feature list, metrics JSON, and a feature
# importance chart. Refactored into functions for testability.

import json
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score, f1_score
import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend — safe for CI/headless environments (no display required)
import matplotlib.pyplot as plt


# Canonical feature list — single source of truth for training and inference
RAW_FEATURES = ["region", "ticket_type", "category", "priority", "aging_days"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = str(PROJECT_ROOT / "data")
DEFAULT_MODEL_DIR = str(PROJECT_ROOT / "models")


def load_and_prepare(data_dir=DEFAULT_DATA_DIR):
    """Load dataset and return encoded features + labels."""
    df = pd.read_csv(os.path.join(data_dir, "synthetic_tickets.csv"))
    # Select raw features used for prediction
    X_raw = df[RAW_FEATURES]
    y = df["sla_breach"]
    # One-hot encode categoricals; drop_first avoids multicollinearity
    X = pd.get_dummies(X_raw, drop_first=True)
    return X, y


def train_model(X, y):
    """Split data, train Random Forest, return model and test sets."""
    # Stratified split preserves breach/non-breach ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # balanced class_weight upweights the minority breach class
    model = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test


def evaluate_model(model, X_test, y_test):
    """Evaluate model, print classification report, return metrics dict."""
    proba = model.predict_proba(X_test)[:, 1]  # P(breach) for each test row
    pred = (proba >= 0.5).astype(int)          # binary prediction at 0.5 threshold

    roc_auc = round(roc_auc_score(y_test, proba), 4)
    print("ROC-AUC:", roc_auc)
    print(classification_report(y_test, pred, digits=3))

    return {
        "roc_auc": roc_auc,
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
    }


def save_artifacts(model, X, metrics, data_dir=DEFAULT_DATA_DIR, model_dir=DEFAULT_MODEL_DIR):
    """Save model, features, metrics JSON, and feature importance chart."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(model, os.path.join(model_dir, "sla_model.joblib"))

    with open(os.path.join(model_dir, "model_features.txt"), "w") as f:
        f.write("\n".join(X.columns))

    with open(os.path.join(data_dir, "model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Horizontal bar chart of feature importances, sorted ascending (most important on top)
    importances = model.feature_importances_
    feature_names = X.columns
    sorted_idx = importances.argsort()

    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.3)))
    ax.barh(range(len(sorted_idx)), importances[sorted_idx])
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels(feature_names[sorted_idx])
    ax.set_xlabel("Feature Importance")
    ax.set_title("Random Forest — Feature Importance")
    fig.tight_layout()
    fig.savefig(os.path.join(model_dir, "feature_importance.png"), dpi=150)
    plt.close(fig)

    print("Saved: sla_model.joblib")
    print("Saved: model_features.txt")
    print("Saved: model_metrics.json")
    print("Saved: feature_importance.png")


if __name__ == "__main__":
    X, y = load_and_prepare()
    model, X_test, y_test = train_model(X, y)
    metrics = evaluate_model(model, X_test, y_test)
    save_artifacts(model, X, metrics)

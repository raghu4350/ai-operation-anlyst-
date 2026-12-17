"""
LLM Evaluation Pipeline

Samples 100 random tickets from the synthetic dataset, classifies each via
the Groq API, and compares the predicted category against ground truth.
Outputs a confusion matrix, accuracy score, and saves per-ticket results
to data/llm_evaluation_results.csv.

Requires GROQ_API_KEY set in .env or environment variables.
"""

import os
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score
from ai_classify import classify_ticket, get_groq_api_key

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_SIZE = 100
CATEGORIES = ["Print", "VTC", "Network", "Endpoint", "Access", "Other"]


def main():
    # Fail fast before batching if API key is missing
    get_groq_api_key()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "synthetic_tickets.csv")
    sample = df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
    delay_seconds = float(os.getenv("LLM_EVAL_DELAY_SECONDS", "0.5"))

    # Classify each sampled ticket and compare predicted category to ground truth
    results = []
    for i, row in sample.iterrows():
        true_category = row["category"]
        description = row["description"]
        region = row["region"]

        try:
            prediction = classify_ticket(description, region_hint=region)
            predicted_category = prediction.get("category", "UNKNOWN")
        except Exception as e:
            print(f"  [{i+1}/{SAMPLE_SIZE}] ERROR: {e}")
            predicted_category = "ERROR"

        match = predicted_category == true_category
        print(f"  [{i+1}/{SAMPLE_SIZE}] true={true_category:<10} pred={predicted_category:<10} {'OK' if match else 'MISS'}")

        results.append({
            "ticket_id": row["ticket_id"],
            "description": description,
            "region": region,
            "true_category": true_category,
            "predicted_category": predicted_category,
            "correct": match,
        })

        if delay_seconds > 0 and i < len(sample) - 1:
            time.sleep(delay_seconds)

    results_df = pd.DataFrame(results)
    output_path = DATA_DIR / "llm_evaluation_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")

    # Filter out errors for metrics
    valid = results_df[results_df["predicted_category"] != "ERROR"]
    if valid.empty:
        print("No successful classifications — cannot compute metrics.")
        return

    y_true = valid["true_category"]
    y_pred = valid["predicted_category"]

    acc = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy: {acc:.2%} ({len(valid)} valid out of {SAMPLE_SIZE} samples)")

    # Sort labels in canonical CATEGORIES order; unknown labels sort to the end
    labels = sorted(set(y_true) | set(y_pred), key=lambda c: CATEGORIES.index(c) if c in CATEGORIES else len(CATEGORIES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("\nConfusion Matrix (rows=true, cols=predicted):")
    header = "            " + "".join(f"{l:>10}" for l in labels)
    print(header)
    for label, row in zip(labels, cm):
        print(f"{label:>12}" + "".join(f"{v:>10}" for v in row))

    error_count = SAMPLE_SIZE - len(valid)
    if error_count:
        print(f"\n({error_count} ticket(s) failed classification and were excluded from metrics)")


if __name__ == "__main__":
    main()

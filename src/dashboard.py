# Streamlit dashboard for SLA breach risk analysis. Sections:
#   1. Sidebar filters → header KPIs → breach-rate chart
#   2. Top-risk tickets table (model-scored)
#   3. What-If breach risk calculator
#   4. Model & LLM evaluation insight tabs
#   5. AI Triage via Groq API

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_classify import DEFAULT_MODEL, classify_ticket, load_env
from bootstrap import ensure_valid_artifacts
from predict import load_model, predict_risk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource(show_spinner="Initializing synthetic dataset & SLA prediction model...")
def ensure_artifacts() -> bool:
    """Generate and validate dataset/model once across sessions."""
    ensure_valid_artifacts(DATA_DIR, MODELS_DIR)
    return True


@st.cache_data
def load_tickets_df(csv_path_str: str) -> pd.DataFrame:
    """Load synthetic ticket dataset once and cache across Streamlit reruns."""
    return pd.read_csv(csv_path_str)


@st.cache_resource
def load_cached_model(model_path_str: str, features_path_str: str):
    """Load serialized Random Forest model and feature columns once across reruns."""
    return load_model(model_path=model_path_str, features_path=features_path_str)


def resolve_groq_setting(name: str, default: str = "") -> str:
    """Read a Groq setting from .env/environment variables or Streamlit secrets."""
    load_env()
    value = os.getenv(name, "").strip()
    if not value:
        try:
            value = str(st.secrets.get(name, "")).strip()
        except Exception:
            value = ""
    if value == "your_groq_api_key_here":
        return ""
    return value or default


st.set_page_config(page_title="SLA Risk Dashboard", layout="wide")

ensure_artifacts()

df = load_tickets_df(str(DATA_DIR / "synthetic_tickets.csv"))

# Load model + expected feature columns
model, feature_cols = load_cached_model(
    str(MODELS_DIR / "sla_model.joblib"),
    str(MODELS_DIR / "model_features.txt"),
)

st.title("SLA Risk Dashboard (Synthetic ITSM Data)")

st.divider()

left, right = st.columns([1, 2])

with left:
    st.subheader("Filters")
    region = st.selectbox("Region", ["All"] + sorted(df["region"].unique().tolist()))
    ticket_type = st.selectbox("Ticket Type", ["All"] + sorted(df["ticket_type"].unique().tolist()))
    priority = st.selectbox("Priority", ["All"] + sorted(df["priority"].unique().tolist()))
    category = st.selectbox("Category", ["All"] + sorted(df["category"].unique().tolist()))

# Apply user-selected filters to the full dataset
filtered = df.copy()
if region != "All":
    filtered = filtered[filtered["region"] == region]
if ticket_type != "All":
    filtered = filtered[filtered["ticket_type"] == ticket_type]
if priority != "All":
    filtered = filtered[filtered["priority"] == priority]
if category != "All":
    filtered = filtered[filtered["category"] == category]

# ---- HEADER METRICS (NOW FILTER-AWARE) ----
m1, m2, m3, m4 = st.columns(4)
m1.metric("Tickets", f"{len(filtered):,}")
m2.metric("Breach Rate", f"{filtered['sla_breach'].mean()*100:.2f}%" if len(filtered) else "—")
m3.metric("Avg Aging (days)", f"{filtered['aging_days'].mean():.2f}" if len(filtered) else "—")
m4.metric("Avg SLA Target", f"{filtered['sla_target_days'].mean():.2f}" if "sla_target_days" in filtered.columns and len(filtered) else "—")

st.divider()

with right:
    st.subheader("Breach Rate by Priority (Filtered)")
    if len(filtered):
        grp = filtered.groupby("priority")["sla_breach"].mean().sort_values(ascending=False) * 100
        st.bar_chart(grp)
    else:
        st.info("No tickets match the current filters.")

st.subheader("Top Risk Tickets (Predicted)")

if len(filtered):
    # Add predicted risk
    filtered = filtered.copy()
    filtered["pred_breach_risk_pct"] = (predict_risk(filtered, model, feature_cols) * 100).round(1)

    # Show riskiest tickets first
    show_cols = [
        "ticket_id", "opened_date", "region", "site", "technician",
        "ticket_type", "category", "priority", "aging_days",
        "sla_target_days", "sla_breach", "pred_breach_risk_pct", "description"
    ]
    # Only keep columns that exist
    show_cols = [c for c in show_cols if c in filtered.columns]

    st.dataframe(
        filtered.sort_values(["pred_breach_risk_pct", "aging_days"], ascending=[False, False])[show_cols].head(50),
        use_container_width=True
    )
else:
    st.write("—")

st.divider()
st.subheader("What-If SLA Breach Risk Calculator")

c1, c2, c3, c4, c5 = st.columns(5)
wi_region = c1.selectbox("Region (What-If)", sorted(df["region"].unique().tolist()), key="wi_region")
wi_type = c2.selectbox("Type (What-If)", sorted(df["ticket_type"].unique().tolist()), key="wi_type")
wi_cat = c3.selectbox("Category (What-If)", sorted(df["category"].unique().tolist()), key="wi_cat")
wi_pri = c4.selectbox("Priority (What-If)", sorted(df["priority"].unique().tolist()), key="wi_pri")
wi_age = c5.number_input("Aging Days (What-If)", min_value=0, max_value=60, value=7, step=1, key="wi_age")

# Build a single-row DataFrame from the what-if inputs and score it
wi_df = pd.DataFrame([{
    "region": wi_region,
    "ticket_type": wi_type,
    "category": wi_cat,
    "priority": wi_pri,
    "aging_days": wi_age
}])

wi_prob = predict_risk(wi_df, model, feature_cols).iloc[0] * 100
st.metric("Predicted SLA Breach Risk", f"{wi_prob:.1f}%")

# ---- MODEL & EVALUATION INSIGHTS ----
st.divider()
st.subheader("Model & Evaluation Insights")

tab_model, tab_llm = st.tabs(["Model Performance", "LLM Evaluation"])

with tab_model:
    metrics_path = DATA_DIR / "model_metrics.json"
    fi_path = MODELS_DIR / "feature_importance.png"

    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")
        mc2.metric("Precision", f"{metrics.get('precision', 0):.4f}")
        mc3.metric("Recall", f"{metrics.get('recall', 0):.4f}")
        mc4.metric("F1 Score", f"{metrics.get('f1', 0):.4f}")
    else:
        st.info("No model metrics found. Run model_sla_risk.py to generate.")

    if fi_path.exists():
        st.image(str(fi_path), caption="Feature Importance", use_container_width=True)
    else:
        st.info("No feature importance chart found. Run model_sla_risk.py to generate.")

with tab_llm:
    llm_path = DATA_DIR / "llm_evaluation_results.csv"
    if llm_path.exists():
        llm_df = pd.read_csv(llm_path)
        if "correct" in llm_df.columns:
            accuracy = llm_df["correct"].mean()
            st.metric("LLM Classification Accuracy", f"{accuracy:.1%}")
        st.dataframe(llm_df, use_container_width=True)
    else:
        st.info("No LLM evaluation results found. Run evaluate_llm.py to generate.")

# ---- AI TRIAGE ----
st.divider()
st.subheader("AI Triage (Groq LLM)")

active_groq_model = resolve_groq_setting("GROQ_MODEL", DEFAULT_MODEL)
st.caption(f"Uses the Groq API (`{active_groq_model}`) to classify a ticket description into category/severity and suggest a queue + next action.")

use_ai = st.checkbox("Enable AI Triage", value=False)

if use_ai:
    groq_key = resolve_groq_setting("GROQ_API_KEY")
    if not groq_key:
        st.warning("GROQ_API_KEY is missing. Add your key to `.env` (local) or environment/Streamlit secrets (deployed).")

    # Option 1: classify a selected existing ticket
    st.markdown("### Classify an Existing Ticket")
    if len(filtered):
        pick_id = st.selectbox("Select ticket_id", filtered["ticket_id"].head(200).tolist())
        row = filtered[filtered["ticket_id"] == pick_id].iloc[0]
        desc = row.get("description", "")
        region_hint = row.get("region", "")

        if st.button("Run AI Classification (Selected Ticket)"):
            try:
                result = classify_ticket(
                    desc,
                    region_hint=region_hint,
                    api_key=groq_key or None,
                    model=active_groq_model,
                )
                st.json(result)
            except Exception as e:
                st.error(f"AI triage failed: {e}")
    else:
        st.info("No tickets available under current filters.")

    # Option 2: what-if description
    st.markdown("### What-If Ticket Description")
    user_desc = st.text_area("Paste a ticket description", height=120)
    user_region = st.selectbox("Region hint", ["", "East", "Central", "West"])

    if st.button("Run AI Classification (What-If)"):
        if not user_desc.strip():
            st.warning("Please enter a description.")
        else:
            try:
                result = classify_ticket(
                    user_desc.strip(),
                    region_hint=user_region,
                    api_key=groq_key or None,
                    model=active_groq_model,
                )
                st.json(result)
            except Exception as e:
                st.error(f"AI triage failed: {e}")

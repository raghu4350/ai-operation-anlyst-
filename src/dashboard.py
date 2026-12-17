# Streamlit dashboard for SLA breach risk analysis & AI ticket triage.
# Organized into four clear tabs with sidebar filters and built-in validation checks:
#   1. Queue & High-Risk Tickets
#   2. What-If Risk Simulator
#   3. Model Health & Validation
#   4. AI Ticket Triage (Groq LLM)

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
from generate_tickets import sla_target_days
from predict import load_model, predict_risk

PROJECT_ROOT = SRC_DIR.parent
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


def risk_badge(pct: float) -> str:
    """Return a readable risk level label for a predicted breach probability (%)."""
    if pct >= 70.0:
        return "🔴 High"
    if pct >= 40.0:
        return "🟡 Medium"
    return "🟢 Low"


def render_triage_result(result: dict, actual_category: str = "") -> None:
    """Display Groq triage JSON as readable cards plus raw JSON."""
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Category", result.get("category", "—"))
    r2.metric("Predicted Severity", result.get("severity", "—"))
    r3.metric("Recommended Queue", result.get("recommended_queue", "—"))

    if actual_category:
        if result.get("category") == actual_category:
            st.success(f"Accuracy check: Matches ground-truth category (`{actual_category}`).")
        else:
            st.info(f"Ground-truth category is `{actual_category}` (AI predicted `{result.get('category')}`).")

    st.markdown(f"**Summary:** {result.get('summary', '—')}")
    st.markdown(f"**Recommended Next Action:** {result.get('next_action', '—')}")
    with st.expander("View Raw Validated JSON"):
        st.json(result)


st.set_page_config(
    page_title="ITSM SLA Risk & AI Ops Dashboard",
    page_icon="🎯",
    layout="wide",
)

ensure_artifacts()

df = load_tickets_df(str(DATA_DIR / "synthetic_tickets.csv"))
model, feature_cols = load_cached_model(
    str(MODELS_DIR / "sla_model.joblib"),
    str(MODELS_DIR / "model_features.txt"),
)

metrics_path = DATA_DIR / "model_metrics.json"
metrics = {}
if metrics_path.exists():
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

active_groq_model = resolve_groq_setting("GROQ_MODEL", DEFAULT_MODEL)
groq_key = resolve_groq_setting("GROQ_API_KEY")

# ---- SIDEBAR FILTERS & SYSTEM HEALTH ----
with st.sidebar:
    st.header("🎛️ Queue Filters")
    region = st.selectbox("Region", ["All"] + sorted(df["region"].unique().tolist()))
    ticket_type = st.selectbox("Ticket Type", ["All"] + sorted(df["ticket_type"].unique().tolist()))
    priority = st.selectbox("Priority", ["All"] + sorted(df["priority"].unique().tolist()))
    category = st.selectbox("Category", ["All"] + sorted(df["category"].unique().tolist()))

    st.divider()
    st.subheader("🩺 System Health")
    st.success(f"Dataset ready ({len(df):,} tickets)")
    roc_auc = metrics.get("roc_auc")
    if roc_auc is not None:
        if roc_auc >= 0.85:
            st.success(f"ML Model healthy (ROC-AUC: {roc_auc:.3f})")
        else:
            st.warning(f"ML Model below target (ROC-AUC: {roc_auc:.3f})")
    else:
        st.info("ML Model loaded (metrics file missing)")

    if groq_key:
        st.success(f"Groq AI ready (`{active_groq_model}`)")
    else:
        st.warning("Groq API key not set (AI Triage disabled)")

    with st.expander("How to check if the project works"):
        st.markdown(
            "1. **Queue tab:** Top-listed tickets should have aging > SLA target and high risk %.\n"
            "2. **What-If tab:** Raise Aging Days past the SLA Target and watch risk jump.\n"
            "3. **Model Health tab:** Verify ROC-AUC ~0.91+ and clear separation between breached vs safe tickets.\n"
            "4. **AI Triage tab:** Classify any ticket and check JSON routing output."
        )

# Apply filters
filtered = df.copy()
if region != "All":
    filtered = filtered[filtered["region"] == region]
if ticket_type != "All":
    filtered = filtered[filtered["ticket_type"] == ticket_type]
if priority != "All":
    filtered = filtered[filtered["priority"] == priority]
if category != "All":
    filtered = filtered[filtered["category"] == category]

if len(filtered):
    filtered = filtered.copy()
    filtered["pred_breach_risk_pct"] = (predict_risk(filtered, model, feature_cols) * 100).round(1)

# ---- HEADER & TOP KPIs ----
st.title("🎯 ITSM SLA Risk & AI Operations Dashboard")
st.caption("Proactive SLA breach prediction, queue analytics, and Groq-powered AI ticket triage.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Filtered Tickets", f"{len(filtered):,}", f"{(len(filtered) / len(df) * 100):.0f}% of {len(df):,}")
m2.metric("Actual Breach Rate", f"{filtered['sla_breach'].mean() * 100:.1f}%" if len(filtered) else "—")
m3.metric("Avg Ticket Aging", f"{filtered['aging_days'].mean():.1f} days" if len(filtered) else "—")
m4.metric("Avg SLA Target", f"{filtered['sla_target_days'].mean():.1f} days" if len(filtered) else "—")

st.divider()

# ---- MAIN ORGANIZED TABS ----
tab_queue, tab_whatif, tab_health, tab_ai = st.tabs([
    "📊 Queue & High-Risk Tickets",
    "🧪 What-If Risk Simulator",
    "✅ Model Health & Validation",
    "🤖 AI Ticket Triage (Groq)",
])

# === TAB 1: QUEUE & HIGH-RISK TICKETS ===
with tab_queue:
    if len(filtered):
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Breach Rate (%) by Priority")
            pri_grp = (filtered.groupby("priority")["sla_breach"].mean() * 100).sort_values(ascending=False)
            st.bar_chart(pri_grp)

        with c_right:
            st.subheader("Breach Rate (%) by Region")
            reg_grp = (filtered.groupby("region")["sla_breach"].mean() * 100).sort_values(ascending=False)
            st.bar_chart(reg_grp)

        st.divider()
        st.subheader("Top-50 Highest Risk Tickets (Predicted by ML)")
        high_only = st.toggle("Show only High-Risk tickets (≥ 70% risk)", value=False)

        display_df = filtered.copy()
        if high_only:
            display_df = display_df[display_df["pred_breach_risk_pct"] >= 70.0]

        if len(display_df):
            display_df = display_df.sort_values(
                ["pred_breach_risk_pct", "aging_days"], ascending=[False, False]
            ).head(50)
            display_df["Risk Level"] = display_df["pred_breach_risk_pct"].apply(risk_badge)
            display_df["Actual Status"] = display_df["sla_breach"].map({1: "Breached", 0: "On Track"})

            renamed = display_df[[
                "Risk Level",
                "pred_breach_risk_pct",
                "priority",
                "ticket_type",
                "category",
                "region",
                "aging_days",
                "sla_target_days",
                "Actual Status",
                "site",
                "technician",
                "description",
            ]].rename(columns={
                "pred_breach_risk_pct": "Predicted Risk (%)",
                "priority": "Priority",
                "ticket_type": "Type",
                "category": "Category",
                "region": "Region",
                "aging_days": "Aging (days)",
                "sla_target_days": "SLA Target (days)",
                "site": "Site",
                "technician": "Technician",
                "description": "Description",
            })
            st.dataframe(renamed, use_container_width=True, hide_index=True)
        else:
            st.info("No tickets match the High-Risk threshold under your current filters.")
    else:
        st.info("No tickets match the current sidebar filters. Try resetting one of the filters.")

# === TAB 2: WHAT-IF SIMULATOR ===
with tab_whatif:
    st.subheader("Simulate Any Ticket Scenario")
    st.write("Adjust ticket attributes below to see how the Random Forest model scores SLA breach probability in real time.")

    c1, c2, c3, c4, c5 = st.columns(5)
    wi_region = c1.selectbox("Region", sorted(df["region"].unique().tolist()), key="wi_region")
    wi_type = c2.selectbox("Ticket Type", sorted(df["ticket_type"].unique().tolist()), key="wi_type")
    wi_cat = c3.selectbox("Category", sorted(df["category"].unique().tolist()), key="wi_cat")
    wi_pri = c4.selectbox("Priority", sorted(df["priority"].unique().tolist()), key="wi_pri")
    wi_age = c5.slider("Aging Days", min_value=0, max_value=45, value=7, step=1, key="wi_age")

    wi_target = sla_target_days(wi_pri, wi_type)
    wi_df = pd.DataFrame([{
        "region": wi_region,
        "ticket_type": wi_type,
        "category": wi_cat,
        "priority": wi_pri,
        "aging_days": wi_age,
    }])
    wi_prob = float(predict_risk(wi_df, model, feature_cols).iloc[0] * 100)

    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Breach Risk", f"{wi_prob:.1f}%", risk_badge(wi_prob))
    r2.metric("Applicable SLA Target", f"{wi_target} days", f"{wi_pri} {wi_type}")
    r3.metric("SLA Margin", f"{wi_target - wi_age:+d} days", "Remaining" if wi_age <= wi_target else "Overdue")

    if wi_prob >= 70.0:
        st.error("High breach risk: prioritize or escalate this ticket immediately.")
    elif wi_prob >= 40.0:
        st.warning("Moderate breach risk: monitor closely before the SLA window closes.")
    else:
        st.success("Low breach risk: ticket is currently tracking safely within its SLA target.")

    st.info(
        "**Quick validation check:** Pick `Priority = Critical`, `Ticket Type = Incident` (SLA Target = 2 days). "
        "Slide **Aging Days** to `1` (Low risk) and then to `8` (High risk) to verify the model responds accurately."
    )

# === TAB 3: MODEL HEALTH & VALIDATION ===
with tab_health:
    st.subheader("How to Tell If the ML Model Is Working Well")

    if metrics:
        roc_val = metrics.get("roc_auc", 0.0)
        if roc_val >= 0.85:
            st.success(
                f"**Model Quality Verdict: Strong ({roc_val:.4f} ROC-AUC)** — "
                "The model reliably ranks high-risk tickets above safe ones despite injected real-world noise."
            )
        else:
            st.warning(f"**Model Quality Verdict: Needs Review ({roc_val:.4f} ROC-AUC)**")

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("ROC-AUC (Target ≥ 0.85)", f"{roc_val:.4f}")
        mc2.metric("Precision (Breach)", f"{metrics.get('precision', 0):.4f}")
        mc3.metric("Recall (Breach)", f"{metrics.get('recall', 0):.4f}")
        mc4.metric("F1 Score", f"{metrics.get('f1', 0):.4f}")
    else:
        st.info("No model metrics found. Run `python src/model_sla_risk.py` to generate `data/model_metrics.json`.")

    st.divider()
    st.subheader("Live Separation Check on Current Tickets")
    if len(filtered):
        breached_avg = filtered.loc[filtered["sla_breach"] == 1, "pred_breach_risk_pct"].mean()
        safe_avg = filtered.loc[filtered["sla_breach"] == 0, "pred_breach_risk_pct"].mean()
        s1, s2, s3 = st.columns(3)
        s1.metric("Avg Predicted Risk (Actual Breaches)", f"{breached_avg:.1f}%" if pd.notna(breached_avg) else "—")
        s2.metric("Avg Predicted Risk (On-Track Tickets)", f"{safe_avg:.1f}%" if pd.notna(safe_avg) else "—")
        if pd.notna(breached_avg) and pd.notna(safe_avg):
            s3.metric("Separation Gap", f"{breached_avg - safe_avg:+.1f} pts", "Higher is better")
    else:
        st.info("Adjust filters to compute live separation metrics.")

    st.divider()
    col_fi, col_llm = st.columns(2)
    with col_fi:
        st.subheader("Feature Importance")
        fi_path = MODELS_DIR / "feature_importance.png"
        if fi_path.exists():
            st.image(str(fi_path), caption="What drives SLA breach predictions most", use_container_width=True)
        else:
            st.info("No feature importance chart found. Run `python src/model_sla_risk.py` to generate.")

    with col_llm:
        st.subheader("LLM Benchmark Evaluation")
        llm_path = DATA_DIR / "llm_evaluation_results.csv"
        if llm_path.exists():
            llm_df = pd.read_csv(llm_path)
            if "correct" in llm_df.columns:
                st.metric("LLM Classification Accuracy", f"{llm_df['correct'].mean():.1%}")
            st.dataframe(llm_df, use_container_width=True, hide_index=True)
        else:
            st.info("No batch LLM benchmark file yet. Run `python src/evaluate_llm.py` locally to evaluate 100 tickets.")

# === TAB 4: AI TICKET TRIAGE (GROQ) ===
with tab_ai:
    st.subheader(f"Groq AI Ticket Triage (`{active_groq_model}`)")
    st.write("Test LLM classification on any existing ticket or paste a custom description to get structured JSON routing.")

    if not groq_key:
        st.warning("`GROQ_API_KEY` is missing. Add it to `.env` (local) or Streamlit Cloud **App Settings → Secrets**.")

    triage_existing, triage_custom = st.tabs(["Classify Existing Ticket", "Test Custom Description"])

    with triage_existing:
        if len(filtered):
            sample_slice = filtered.head(200)
            pick_id = st.selectbox("Choose a ticket_id", sample_slice["ticket_id"].tolist())
            row = sample_slice[sample_slice["ticket_id"] == pick_id].iloc[0]
            desc = str(row.get("description", ""))
            region_hint = str(row.get("region", ""))
            actual_cat = str(row.get("category", ""))

            st.info(f"**Ticket Text:** {desc}\n\n**Metadata:** Region=`{region_hint}` • Priority=`{row.get('priority', '')}` • Actual Category=`{actual_cat}`")

            if st.button("Classify Selected Ticket with Groq", type="primary"):
                with st.spinner("Calling Groq API..."):
                    try:
                        result = classify_ticket(
                            desc,
                            region_hint=region_hint,
                            api_key=groq_key or None,
                            model=active_groq_model,
                        )
                        render_triage_result(result, actual_category=actual_cat)
                    except Exception as e:
                        st.error(f"AI triage failed: {e}")
        else:
            st.info("No tickets available under current sidebar filters.")

    with triage_custom:
        default_sample = "VTC conference room codec has no audio during leadership briefing at Site_0120. Reboot did not help."
        user_desc = st.text_area("Enter a ticket description", value=default_sample, height=110)
        user_region = st.selectbox("Optional region hint", ["", "East", "Central", "West"])

        if st.button("Classify Custom Description with Groq", type="primary"):
            if not user_desc.strip():
                st.warning("Please enter a ticket description.")
            else:
                with st.spinner("Calling Groq API..."):
                    try:
                        result = classify_ticket(
                            user_desc.strip(),
                            region_hint=user_region,
                            api_key=groq_key or None,
                            model=active_groq_model,
                        )
                        render_triage_result(result)
                    except Exception as e:
                        st.error(f"AI triage failed: {e}")

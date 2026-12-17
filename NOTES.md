# Deep Technical Reference & Architecture Notes

Detailed engineering walkthrough, design trade-offs, system visuals, and interview preparation notes for the **AI-Enabled ITSM Operations Analytics Platform**.

---

## 30-Second Pitch
> I built an AI-assisted ITSM operations analytics platform that simulates enterprise queue governance across 500 sites and 3 regions. It pairs in-process DuckDB SQL reporting and a balanced Random Forest model (~0.91 ROC-AUC) for proactive SLA breach scoring with a Groq-powered LLM triage assistant that validates structured routing JSON. The repository has GitHub Actions CI, atomic startup bootstrapping, and 44 automated pytest tests.

## 60-Second Pitch
> In enterprise IT operations, teams typically discover SLA breaches after the deadline has already passed. I built this prototype using Python, DuckDB, scikit-learn, Streamlit, and the Groq API to shift ticket governance from reactive reporting to proactive risk management.
> First, I built a 15,000-ticket synthetic data generator modeled on realistic queue weights, aging curves, and injected label noise so the ML problem isn't trivially solvable. Next, I trained a 400-tree balanced Random Forest model that logs metrics (`~0.91` ROC-AUC) and feature importance on every run, backed by a shared inference module (`predict.py`) that eliminates training-serving feature drift. Finally, I wrapped everything in a Streamlit dashboard featuring live filters, a What-If aging simulator, model/LLM evaluation tabs, and a Groq LLM triage assistant with prompt-injection role separation, schema validation, and `.env`/secret support for effortless cloud deployment.

---

## Full Component & Data-Flow Architecture

```mermaid
flowchart TB
    subgraph Config["Configuration & Secrets"]
        DOTENV[".env (Local)\nGROQ_API_KEY, GROQ_MODEL"]
        HOSTENV["Host Env Vars / Streamlit Secrets\n(Cloud Deployment)"]
    end

    subgraph Pipeline["Offline / Bootstrap Pipeline"]
        GEN["src/generate_tickets.py\n- 15,000 tickets\n- 75 techs, 500 sites, 3 regions\n- Noise: 10-15% saves, 5% surprise breaches"]
        CSV[("data/synthetic_tickets.csv")]
        DUCK["src/analysis_duckdb.py\nSQL KPIs via read_csv_auto(?)"]
        TRAIN["src/model_sla_risk.py\n- RAW_FEATURES + get_dummies(drop_first=True)\n- Stratified 80/20 split\n- RandomForest(400 trees, balanced)"]
        MODEL[("models/sla_model.joblib\nmodels/model_features.txt\nmodels/feature_importance.png")]
        METRICS[("data/model_metrics.json")]

        GEN --> CSV
        CSV --> DUCK
        CSV --> TRAIN
        TRAIN --> MODEL
        TRAIN --> METRICS
    end

    subgraph Serving["Runtime Serving & Evaluation"]
        PRED["src/predict.py\nload_model() + predict_risk()\nreindex(columns=feature_cols, fill_value=0)"]
        DASH["src/dashboard.py\n- ensure_artifacts() on boot\n- KPIs, Priority Chart, Top-50 Risk Table\n- What-If Calculator & Eval Tabs"]
        AI["src/ai_classify.py\n- load_env() + get_groq_api_key()\n- System/User role separation\n- 429 retry + JSON schema check"]
        EVAL["src/evaluate_llm.py\n- 100-ticket sample\n- Accuracy + Confusion Matrix"]
        EVALCSV[("data/llm_evaluation_results.csv")]
        GROQ(("Groq Cloud API\n/openai/v1/chat/completions"))

        MODEL --> PRED
        CSV --> DASH
        METRICS --> DASH
        PRED --> DASH
        DOTENV --> AI
        HOSTENV --> AI
        AI <--> GROQ
        AI --> DASH
        CSV --> EVAL
        AI --> EVAL
        EVAL --> EVALCSV
        EVALCSV --> DASH
    end
```

---

## Module-by-Module Deep Dive

### 1. Synthetic Ticket Simulator (`src/generate_tickets.py`)
Generates `15,000` synthetic tickets representing enterprise operations:
* **Pool dimensions**: `3` regions (`East`, `Central`, `West`), `75` technicians (`Tech_001`–`Tech_075`), `500` sites (`Site_0001`–`Site_0500`).
* **Weighted operational distributions**:
  * **Ticket Type**: `Incident` (78%), `Quote` (22%)
  * **Priority**: `Low` (52%), `Medium` (30%), `High` (16%), `Critical` (2%)
  * **Category**: `Print` (28%), `Endpoint` (20%), `VTC` (18%), `Network` (15%), `Other` (11%), `Access` (8%)
* **Aging simulation (`sample_aging_days`)**:
  * Priority Gaussian centers: `Critical` (`mean=2.0, std=2.0`), `High` (`5.0, 3.0`), `Medium` (`9.0, 5.0`), `Low` (`14.0, 6.0`).
  * Quotes sit longer in procurement/approval queues (`mean += 4.0`).
  * `3%` outlier tail adds `10–25` aging days; final value clamped to `[0, 45]`.
* **SLA Targets (`sla_target_days`)**:
  * `Incident`: Critical `2d`, High `5d`, Medium `10d`, Low `15d`
  * `Quote`: Critical `5d`, High `7d`, Medium `14d`, Low `21d`
* **Realistic Label Noise**:
  * Deterministic rule: `should_breach = aging_days > target`
  * Noise flips `10–15%` (`random.uniform(0.10, 0.15)`) of `should_breach` tickets to `0` (saved by technician intervention/escalation) and `5%` of safe tickets to `1` (missed due to workload spikes or dependency chains).
  * This prevents a trivial `1.00` ROC-AUC and makes probability calibration meaningful.

### 2. In-Process SQL Analytics (`src/analysis_duckdb.py`)
* Connects to DuckDB in-memory (`duckdb.connect()`) — zero database server needed.
* Queries the CSV directly via parameterized `read_csv_auto(?)` using POSIX-normalized paths (`Path.as_posix()`), returning per-region `total_tickets`, `breaches`, `breach_rate_pct`, and `avg_aging_days`.

### 3. Machine Learning Pipeline (`src/model_sla_risk.py` & `src/predict.py`)
* **Shared Feature Contract (`RAW_FEATURES`)**:
  * Defined once in `model_sla_risk.py`: `["region", "ticket_type", "category", "priority", "aging_days"]`.
  * Imported by `predict.py` so training and inference schemas cannot drift apart.
* **Encoding & Training**:
  * `pd.get_dummies(X_raw, drop_first=True)` prevents dummy multicollinearity (e.g., 3 regions become 2 columns).
  * `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` preserves the ~39% breach rate across train and test sets.
  * `RandomForestClassifier(n_estimators=400, random_state=42, class_weight="balanced")` upweights minority breach examples.
* **Inference Alignment (`predict_risk`)**:
  * A single What-If row or filtered slice lacks unseen categorical levels after `get_dummies`.
  * `X_enc.reindex(columns=feature_cols, fill_value=0)` guarantees exact feature order and presence matching `model_features.txt`.
* **Artifacts & Observed Results**:
  * Saves `models/sla_model.joblib`, `models/model_features.txt`, `models/feature_importance.png` (using `matplotlib.use("Agg")`), and `data/model_metrics.json`.
  * Verified run metrics: `ROC-AUC = 0.9127`, `Precision = 0.8668`, `Recall = 0.8936`, `F1 = 0.8800`.

### 4. Groq LLM Triage Pipeline (`src/ai_classify.py` & `src/evaluate_llm.py`)

```mermaid
flowchart LR
    IN["Ticket Description\n+ Region Hint"] --> ENV["load_env() + get_groq_api_key()\n.env or Host Env"]
    ENV --> REQ["POST api.groq.com/openai/v1/chat/completions\nrole: system (SYSTEM_RULES)\nrole: user (ticket text)\ntemperature=0.0, response_format=json_object"]
    REQ -->|"HTTP 429"| RETRY["Backoff / Retry-After\n(up to 2 retries)"]
    RETRY --> REQ
    REQ -->|"HTTP 200"| PARSE["_extract_json_object()\nSlice first '{' to last '}'"]
    PARSE --> VAL["Validate REQUIRED_KEYS\n& ALLOWED_VALUES"]
    VAL --> OUT["Structured JSON\ncategory, severity, recommended_queue,\nsummary, next_action"]
```

* **Prompt Injection Defense**: Separates system instructions (`SYSTEM_RULES`) from untrusted ticket descriptions at the API message-role level instead of concatenating them into a single prompt string.
* **Flexible Configuration**: Reads `GROQ_API_KEY` and `GROQ_MODEL` (defaults to `llama-3.1-8b-instant`; verified live with `openai/gpt-oss-120b`) from `.env` locally or host env vars / `st.secrets` in deployment. Never overrides non-empty host env vars, while filling blank values if `.env` is updated.
* **Validation Guardrails**: Checks all 5 required keys and enforces allowed sets (`category`, `severity`, `recommended_queue`) so invalid hallucinations fail loudly rather than corrupting evaluation metrics.
* **Batch Benchmark (`evaluate_llm.py`)**: Fails fast on missing key, samples 100 tickets (`random_state=42`), paces calls (`LLM_EVAL_DELAY_SECONDS=0.5`), exports `data/llm_evaluation_results.csv`, and prints accuracy + confusion matrix.

### 5. Interactive Streamlit Dashboard (`src/dashboard.py`)
* **Zero-Manual-Setup Startup (`ensure_artifacts`)**: Checks for `synthetic_tickets.csv`, `sla_model.joblib`, and `model_features.txt` on boot and generates/trains them automatically if absent — making PaaS deployments (e.g., Streamlit Community Cloud, Render) single-command setups.
* **Dashboard Capabilities**:
  1. Multi-dimensional filtering (`Region`, `Ticket Type`, `Priority`, `Category`) updating KPI cards (`Tickets`, `Breach Rate`, `Avg Aging`, `Avg SLA Target`).
  2. Breach Rate by Priority bar chart.
  3. Top-50 risk-scored tickets sorted by predicted breach probability and aging days.
  4. Real-time What-If SLA Breach Risk Calculator.
  5. `Model Performance` tab (`model_metrics.json` + `feature_importance.png`) and `LLM Evaluation` tab (`llm_evaluation_results.csv`).
  6. `AI Triage (Groq LLM)` panel supporting both existing-ticket triage and custom What-If ticket descriptions.

---

## Key Engineering Decisions — Why They Were Made

* **ROC-AUC over accuracy**: Accuracy misleads on imbalanced queues; ROC-AUC measures how reliably the model ranks actual breaches ahead of non-breaches across thresholds (~0.91 means ~91% pairwise ranking accuracy).
* **`class_weight="balanced"`**: Prevents the Random Forest from favoring the majority non-breach class.
* **Noise injection in synthetic labels**: Ensures the ML evaluation reflects real-world ambiguity instead of memorizing a deterministic rule.
* **`RAW_FEATURES` + `predict.py`**: Centralizes feature definitions and `reindex` alignment so training and serving cannot diverge.
* **Groq Chat Completions + `json_object` + Defensive Validation**: Combines role separation against prompt injection, fast serverless LLM inference without local GPU/Ollama requirements, and strict post-parse value validation.
* **Path-independent resolution (`Path(__file__).resolve().parent.parent`)**: Eliminates working-directory failures regardless of whether commands run from the repo root or `src/`.

---

## Automated Verification & CI

* **CI Pipeline (`.github/workflows/ci.yml`)**: Runs on push/PR to `main` — installs dependencies + `pytest`, generates synthetic data, trains the Random Forest model, and runs all `44` tests.
* **Test Coverage (`44` tests total)**:
  * `tests/test_ai_classify.py` (`8` tests): `.env` loading/precedence, missing/placeholder key rejection, Groq payload structure, wrapped JSON slicing, schema/allowed-value checks, and `429` retry handling.
  * `tests/test_bootstrap.py` (`4` tests): Fresh artifact creation, recovery from malformed CSV (`ParserError`) & corrupted models, and concurrent thread safety.
  * `tests/test_generate_tickets.py` (`24` tests): Helper clamping, SLA targets, aging curve behavior, schema columns, row count, priority weight tolerances, and label noise verification.
  * `tests/test_model_sla_risk.py` (`8` tests): Model loading, `[0, 1]` probability outputs, feature alignment, feature importance count, training functions, and `tmp_path` artifact persistence.

---

## Likely Interview Follow-Up Questions

* **"Why synthetic data instead of real data?"**
  Real ITSM ticket descriptions and site/technician logs are proprietary and often contain sensitive PII or infrastructure details. Synthetic data modeled after 13+ years of operational experience demonstrates the full pipeline end-to-end safely.
* **"Why Random Forest instead of XGBoost or a neural network?"**
  Random Forest trains in seconds on 15K mixed-type tabular rows, naturally captures threshold rules like `aging_days` vs `sla_target_days`, resists overfitting when tuned with balanced weights, and outputs directly interpretable feature importances for ops leaders.
* **"What would you add with production historical data?"**
  Technician active queue load at ticket creation, historical site breach rate, business-hours SLA calendars, description text embeddings, time-based (chronological) train/test splits instead of random splits, model drift monitoring, and ServiceNow / Jira REST webhook ingestion.
* **"How do you keep your LLM integration safe and deployable?"**
  Credentials load from `.env` locally or platform secrets in production (never committed). Ticket text is isolated in the `user` message role away from `system` instructions, JSON output is defensively extracted and validated against `ALLOWED_VALUES`, and `429` rate limits trigger automatic retry backoff.

# AI-Enabled ITSM Operations Analytics Platform

An end-to-end, cloud-ready **IT Service Management (ITSM) Operations Analytics & Predictive SLA Governance Platform**. It combines realistic synthetic queue simulation, in-process DuckDB SQL reporting, a Random Forest SLA breach prediction engine, a Streamlit interactive executive dashboard, and Groq-powered LLM ticket triage with structured output validation.

Built from 13+ years of hands-on enterprise IT operations experience to shift ticket governance from **reactive breach reporting** to **proactive risk prioritization**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph DataLayer["1. Data Simulation & Storage"]
        GEN["generate_tickets.py\n15,000 ITSM Tickets"] --> CSV[("data/synthetic_tickets.csv\n12 Schema Columns")]
    end

    subgraph AnalyticsML["2. SQL Analytics & ML Training"]
        CSV --> DUCK["analysis_duckdb.py\nIn-Process SQL KPIs"]
        CSV --> TRAIN["model_sla_risk.py\nRandom Forest (400 trees)"]
        TRAIN --> ART_M[("models/sla_model.joblib\nmodel_features.txt\nfeature_importance.png")]
        TRAIN --> ART_D[("data/model_metrics.json\nROC-AUC, Precision, Recall, F1")]
    end

    subgraph Serving["3. Shared Inference & Dashboard"]
        ART_M --> PRED["predict.py\nRAW_FEATURES + reindex"]
        CSV --> DASH["dashboard.py\nStreamlit UI"]
        PRED --> DASH
        ART_D --> DASH
    end

    subgraph LLMTriage["4. Groq LLM Triage & Evaluation"]
        ENV[(".env / Host Secrets\nGROQ_API_KEY & GROQ_MODEL")] --> AIC["ai_classify.py\nGroq Chat Completions API"]
        AIC -->|"JSON + Schema Validation"| DASH
        CSV --> EVAL["evaluate_llm.py\n100-Ticket Benchmark"]
        AIC --> EVAL
        EVAL --> LLM_CSV[("data/llm_evaluation_results.csv")]
        LLM_CSV --> DASH
    end
```

---

## End-to-End Request & Pipeline Flow

```mermaid
sequenceDiagram
    actor User as Ops Analyst / User
    participant UI as dashboard.py (Streamlit)
    participant Boot as ensure_artifacts()
    participant ML as predict.py + RandomForest
    participant Env as .env / st.secrets
    participant Groq as Groq API (/chat/completions)

    User->>UI: Open Dashboard
    UI->>Boot: Check data/ & models/
    alt Artifacts missing (fresh deploy)
        Boot->>Boot: Run generate_dataset() + train_model()
    end
    UI->>ML: Score filtered tickets & What-If scenario
    ML-->>UI: Return P(sla_breach) probabilities

    opt User enables AI Triage
        User->>UI: Select ticket or enter description
        UI->>Env: resolve_groq_api_key()
        UI->>Groq: POST system + user messages (temperature=0.0, json_object)
        Groq-->>UI: Raw JSON triage response
        UI->>UI: Validate REQUIRED_KEYS & ALLOWED_VALUES
        UI-->>User: Render category, severity, queue, summary, next_action
    end
```

---

## The Problem & Solution

Enterprise IT operations teams manage thousands of open tickets across distributed sites and technician queues. In traditional workflows, SLA breaches are discovered *after* targets expire — hurting compliance and customer satisfaction.

This platform demonstrates how combining **operational domain heuristics**, **machine learning**, and **LLMs** enables proactive governance:
1. **Predict** which active tickets carry the highest breach probability *before* their SLA expires.
2. **Simulate** aging impact interactively using the What-If SLA Breach Risk Calculator.
3. **Automate** ticket triage into structured category, severity, regional routing, summary, and next action using the Groq API.

---

## Core Modules & File Inventory

| File | Role | Key Implementation Details |
|------|------|----------------------------|
| `src/generate_tickets.py` | Synthetic Data Generator | Generates 15,000 tickets across 3 regions, 75 technicians, 500 sites with weighted distributions and realistic noise injection. |
| `src/analysis_duckdb.py` | SQL Analytics Engine | Runs parameterized `read_csv_auto(?)` queries in-process via DuckDB to compute regional ticket counts, breaches, breach %, and average aging. |
| `src/model_sla_risk.py` | ML Training & Export | Defines `RAW_FEATURES`, one-hot encodes (`drop_first=True`), trains a balanced 400-tree `RandomForestClassifier`, logs metrics JSON, and plots feature importance (`Agg` headless backend). |
| `src/predict.py` | Shared Inference Module | Loads `sla_model.joblib` + `model_features.txt`, encodes inputs using `RAW_FEATURES`, and aligns columns via `reindex(..., fill_value=0)`. |
| `src/dashboard.py` | Interactive Streamlit App | Auto-bootstraps missing artifacts on first run (`ensure_artifacts`), serves KPIs, priority breach chart, top-50 risk table, What-If calculator, evaluation tabs, and Groq AI Triage. |
| `src/ai_classify.py` | Groq LLM Triage Client | Loads `.env` / host environment vars, sends role-separated requests to Groq Chat Completions API, retries on HTTP `429`, extracts JSON, and enforces schema + `ALLOWED_VALUES`. |
| `src/evaluate_llm.py` | LLM Evaluation Benchmark | Fails fast on missing API key, samples 100 tickets (`random_state=42`), classifies each via `classify_ticket()`, computes accuracy + confusion matrix, and saves CSV results. |
| `tests/conftest.py` | Pytest Fixtures | Session-scoped `project_root`, `dataset`, and `trained_model` fixtures. |
| `tests/test_generate_tickets.py` | Data Suite (24 tests) | Tests helpers (`clamp_int`, `sla_target_days`, `sample_aging_days`), schema, priority distribution tolerance, SLA rules, and label noise. |
| `tests/test_model_sla_risk.py` | ML Suite (8 tests) | Tests model loading, `[0, 1]` probability bounds, feature count alignment, training pipeline shapes, and artifact saving in `tmp_path`. |
| `tests/test_ai_classify.py` | LLM Suite (8 tests) | Tests `.env` precedence/loading, missing/placeholder key rejection, Groq request payload, wrapped JSON extraction, schema/value errors, and `429` retry logic. |

---

## Data Schema, Distributions & Noise Model

### Dataset Schema (`data/synthetic_tickets.csv`)

| Column | Type / Values | Generation Rule |
|--------|---------------|-----------------|
| `ticket_id` | UUID string | `fake.uuid4()` |
| `opened_date` | ISO Date | Back-dated from current timestamp by `aging_days` + random hours/minutes |
| `region` | `East`, `Central`, `West` | Uniform random selection |
| `site` | `Site_0001` – `Site_0500` | Uniform across 500 enterprise sites |
| `technician` | `Tech_001` – `Tech_075` | Uniform across 75 technicians |
| `ticket_type` | `Incident` (78%), `Quote` (22%) | Weighted random choice |
| `category` | `Print` (28%), `Endpoint` (20%), `VTC` (18%), `Network` (15%), `Other` (11%), `Access` (8%) | Weighted random choice |
| `priority` | `Low` (52%), `Medium` (30%), `High` (16%), `Critical` (2%) | Weighted random choice |
| `aging_days` | Integer `[0, 45]` | Priority Gaussian curve (`Critical` $\mu=2,\sigma=2$; `High` $\mu=5,\sigma=3$; `Medium` $\mu=9,\sigma=5$; `Low` $\mu=14,\sigma=6$), `+4.0` mean for `Quote`, 3% chance of `+10..25` day outlier |
| `sla_target_days` | Integer (`2`–`21`) | Incident: `2/5/10/15` (`Critical/High/Medium/Low`); Quote: `5/7/14/21` |
| `sla_breach` | Binary (`0` or `1`) | Baseline `aging_days > sla_target_days`, flipped with realistic noise: 10–15% of overdue tickets saved (`1 -> 0`), 5% of safe tickets breached unexpectedly (`0 -> 1`) |
| `description` | Text | `"{category} issue reported at {site}. Notes: {fake.sentence(nb_words=12)}"` |

---

## ML Pipeline & Observed Performance

### Feature & Training Pipeline

```mermaid
flowchart LR
    A["Raw Columns (RAW_FEATURES)\nregion, ticket_type, category, priority, aging_days"] --> B["pd.get_dummies(drop_first=True)\nAvoids dummy multicollinearity"]
    B --> C["Stratified Split (80/20)\nrandom_state=42, stratify=sla_breach"]
    C --> D["RandomForestClassifier\nn_estimators=400, class_weight='balanced'"]
    D --> E["Evaluate at threshold 0.5\nROC-AUC, Precision, Recall, F1"]
    E --> F["Artifacts\nsla_model.joblib\nmodel_features.txt\nmodel_metrics.json\nfeature_importance.png"]
```

### Latest Verified Run Metrics (`data/model_metrics.json`)

| Metric | Observed Score | Notes |
|--------|----------------|-------|
| **ROC-AUC** | `0.9127` | Primary ranking metric for imbalanced SLA classes |
| **Precision** | `0.8668` | Breach class precision (`1,165` test breaches) |
| **Recall** | `0.8936` | Breach class recall at `0.5` probability threshold |
| **F1 Score** | `0.8800` | Harmonic mean of precision and recall |

Because synthetic data injects ~10–15% technician interventions and ~5% unexpected breaches, perfect `1.0` classification is intentionally prevented — mirroring real operational uncertainty from technician workload, vendor dependencies, and escalations.

---

## Groq LLM Triage Architecture

`src/ai_classify.py` uses Groq's OpenAI-compatible Chat Completions endpoint (`https://api.groq.com/openai/v1/chat/completions`):

* **Credential Resolution**: `load_env()` loads `.env` at runtime without overwriting non-empty host environment variables, making local development (`.env`) and cloud deployment (environment vars or `st.secrets`) seamless.
* **Prompt Injection Defense**: Separates trusted `SYSTEM_RULES` (`role: "system"`) from untrusted ticket text (`role: "user"`).
* **Deterministic Structured Output**: Sends `temperature: 0.0` and `response_format: {"type": "json_object"}`.
* **Defensive Extraction & Validation**: Slices first `{` to last `}`, parses JSON, checks `REQUIRED_KEYS` (`category`, `severity`, `recommended_queue`, `summary`, `next_action`), and enforces `ALLOWED_VALUES`:
  * `category`: `Print | VTC | Network | Endpoint | Access | Other`
  * `severity`: `Low | Medium | High | Critical`
  * `recommended_queue`: `East | Central | West`
* **Rate-Limit Resilience**: Automatically retries HTTP `429` responses up to 2 times using `Retry-After` or exponential backoff.

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| **Language** | Python 3.10+ | Core runtime (tested on Python 3.12 & CI Python 3.14) |
| **Data & Simulation** | Pandas, Faker | Synthetic ITSM dataset generation and tabular processing |
| **SQL Engine** | DuckDB | Serverless in-process SQL KPI aggregations |
| **Machine Learning** | scikit-learn, joblib | Balanced Random Forest training, evaluation, and serialization |
| **Visualization** | matplotlib | Headless (`Agg`) feature importance plotting |
| **Web Dashboard** | Streamlit | Interactive executive UI, filters, What-If simulator, and triage |
| **LLM Inference** | Groq API (`requests`, `python-dotenv`) | Fast cloud LLM ticket classification (supports `llama-3.1-8b-instant`, `openai/gpt-oss-120b`, etc.) |
| **Testing & CI** | pytest, GitHub Actions | 40 automated unit & integration tests + CI pipeline |

---

## How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install pytest   # required only if running tests
```

### 2. Configure `.env` for AI Triage (Optional for ML Dashboard)
Copy `.env.example` to `.env` (or edit `.env` directly) and add your Groq API key from [Groq Console](https://console.groq.com/keys):
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
```
*(You can specify any Groq chat model in `GROQ_MODEL`, e.g., `llama-3.1-8b-instant` or `openai/gpt-oss-120b`.)*

### 3. Run the Pipeline & Dashboard
Scripts resolve `data/`, `models/`, and `.env` relative to the project root, so they can be run from either the project root or `src/`:

```bash
# 1. Generate 15,000 synthetic tickets (creates data/ automatically)
python src/generate_tickets.py

# 2. (Optional) Print DuckDB regional SQL summary
python src/analysis_duckdb.py

# 3. Train Random Forest model & export metrics/charts (creates models/ automatically)
python src/model_sla_risk.py

# 4. Launch Streamlit dashboard (also auto-bootstraps data/model if steps 1 & 3 were skipped)
streamlit run src/dashboard.py
```

### 4. Run AI Triage CLI or Benchmark
```bash
# Classify a single sample ticket via Groq
python src/ai_classify.py

# Evaluate 100 sampled tickets against ground truth (writes data/llm_evaluation_results.csv)
python src/evaluate_llm.py
```

### 5. Run the Test Suite
```bash
python -m pytest tests/ -v    # 40 tests across data generation, ML training, and Groq triage
```

*(On Linux/macOS with `make`, `make all` runs data generation + model training + tests, and `make run` starts the dashboard.)*

---

## Deploying Elsewhere (Without Docker)

Because `dashboard.py` resolves paths from the project root and runs `ensure_artifacts()` on startup if `data/synthetic_tickets.csv` or `models/sla_model.joblib` are missing, you can deploy directly to cloud platforms without Docker:

* **Streamlit Community Cloud**:
  1. Connect your GitHub repository.
  2. Set the main file path to `src/dashboard.py`.
  3. Add `GROQ_API_KEY` (and optional `GROQ_MODEL`) under **App Settings → Secrets** (e.g., `GROQ_API_KEY = "gsk_..."`).
* **Render / Railway / VPS**:
  * **Build Command**: `pip install -r requirements.txt`
  * **Start Command**: `streamlit run src/dashboard.py --server.port $PORT --server.address 0.0.0.0` (or `8501` on a VPS)
  * **Environment Variables**: Set `GROQ_API_KEY` and optional `GROQ_MODEL`.

---

## Project Structure

```text
ai-ops-project-main/
├── src/
│   ├── generate_tickets.py         # Synthetic 15K-ticket ITSM generator
│   ├── analysis_duckdb.py          # In-process DuckDB regional SQL KPIs
│   ├── model_sla_risk.py           # Random Forest training, evaluation & artifact export
│   ├── predict.py                  # Shared model loader & reindex feature alignment
│   ├── dashboard.py                # Streamlit interactive dashboard & artifact bootstrap
│   ├── ai_classify.py              # Groq API triage client, .env loader & schema validator
│   └── evaluate_llm.py             # 100-ticket LLM accuracy & confusion matrix benchmark
├── tests/
│   ├── conftest.py                 # Session fixtures (project_root, dataset, trained_model)
│   ├── test_ai_classify.py         # 8 tests: .env loading, Groq payload, JSON & 429 retry
│   ├── test_generate_tickets.py    # 24 tests: schema, distributions, SLA targets, noise
│   └── test_model_sla_risk.py      # 8 tests: model loading, predictions, alignment, export
├── data/                           # Generated at runtime (gitignored)
│   ├── synthetic_tickets.csv
│   ├── model_metrics.json
│   └── llm_evaluation_results.csv  # Created when evaluate_llm.py is run
├── models/                         # Generated at runtime (gitignored)
│   ├── sla_model.joblib
│   ├── model_features.txt
│   └── feature_importance.png
├── .github/workflows/
│   └── ci.yml                      # GitHub Actions CI (generate → train → pytest)
├── .env.example                    # Template for GROQ_API_KEY and GROQ_MODEL
├── .gitignore                      # Excludes .env, data/, models/, caches
├── Makefile                        # Unix targets: data, train, test, run, clean, all
├── requirements.txt                # Runtime Python dependencies
├── CLAUDE.md                       # AI engineering context & project conventions
├── NOTES.md                        # Deep architectural guide & interview walkthrough
└── README.md                       # Project overview, architecture visuals & setup
```

---

## License

This project is intended for portfolio, learning, and operational prototyping purposes.

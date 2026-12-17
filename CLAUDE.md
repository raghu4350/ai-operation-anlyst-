# AI-Enabled ITSM Operations Analytics
    AI-powered ITSM analytics prototype: synthetic ticket data, SQL analytics, ML-based SLA breach prediction, Streamlit dashboard, and LLM ticket triage via the Groq API.

## Tech stack
    ** Python 3.14 **
        Core language

    ** Pandas **
        Data manipulation and feature engineering

    ** DuckDB **
        SQL analytics engine (lightweight, no server required)

    ** scikit-learn **
        Random Forest classifier with ROC-AUC evaluation

    ** matplotlib **
        Feature importance visualization

    ** Streamlit **
        Interactive dashboard framework

    ** Groq API **
        Cloud LLM runtime (Llama 3.1 8B Instant for ticket classification via /openai/v1/chat/completions)

    ** Faker **
        Realistic synthetic data generation

    ** requests & python-dotenv **
        Groq HTTP API integration and .env configuration

    ** pytest **
        44 tests covering data generation, model training, bootstrap safety, and Groq LLM triage

## Project structure
    ai_ops_project/
    ├── src/
    │   ├── generate_tickets.py         # Synthetic data generator (15K tickets, 75+ techs, 500+ sites, 3 regions)
    │   ├── model_sla_risk.py           # Random Forest SLA breach model (training & evaluation); defines RAW_FEATURES
    │   ├── predict.py                  # Shared prediction module (model loading + inference); imports RAW_FEATURES
    │   ├── bootstrap.py                # Concurrency-safe atomic artifact bootstrap & self-healing recovery
    │   ├── dashboard.py                # Streamlit interactive dashboard with caching & model/LLM insight tabs
    │   ├── ai_classify.py              # LLM ticket classification via Groq API with .env loading and validation
    │   ├── analysis_duckdb.py          # SQL analytics via DuckDB (has __main__ guard)
    │   └── evaluate_llm.py             # LLM evaluation pipeline (100-ticket batch classification)
    ├── tests/
    │   ├── conftest.py                 # Shared session-scoped fixtures (project_root, dataset, trained_model)
    │   ├── test_ai_classify.py         # 8 tests: .env loading, Groq API payload, JSON extraction, retry/validation
    │   ├── test_bootstrap.py           # 4 tests: atomic bootstrap, corrupted CSV/model recovery, concurrency
    │   ├── test_generate_tickets.py    # 24 tests: schema, distributions, SLA targets, breach labels, noise
    │   └── test_model_sla_risk.py      # 8 tests: model loading, predictions, feature alignment, train pipeline
    ├── data/                           # Generated artifacts (not checked in)
    │   ├── synthetic_tickets.csv       # 15K-row synthetic ticket dataset
    │   └── model_metrics.json          # ROC-AUC, precision, recall, F1 from training
    ├── models/                         # Trained model artifacts (not checked in)
    │   ├── sla_model.joblib            # Serialized Random Forest model
    │   ├── model_features.txt          # Feature column reference for inference
    │   └── feature_importance.png      # Horizontal bar chart of feature importances
    ├── .github/workflows/
    │   └── ci.yml                      # GitHub Actions CI (generate → train → pytest)
    ├── .env.example                    # Template for GROQ_API_KEY and GROQ_MODEL
    ├── Makefile                        # Build targets: data, train, test, run, clean, all
    ├── requirements.txt
    ├── NOTES.md                        # Interview preparation and technical explanations
    └── README.md

## How to run
    # Quick start via Makefile
    make all          # generate data → train model → run tests

    # Or step by step
    cd src
    python generate_tickets.py      # 1. Generate data
    python model_sla_risk.py        # 2. Train model + save metrics/chart
    streamlit run dashboard.py      # 3. Launch dashboard

    Set `GROQ_API_KEY` in `.env` (or environment/Streamlit secrets) for AI triage and LLM evaluation.

## Key conventions
    ** Path resolution **
        Scripts resolve `data/`, `models/`, and `.env` relative to the project root (safe to run from root or `src/`), and `dashboard.py` bootstraps missing data/model artifacts automatically on startup

    ** Class imbalance **
        Model training uses `class_weight="balanced"` to upweight minority breach class

    ** Feature alignment **
        Training and inference use `reindex` with `fill_value=0` for column matching

    ** Shared prediction module **
        `predict.py` is the single source of truth for model loading and inference encoding

    ** Shared feature constant **
        `RAW_FEATURES` in model_sla_risk.py is the single source of truth for feature columns; predict.py imports it

    ** One-hot encoding **
        `drop_first=True` avoids multicollinearity (3 regions → 2 columns)

    ** LLM prompt injection defense **
        ai_classify.py uses the Groq Chat Completions API with separate system/user roles to isolate user input from instructions

    ** LLM output validation **
        Defensive JSON extraction (first "{" to last "}") plus ALLOWED_VALUES check on category, severity, and recommended_queue

    ** Evaluation metric **
        ROC-AUC (~0.92 typical) preferred over accuracy due to imbalanced classes

    ** Metrics logging **
        Every training run writes model_metrics.json; dashboard reads and displays it automatically

    ** Headless rendering **
        `matplotlib.use("Agg")` in model_sla_risk.py for CI/headless environments

    ** All scripts have __main__ guards **
        Safe to import without side effects

## Dependencies
    Install via `pip install -r requirements.txt`. Virtual env is in `venv/`.
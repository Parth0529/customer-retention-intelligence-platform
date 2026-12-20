# RetentionIQ — Customer Retention Intelligence Platform

**RetentionIQ** is an end-to-end customer churn analytics, calibrated machine learning, SHAP explainability, and retention planning platform built on the IBM Telco Customer Churn dataset (`7,043` customers). It combines a normalized PostgreSQL analytical warehouse, a calibrated XGBoost classification pipeline, raw-margin SHAP explanations, rule-based retention recommendations, a hypothetical campaign ROI simulator, and a seven-page Streamlit dashboard.

> **Deployment Status:** *Pending manual GitHub publishing and Streamlit Community Cloud deployment.*

---

## Business Problem & Solution

- **Problem:** Subscription businesses lose recurring revenue to preventable customer churn, yet raw churn predictions alone rarely tell retention teams *who* to prioritize, *why* a customer is at risk, *what* action to take, or *how* to allocate a limited retention budget.
- **Solution:** RetentionIQ separates **observed historical snapshot analytics** from **calibrated model risk**, pairs predictions with **aggregated business-feature SHAP explanations**, assigns **transparent rule-based actions** (excluding protected demographic attributes), and models **hypothetical budget-constrained campaign scenarios**.

---

## Main Features

- **Normalized PostgreSQL Warehouse:** 3NF relational tables (`customers`, `customer_services`, `customer_billing`), 7 analytical SQL views, versioned `churn_predictions` (`train_oof` vs. `test_holdout`), and Phase 5 `customer_retention_intelligence` + `shap_global_importance` tables.
- **Calibrated Churn Modeling:** 5-fold stratified CV comparison across 4 models (`DummyClassifier`, `LogisticRegression`, `RandomForest`, `XGBoost`), isotonic probability calibration, and a frozen `0.34` operating threshold selected strictly on out-of-fold (OOF) predictions.
- **Ensemble-Faithful SHAP Explainability:** Exact raw-margin (`log-odds`) `TreeExplainer` attributions averaged across all 5 fold XGBoost classifiers (`max additivity abs error <= 1.26e-06`), aggregated from 42 one-hot features back to 19 business features.
- **Risk Segmentation & Rule-Based Actions:** Independent `Low` / `Medium` / `High` / `Critical` risk tiers plus actionable service/contract recommendations that explicitly strip `gender`, `is_senior_citizen`, `has_partner`, and `has_dependents`.
- **Hypothetical Campaign Simulator:** Interactive budget, fixed vs. rule-based intervention cost, save rate, retention duration, and break-even sensitivity analysis.
- **Dual-Mode Dashboard:** Runs against **live PostgreSQL** (via `DATABASE_URL` or Streamlit Secrets) with automatic fallback to a clearly labeled **Offline Demo Mode** on clean checkouts.

---

## Seven Dashboard Pages

1. **Executive Overview** — Observed snapshot KPIs vs. model-estimated risk/exposure, risk distribution, contract & tenure churn charts, high-risk cohorts, dynamic insights, CSV export.
2. **Customer Analytics** — Interactive cohort filters, tenure & monthly charge distributions, payment/internet churn breakdowns, Contract × Internet/Payment heatmaps, service-level metrics, CSV export.
3. **Churn Intelligence** — Defaults to held-out evaluation (`test_holdout`, `n=1,409`), risk tiers, frozen `0.34` threshold separation, priority rankings, recommended actions & rationale, CSV export.
4. **AI Explainability** — Global business-feature and one-hot SHAP importance, individual customer positive/negative raw-margin drivers separated from calibrated probability.
5. **Customer Explorer** — Customer ID search and profile inspection (no fabricated PII) + validated 19-feature **New Customer Scoring** form.
6. **Retention Campaign Simulator** — Budget, cost mode, save rate, retention duration, and risk-tier controls; budget & save-rate sensitivity curves; Conservative/Base/Optimistic comparison; break-even analysis.
7. **Model Performance** — Model comparison table, `0.50` vs. `0.34` threshold comparison, held-out confusion matrix, ROC/PR/Calibration/Threshold curves, selection rationale, and limitations.

---

## Dashboard Screenshots

| Executive Overview | Churn Intelligence |
|---|---|
| ![Executive Overview](docs/screenshots/executive_overview.png) | ![Churn Intelligence](docs/screenshots/churn_intelligence.png) |

| AI Explainability | Campaign Simulator |
|---|---|
| ![AI Explainability](docs/screenshots/ai_explainability.png) | ![Campaign Simulator](docs/screenshots/campaign_simulator.png) |

---

## System Architecture

```mermaid
flowchart LR
    A["IBM Telco CSV\n(7,043 rows)"] --> B["data_pipeline.py\nValidation & Cleaning"]
    B --> C[("PostgreSQL\n3NF Tables & Views")]
    B --> D["features.py & train.py\n5-Fold CV + Isotonic XGBoost"]
    D --> E["models/churn_model_pipeline.joblib\nFrozen Threshold = 0.34"]
    E --> F["explainability.py\n5-Fold Raw-Margin SHAP"]
    E --> G["retention_intelligence.py\nTiers, Rules, Priority, Simulator"]
    F --> C
    G --> C
    C --> H["RetentionIQ Streamlit App\n(app/main.py — 7 Pages)"]
    E -.->|"Offline Demo Bootstrap"| H
```

---

## Data Pipeline & Database Architecture

- **Source Acquisition:** `src/retention/download_data.py` downloads and verifies the 7,043 × 21 IBM Telco CSV with SHA-256 checksums.
- **Cleaning & Validation:** `src/retention/data_pipeline.py` enforces strict schema/domain checks, converts blank `TotalCharges` for `tenure == 0` customers (`11` rows) to `0.0` with an explicit audit flag `total_charges_was_blank`, and outputs `telco_churn_cleaned.csv`.
- **PostgreSQL Schema (`sql/`):**
  - `schema.sql`: `customers`, `customer_services`, `customer_billing`.
  - `analytics_views.sql`: 7 analytical views including `vw_customer_analytics_base`, `vw_kpi_summary`, `vw_churn_by_contract`, `vw_churn_by_tenure_segment`, `vw_high_value_segments`, `vw_service_level_churn`, `vw_high_risk_cohorts`.
  - `predictions_schema.sql`: `churn_predictions` keyed by `(customer_id, model_version, evaluation_split)`.
  - `intelligence_schema.sql`: `customer_retention_intelligence`, `shap_global_importance`, `vw_retention_intelligence_summary`, `vw_retention_action_summary`.

---

## Machine Learning Methodology & Actual Metrics

- **Leak-Free Split:** Stratified 80/20 split (`5,634` train / `1,409` held-out test; `26.54%` churn rate in both). All scaling (`StandardScaler`) and one-hot encoding (`OneHotEncoder`) live inside a `ColumnTransformer` fitted strictly per training fold.
- **Model Selection Criterion:** 5-fold stratified CV **Average Precision** (`PR-AUC`).
- **Calibration:** **Isotonic regression** selected on OOF Brier score (`0.1334` vs. `0.1335` sigmoid and `0.1604` uncalibrated).
- **Threshold Policy:** Frozen at **`0.34`** using OOF predictions (`F1 = 0.6400`, `Recall = 0.7010`, `Precision = 0.5888` on OOF). Never tuned on the held-out test set.

### Model Comparison (5-Fold CV & Held-Out Test at Default `0.50` Threshold)

| Model | CV Avg Precision | Test ROC-AUC | Test Accuracy (`0.50`) | Test Precision (`0.50`) | Test Recall (`0.50`) | Test F1 (`0.50`) | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DummyClassifier` | 0.2654 | 0.5000 | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.2654 |
| `LogisticRegression` | 0.6602 | 0.8417 | 0.7374 | 0.5034 | 0.7834 | 0.6130 | 0.1686 |
| `RandomForest` | 0.6604 | 0.8412 | 0.7573 | 0.5291 | 0.7781 | 0.6299 | 0.1610 |
| **`XGBoost` (Selected)** | **0.6693** | **0.8468** | **0.8091** | **0.6688** | **0.5561** | **0.6073** | **0.1348** |

### Selected Model (`XGBoost` + Isotonic Calibration) — Held-Out Test (`n = 1,409`)

| Threshold | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default (`0.50`) | 0.8091 | 0.7283 | 0.6688 | 0.5561 | 0.6073 | 0.8468 | 0.1348 |
| **Frozen (`0.34`)** | **0.7743** | **0.7601** | **0.5571** | **0.7299** | **0.6319** | **0.8468** | **0.1348** |

---

## SHAP Explainability, Risk Tiers & Campaign Simulation

- **SHAP Explainability (`src/retention/explainability.py`):** Computes `shap.TreeExplainer` values in **raw model margin (`log-odds`)** space across all 5 fold XGBoost classifiers and averages them (`base_value + sum(SHAP) = raw_margin`, max abs error `1.006e-06` on `test_holdout`, `1.256e-06` on `train_oof`). One-hot features (`42`) are summed into `19` business features while preserving exact additivity. Calibrated probabilities are always displayed separately because isotonic calibration is non-linear.
- **Risk Segmentation (`src/retention/retention_intelligence.py`):** Decoupled from the `0.34` binary threshold:
  - `Low`: `[0.00, 0.20)` | `Medium`: `[0.20, 0.40)` | `High`: `[0.40, 0.65)` | `Critical`: `[0.65, 1.00]`
- **Rule-Based Recommendations:** Uses actionable contract, billing, tenure, and service-addon attributes while stripping `gender`, `is_senior_citizen`, `has_partner`, and `has_dependents`. Heuristic only — no causal retention effectiveness is claimed.
- **Hypothetical Campaign Simulation:** Ranks eligible customers within a contact budget and computes `expected_saved_customers = sum(p_i * save_rate)`, hypothetical gross retained revenue, net benefit, ROI, and break-even save rate / retention months. **All simulation outputs are hypothetical what-if scenarios, not validated forecasts.**

---

## Technology Stack

- **Language & Runtime:** Python 3.13
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `joblib`
- **Database:** PostgreSQL 16, `sqlalchemy` 2.x, `psycopg` 3
- **Dashboard & Visualization:** `streamlit`, `plotly`, `matplotlib`
- **Quality & CI:** `pytest`, `ruff`, GitHub Actions

---

## Repository Structure

```text
customer-retention-intelligence-platform/
├── .github/workflows/ci.yml        # Lint, offline tests, & PostgreSQL CI
├── .streamlit/config.toml          # Dark-navy RetentionIQ Streamlit theme
├── app/
│   ├── main.py                     # Streamlit multipage entrypoint
│   ├── data_access.py              # PostgreSQL + Offline Demo bootstrap & caching
│   ├── ui.py                       # Shared UI styling & helpers
│   ├── charts.py                   # Plotly dark-navy charts
│   └── pages/                      # 7 dashboard pages
├── docs/screenshots/               # Genuine dashboard screenshots
├── models/
│   ├── churn_model_pipeline.joblib # Frozen calibrated XGBoost ensemble
│   ├── model_metadata.json         # Training & evaluation metadata
│   ├── split_ids.json              # Disjoint train/test customer IDs
│   ├── figures/                    # ROC, PR, calibration, threshold plots
│   └── intelligence/               # Phase 5 summary & global SHAP importance
├── sql/                            # 3NF schema, views, predictions, Phase 5 DDL
├── src/retention/                  # Core ETL, features, train, predict, SHAP, rules
├── tests/                          # 37 automated unit, integration, & AppTest tests
├── .env.example                    # Environment variable template (placeholders only)
├── pyproject.toml                  # Project, pytest, & ruff configuration
├── requirements.txt                # Production runtime dependencies
└── requirements-dev.txt            # Development & test dependencies
```

---

## Local Installation & Running

```bash
git clone https://github.com/Parth0529/customer-retention-intelligence-platform.git
cd customer-retention-intelligence-platform

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
```

### Option A — Offline Demo Mode (No Database Required)

On a clean checkout without `DATABASE_URL`, the app automatically acquires the IBM Telco dataset via `retention.download_data`, cleans it, and generates local Phase 5 intelligence from the frozen model artifact:

```bash
streamlit run app/main.py
```

### Option B — Live PostgreSQL Setup (Local or Neon)

1. Copy `.env.example` to `.env` and set `DATABASE_URL`:
   ```env
   DATABASE_URL=postgresql+psycopg://<user>:<password>@localhost:5432/retention_db
   ```
   *(For Neon PostgreSQL, append `?sslmode=require`.)*
2. Initialize data, schema, predictions, and Phase 5 intelligence tables:
   ```bash
   python -m retention.download_data
   python -m retention.data_pipeline
   python -m retention.db
   python -m retention.phase5_pipeline
   ```
3. Launch the dashboard:
   ```bash
   streamlit run app/main.py
   ```

### Testing & Linting

```bash
ruff check src tests app
pytest -m "not integration"   # Offline unit + Streamlit AppTest suite
pytest                        # Full suite (requires live PostgreSQL for integration tests)
```

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`Parth0529/customer-retention-intelligence-platform`).
2. In Streamlit Community Cloud, create a new app pointing to `app/main.py` (Python `3.13`).
3. *(Optional for Live DB mode)* Add `DATABASE_URL` in **App Settings → Secrets**:
   ```toml
   DATABASE_URL = "postgresql+psycopg://<user>:<password>@<endpoint>.neon.tech/<dbname>?sslmode=require"
   ```
4. If `DATABASE_URL` is omitted, the app runs in **Offline Demo Mode** automatically.

---

## Dataset Attribution, Licensing & Responsible Use

- **Dataset Source:** IBM Sample Data (`Telco-Customer-Churn.csv` from `IBM/telco-customer-churn-on-icp4d`). Raw and processed customer-level CSVs are excluded from Git via `.gitignore` and acquired on demand via `src/retention/download_data.py`.
- **Code License:** No software license file has been added yet pending author selection; third-party dataset and package licenses remain governed by their respective owners.
- **Limitations & Responsible Use:**
  - The dataset is a **retrospective cross-sectional snapshot**, not a prospective longitudinal cohort; evaluation metrics do not guarantee future temporal forecasting accuracy.
  - Rule-based retention actions intentionally exclude protected/demographic features and do **not** claim causal uplift.
  - Revenue exposure and campaign ROI outputs are **illustrative hypothetical scenarios**, not validated financial forecasts.

---

## Author

**Parth Lahane**  
GitHub: [https://github.com/Parth0529](https://github.com/Parth0529)

## Live Application

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retentioniq-parth.streamlit.app/)

**Live Dashboard:** https://retentioniq-parth.streamlit.app/

RetentionIQ is deployed on Streamlit Community Cloud and connected to a live Neon PostgreSQL database.

- 7 interactive dashboard pages
- 7,043 customer records analyzed
- XGBoost churn prediction with SHAP explainability
- Customer risk segmentation and retention recommendations
- Interactive campaign ROI simulator
- 37 automated tests passed locally

**Deployment Stack:** Streamlit Community Cloud | Neon PostgreSQL | GitHub Actions


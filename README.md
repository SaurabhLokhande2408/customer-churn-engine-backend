# MEOW — Model Evaluation & Optimization Workbench

**MEOW (Model Evaluation & Optimization Workbench)** is a modular, full-stack machine learning experimentation platform built around Telecom Customer Churn Prediction. Rather than serving as a simple single-model inference endpoint, MEOW is engineered to run, benchmark, cross-validate, optimize, and compare multiple classification algorithms and ensemble architectures through an interactive web dashboard backed by a cancellable FastAPI execution engine.

---

## Table of Contents
- [Project Overview](#project-overview)
- [1. Machine Learning Pipeline](#1-machine-learning-pipeline)
- [2. Baseline Models](#2-baseline-models)
- [3. Hyperparameter Optimization](#3-hyperparameter-optimization)
- [4. Baseline Performance](#4-baseline-performance)
- [5. Tuned Model Results](#5-tuned-model-results)
- [6. Ensemble Learning](#6-ensemble-learning)
- [7. Evaluation Methodology](#7-evaluation-methodology)
- [8. Dataset](#8-dataset)
- [9. Technology Stack](#9-technology-stack)
- [10. Application Features & API Reference](#10-application-features--api-reference)
- [11. Deployment Architecture](#11-deployment-architecture)
- [12. Project Structure](#12-project-structure)
- [Local Setup & Running](#local-setup--running)
- [Known Limitations & Future Improvements](#known-limitations--future-improvements)

---

## Project Overview

MEOW focuses on the complete **ML experimentation lifecycle**:
- **Baseline Benchmarking:** Training 9 distinct classifiers under a unified train/test split and 5-fold cross-validation.
- **Hyperparameter Optimization:** Systematic search across 5 priority algorithms using `RandomizedSearchCV` with `average_precision` as the refit objective.
- **Ensemble Learning:** Combining complementary base learners via Soft Voting and Stacking.
- **Live Experimentation Control:** Triggering training or ensemble runs from an interactive frontend, streaming real-time logs over WebSockets, inspecting metrics, and instantly cancelling/resetting active jobs to free compute resources.

> **Scope Note:** MEOW is an experimentation and evaluation workbench, not a production-grade automated customer retention system.

---

## 1. Machine Learning Pipeline

```mermaid
flowchart LR
    A["Dataset (telco.csv)"] --> B["Data Preprocessing"]
    B --> C["Train-Test Split (80/20 Stratified)"]
    C --> D["Feature Engineering (Fit on Train)"]
    D --> E["Baseline Model Training (9 Models)"]
    E --> F["5-Fold Cross-Validation"]
    F --> G["Hyperparameter Optimization (RandomizedSearchCV)"]
    G --> H["Ensemble Learning (Soft Voting & Stacking)"]
    H --> I["Model Evaluation"]
    I --> J["Interactive Dashboard"]
```

### Pipeline Stages
1. **Data Preprocessing (`src/preprocessing.py`):** Constant imputation (`fill_value="Unknown"`) for missing values in `Internet Type` and `Offer`.
2. **Train-Test Split (`main.py`):** Stratified `80/20` split (`random_state=42`) on `Churn Label`.
3. **Feature Engineering (`src/feature_engineering.py`):** Fitted on `train_df` and applied to `test_df` to prevent feature-encoding leakage:
   - `LabelEncoder` for binary/ordinal categorical columns and `Churn Label`.
   - Drops non-predictive identifiers and post-churn leakage columns (`Customer ID`, `Churn Category`, `Churn Reason`, `Churn Score`, `Satisfaction Score`, `Customer Status`, `Total Revenue`, etc.).
   - `OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")` for multi-class categorical columns (`Country`, `State`, `Quarter`, `Offer`, `Phone Service`, `Internet Type`, `Contract`, `Payment Method`).
4. **Feature Scaling (`src/train.py`, `src/cross_validation.py`):** `StandardScaler` applied to distance/margin/linear models (`KNN`, `Logistic Regression`, `SVM`), fitted inside each CV fold during cross-validation.

---

## 2. Baseline Models

MEOW benchmarks **nine classification algorithms** (`src/train.py`) spanning linear, distance-based, tree-based, kernel, probabilistic, and gradient-boosted families:

1. **Logistic Regression** (scaled)
2. **K-Nearest Neighbors (KNN)** (`n_neighbors=5`, scaled)
3. **Decision Tree** (unscaled)
4. **Random Forest** (`n_estimators=100`, unscaled)
5. **Support Vector Machine (SVM)** (RBF kernel, `probability=True`, scaled)
6. **Naive Bayes** (`GaussianNB`, unscaled)
7. **XGBoost** (`n_estimators=200`, `learning_rate=0.05`, `max_depth=5`)
8. **CatBoost** (`iterations=200`, `learning_rate=0.05`, `depth=6`)
9. **LightGBM** (`n_estimators=200`, `learning_rate=0.05`, `max_depth=-1`)

**Why Baseline Benchmarking Matters:** Establishing untuned baselines across diverse model families reveals how linear, kernel, and tree-based inductive biases behave on the same split, sets a performance floor, and identifies which model families warrant expensive hyperparameter search.

---

## 3. Hyperparameter Optimization

MEOW uses `RandomizedSearchCV` (`src/hyperparameter_tuning.py`) on **5 priority models** (XGBoost, CatBoost, LightGBM, Random Forest, and Logistic Regression):

- **Cross-Validation:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Search Budget:** `n_iter=30` randomized candidates per model
- **Models Optimized:** 5 models
- **Total Model Fits:** `5 models × 30 candidates × 5 folds = 750 total fits`
- **Scoring & Refit Metric:** Computes both `average_precision` and `roc_auc`, refitting the best estimator on **`average_precision` (PR-AUC)**

**Why Randomized Search + Average Precision:** Randomized search samples broad hyperparameter spaces (regularization, depth, learning rate, subsampling) far more efficiently than exhaustive grid search, while refitting on `average_precision` prioritizes minority-class (`Churn = 1`) ranking quality rather than raw accuracy.

---

## 4. Baseline Performance

Evaluated on the stratified holdout test set (`1,409` samples):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| KNN | 80.06% | 61.65% | 65.78% | 63.65% |
| Logistic Regression | 84.53% | 73.08% | 66.04% | 69.38% |
| Decision Tree | 78.85% | 59.27% | 64.97% | 61.99% |
| Random Forest | 83.96% | 75.52% | 58.56% | 65.96% |
| SVM | 84.67% | 75.82% | 62.03% | 68.24% |
| Naive Bayes | 73.31% | 49.84% | 84.22% | 62.62% |
| XGBoost | 85.73% | 75.67% | 68.18% | 71.73% |
| CatBoost | 85.66% | 76.71% | 66.04% | 70.98% |
| LightGBM | 85.45% | 74.78% | 68.18% | 71.33% |

- **Baseline XGBoost ROC-AUC:** `91.46%`

---

## 5. Tuned Model Results

Test-set evaluation after `RandomizedSearchCV` (`refit="average_precision"`):

| Model | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| XGBoost | 70.55% | 91.27% | 79.09% |
| CatBoost | 70.07% | 91.30% | 78.92% |
| LightGBM | 70.07% | 91.16% | 78.63% |
| Random Forest | 68.15% | 89.99% | 76.10% |
| Logistic Regression | 69.58% | 90.38% | 77.31% |

- **Best Cross-Validation Average Precision:** **CatBoost — `79.53%`**

> **Baseline vs. Tuned Observation:** Hyperparameter tuning does **not** automatically improve every test-set metric. For example, Random Forest F1 improved from `65.96%` to `68.15%` and Logistic Regression F1 ticked up from `69.38%` to `69.58%`, whereas XGBoost, CatBoost, and LightGBM showed slightly lower test F1 at the default `0.5` threshold compared to their untuned runs—reflecting that `RandomizedSearchCV` optimized 5-fold CV `average_precision` (threshold-independent ranking) rather than test-set F1.

---

## 6. Ensemble Learning

MEOW implements two ensemble strategies in `src/ensemble.py`:

### Soft Voting Classifier
Combines the three tuned gradient-boosted models:
- **XGBoost** + **CatBoost** + **LightGBM**

Uses `predict_proba` from each model, averages the predicted churn probabilities (`np.mean(model_probabilities, axis=0)`), and classifies `>= 0.5` as churn.

**Verified Soft Voting Results:**
- **Accuracy:** `85.24%`
- **Precision:** `75.62%`
- **Recall:** `65.51%`
- **F1-score:** `70.20%`
- **ROC-AUC:** `91.35%`
- **PR-AUC:** `79.06%`

### Stacking Classifier
Combines diverse model families using `sklearn.ensemble.StackingClassifier`:
- **Base Learners:** XGBoost, KNN, Logistic Regression, Random Forest
- **Meta-Learner:** `LogisticRegression(max_iter=5000)`
- **Configuration:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `stack_method="predict_proba"`, `passthrough=False` (default)

**How Stacking Works:** Instead of averaging predictions directly, 5-fold cross-validation generates out-of-fold probability predictions from each base learner. The meta-learner (`LogisticRegression`) trains on those out-of-fold probabilities to learn how to optimally weight and combine the strengths of tree-based, linear, and distance-based learners.

---

## 7. Evaluation Methodology

Because telecom churn datasets are **class-imbalanced** (~26.5% churners in the test split), relying on a single metric like Accuracy can be misleading (a naive majority-class classifier would score ~73.5% accuracy while catching 0% of churners). MEOW reports multiple complementary metrics (`src/evaluation.py`, `src/ensemble.py`):

- **Accuracy:** Overall fraction of correct predictions.
- **Precision:** Of customers predicted to churn, how many actually churned (controls false-positive retention outreach).
- **Recall:** Of actual churners, how many were identified (controls missed churners / false negatives).
- **F1-Score:** Harmonic mean of Precision and Recall at the `0.5` decision threshold.
- **ROC-AUC:** Threshold-independent ranking ability across True Positive Rate vs. False Positive Rate.
- **PR-AUC (Average Precision):** Precision-Recall trade-off across thresholds; particularly informative for imbalanced minority-class problems.
- **Confusion Matrix:** Exact `TN`, `FP`, `FN`, `TP` counts.
- **Classification Report:** Per-class Precision, Recall, F1, and support.

---

## 8. Dataset

- **Source File:** `dataset/data/telco.csv` (Telecom Customer Churn)
- **Full Dataset:** `7,043` rows × `50` raw columns
- **Holdout Test Set (20% stratified split):**
  - **Total samples:** `1,409`
  - **Non-churn (`Class 0`):** `1,035`
  - **Churn (`Class 1`):** `374`

---

## 9. Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React, Vite |
| **Backend** | Python (3.11), FastAPI, Uvicorn |
| **Machine Learning** | Scikit-learn, XGBoost, CatBoost, LightGBM |
| **Data Processing** | Pandas, NumPy |
| **Communication** | REST APIs, WebSockets |
| **Deployment** | AWS EC2 (`t3.small`, Ubuntu), Vercel, Caddy, Let's Encrypt, `systemd` |

---

## 10. Application Features & API Reference

### Platform Capabilities
- Interactive ML dashboard with API-driven frontend/backend integration
- On-demand model training & hyperparameter optimization execution
- Baseline model comparison & ensemble model evaluation
- Performance visualization from `/api/metrics`
- Real-time training & evaluation log streaming over WebSockets (`/ws/logs`)
- Backend health monitoring (`/api/health`)
- Instant training/ensemble job cancellation, state reset, and artifact cleanup (`/api/session/close`, `/api/reset`)

### API & WebSocket Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check (`{"status": "healthy", ...}`) |
| `POST` | `/api/training/start` | Starts training + tuning in an isolated `spawn` child process (`409` if any job is active) |
| `GET` | `/api/training/status` | Returns `{"status": "idle" \| "running" \| "completed" \| "failed", "result": ..., "error": ...}` |
| `GET` | `/api/ensemble/artifacts` | Checks if `models/tuned_ensemble_models.pkl` is present |
| `POST` | `/api/ensemble/start` | Starts Soft Voting + Stacking evaluation in a `spawn` child process (`409` if missing artifact or job active) |
| `GET` | `/api/ensemble/status` | Returns ensemble job status and serialized metrics |
| `GET` | `/api/metrics` | Returns `soft_voting` and `stacking` metrics once ensemble evaluation completes |
| `GET` | `/api/logs?limit=100` | Returns the latest `1`–`1000` lines from `logs.txt` |
| `WS` | `/ws/logs` | Streams `logs.txt` updates in real time and broadcasts `session_reset` events |
| `POST` | `/api/session/close` | Terminates/kills active child process (`SIGTERM` → `SIGKILL`), resets state, cleans generated artifacts, notifies WS clients (`200` idempotent; supports `sendBeacon` / `fetch keepalive`) |
| `POST` | `/api/reset` | Alias for `POST /api/session/close` |

---

## 11. Deployment Architecture

```mermaid
flowchart LR
    U["User Browser (React + Vite on Vercel HTTPS)"] -->|"REST (HTTPS) & WS (WSS)"| C["Caddy Reverse Proxy (Let's Encrypt SSL)"]
    C -->|"127.0.0.1:8000"| F["FastAPI + Uvicorn (--workers 1, systemd on EC2 t3.small)"]
    F -->|"multiprocessing (spawn)"| W["Isolated ML Child Process (XGBoost / CatBoost / LightGBM / Sklearn)"]
    W -->|"Writes"| L["logs.txt & models/*.pkl"]
    F -->|"Tails logs.txt"| U
```

- **Frontend (Vercel):** Hosts the React + Vite UI over HTTPS. Fires `POST /api/session/close` via `navigator.sendBeacon()` or `fetch(..., { keepalive: true })` on tab/session close.
- **Reverse Proxy (Caddy + Let's Encrypt):** Terminates HTTPS/WSS TLS on EC2 and proxies REST + WebSocket traffic to `127.0.0.1:8000`.
- **Backend (AWS EC2 `t3.small`, Ubuntu, `systemd`):** Runs Uvicorn with `--workers 1` (required for shared in-memory state and process handles) and `ALLOWED_ORIGINS` configured for the Vercel domain.

See [`EC2_DEPLOYMENT.md`](EC2_DEPLOYMENT.md) for server setup, swap sizing (`2 GB`), and `systemd` service configuration.

---

## 12. Project Structure

```text
customer-churn-engine-backend-migration/
├── backend/
│   ├── app/
│   │   ├── core/config.py                  # BASE_DIR, MODEL_DIR, LOG_FILE
│   │   ├── routers/
│   │   │   ├── ensemble.py                 # /api/ensemble/*
│   │   │   ├── logs.py                     # /api/logs & /ws/logs
│   │   │   ├── metrics.py                  # /api/metrics
│   │   │   ├── session.py                  # /api/session/close & /api/reset
│   │   │   └── training.py                 # /api/training/*
│   │   ├── schemas/request.py              # Pydantic schemas
│   │   ├── services/
│   │   │   ├── ensemble_job_manager.py     # Ensemble job state & process launcher
│   │   │   ├── ensemble_service.py         # Ensemble runner & spawn entrypoint
│   │   │   ├── execution_lock.py           # Shared lock, session_version, spawn & kill
│   │   │   ├── job_manager.py              # Training job state & process launcher
│   │   │   ├── log_service.py              # Tail reader for logs.txt
│   │   │   ├── session_service.py          # Cancellation, state reset & artifact cleanup
│   │   │   └── training_service.py         # Training runner & spawn entrypoint
│   │   └── main.py                         # FastAPI app, dynamic CORS & router setup
│   └── requirements.txt                    # Legacy unpinned requirements
├── dataset/
│   ├── data/telco.csv                      # Telecom churn dataset (7,043 rows)
│   └── data_loading.py                     # Dataset loader
├── models/
│   ├── hyper_tunned_para.ipynb             # Parameter inspection notebook
│   ├── tuned_ensemble_models.pkl           # Generated tuned model bundle
│   └── tuned_models_parameters.pkl         # Generated best parameters
├── reports/                                # Generated report outputs
├── src/
│   ├── cross_validation.py                 # 5-fold StratifiedKFold F1 evaluation
│   ├── ensemble.py                         # Soft voting & stacking classifiers
│   ├── evaluation.py                       # Classification metrics & reports
│   ├── feature_engineering.py              # Encoding & leakage-column drops
│   ├── hyperparameter_tuning.py            # RandomizedSearchCV (5 models)
│   ├── predict.py                          # Inference helper
│   ├── preprocessing.py                    # Missing-value imputation
│   └── train.py                            # 9 baseline model trainers
├── EC2_DEPLOYMENT.md                       # AWS EC2 deployment guide
├── main.py                                 # Standalone ML pipeline & Tee logging
└── requirements.txt                        # Pinned Python 3.11 dependencies
```

---

## Local Setup & Running

```bash
git clone <your-repo-url>
cd customer-churn-engine-backend-migration

python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Variables
| Variable | Required | Default | Description |
|---|---|---|---|
| `ALLOWED_ORIGINS` | No | `""` | Comma-separated CORS origins (e.g. `https://meow.vercel.app`) |
| `PYTHONPATH` | Recommended | `.` | Repo root path when running via `systemd` |

### Start Backend API
```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

### Run Standalone ML Pipeline
```bash
python main.py
```

---

## Known Limitations & Future Improvements

- **Preprocessing Leakage (Known Limitation):** In `main.py`, `preprocessing_data(df)` is currently invoked *before* `train_test_split(...)`. Although `feature_eng(train_df, test_df)` fits encoders strictly on `train_df` after the split and `preprocessing_data()` uses constant `"Unknown"` imputation (no learned statistics), moving preprocessing strictly after the split or inside a Scikit-learn `Pipeline` is cleaner practice.
- **Single-Worker In-Memory State:** Job states (`training_state`, `ensemble_state`) and `session_version` live in process memory, requiring `--workers 1`.
- **Future Improvements:**
  - Encapsulate preprocessing + feature engineering + scaling into a single serializable `ColumnTransformer` / `Pipeline`.
  - Add decision-threshold optimization (e.g., F1/cost-sensitive thresholding) on top of calibrated probabilities.
  - Persist experiment runs and confusion matrices to structured JSON/artifact storage for historical run comparison.

<div align="center">
  <h1>MEOW — Model Evaluation &amp; Optimization Workbench (Backend)</h1>
  <p>
    <strong>FastAPI ML Execution Engine · Isolated Process Orchestration · Real-Time WebSocket Telemetry · Telecom Churn Experimentation</strong>
  </p>
  <p>
    9 Baseline Classifiers · 5-Fold Cross-Validation · 750-Fit RandomizedSearchCV · Soft Voting &amp; Stacking Ensembles · Instant Job Cancellation &amp; Session Reset
  </p>
</div>

---

## Backend Overview

This repository is the **Python / FastAPI backend** for **MEOW (Model Evaluation & Optimization Workbench)**. Rather than acting as a thin CRUD API or a single-model inference wrapper, it is engineered as an **asynchronous ML orchestration and experimentation server** capable of running heavy CPU-bound training and ensemble pipelines safely inside a resource-constrained **2 GB RAM AWS EC2 (`t3.small`)** environment.

### Core Backend Engineering Design
- **Isolated `spawn` Child Processes (`backend/app/services/execution_lock.py`):** Heavy ML workloads (`training_of_models`, `ensemble_model_voting`, `ensemble_model_stacking`) execute in isolated `multiprocessing.get_context("spawn")` child processes rather than inside FastAPI's event loop or daemon threads—allowing **instant `SIGTERM` → `SIGKILL` cancellation** and immediate OS-level RAM reclamation.
- **Mutual Exclusion & Generation Token (`job_execution_lock` + `session_version`):** Prevents concurrent training and ensemble runs from OOM-crashing the server (`HTTP 409 Conflict`), while an incrementing `session_version` counter ensures trailing callbacks from cancelled runs can never overwrite freshly reset state.
- **Live Log Tailing & Reset Broadcast (`backend/app/routers/logs.py`):** Child processes stream stdout/stderr to `logs.txt` via `Tee`, which `WS /ws/logs` tails at `0.3s` intervals and broadcasts `session_reset` events to all connected clients on reset.
- **Idempotent Session Lifecycle (`POST /api/session/close`, `POST /api/reset`):** Accepts empty or `text/plain` bodies from browser `navigator.sendBeacon()` / `fetch(..., { keepalive: true })` on tab close, terminates any active child process, resets in-memory state, and cleans generated `.pkl`/log/report artifacts while preserving source code and raw datasets.

> **Scope Note:** MEOW is an experimentation and evaluation workbench, not a production-grade automated customer retention system.

---

## 1. Backend Execution & Process Lifecycle

```mermaid
sequenceDiagram
    participant Client as Vercel Frontend / Browser
    participant API as FastAPI + Uvicorn (1 Worker)
    participant Lock as execution_lock (Lock + session_version)
    participant Worker as Spawned ML Child Process
    participant Disk as logs.txt & models/*.pkl

    Client->>API: POST /api/training/start (or /api/ensemble/start)
    API->>Lock: acquire(blocking=False)
    alt Job already running
        Lock-->>API: False
        API-->>Client: 409 Conflict
    else Acquired
        Lock->>Worker: spawn Process + Monitor Thread
        API-->>Client: 200 OK (status: running)
        Worker->>Disk: Write logs.txt & models/*.pkl
        API->>Disk: WS /ws/logs tails logs.txt (0.3s)
        API-->>Client: Stream live log lines
    end

    Client->>API: POST /api/session/close (or /api/reset)
    API->>Lock: session_version += 1, terminate() -> kill() -> join()
    API->>Disk: Delete generated logs, models/*.pkl, reports/*
    API-->>Client: WS broadcast session_reset + 200 OK
```

### Why Single-Worker + `spawn` Process Architecture?
- **`--workers 1`:** Job state (`training_state`, `ensemble_state`), `session_version`, and active WebSocket client sets live in process memory; a single Uvicorn worker guarantees every `/status`, `/metrics`, `/ws/logs`, and `/session/close` request sees the exact same state.
- **`spawn` Context:** Avoids forking FastAPI's `asyncio` event loop and open sockets, prevents C++ OpenMP/threading deadlocks in XGBoost/LightGBM/CatBoost, and ensures `kill()` releases 100% of worker RAM back to Ubuntu immediately.

---

## 2. Machine Learning Pipeline

The backend wraps a modular ML experimentation pipeline (`main.py` + `src/`):

```mermaid
flowchart LR
    A[Dataset] --> B[Data Preprocessing]
    B --> C[Train-Test Split]
    C --> D[Baseline Model Training]
    D --> E[Cross-Validation]
    E --> F[Hyperparameter Optimization]
    F --> G[Ensemble Learning]
    G --> H[Model Evaluation]
    H --> I[Interactive Dashboard]
```

- **Data Loading (`dataset/data_loading.py`):** Loads `dataset/data/telco.csv` (`7,043` rows × `50` columns) via `pathlib.Path`.
- **Data Preprocessing (`src/preprocessing.py`):** Constant imputation (`fill_value="Unknown"`) for `Internet Type` and `Offer`.
- **Train-Test Split (`main.py`):** Stratified `80/20` split (`random_state=42`) on `Churn Label` (`5,634` train / `1,409` test).
- **Feature Engineering (`src/feature_engineering.py`):** Fitted strictly on `train_df` and applied to `test_df` (`LabelEncoder`, dropping post-churn leakage/identifier columns, and `OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")`).
- **Feature Scaling (`src/train.py`, `src/cross_validation.py`):** `StandardScaler` applied to `KNN`, `Logistic Regression`, and `SVM`, fitted inside each CV fold during cross-validation.

> **Known Limitation — Preprocessing Leakage:** In `main.py`, `preprocessing_data(df)` is currently invoked prior to `train_test_split(...)`. Although `preprocessing_data()` uses constant `"Unknown"` imputation (no learned dataset statistics) and `feature_eng(train_df, test_df)` fits encoders strictly after the split, encapsulating all preprocessing and encoding inside a fold-level `scikit-learn` `Pipeline` / `ColumnTransformer` is planned as a core improvement.

---

## 3. Baseline Models & Hyperparameter Optimization

### 9 Baseline Algorithms (`src/train.py`)
1. **Logistic Regression** (scaled)
2. **K-Nearest Neighbors (KNN)** (`n_neighbors=5`, scaled)
3. **Decision Tree** (unscaled)
4. **Random Forest** (`n_estimators=100`, unscaled)
5. **Support Vector Machine (SVM)** (RBF kernel, `probability=True`, scaled)
6. **Naive Bayes** (`GaussianNB`, unscaled)
7. **XGBoost** (`n_estimators=200`, `learning_rate=0.05`, `max_depth=5`)
8. **CatBoost** (`iterations=200`, `learning_rate=0.05`, `depth=6`)
9. **LightGBM** (`n_estimators=200`, `learning_rate=0.05`, `max_depth=-1`)

Baseline benchmarking establishes an empirical performance floor across diverse inductive biases before investing compute in hyperparameter search or ensembling.

### Hyperparameter Optimization (`src/hyperparameter_tuning.py`)

| Parameter | Configuration |
| --- | --- |
| **Search Strategy** | `RandomizedSearchCV` |
| **Cross-Validation** | 5-Fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| **Candidates per Model** | 30 randomized candidates |
| **Models Selected** | 5 models (`XGBoost`, `CatBoost`, `LightGBM`, `Random Forest`, `Logistic Regression`) |
| **Refitting Metric** | Average Precision (`average_precision` / PR-AUC) |
| **Total Model Fits** | `5 models × 30 candidates × 5 folds = 750 fits` |

Refitting on **Average Precision** prioritizes ranking quality on the minority churn class (`Class 1`) rather than raw accuracy, which can be dominated by the majority non-churn class.

---

## 4. Verified Experimentation Results

### Baseline Performance (Holdout Test Set: 1,409 Samples)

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

### Tuned Model Results (`RandomizedSearchCV` Refit on Average Precision)

| Model | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| XGBoost | 70.55% | 91.27% | 79.09% |
| CatBoost | 70.07% | 91.30% | 78.92% |
| LightGBM | 70.07% | 91.16% | 78.63% |
| Random Forest | 68.15% | 89.99% | 76.10% |
| Logistic Regression | 69.58% | 90.38% | 77.31% |

- **Best Cross-Validation Average Precision:** **CatBoost — `79.53%`**

> **Baseline vs. Tuned Observations:** Tuning does **not** automatically improve every metric. Random Forest (`65.96%` → `68.15%`) and Logistic Regression (`69.38%` → `69.58%`) improved in F1, whereas default-parameter gradient boosters achieved slightly higher single-threshold F1 (`71.73%`, `70.98%`, `71.33%`) than their `average_precision`-refitted counterparts (`70.55%`, `70.07%`, `70.07%`).

---

## 5. Ensemble Learning & Evaluation Methodology

### Soft Voting Classifier (`src/ensemble.py`)
Combines tuned **XGBoost**, **CatBoost**, and **LightGBM** by averaging `predict_proba` outputs (`np.mean(model_probabilities, axis=0)`) with a `0.5` classification threshold:

| Metric | Score |
|---|---:|
| **Accuracy** | 85.24% |
| **Precision** | 75.62% |
| **Recall** | 65.51% |
| **F1-score** | 70.20% |
| **ROC-AUC** | 91.35% |
| **PR-AUC** | 79.06% |

### Stacking Classifier (`src/ensemble.py`)
- **Base Learners:** `XGBoost`, `KNN`, `Logistic Regression`, `Random Forest`
- **Meta-Learner:** `LogisticRegression(max_iter=5000)`
- **Configuration:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `stack_method="predict_proba"`, `passthrough=False`
- **Mechanism:** Generates out-of-fold probability predictions from each base learner so the meta-learner learns optimal combination weights across tree, linear, and nearest-neighbor families without target leakage.

### Evaluation Metrics & Dataset Split
Because the holdout test set (`1,409` samples) is imbalanced—**`1,035` non-churn (`Class 0`, `73.46%`)** vs. **`374` churn (`Class 1`, `26.54%`)**—the backend computes **Accuracy**, **Precision**, **Recall**, **F1-score**, **ROC-AUC**, **PR-AUC (Average Precision)**, **Confusion Matrix**, and **Classification Report** (`src/evaluation.py`, `src/ensemble.py`), and serializes NumPy outputs to JSON via `ensemble_service.py`.

---

## 6. API & WebSocket Reference

| Protocol / Method | Route | Behavior & Status Codes |
| --- | --- | --- |
| `GET` | `/api/health` | `200` — Health check (`{"status": "healthy", "message": "Customer Churn API is running!"}`) |
| `POST` | `/api/training/start` | `200` — Spawns training + tuning process; `409` if training or ensemble is already running |
| `GET` | `/api/training/status` | `200` — `{"status": "idle" \| "running" \| "completed" \| "failed", "result": ..., "error": ...}` |
| `GET` | `/api/ensemble/artifacts` | `200` — `{"present": bool, "path": "models/tuned_ensemble_models.pkl"}` |
| `POST` | `/api/ensemble/start` | `200` — Spawns Soft Voting + Stacking process; `409` if model artifact is missing or a job is running |
| `GET` | `/api/ensemble/status` | `200` — `{"status": "idle" \| "running" \| "completed" \| "failed", "result": ..., "error": ...}` |
| `GET` | `/api/metrics` | `200` — Returns `soft_voting` and `stacking` metrics once completed; `409` if `idle`, `running`, or `failed` |
| `GET` | `/api/logs?limit=100` | `200` — Returns latest `1`–`1000` lines from `logs.txt` |
| `WS` | `/ws/logs` | Streams appended `logs.txt` lines (`0.3s` poll) and broadcasts `{"type": "session_reset", "status": "closed", ...}` on reset |
| `POST` | `/api/session/close` | `200` — Idempotent; kills active process (`SIGTERM` → `SIGKILL`), resets state to `idle`, deletes generated artifacts, notifies WS clients |
| `POST` | `/api/reset` | `200` — Alias for `POST /api/session/close` |

---

## 7. Technology Stack & Deployment Architecture

| Layer | Technologies |
| --- | --- |
| **API & ASGI** | Python 3.11, FastAPI (`0.115.0`), Uvicorn (`0.30.6`), Pydantic (`2.14.3`) |
| **ML & Data** | Scikit-learn (`1.5.2`), XGBoost (`3.2.0`), CatBoost (`1.2.10`), LightGBM (`4.6.0`), Pandas (`2.2.3`), NumPy (`1.26.4`), SciPy (`1.11.4`), Joblib (`1.4.2`) |
| **Communication** | REST (HTTP/HTTPS), WebSockets (`ws://` / `wss://`) |
| **Infrastructure** | AWS EC2 `t3.small` (Ubuntu, `2 GB` RAM + `2 GB` swap, `16 GB gp3`), Caddy + Let's Encrypt SSL, `systemd`, Vercel (Frontend) |

```mermaid
flowchart TB
    User["Browser Client"] -->|HTTPS / REST| Vercel["Vercel (React + Vite Frontend)"]
    User -->|HTTPS REST + WSS WebSockets| Caddy["Caddy Reverse Proxy (Let's Encrypt SSL)"]
    subgraph EC2["AWS EC2 t3.small (Ubuntu)"]
        Caddy -->|Reverse Proxy 127.0.0.1:8000| Uvicorn["FastAPI + Uvicorn (--workers 1, systemd)"]
        Uvicorn -->|multiprocessing spawn| ML["Isolated ML Child Process (XGBoost / CatBoost / LightGBM / Sklearn)"]
    end
```

See [`EC2_DEPLOYMENT.md`](EC2_DEPLOYMENT.md) for the full Ubuntu setup, swap creation, and `systemd` unit configuration.

---

## 8. Backend Repository Structure

```text
customer-churn-engine-backend-migration/
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   └── config.py                  # BASE_DIR, MODEL_DIR, LOG_FILE, API metadata
│   │   ├── routers/
│   │   │   ├── ensemble.py                # /api/ensemble/*
│   │   │   ├── logs.py                    # /api/logs & /ws/logs + reset broadcast
│   │   │   ├── metrics.py                 # /api/metrics
│   │   │   ├── session.py                 # /api/session/close & /api/reset
│   │   │   └── training.py                # /api/training/*
│   │   ├── schemas/
│   │   │   └── request.py                 # Pydantic schemas
│   │   ├── services/
│   │   │   ├── ensemble_job_manager.py    # Ensemble state & process launcher
│   │   │   ├── ensemble_service.py        # Ensemble runner & spawn entrypoint
│   │   │   ├── execution_lock.py          # Shared lock, session_version, spawn & kill
│   │   │   ├── job_manager.py             # Training state & process launcher
│   │   │   ├── log_service.py             # Tail reader for logs.txt
│   │   │   ├── session_service.py         # Process cancellation, state reset & cleanup
│   │   │   └── training_service.py        # Training runner & spawn entrypoint
│   │   └── main.py                        # FastAPI app, dynamic CORS & router wiring
│   └── requirements.txt                   # Legacy unpinned requirements (use root)
├── dataset/
│   ├── data/telco.csv                     # Telecom churn dataset (7,043 rows, 50 columns)
│   └── data_loading.py                    # CSV loader
├── models/
│   ├── hyper_tunned_para.ipynb            # Parameter inspection notebook
│   ├── tuned_ensemble_models.pkl          # Generated tuned model bundle
│   └── tuned_models_parameters.pkl        # Generated best hyperparameters
├── reports/                               # Generated report outputs
├── src/
│   ├── cross_validation.py                # 5-fold StratifiedKFold F1 evaluation
│   ├── ensemble.py                        # Soft voting & stacking classifiers
│   ├── evaluation.py                      # Classification metrics & reports
│   ├── feature_engineering.py             # Encoding & leakage-column drops
│   ├── hyperparameter_tuning.py           # RandomizedSearchCV (5 models)
│   ├── predict.py                         # Inference helper
│   ├── preprocessing.py                   # Missing-value imputation
│   └── train.py                           # 9 baseline model trainers
├── EC2_DEPLOYMENT.md                      # AWS EC2 deployment guide
├── main.py                                # Standalone ML pipeline & Tee logging
└── requirements.txt                       # Pinned Python 3.11 dependencies
```

---

## Installation & Setup

### Prerequisites
- **Python 3.11** (required for binary compatibility with `scikit-learn==1.5.2` pickled artifacts)

### 1. Install Dependencies

```bash
git clone <your-repo-url>
cd customer-churn-engine-backend-migration

python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `ALLOWED_ORIGINS` | No | `""` | Comma-separated CORS origins (e.g. `https://my-app.vercel.app,https://customdomain.com`). Whitespace and trailing slashes are stripped automatically. |
| `PYTHONPATH` | Recommended | `.` | Set to the repository root when running via `systemd` or outside the root directory. |

### 3. Run the FastAPI Server

Run from the **repository root** with `--workers 1`:

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run Standalone ML Pipeline (CLI)

```bash
python main.py
```

---

## Future Improvements

- **Strict Pipeline Isolation for Preprocessing:** Encapsulate imputation, encoding, and scaling strictly inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects fit only on training folds.
- **Threshold Optimization & Calibration:** Add precision-recall threshold tuning and probability calibration curves (e.g., Platt scaling / isotonic regression) for cost-sensitive churn decisions.
- **Experiment History Persistence:** Save structured JSON summaries and confusion matrices per run for historical experiment comparison.
- **Dedicated Inference Endpoint:** Add a single-customer / batch prediction endpoint once experimentation workflows are finalized.

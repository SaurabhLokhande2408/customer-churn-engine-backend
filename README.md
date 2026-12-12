# Customer Churn Prediction Engine (Backend)

A FastAPI-powered Machine Learning backend for telecom customer churn prediction, model benchmarking, hyperparameter tuning, and ensemble evaluation. Designed to run as a single-worker ASGI service with isolated, cancellable child-process ML execution, real-time WebSocket log streaming, and full session lifecycle reset.

---

## Key Features

- **End-to-End ML Pipeline (`src/` + `main.py`):**
  - Leakage-free `80/20` stratified train/test split before feature engineering.
  - Trains and cross-validates **9 baseline classifiers** (KNN, Logistic Regression, Decision Tree, Random Forest, SVM, Naive Bayes, XGBoost, CatBoost, LightGBM).
  - Performs 5-fold `RandomizedSearchCV` (`n_iter=30`, optimizing `average_precision` and `roc_auc`) on **5 priority models** (XGBoost, CatBoost, LightGBM, Random Forest, Logistic Regression).
  - Builds and evaluates **Soft Voting** (XGBoost + CatBoost + LightGBM) and **Stacking** (XGBoost + KNN + Logistic Regression + Random Forest with Logistic Regression meta-learner) ensembles.
- **Cancellable Child-Process Execution (`multiprocessing` `spawn`):**
  - Heavy training and ensemble jobs run in an isolated spawned child process protected by a shared mutual-exclusion lock (`job_execution_lock`) and generation token (`session_version`).
  - Supports instant termination (`SIGTERM` → 2.5s grace → `SIGKILL`) to immediately stop CPU-intensive fits and release RAM.
- **Real-Time Log Streaming (`WS /ws/logs` & `GET /api/logs`):**
  - Child processes stream stdout/stderr to `logs.txt`, which is tailed over WebSocket (at `0.3s` intervals) and via REST.
- **Session Reset & Artifact Cleanup (`POST /api/session/close`, `POST /api/reset`):**
  - Idempotent, `navigator.sendBeacon()` / `fetch(..., { keepalive: true })`-compatible endpoint that terminates any active job, resets in-memory state, deletes generated `.pkl`/log/report artifacts (preserving source code and `dataset/data/telco.csv`), and notifies connected WebSocket clients.
- **Dynamic CORS:**
  - Supports local development (`localhost:3000`, `localhost:5173`) out of the box plus comma-separated production origins via `ALLOWED_ORIGINS`.

---

## Project Structure

```text
customer-churn-engine-backend-migration/
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   └── config.py               # BASE_DIR, MODEL_DIR, LOG_FILE, API metadata
│   │   ├── routers/
│   │   │   ├── ensemble.py             # /api/ensemble/* endpoints
│   │   │   ├── logs.py                 # /api/logs & /ws/logs WebSocket + reset broadcast
│   │   │   ├── metrics.py              # /api/metrics endpoint
│   │   │   ├── session.py              # /api/session/close & /api/reset endpoints
│   │   │   └── training.py             # /api/training/* endpoints
│   │   ├── schemas/
│   │   │   └── request.py              # Pydantic request schemas
│   │   ├── services/
│   │   │   ├── ensemble_job_manager.py # Ensemble job state & process launcher
│   │   │   ├── ensemble_service.py     # Soft voting & stacking runner + process entrypoint
│   │   │   ├── execution_lock.py       # Shared lock, session_version, spawn & cancel logic
│   │   │   ├── job_manager.py          # Training job state & process launcher
│   │   │   ├── log_service.py          # Tail reader for logs.txt
│   │   │   ├── session_service.py      # Job cancellation, state reset & artifact cleanup
│   │   │   └── training_service.py     # Training runner + process entrypoint
│   │   └── main.py                     # FastAPI app, CORS middleware & router registration
│   └── requirements.txt                # Legacy unpinned requirements (use root requirements.txt)
├── dataset/
│   ├── data/
│   │   └── telco.csv                   # Telecom churn dataset (7,043 rows, 50 columns)
│   └── data_loading.py                 # CSV loader using pathlib
├── models/
│   ├── hyper_tunned_para.ipynb         # Notebook for inspecting tuned parameters
│   ├── tuned_ensemble_models.pkl       # Serialized tuned models (generated at runtime)
│   └── tuned_models_parameters.pkl     # Serialized best hyperparameters (generated at runtime)
├── reports/                            # Evaluation report output directory
├── src/
│   ├── cross_validation.py             # 5-fold StratifiedKFold F1 evaluation
│   ├── ensemble.py                     # soft_voting() and stacking_ensemble()
│   ├── evaluation.py                   # Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
│   ├── feature_engineering.py          # Label encoding, column drops, OneHotEncoder
│   ├── hyperparameter_tuning.py        # RandomizedSearchCV grids for 5 models
│   ├── predict.py                      # Prediction & probability helper
│   ├── preprocessing.py                # Constant imputation for Internet Type & Offer
│   └── train.py                        # Training functions for 9 classifiers
├── EC2_DEPLOYMENT.md                   # AWS EC2 (t3.small / Ubuntu 22.04+ / systemd) guide
├── main.py                             # Standalone ML pipeline & Tee logging utilities
└── requirements.txt                    # Pinned Python 3.11 dependencies
```

---

## API Reference

### Health
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Returns `{"status": "healthy", "message": "Customer Churn API is running!"}` |

### Training
| Method | Path | Description |
|---|---|---|
| `POST` | `/api/training/start` | Starts full model training + hyperparameter tuning in a spawned child process. Returns `409` if a training or ensemble job is already running. |
| `GET` | `/api/training/status` | Returns `{"status": "idle" \| "running" \| "completed" \| "failed", "result": ..., "error": ...}` |

### Ensemble & Metrics
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/ensemble/artifacts` | Checks whether `models/tuned_ensemble_models.pkl` exists (`{"present": bool, "path": "..."}`). |
| `POST` | `/api/ensemble/start` | Runs soft voting + stacking evaluation in a spawned child process. Returns `409` if the model artifact is missing or another job is running. |
| `GET` | `/api/ensemble/status` | Returns `{"status": "idle" \| "running" \| "completed" \| "failed", "result": ..., "error": ...}` |
| `GET` | `/api/metrics` | Returns serialized `soft_voting` and `stacking` metrics once ensemble evaluation completes (`409` otherwise). |

### Logs
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/logs?limit=100` | Returns the most recent `limit` (`1`–`1000`) lines from `logs.txt`. |
| `WS` | `/ws/logs` | Streams new `logs.txt` lines in real time and broadcasts `{"type": "session_reset", "status": "closed", ...}` on session reset. |

### Session Lifecycle
| Method | Path | Description |
|---|---|---|
| `POST` | `/api/session/close` | Terminates any active training/ensemble process, resets all in-memory state to `idle`, deletes generated `.pkl`/log/report artifacts, and notifies `/ws/logs` clients. Idempotent (`200 OK`); accepts empty/`text/plain` bodies for `sendBeacon` and `fetch(..., { keepalive: true })`. |
| `POST` | `/api/reset` | Alias for `POST /api/session/close`. |

---

## Local Setup & Running

### Prerequisites
- **Python 3.11** (required for binary compatibility with serialized `scikit-learn==1.5.2` artifacts).

### Installation
```bash
git clone <your-repo-url>
cd customer-churn-engine-backend-migration

python3.11 -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### Start the FastAPI Server
Run from the **repository root** with `--workers 1` (required because job state and process handles live in process memory, and `main.py` resolves `models/` and `logs.txt` relative to the working directory):

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Interactive API docs are available at `http://localhost:8000/docs`.

### Run the ML Pipeline Standalone (CLI)
```bash
python main.py
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `ALLOWED_ORIGINS` | No | `""` | Comma-separated list of extra CORS origins (e.g. `https://my-app.vercel.app,https://example.com`). Whitespace and trailing slashes are stripped automatically. |
| `PYTHONPATH` | Recommended | `.` | Set to the repository root when running via `systemd` or outside the root directory. |

---

## Production Deployment (AWS EC2 + Vercel)

See [`EC2_DEPLOYMENT.md`](EC2_DEPLOYMENT.md) for the full AWS EC2 (`ap-south-1`, `t3.small` `x86_64`, `16 GB gp3`, `2 GB` swap) setup, `systemd` unit file, and HTTPS/WSS reverse-proxy requirements.

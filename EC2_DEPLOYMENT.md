# AWS EC2 Deployment Requirements & Suggestions (`ap-south-1` Mumbai)

This document summarizes the minimum EC2 infrastructure, OS/runtime setup, and deployment blockers identified from a read-only audit of the repository for pairing with a Vercel HTTPS frontend.

---

## 1. Minimum Viable EC2 Instance & Storage

| Component | Recommendation | Rationale |
|---|---|---|
| **Region** | `ap-south-1` (Mumbai) | Target region |
| **Instance Type** | **`t3.small`** (2 vCPU, 2 GB RAM, `x86_64`) | Minimum viable instance; `t3.micro` (1 GB) will OOM during `/api/training/start` or `/api/ensemble/start` |
| **Architecture** | **`x86_64`** (avoid `t4g.*` ARM64) | `catboost==1.2.10` has no PyPI `linux/aarch64` wheel and falls back to failing/heavy C++ source builds |
| **OS** | Ubuntu 22.04 LTS or 24.04 LTS (`x86_64`) | Standard LTS support |
| **Python** | **Python 3.11** | Matches local environment used to serialize `models/*.pkl` (`scikit-learn==1.5.2`) |
| **EBS Volume** | **16 GB `gp3`** | Covers OS (~4 GB) + Python 3.11 & ML wheels (~2 GB) + repo/models (~45 MB) + 2 GB swap + logs |
| **Swap** | **2 GB `/swapfile`** | Buffers transient RAM spikes from `n_jobs=-1` `loky` worker processes |

### Measured & Estimated Memory Profile
- **Idle FastAPI (imports only):** ~57 MB RSS
- **After loading `models/tuned_ensemble_models.pkl` (41.8 MB):** ~327 MB RSS
- **Peak `/api/ensemble/start`:** ~600–900 MB (`StackingClassifier` with 5-fold CV, `n_jobs=-1`)
- **Peak `/api/training/start`:** ~1.0–1.4 GB (9 baseline models + 5 × 30-iter 5-fold `RandomizedSearchCV`, `n_jobs=-1`)

---

## 2. Ubuntu Server Setup Checklist

### A. Create 2 GB Swap
```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### B. Install Python 3.11 & Dependencies
```bash
sudo apt update && sudo apt install -y software-properties-common git nginx
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update && sudo apt install -y python3.11 python3.11-venv python3.11-dev

cd /opt
git clone <your-repo-url> customer-churn-engine-backend-migration
cd customer-churn-engine-backend-migration

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. `systemd` Service Configuration

`WorkingDirectory` **must** be the repository root because `main.py` reads/writes `logs.txt` and `models/*.pkl` via relative paths. `--workers 1` is **mandatory** because job states (`training_state`, `ensemble_state`) are stored in process-local memory.

Create `/etc/systemd/system/churn-api.service`:

```ini
[Unit]
Description=Customer Churn Prediction FastAPI Service
After=network.target

[Service]
User=ubuntu
Group=ubuntu
WorkingDirectory=/opt/customer-churn-engine-backend-migration
Environment="PYTHONPATH=/opt/customer-churn-engine-backend-migration"
ExecStart=/opt/customer-churn-engine-backend-migration/.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now churn-api
sudo systemctl status churn-api
```

---

## 4. Known Blockers & Required Pre-Production Fixes

1. **CORS Blocks Vercel (`backend/app/main.py`):**
   - `origins` currently only allows `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`, and `http://127.0.0.1:3000`.
   - **Action:** Add your `https://<your-app>.vercel.app` (and custom domain) to `origins`, or load it from an environment variable.
2. **HTTPS & `WSS` Required for Vercel (`WS /ws/logs`):**
   - A Vercel `https://` page cannot connect to `http://` or `ws://` (mixed-content blocked by browsers).
   - **Action:** Put Nginx + TLS (Let's Encrypt Certbot with a domain, or Cloudflare Origin Cert) in front of `127.0.0.1:8000`, with WebSocket upgrade headers (`Upgrade`, `Connection "upgrade"`, and `proxy_read_timeout 3600s;`) for `/ws/logs`.
3. **Aggressive WebSocket Polling (`backend/app/routers/logs.py`):**
   - `await asyncio.sleep(0.005)` polls `logs.txt` 200 times/sec per connected client.
   - **Action:** Increase to `0.25`–`0.5` seconds to reduce unnecessary CPU/disk I/O on `t3.small`.
4. **Concurrent Training & Ensemble Jobs Not Mutually Blocked:**
   - `job_manager.py` and `ensemble_job_manager.py` use separate locks, so `/api/training/start` and `/api/ensemble/start` can run simultaneously, risking OOM and `tuned_ensemble_models.pkl` read/write races.
   - **Action:** Guard both endpoints with a shared lock or mutual state check before allowing concurrent execution.
5. **`sys.stdout` / `sys.stderr` File Handle Leak (`main.py`):**
   - `start_logging()` opens `logs.txt` without closing it and wraps `sys.stdout`/`sys.stderr` globally on every training run.
   - **Action:** Close the file handle in a `finally` block or switch to Python's `logging` module with `RotatingFileHandler`.
6. **CPU Burst Credits:**
   - `/api/training/start` runs ~750 CV fits with `n_jobs=-1` (~5–12 min on 2 vCPUs). Repeated back-to-back runs will drain `t3.small` CPU credits; avoid triggering training repeatedly in a loop or enable `T3 Unlimited` if needed.

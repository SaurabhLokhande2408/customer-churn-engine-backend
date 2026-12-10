
from pathlib import Path
# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]
# ML artifacts and logs
MODEL_DIR = BASE_DIR / "models"
LOG_FILE = BASE_DIR / "logs.txt"
# API settings
API_TITLE = "Customer Churn Prediction API"
API_VERSION = "1.0.0"

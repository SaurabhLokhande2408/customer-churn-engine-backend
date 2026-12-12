from pathlib import Path
from backend.app.core.config import BASE_DIR, LOG_FILE, MODEL_DIR
from backend.app.services.ensemble_job_manager import reset_ensemble_state
from backend.app.services.execution_lock import cancel_active_job
from backend.app.services.job_manager import reset_training_state

GENERATED_MODEL_EXTENSIONS = {".pkl", ".joblib", ".cbm", ".json"}
GENERATED_REPORT_EXTENSIONS = {".txt", ".csv", ".json", ".png"}


def _safe_unlink(path: Path, deleted_files: list[str]):
    if path.is_file():
        path.unlink()
        try:
            deleted_files.append(path.relative_to(BASE_DIR).as_posix())
        except ValueError:
            deleted_files.append(path.as_posix())


def _clean_generated_artifacts() -> list[str]:
    deleted_files: list[str] = []

    # 1. Runtime log file
    _safe_unlink(LOG_FILE, deleted_files)

    # 2. Generated model artifacts (preserve source files like .ipynb)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for item in MODEL_DIR.rglob("*"):
        if item.is_file() and item.suffix.lower() in GENERATED_MODEL_EXTENSIONS:
            _safe_unlink(item, deleted_files)

    ensemble_subdir = MODEL_DIR / "ensemble"
    if ensemble_subdir.is_dir():
        try:
            ensemble_subdir.rmdir()
        except OSError:
            pass

    # 3. Generated reports (preserve directory)
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for item in reports_dir.rglob("*"):
        if item.is_file() and item.suffix.lower() in GENERATED_REPORT_EXTENSIONS:
            _safe_unlink(item, deleted_files)

    return deleted_files


def close_and_reset_session() -> dict:
    """
    Terminates any running training/ensemble process, resets all in-memory
    state, and removes generated artifacts while preserving source & dataset files.
    """
    cancelled = cancel_active_job()
    reset_training_state()
    reset_ensemble_state()
    deleted_files = _clean_generated_artifacts()

    return {
        "status": "closed",
        "cancelled_running_job": cancelled,
        "deleted_files": deleted_files,
        "message": "Session closed and backend restored to initial state.",
    }

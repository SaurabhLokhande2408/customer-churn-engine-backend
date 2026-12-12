
from fastapi import APIRouter, HTTPException
from backend.app.core.config import MODEL_DIR
from backend.app.services.ensemble_job_manager import (
    start_ensemble,
    get_ensemble_status
)

ENSEMBLE_ARTIFACT = MODEL_DIR / "tuned_ensemble_models.pkl"
ENSEMBLE_ARTIFACT_DISPLAY_PATH = "models/tuned_ensemble_models.pkl"

router = APIRouter(
    prefix="/api/ensemble",
    tags=["Ensemble"]
)

@router.get("/artifacts")
def ensemble_artifact_status_endpoint():
    return {
        "present": ENSEMBLE_ARTIFACT.is_file(),
        "path": ENSEMBLE_ARTIFACT_DISPLAY_PATH
    }

@router.post("/start")
def start_ensemble_endpoint():
    if not ENSEMBLE_ARTIFACT.is_file():
        raise HTTPException(
            status_code=409,
            detail=(
                f"Required training artifact is missing: "
                f"{ENSEMBLE_ARTIFACT_DISPLAY_PATH}. Run the training pipeline first."
            )
        )

    started = start_ensemble()
    if not started:
        raise HTTPException(
            status_code=409,
            detail="Another training or ensemble job is currently running. Please wait until it finishes."
        )
    return {
        "message": "Ensemble execution started successfully",
        "status": "running"
    }
@router.get("/status")
def ensemble_status_endpoint():
    return get_ensemble_status()

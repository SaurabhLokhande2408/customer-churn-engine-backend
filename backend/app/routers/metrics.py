
from fastapi import APIRouter, HTTPException
from backend.app.services.ensemble_job_manager import (
    get_ensemble_status
)
router = APIRouter(
    prefix="/api/metrics",
    tags=["Metrics"]
)
@router.get("")
def get_metrics():
    ensemble_status = get_ensemble_status()
    if ensemble_status["status"] == "idle":
        raise HTTPException(
            status_code=409,
            detail="Metrics are not available. Run ensemble evaluation first."
        )
    if ensemble_status["status"] == "running":
        raise HTTPException(
            status_code=409,
            detail="Ensemble evaluation is still running."
        )
    if ensemble_status["status"] == "failed":
        raise HTTPException(
            status_code=409,
            detail="Ensemble evaluation failed. Check the ensemble status and logs."
        )
    return {
        "status": "success",
        "metrics": ensemble_status["result"]
    }

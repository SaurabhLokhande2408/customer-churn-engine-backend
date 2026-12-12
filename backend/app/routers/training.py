from fastapi import APIRouter, HTTPException
from backend.app.services.job_manager import (
    start_training,
    get_training_status
)

router = APIRouter(
    prefix="/api/training",
    tags=["Training"]
)

@router.post("/start")
def start_training_endpoint():
    started = start_training()
    if not started:
        raise HTTPException(
            status_code=409,
            detail="Another training or ensemble job is currently running. Please wait until it finishes."
        )
    return {
        "message": "Training started successfully",
        "status": "running"
    }
@router.get("/status")
def training_status_endpoint():

    return get_training_status()

import asyncio
from fastapi import APIRouter
from backend.app.routers.logs import broadcast_session_reset
from backend.app.services.session_service import close_and_reset_session

router = APIRouter(tags=["Session"])


@router.post("/api/session/close")
@router.post("/api/reset")
async def close_session_endpoint():
    """
    Cancels any running ML job, resets in-memory state, cleans generated
    artifacts, and notifies connected WebSocket log subscribers.
    Accepts empty or text/plain bodies for sendBeacon / keepalive compatibility.
    """
    result = await asyncio.to_thread(close_and_reset_session)
    await broadcast_session_reset(
        {
            "type": "session_reset",
            "status": result["status"],
            "cancelled_running_job": result["cancelled_running_job"],
            "message": result["message"],
        }
    )
    return result

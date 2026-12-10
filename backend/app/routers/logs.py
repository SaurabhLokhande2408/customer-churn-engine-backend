
import asyncio

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from backend.app.services.log_service import (
    LOG_FILE,
    get_recent_logs
)

router = APIRouter(tags=["Logs"])

@router.get("/api/logs")
def read_logs(limit: int = Query(default=100, ge=1, le=1000)):
    """
    Returns recent ML logs.
    """
    return get_recent_logs(limit)

@router.websocket("/ws/logs")
async def stream_logs(websocket: WebSocket):
    """
    Streams new lines from logs.txt over WebSocket.
    """
    await websocket.accept()
    try:
        # Send the latest existing logs first
        recent = get_recent_logs(100)
        if recent["logs"]:
            await websocket.send_text("\n".join(recent["logs"]))
        # Start watching for new log output
        position = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
        while True:
            if LOG_FILE.exists():
                current_size = LOG_FILE.stat().st_size
                # Handle log file truncation or replacement
                if current_size < position:
                    position = 0
                with LOG_FILE.open(
                    "r",
                    encoding="utf-8",
                    errors="replace"
                ) as file:
                    file.seek(position)
                    new_content = file.read()
                    position = file.tell()
                if new_content:
                    await websocket.send_text(new_content)
            await asyncio.sleep(0.005)
    except WebSocketDisconnect:
        pass

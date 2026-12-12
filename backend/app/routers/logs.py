
import asyncio
import json

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from backend.app.services.execution_lock import get_session_version
from backend.app.services.log_service import (
    LOG_FILE,
    get_recent_logs
)

router = APIRouter(tags=["Logs"])

_active_websockets: set[WebSocket] = set()
_ws_lock = asyncio.Lock()


async def broadcast_session_reset(payload: dict):
    """
    Notifies all connected /ws/logs clients that the session was reset.
    """
    message = json.dumps(payload)
    async with _ws_lock:
        clients = list(_active_websockets)

    for ws in clients:
        try:
            await ws.send_text(message)
        except Exception:
            async with _ws_lock:
                _active_websockets.discard(ws)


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
    async with _ws_lock:
        _active_websockets.add(websocket)

    try:
        # Send the latest existing logs first
        recent = get_recent_logs(100)
        if recent["logs"]:
            await websocket.send_text("\n".join(recent["logs"]))
        # Start watching for new log output
        position = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
        last_version = get_session_version()
        while True:
            current_version = get_session_version()
            if current_version != last_version:
                last_version = current_version
                position = 0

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
            await asyncio.sleep(0.3)
    except WebSocketDisconnect:
        pass
    finally:
        async with _ws_lock:
            _active_websockets.discard(websocket)

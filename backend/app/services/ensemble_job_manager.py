from threading import Lock
from backend.app.services.ensemble_service import run_ensemble_process
from backend.app.services.execution_lock import (
    get_session_version,
    launch_cancellable_job,
)

ensemble_state = {
    "status": "idle",
    "result": None,
    "error": None
}
ensemble_lock = Lock()


def _on_ensemble_complete(result, run_version: int):
    with ensemble_lock:
        if run_version != get_session_version():
            return
        ensemble_state["status"] = "completed"
        ensemble_state["result"] = result
        ensemble_state["error"] = None


def _on_ensemble_error(error_msg: str, run_version: int):
    with ensemble_lock:
        if run_version != get_session_version():
            return
        ensemble_state["status"] = "failed"
        ensemble_state["error"] = str(error_msg)


def start_ensemble():
    """
    Starts ensemble evaluation in a cancellable child process if no job is running.
    """
    with ensemble_lock:
        if ensemble_state["status"] == "running":
            return False
        ensemble_state["status"] = "running"
        ensemble_state["result"] = None
        ensemble_state["error"] = None

    try:
        started = launch_cancellable_job(
            job_type="ensemble",
            target_fn=run_ensemble_process,
            on_complete=_on_ensemble_complete,
            on_error=_on_ensemble_error,
        )
    except Exception:
        with ensemble_lock:
            ensemble_state["status"] = "idle"
            ensemble_state["result"] = None
            ensemble_state["error"] = None
        raise

    if not started:
        with ensemble_lock:
            if ensemble_state["status"] == "running":
                ensemble_state["status"] = "idle"
        return False

    return True


def get_ensemble_status():
    with ensemble_lock:
        return ensemble_state.copy()


def reset_ensemble_state():
    """
    Resets ensemble state back to startup defaults.
    """
    with ensemble_lock:
        ensemble_state["status"] = "idle"
        ensemble_state["result"] = None
        ensemble_state["error"] = None

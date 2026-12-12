from threading import Lock
from backend.app.services.execution_lock import (
    get_session_version,
    launch_cancellable_job,
)
from backend.app.services.training_service import run_training_process

# Stores the current training job information
training_state = {
    "status": "idle",
    "result": None,
    "error": None
}
# Prevents multiple threads from modifying state simultaneously
state_lock = Lock()


def _on_training_complete(result, run_version: int):
    with state_lock:
        if run_version != get_session_version():
            return
        training_state["status"] = "completed"
        training_state["result"] = str(result) if result is not None else None
        training_state["error"] = None


def _on_training_error(error_msg: str, run_version: int):
    with state_lock:
        if run_version != get_session_version():
            return
        training_state["status"] = "failed"
        training_state["error"] = str(error_msg)


def start_training():
    """
    Starts training in a cancellable child process if no training or ensemble job is running.
    """
    with state_lock:
        if training_state["status"] == "running":
            return False
        training_state["status"] = "running"
        training_state["result"] = None
        training_state["error"] = None

    try:
        started = launch_cancellable_job(
            job_type="training",
            target_fn=run_training_process,
            on_complete=_on_training_complete,
            on_error=_on_training_error,
        )
    except Exception:
        with state_lock:
            training_state["status"] = "idle"
            training_state["result"] = None
            training_state["error"] = None
        raise

    if not started:
        with state_lock:
            if training_state["status"] == "running":
                training_state["status"] = "idle"
        return False

    return True


def get_training_status():
    """
    Returns the current training status.
    """
    with state_lock:
        return training_state.copy()


def reset_training_state():
    """
    Resets training state back to startup defaults.
    """
    with state_lock:
        training_state["status"] = "idle"
        training_state["result"] = None
        training_state["error"] = None

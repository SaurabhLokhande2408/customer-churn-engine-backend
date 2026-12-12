from threading import Thread, Lock
from backend.app.services.execution_lock import job_execution_lock
from backend.app.services.training_service import run_training
# Stores the current training job information
training_state = {
    "status": "idle",
    "result": None,
    "error": None
}
# Prevents multiple threads from modifying state simultaneously
state_lock = Lock()
def _training_worker():
    """
    Executes training in a separate thread.
    """
    try:
        with state_lock:
            training_state["status"] = "running"
        result = run_training()
        with state_lock:
            training_state["status"] = "completed"
            training_state["result"] = str(result)
            training_state["error"] = None
    except Exception as e:
        with state_lock:
            training_state["status"] = "failed"
            training_state["error"] = str(e)
    finally:
        job_execution_lock.release()

def start_training():
    """
    Starts training if no training or ensemble job is currently running.
    """
    if not job_execution_lock.acquire(blocking=False):
        return False
    try:
        with state_lock:
            if training_state["status"] == "running":
                job_execution_lock.release()
                return False
            training_state["status"] = "running"
            training_state["result"] = None
            training_state["error"] = None
        thread = Thread(
            target=_training_worker,
            daemon=True
        )
        thread.start()
    except Exception:
        job_execution_lock.release()
        raise
    return True
def get_training_status():
    """
    Returns the current training status.
    """
    with state_lock:
        return training_state.copy()

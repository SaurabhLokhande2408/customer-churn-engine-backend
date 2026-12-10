from threading import Thread, Lock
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

def start_training():
    """
    Starts training if no training job is currently running.
    """
    with state_lock:
        if training_state["status"] == "running":
            return False
        training_state["status"] = "running"
        training_state["result"] = None
        training_state["error"] = None
    thread = Thread(
        target=_training_worker,
        daemon=True
    )
    thread.start()
    return True
def get_training_status():
    """
    Returns the current training status.
    """
    with state_lock:
        return training_state.copy()

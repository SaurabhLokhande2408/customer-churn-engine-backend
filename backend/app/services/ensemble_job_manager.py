from threading import Thread, Lock
from backend.app.services.ensemble_service import run_ensemble
ensemble_state = {
    "status": "idle",
    "result": None,
    "error": None
}
ensemble_lock = Lock()
def _ensemble_worker():
    """
    Executes ensemble evaluation in a background thread.
    """

    try:
        result = run_ensemble()
        with ensemble_lock:
            ensemble_state["status"] = "completed"
            ensemble_state["result"] = result
            ensemble_state["error"] = None
    except Exception as e:
        with ensemble_lock:
            ensemble_state["status"] = "failed"
            ensemble_state["error"] = str(e)

def start_ensemble():
    with ensemble_lock:
        if ensemble_state["status"] == "running":
            return False
        ensemble_state["status"] = "running"
        ensemble_state["result"] = None
        ensemble_state["error"] = None
    thread = Thread(
        target=_ensemble_worker,
        daemon=True
    )
    thread.start()
    return True
def get_ensemble_status():

    with ensemble_lock:
        return ensemble_state.copy()

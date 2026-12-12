
import os
import sys
from backend.app.core.config import BASE_DIR


def _serialize_metrics(metrics):
    """
    Converts NumPy values and arrays into JSON-compatible Python values.
    """
    serialized = {}
    for key, value in metrics.items():
        if hasattr(value, "tolist"):
            value = value.tolist()
        elif hasattr(value, "item"):
            value = value.item()
        serialized[key] = value
    return serialized


def run_ensemble():
    """
    Executes the existing soft voting and stacking pipelines.
    """
    from main import (
        ensemble_model_voting,
        ensemble_model_stacking
    )
    voting_results = ensemble_model_voting()
    stacking_results, stacking_model = ensemble_model_stacking()
    return {
        "soft_voting": _serialize_metrics(voting_results),
        "stacking": _serialize_metrics(stacking_results)
    }


def run_ensemble_process(result_queue):
    """
    Top-level entrypoint for spawned ensemble evaluation child process.
    """
    root_dir = str(BASE_DIR)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    os.chdir(root_dir)
    try:
        from main import start_logging, stop_logging
        start_logging()
        try:
            result = run_ensemble()
        finally:
            stop_logging()
        result_queue.put(("ok", result))
    except Exception as e:
        result_queue.put(("error", str(e)))

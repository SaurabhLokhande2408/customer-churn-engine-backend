
import os
import sys
from backend.app.core.config import BASE_DIR


def run_training():
    """
    Executes the existing ML training pipeline.
    """
    from main import training_of_models
    result = training_of_models()
    return result


def run_training_process(result_queue):
    """
    Top-level entrypoint for spawned training child process.
    """
    root_dir = str(BASE_DIR)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    os.chdir(root_dir)
    try:
        result = run_training()
        result_queue.put(("ok", str(result)))
    except Exception as e:
        result_queue.put(("error", str(e)))

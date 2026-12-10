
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

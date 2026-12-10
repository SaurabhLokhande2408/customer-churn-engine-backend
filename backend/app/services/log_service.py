
from pathlib import Path
# Locate logs.txt in the project root
LOG_FILE = Path(__file__).resolve().parents[3] / "logs.txt"
def get_recent_logs(limit: int = 100):
    """
    Returns the latest lines from the existing ML log file.
    """
    if not LOG_FILE.exists():
        return {
            "available": False,
            "logs": []
        }
    with LOG_FILE.open("r", encoding="utf-8", errors="replace") as file:
        lines = file.readlines()
    return {
        "available": True,
        "logs": [line.rstrip("\n") for line in lines[-limit:]]
    }

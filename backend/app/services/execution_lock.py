from threading import Lock

# Shared lock preventing concurrent training and ensemble execution
job_execution_lock = Lock()

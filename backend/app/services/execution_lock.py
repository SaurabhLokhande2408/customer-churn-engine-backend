import multiprocessing
from threading import Lock, Thread

# Shared lock preventing concurrent training and ensemble execution
job_execution_lock = Lock()

# Protects session_version and active child process state
session_lock = Lock()
_session_version = 0
_active_process = None
_active_monitor_thread = None
_active_job_type = None


def get_session_version() -> int:
    with session_lock:
        return _session_version


def _drain_queue(result_queue):
    payload = None
    try:
        if not result_queue.empty():
            payload = result_queue.get_nowait()
    except Exception:
        payload = None
    finally:
        try:
            result_queue.close()
            result_queue.join_thread()
        except Exception:
            pass
    return payload


def _monitor_process(proc, result_queue, run_version, on_complete, on_error):
    global _active_process, _active_monitor_thread, _active_job_type
    try:
        proc.join()
        payload = _drain_queue(result_queue)

        with session_lock:
            if _active_process is proc:
                _active_process = None
                _active_monitor_thread = None
                _active_job_type = None
            is_stale = run_version != _session_version

        if is_stale:
            return

        if payload is not None:
            status, value = payload
            if status == "ok":
                on_complete(value, run_version)
            else:
                on_error(value, run_version)
        elif proc.exitcode == 0:
            on_complete(None, run_version)
        else:
            on_error(f"Worker process exited with code {proc.exitcode}", run_version)
    finally:
        try:
            job_execution_lock.release()
        except RuntimeError:
            pass


def launch_cancellable_job(job_type: str, target_fn, on_complete, on_error) -> bool:
    """
    Launches a heavy ML job in an isolated spawned child process if no other
    training or ensemble job is currently running.
    """
    global _active_process, _active_monitor_thread, _active_job_type

    if not job_execution_lock.acquire(blocking=False):
        return False

    try:
        ctx = multiprocessing.get_context("spawn")
        result_queue = ctx.Queue()
        proc = ctx.Process(target=target_fn, args=(result_queue,), daemon=True)

        with session_lock:
            run_version = _session_version
            proc.start()
            _active_process = proc
            _active_job_type = job_type
            monitor = Thread(
                target=_monitor_process,
                args=(proc, result_queue, run_version, on_complete, on_error),
                daemon=True,
            )
            _active_monitor_thread = monitor

        monitor.start()
        return True
    except Exception:
        with session_lock:
            _active_process = None
            _active_monitor_thread = None
            _active_job_type = None
        try:
            job_execution_lock.release()
        except RuntimeError:
            pass
        raise


def cancel_active_job(terminate_timeout: float = 2.5) -> bool:
    """
    Increments session_version to invalidate trailing callbacks and immediately
    terminates/kills any running child worker process.
    """
    global _session_version

    with session_lock:
        _session_version += 1
        proc = _active_process
        monitor = _active_monitor_thread

    if proc is None:
        return False

    was_alive = proc.is_alive()
    if was_alive:
        proc.terminate()
        proc.join(timeout=terminate_timeout)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
    else:
        proc.join(timeout=0.5)

    if monitor is not None and monitor.is_alive():
        monitor.join(timeout=2.0)

    return was_alive

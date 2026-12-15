"""Runs one analysis in its own process.

Each run gets a separate process with its own detection models, so runs never share mutable model
state (YOLOE class prompts, the pose tracker), and a crash or out-of-memory error in one run cannot
take down another run or the web server. Progress and the result go back to the server through a
queue; the server is the only process that writes to the SQLite database.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


def _limit_threads(n: int):
    """Share the CPU cores between the runs that process at the same time."""
    n = max(1, int(n))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    try:
        import cv2
        cv2.setNumThreads(n)
    except Exception:
        pass
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass


def _backend():
    if os.environ.get("GAZEPLAY_BACKEND") == "mock":   # test mode, see tests/
        root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(root))
        from tests.mock_backend import MockBackend
        return MockBackend()
    from .detectors import UltralyticsBackend
    return UltralyticsBackend()


def _exit_with_parent():
    """Stop when the app that started this run is gone (e.g. killed), instead of running on
    unseen. The app marks such runs as interrupted at its next start."""
    import multiprocessing as mp
    import threading
    import time

    parent = mp.parent_process()
    if parent is None:
        return

    def watch():
        while True:
            time.sleep(2.0)
            if not parent.is_alive():
                os._exit(3)

    threading.Thread(target=watch, name="parent-watchdog", daemon=True).start()


def run_worker(run_id: str, paths: dict, settings, out_dir: str, queue, cancel, threads: int):
    """Process entry point. Sends ("progress", dict), then ("done", result) or ("failed", message,
    details) or ("cancelled", message)."""
    _exit_with_parent()
    _limit_threads(threads)
    from .pipeline import Cancelled, run_analysis

    def progress(**kw):
        queue.put(("progress", kw))

    try:
        progress(stage=None, stage_frac=0.0, overall=0.0, message="Loading detection models...",
                 eta_s=None, logs=[])
        backend = _backend()
        result = run_analysis(paths["ego"], paths["room"], paths["gaze"], out_dir, settings,
                              progress_cb=progress, cancel=cancel, backend=backend,
                              room2_video=paths.get("room2"))
        result.pop("timeline", None)    # the per-time-point table stays in this process
        queue.put(("done", result))
    except Cancelled:
        queue.put(("cancelled", "Cancelled by the user."))
    except Exception as exc:
        queue.put(("failed", str(exc) or exc.__class__.__name__, traceback.format_exc()))

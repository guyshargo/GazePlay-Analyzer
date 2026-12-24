"""Background analyses: a queue kept in SQLite, and up to N runs processing at the same time.

Each run processes in its own worker process (worker.py) with its own ID, inputs and output folder,
so a failure in one run never interrupts another or overwrites its files. When the concurrency
limit is reached, new runs wait as "queued" and start in order of creation as soon as a slot is
free. Status changes are written to SQLite in short transactions; live progress (stage, percentage,
log) stays in memory.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_mod
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

from .config import Settings
from .runs import RunStore
from .worker import run_worker

INPUT_KINDS = {"pov_video": "ego", "room_video": "room", "room2_video": "room2", "gaze_data": "gaze"}
REQUIRED_INPUTS = ("ego", "room", "gaze")    # room2 (a second room camera) is optional
OUTPUT_KINDS = {"excel": "excel", "video": "review_video", "json": "summary_json"}
CANCEL_GRACE_S = 60      # a cancelled run that has not stopped by then is terminated


def default_max_concurrent() -> int:
    try:
        return max(1, int(os.environ.get("GAZEPLAY_MAX_RUNS", "2")))
    except ValueError:
        return 2


def settings_from_dict(d: dict) -> Settings:
    known = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in (d or {}).items() if k in known})


class RunManager:
    def __init__(self, store: RunStore, max_concurrent: int | None = None):
        self.store = store
        self.max_concurrent = max_concurrent or default_max_concurrent()
        self._lock = threading.RLock()
        self._active: dict[str, dict] = {}
        self._wake = threading.Event()
        self._ctx = mp.get_context("spawn")    # same behaviour on Windows, macOS and Linux
        self._started = False
        self._pass_cv = threading.Condition()  # scheduler passes: numbered, so submit() can wait for one
        self._pass_no = 0                      # number of the latest pass that started
        self._done_no = 0                      # number of the latest pass that finished

    # -- public ---------------------------------------------------------------------
    def start(self):
        with self._lock:
            if self._started:
                return
            self._started = True
        self.store.recover_after_restart()
        threading.Thread(target=self._dispatch_loop, name="gazeplay-dispatcher", daemon=True).start()
        self._wake.set()

    def submit(self, run_id: str, wait_s: float = 0.0):
        """Tell the scheduler about a new queued run. With wait_s, wait (at most that long) until the
        scheduler has looked at the queue again, so the run's status then says whether it started
        or is waiting for a free slot."""
        with self._pass_cv:
            need = self._pass_no + 1           # the first pass that starts from now on sees the run
            self._wake.set()
            if wait_s > 0 and self._started:
                self._pass_cv.wait_for(lambda: self._done_no >= need, timeout=wait_s)

    @contextmanager
    def staging(self):
        """Keep the dispatcher from launching a queued run until its inputs are in place."""
        with self._lock:
            yield

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            entry = self._active.get(run_id)
            if entry:
                entry["cancel"].set()
                entry["cancel_at"] = time.time()
                entry["progress"]["message"] = "Cancelling..."
                return True
            run = self.store.get_run(run_id)
            if run and run["status"] == "queued":
                self.store.set_status(run_id, "failed", "Cancelled before it started.")
                return True
        return False

    def delete(self, run_id: str) -> str | None:
        """Delete a run that is not being processed (a queued one leaves the queue). Raises
        RuntimeError for a running run (cancel it first) and KeyError for an unknown one. Returns
        None, or the folder that could not be removed completely."""
        with self._lock:                       # the scheduler cannot start it meanwhile
            run = self.store.get_run(run_id)
            if not run:
                raise KeyError(run_id)
            if run_id in self._active or run["status"] == "running":
                raise RuntimeError("This analysis is running. Cancel it first, then delete it.")
            return self.store.delete_run(run_id)

    def live(self, run_id: str, status: str) -> dict | None:
        """Progress of a queued or running run (None otherwise)."""
        with self._lock:
            entry = self._active.get(run_id)
            if entry:
                p = dict(entry["progress"])
                p["logs"] = list(p.get("logs") or [])[-200:]
                p["elapsed_s"] = round(time.time() - entry["started"], 1)
                p["cancelling"] = "cancel_at" in entry
                return p
        if status == "queued":
            ids = self.store.queued_ids()
            pos = ids.index(run_id) + 1 if run_id in ids else None
            running = len(self._active)
            return {"stage": None, "overall": 0.0, "queue_position": pos, "logs": [],
                    "message": (f"Waiting for a free slot: {running} of {self.max_concurrent} analyses are "
                                f"running" + (f" (number {pos} in the queue)." if pos else "."))}
        return None

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def wait_idle(self, timeout: float = 600) -> bool:
        """For tests and scripts: wait until nothing is queued or running."""
        end = time.time() + timeout
        while time.time() < end:
            if not self.active_count() and not self.store.queued_ids():
                return True
            time.sleep(0.2)
        return False

    # -- scheduling -------------------------------------------------------------------
    def _dispatch_loop(self):
        while True:
            self._wake.wait(timeout=2.0)
            with self._pass_cv:
                self._wake.clear()
                self._pass_no += 1
                no = self._pass_no
            try:
                self._dispatch()
            except Exception:
                traceback.print_exc()
            finally:
                with self._pass_cv:
                    self._done_no = no
                    self._pass_cv.notify_all()

    def _dispatch(self):
        with self._lock:
            for run_id in self.store.queued_ids():
                if len(self._active) >= self.max_concurrent:
                    break
                if run_id not in self._active:
                    self._launch(run_id)

    def _launch(self, run_id: str):
        try:
            params = self.store.params(run_id)
            settings = settings_from_dict(params.get("settings"))
            paths = {}
            for f in self.store.files(run_id):
                if f["role"] == "input" and f["kind"] in INPUT_KINDS:
                    paths[INPUT_KINDS[f["kind"]]] = str(self.store.runs_dir / f["path"])
            missing = [k for k in REQUIRED_INPUTS if k not in paths or not Path(paths[k]).exists()]
            missing += [k for k in paths if k not in REQUIRED_INPUTS and not Path(paths[k]).exists()]
            if missing:
                raise FileNotFoundError("Input file(s) missing from the run folder: " + ", ".join(missing))
            out_dir = self.store.run_dir(run_id) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            q = self._ctx.Queue()
            cancel = self._ctx.Event()
            threads = max(1, (os.cpu_count() or 2) // self.max_concurrent)
            proc = self._ctx.Process(target=run_worker, name=f"gazeplay-run-{run_id}", daemon=True,
                                     args=(run_id, paths, settings, str(out_dir), q, cancel, threads))
            self.store.set_status(run_id, "running")
            proc.start()
        except Exception as exc:
            traceback.print_exc()
            self.store.set_status(run_id, "failed", f"Could not start the analysis: {exc}")
            return
        entry = {"proc": proc, "queue": q, "cancel": cancel, "started": time.time(),
                 "progress": {"stage": None, "stage_frac": 0.0, "overall": 0.0, "eta_s": None,
                              "message": "Starting...", "logs": []}}
        self._active[run_id] = entry
        threading.Thread(target=self._monitor, args=(run_id, entry), name=f"gazeplay-monitor-{run_id}",
                         daemon=True).start()

    def _monitor(self, run_id: str, entry: dict):
        proc, q = entry["proc"], entry["queue"]
        outcome = None
        while outcome is None:
            try:
                msg = q.get(timeout=0.5)
            except queue_mod.Empty:
                if not proc.is_alive():
                    try:                                  # last messages sent just before exiting
                        while outcome is None:
                            outcome = self._handle(entry, q.get(timeout=1.0))
                    except queue_mod.Empty:
                        pass
                    if outcome is None:
                        outcome = ("failed", f"The analysis process stopped unexpectedly "
                                             f"(exit code {proc.exitcode}).")
                    break
                if "cancel_at" in entry and time.time() - entry["cancel_at"] > CANCEL_GRACE_S:
                    proc.terminate()
                    outcome = ("failed", "Cancelled by the user.")
                continue
            outcome = self._handle(entry, msg)
        proc.join(timeout=30)
        if proc.is_alive():
            proc.terminate()
        try:
            self._finish(run_id, entry, outcome)
        except Exception as exc:
            traceback.print_exc()
            self.store.set_status(run_id, "failed", f"Could not save the results: {exc}")
        finally:
            with self._lock:
                self._active.pop(run_id, None)
            self._wake.set()

    @staticmethod
    def _handle(entry: dict, msg) -> tuple | None:
        kind = msg[0]
        if kind == "progress":
            entry["progress"].update(msg[1])
            return None
        if kind == "done":
            return ("completed", msg[1])
        if kind == "failed":
            entry["details"] = msg[2] if len(msg) > 2 else ""
            return ("failed", msg[1])
        if kind == "cancelled":
            return ("failed", msg[1])
        return None

    def _finish(self, run_id: str, entry: dict, outcome: tuple):
        out_dir = self.store.run_dir(run_id) / "output"
        logs = entry["progress"].get("logs") or []
        if logs or entry.get("details"):
            log_path = out_dir / "analysis_log.txt"
            log_path.write_text("\n".join(logs) + ("\n\n" + entry["details"] if entry.get("details") else "") + "\n",
                                encoding="utf-8")
            self.store.add_file(run_id, "output", "log", log_path.name, log_path)
        status, payload = outcome
        if status == "completed":
            for key, kind in OUTPUT_KINDS.items():
                p = (payload.get("files") or {}).get(key)
                if p and Path(p).exists():
                    self.store.add_file(run_id, "output", kind, Path(p).name, p)
            self.store.set_status(run_id, "completed")
        else:
            self.store.set_status(run_id, "failed", str(payload))

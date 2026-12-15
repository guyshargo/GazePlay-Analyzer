"""Run history, kept in SQLite on the backend.

* `runs`       one row per analysis: ID, optional name, creation time, status, error details and the
               settings it was started with (so a queued run can still start after a restart).
* `run_files`  the input and output files of each run: role, type, original name, storage path.

The files themselves are stored outside the database, in DATA_DIR/runs/<run_id>/ (input/ and
output/ subfolders). Storage paths are saved relative to DATA_DIR/runs, so the whole data folder
can be moved or mounted elsewhere (e.g. as a Docker volume) without breaking the history.

The database is created automatically; nothing needs to be installed or configured. Every write
is a short transaction of its own; no transaction is ever held open while a video is processed.

Analysis IDs are made on the server from the date and time the analysis is created, in UTC with
microseconds, e.g. 20261208T081530.123456Z (see RUN_ID_FORMAT). They are safe in URLs and file
names, sort in creation order, and are never reused (see new_run_id). Analyses created before this
scheme keep their 12-character IDs; nothing depends on the format.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import sys
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

STATUSES = ("queued", "running", "completed", "failed")
ACTIVE = ("queued", "running")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    name          TEXT,
    created_at    TEXT NOT NULL,              -- local time, ISO 8601 with UTC offset
    created_year  INTEGER NOT NULL,           -- local calendar year / month of created_at,
    created_month INTEGER NOT NULL,           -- stored so the library filters are exact
    status        TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    started_at    TEXT,
    finished_at   TEXT,
    error         TEXT,
    params_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_year_month ON runs (created_year, created_month);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs (status);

CREATE TABLE IF NOT EXISTS run_files (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('input', 'output', 'preview')),
    kind        TEXT NOT NULL,                -- pov_video, room_video, gaze_data, excel, review_video, ...
    name        TEXT NOT NULL,                -- file name shown and used for downloads
    path        TEXT NOT NULL,                -- relative to DATA_DIR/runs
    size_bytes  INTEGER,
    created_at  TEXT NOT NULL,
    UNIQUE (run_id, kind)
);
CREATE INDEX IF NOT EXISTS idx_run_files_run ON run_files (run_id);
"""


class InstanceLock:
    """Only one running copy of the app may manage a data folder: a second copy would otherwise
    mark the first one's running analyses as interrupted and start its queued runs twice.
    The lock is an OS file lock, released automatically when the process ends."""

    def __init__(self, data_dir: str | Path):
        self.path = Path(data_dir) / "instance.lock"
        self._fh = None

    def acquire(self, info: str = "") -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        fh.seek(0)
        fh.truncate()
        fh.write(info)
        fh.flush()
        self._fh = fh
        return True

    def holder_info(self) -> str:
        try:
            return self.path.read_text().strip()
        except OSError:
            return ""


def now_local() -> datetime:
    return datetime.now().astimezone()


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


# Analysis IDs: creation instant in UTC, e.g. 20261208T081530.123456Z. Only digits, "T", "." and "Z",
# so the ID can be used as it is in links and folder names on every operating system.
RUN_ID_FORMAT = "%Y%m%dT%H%M%S.%fZ"
_id_lock = threading.Lock()
_last_instant: datetime | None = None


def run_id_for(instant: datetime) -> str:
    """The analysis ID for a moment in time (any time zone; naive times are taken as local time)."""
    return instant.astimezone(timezone.utc).strftime(RUN_ID_FORMAT)


def new_run_instant() -> datetime:
    """The current UTC time, always later than every instant this process handed out before.

    Two requests in the same microsecond, or a system clock that is set back, would otherwise give
    the same ID twice: the second one is moved on by a microsecond. (The database's primary key
    catches the rest, e.g. another process; see RunStore.create_run.)"""
    global _last_instant
    with _id_lock:
        instant = datetime.now(timezone.utc)
        if _last_instant is not None and instant <= _last_instant:
            instant = _last_instant + timedelta(microseconds=1)
        _last_instant = instant
        return instant


class RunStore:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.runs_dir = self.data_dir / "runs"
        self.db_path = self.data_dir / "gazeplay.db"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")   # readers never wait for the (short) writes
            conn.executescript(SCHEMA)

    # -- plumbing -----------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _write(self, sql: str, args=()) -> int:
        with closing(self._connect()) as conn, conn:   # one short transaction
            return conn.execute(sql, args).rowcount

    def _read(self, sql: str, args=()) -> list[sqlite3.Row]:
        with closing(self._connect()) as conn:
            return conn.execute(sql, args).fetchall()

    # -- runs ------------------------------------------------------------------------
    def create_run(self, name: str | None, params: dict, created: datetime | None = None) -> dict:
        """A new queued run. Its ID is its creation time (now, unless `created` is given, e.g. by tests
        that add history), in UTC with microseconds; see RUN_ID_FORMAT."""
        instant = created.astimezone(timezone.utc) if created else new_run_instant()
        created = created or instant.astimezone()          # local time, for the Library and its filters
        args = ((name or "").strip() or None, iso(created), created.year, created.month,
                json.dumps(params, default=str))
        for _ in range(10_000):
            run_id = run_id_for(instant)
            if not (self.runs_dir / run_id).exists():     # never reuse a folder, even one left behind
                try:
                    self._write("INSERT INTO runs (id, name, created_at, created_year, created_month, status, "
                                "params_json) VALUES (?, ?, ?, ?, ?, 'queued', ?)", (run_id, *args))
                    break
                except sqlite3.IntegrityError:            # taken, e.g. by another process: next microsecond
                    pass
            instant += timedelta(microseconds=1)
        else:  # pragma: no cover - would need 10 000 runs created in the same 10 ms
            raise RuntimeError("Could not allocate a unique analysis ID.")
        (self.runs_dir / run_id / "input").mkdir(parents=True, exist_ok=True)
        (self.runs_dir / run_id / "output").mkdir(parents=True, exist_ok=True)
        return self.get_run(run_id)

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def rename_run(self, run_id: str, name: str) -> dict | None:
        """Give a run a new name (the ID stays). None if there is no such run."""
        name = (name or "").strip()
        if not name:
            raise ValueError("The name can't be empty.")
        if len(name) > 120:
            raise ValueError("The name is too long (at most 120 characters).")
        if not self._write("UPDATE runs SET name=? WHERE id=?", (name, run_id)):
            return None
        return self.get_run(run_id)

    def delete_run(self, run_id: str) -> str | None:
        """Delete a run: its history entry, file records and its folder (inputs and outputs).
        Returns None when everything is gone, or the folder that could not be removed completely
        (e.g. a file still open in another program); the run is then gone from the history anyway.
        The caller makes sure the run is not being processed (RunManager.delete)."""
        folder = self.run_dir(run_id).resolve()
        if folder.parent != self.runs_dir.resolve() or not run_id or run_id in (".", ".."):
            raise ValueError("Not a run folder.")
        if not self._write("DELETE FROM runs WHERE id=?", (run_id,)):   # run_files: ON DELETE CASCADE
            raise KeyError(run_id)
        if not folder.exists():
            return None

        def writable(func, path, _exc):          # read-only files (e.g. copied from a CD) on Windows
            try:
                os.chmod(path, stat.S_IWRITE)
                func(path)
            except OSError:
                pass

        handler = {"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}
        for attempt in range(3):                 # a file released a moment later (e.g. a video stream)
            shutil.rmtree(folder, **handler)
            if not folder.exists():
                return None
            time.sleep(0.3 * (attempt + 1))
        return str(folder)

    def set_status(self, run_id: str, status: str, error: str | None = None):
        if status not in STATUSES:
            raise ValueError(status)
        stamp = iso(now_local())
        if status == "running":
            self._write("UPDATE runs SET status=?, started_at=?, error=NULL WHERE id=?", (status, stamp, run_id))
        elif status in ("completed", "failed"):
            self._write("UPDATE runs SET status=?, finished_at=?, error=? WHERE id=?",
                        (status, stamp, error if status == "failed" else None, run_id))
        else:
            self._write("UPDATE runs SET status=? WHERE id=?", (status, run_id))

    def get_run(self, run_id: str) -> dict | None:
        rows = self._read("SELECT * FROM runs WHERE id=?", (run_id,))
        if not rows:
            return None
        run = self._run_dict(rows[0])
        run["files"] = self.files(run_id)
        return run

    def params(self, run_id: str) -> dict:
        rows = self._read("SELECT params_json FROM runs WHERE id=?", (run_id,))
        return json.loads(rows[0]["params_json"] or "{}") if rows else {}

    def list_runs(self, month: int | None = None, year: int | None = None, status: str | None = None,
                  page: int = 1, page_size: int = 25) -> tuple[list[dict], int]:
        """Runs newest first. The month / year filters use the creation date and apply to the whole
        history before paging; either can be used alone or both together."""
        where, args = [], []
        if month:
            where.append("created_month = ?")
            args.append(int(month))
        if year:
            where.append("created_year = ?")
            args.append(int(year))
        if status == "active":
            where.append("status IN ('queued', 'running')")
        elif status in STATUSES:
            where.append("status = ?")
            args.append(status)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = self._read(f"SELECT COUNT(*) AS n FROM runs{clause}", args)[0]["n"]
        page_size = max(1, min(200, int(page_size)))
        page = max(1, int(page))
        rows = self._read(f"SELECT * FROM runs{clause} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                          args + [page_size, (page - 1) * page_size])
        runs = [self._run_dict(r) for r in rows]
        if runs:
            files = self._files_for([r["id"] for r in runs])
            for r in runs:
                r["inputs"] = {f["kind"]: f["name"] for f in files.get(r["id"], []) if f["role"] == "input"}
        return runs, total

    def years(self) -> list[int]:
        return [r["y"] for r in self._read("SELECT DISTINCT created_year AS y FROM runs ORDER BY y DESC")]

    def queued_ids(self) -> list[str]:
        return [r["id"] for r in self._read("SELECT id FROM runs WHERE status='queued' ORDER BY created_at, rowid")]

    def recover_after_restart(self) -> int:
        """Runs that were processing when the backend stopped cannot be resumed: mark them failed.
        Queued runs keep their place and start again (their input files are stored)."""
        return self._write("UPDATE runs SET status='failed', finished_at=?, error=? WHERE status='running'",
                           (iso(now_local()), "The application was closed while this analysis was running. "
                                              "Start it again from the same files."))

    @staticmethod
    def _run_dict(row: sqlite3.Row) -> dict:
        d = {k: row[k] for k in row.keys() if k != "params_json"}
        d["display_name"] = d["name"] or d["id"]
        return d

    # -- files ----------------------------------------------------------------------
    def add_file(self, run_id: str, role: str, kind: str, name: str, path: str | Path):
        path = Path(path).resolve()
        rel = path.relative_to(self.runs_dir.resolve()).as_posix()
        size = path.stat().st_size if path.exists() else None
        self._write("INSERT OR REPLACE INTO run_files (run_id, role, kind, name, path, size_bytes, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)", (run_id, role, kind, name, rel, size, iso(now_local())))

    def files(self, run_id: str) -> list[dict]:
        return self._files_for([run_id]).get(run_id, [])

    def _files_for(self, run_ids: list[str]) -> dict[str, list[dict]]:
        marks = ",".join("?" * len(run_ids))
        rows = self._read(f"SELECT * FROM run_files WHERE run_id IN ({marks}) ORDER BY id", run_ids)
        out: dict[str, list[dict]] = {}
        for r in rows:
            out.setdefault(r["run_id"], []).append({k: r[k] for k in r.keys()})
        return out

    def file_path(self, run_id: str, file_id: int) -> tuple[dict, Path] | None:
        """The file record and its absolute path, only if it belongs to this run and lies inside
        the run's own folder."""
        rows = self._read("SELECT * FROM run_files WHERE id=? AND run_id=?", (int(file_id), run_id))
        if not rows:
            return None
        rec = {k: rows[0][k] for k in rows[0].keys()}
        path = (self.runs_dir / rec["path"]).resolve()
        if not path.is_relative_to(self.run_dir(run_id).resolve()):
            return None
        return rec, path

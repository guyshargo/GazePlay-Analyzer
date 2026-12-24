"""Analysis IDs: made on the server from the creation date and time (UTC, microseconds), never
duplicated, and older IDs keep working.

    pytest tests/test_run_ids.py
"""
from __future__ import annotations

import re
import sqlite3
import sys
import threading
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gazeplay import runs as runs_mod  # noqa: E402
from gazeplay.run_manager import RunManager  # noqa: E402
from gazeplay.runs import RunStore, run_id_for  # noqa: E402

ID_RE = re.compile(r"^\d{8}T\d{6}\.\d{6}Z$")


def id_time(run_id: str) -> datetime:
    return datetime.strptime(run_id, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)


def test_id_is_the_creation_time_in_utc(tmp_path):
    store = RunStore(tmp_path / "data")
    before = datetime.now(timezone.utc)
    run = store.create_run("x", {})
    after = datetime.now(timezone.utc)
    rid = run["id"]
    assert ID_RE.match(rid), rid
    assert urllib.parse.quote(rid, safe="") == rid                  # URL-safe as it is
    assert before - timedelta(milliseconds=1) <= id_time(rid) <= after + timedelta(milliseconds=1)
    created = datetime.fromisoformat(run["created_at"])            # local time, whole seconds
    assert abs((created - id_time(rid)).total_seconds()) < 1.0
    assert store.run_dir(rid).is_dir() and (store.run_dir(rid) / "output").is_dir()


def test_format_example():
    t = datetime(2026, 12, 8, 10, 15, 30, 123456, tzinfo=timezone(timedelta(hours=2)))
    assert run_id_for(t) == "20261208T081530.123456Z"


def test_requests_close_together_get_different_ids(tmp_path):
    store = RunStore(tmp_path / "data")
    ids, errors = [], []

    def make():
        try:
            for _ in range(20):
                ids.append(store.create_run(None, {})["id"])
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=make) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(ids) == 160 and len(set(ids)) == 160
    assert all(ID_RE.match(i) for i in ids)
    assert store.list_runs(page_size=200)[1] == 160


def test_same_clock_reading_or_clock_set_back(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "data")
    fixed = [datetime(2026, 12, 8, 8, 15, 30, 123456, tzinfo=timezone.utc)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed[0] if tz else fixed[0].astimezone()

    monkeypatch.setattr(runs_mod, "datetime", Clock)
    monkeypatch.setattr(runs_mod, "_last_instant", None)
    a = store.create_run(None, {})["id"]
    b = store.create_run(None, {})["id"]                            # same clock reading
    fixed[0] -= timedelta(seconds=5)                                # clock set back
    c = store.create_run(None, {})["id"]
    assert a == "20261208T081530.123456Z"
    assert b == "20261208T081530.123457Z"
    assert c == "20261208T081530.123458Z"


def test_id_taken_by_another_process_or_left_over_folder(tmp_path):
    t = datetime(2026, 3, 1, 9, 0, 0, 500, tzinfo=timezone.utc)
    s1, s2 = RunStore(tmp_path / "data"), RunStore(tmp_path / "data")   # two handles on one database
    a = s1.create_run(None, {}, created=t)["id"]
    b = s2.create_run(None, {}, created=t)["id"]
    (s1.run_dir(run_id_for(t + timedelta(microseconds=2)))).mkdir(parents=True)   # orphan folder
    c = s1.create_run(None, {}, created=t)["id"]
    assert (a, b, c) == ("20260301T090000.000500Z", "20260301T090000.000501Z", "20260301T090000.000503Z")


@pytest.fixture()
def client(tmp_path):
    """The real Flask routes on a temporary history (the background scheduler is not started)."""
    from gazeplay.web import server
    store = RunStore(tmp_path / "data")
    saved = dict(server._RUNS)
    server._RUNS.clear()
    server._RUNS.update(store=store, manager=RunManager(store, max_concurrent=1))
    try:
        yield server.app.test_client(), store
    finally:
        server._RUNS.clear()
        server._RUNS.update(saved)


def test_old_and_new_ids_both_work(client):
    c, store = client
    # an analysis from before date-time IDs: 12 hex characters
    legacy = "3fa9c01b7d2e"
    with sqlite3.connect(store.db_path) as db:
        db.execute("INSERT INTO runs (id, name, created_at, created_year, created_month, status, params_json) "
                   "VALUES (?, 'old run', '2026-11-20T10:00:00+02:00', 2026, 11, 'completed', '{}')", (legacy,))
    (store.run_dir(legacy) / "output").mkdir(parents=True)
    report = store.run_dir(legacy) / "output" / "report.xlsx"
    report.write_bytes(b"old report")
    store.add_file(legacy, "output", "excel", "report.xlsx", report)
    new = store.create_run("new run", {})["id"]
    store.set_status(new, "failed", "test")

    for rid, name in ((legacy, "old run"), (new, "new run")):
        r = c.get(f"/api/runs/{rid}")
        assert r.status_code == 200 and r.get_json()["display_name"] == name and r.get_json()["id"] == rid
    files = c.get(f"/api/runs/{legacy}").get_json()["files"]
    assert c.get(files[0]["url"]).data == b"old report"
    listed = [r["id"] for r in c.get("/api/runs").get_json()["runs"]]
    assert listed == [new, legacy]                                   # newest first
    assert c.get("/api/runs/20991231T000000.000000Z").status_code == 404
    assert c.get("/api/runs/..").status_code == 404


def test_page_links_accept_both_id_formats():
    js = (ROOT / "gazeplay" / "web" / "static" / "app.js").read_text(encoding="utf-8")
    pattern = re.search(r"h\.match\(/\^#\\/runs\\/\((.+?)\)/\)", js).group(1)
    rx = re.compile("^#/runs/(" + pattern.replace("\\/", "/") + ")")
    for rid in ("3fa9c01b7d2e", "20261208T081530.123456Z"):
        assert rx.match(f"#/runs/{rid}").group(1) == rid

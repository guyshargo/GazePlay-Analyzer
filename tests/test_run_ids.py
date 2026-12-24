"""Analysis IDs: the date and time the analysis was started (the same timestamp as its default name),
never duplicated, and older IDs keep working.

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

from gazeplay.run_manager import RunManager  # noqa: E402
from gazeplay.runs import RunStore, run_id_for, run_name_for  # noqa: E402

ID_RE = re.compile(r"^\d{2}-\d{2}-\d{4}_\d{2}-\d{2}(_\d+)?$")
TZ = timezone(timedelta(hours=2))


def test_id_and_default_name_are_the_start_time(tmp_path):
    store = RunStore(tmp_path / "data")
    run = store.create_run(None, {}, created=datetime(2026, 12, 8, 10, 15, 30, tzinfo=TZ))
    assert run["id"] == "08-12-2026_10-15"                              # the clock time, not UTC
    assert run["name"] == run["display_name"] == "08\\12\\2026_10:15"
    assert urllib.parse.quote(run["id"], safe="") == run["id"]          # URL-safe as it is
    assert store.run_dir(run["id"]).is_dir() and (store.run_dir(run["id"]) / "output").is_dir()
    named = store.create_run("Child 3", {}, created=datetime(2026, 12, 8, 10, 16, tzinfo=TZ))
    assert (named["id"], named["name"]) == ("08-12-2026_10-16", "Child 3")


def test_same_minute_and_left_over_folder(tmp_path):
    t = datetime(2026, 3, 1, 9, 0, tzinfo=TZ)
    s1, s2 = RunStore(tmp_path / "data"), RunStore(tmp_path / "data")   # two handles on one database
    a = s1.create_run(None, {}, created=t)
    b = s2.create_run(None, {}, created=t)
    s1.run_dir(run_id_for(t) + "_3").mkdir(parents=True)                # orphan folder
    c = s1.create_run(None, {}, created=t)
    assert [r["id"] for r in (a, b, c)] == ["01-03-2026_09-00", "01-03-2026_09-00_2", "01-03-2026_09-00_4"]
    assert c["name"] == "01\\03\\2026_09:00 (4)" == run_name_for(c["id"])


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
    assert c.get("/api/runs/31-12-2099_00-00").status_code == 404
    assert c.get("/api/runs/..").status_code == 404


def test_page_links_accept_both_id_formats():
    js = (ROOT / "gazeplay" / "web" / "static" / "app.js").read_text(encoding="utf-8")
    pattern = re.search(r"h\.match\(/\^#\\/runs\\/\((.+?)\)/\)", js).group(1)
    rx = re.compile("^#/runs/(" + pattern.replace("\\/", "/") + ")")
    for rid in ("3fa9c01b7d2e", "20261208T081530.123456Z", "08-12-2026_10-15_2"):
        assert rx.match(f"#/runs/{rid}").group(1) == rid

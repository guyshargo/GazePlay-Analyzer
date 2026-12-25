"""Library management: rename an analysis, delete one or several (history entry and folder), and the
default name (the date and time, DD\\MM\\YYYY_HH:MM).

    pytest tests/test_library_manage.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gazeplay.run_manager import RunManager  # noqa: E402
from gazeplay.runs import RunStore  # noqa: E402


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


def make_run(store: RunStore, name: str, status: str = "completed") -> str:
    rid = store.create_run(name, {"objects": ["ball"]})["id"]
    for role, kind, fname in (("input", "ego_video", "scene.mp4"), ("output", "excel", "report.xlsx")):
        sub = store.run_dir(rid) / role
        sub.mkdir(parents=True, exist_ok=True)
        (sub / fname).write_bytes(b"x" * 100)
        store.add_file(rid, role, kind, fname, sub / fname)
    if status != "queued":
        store.set_status(rid, status, "test" if status == "failed" else None)
    return rid


def test_default_name_format():
    from gazeplay.runs import run_id_for, run_name_for
    from gazeplay.web.server import start_time
    when = start_time("2026-12-15T09:05:41+02:00")
    assert run_name_for(run_id_for(when)) == "15\\12\\2026_09:05"
    assert run_name_for("02-01-2027_23-59_2") == "02\\01\\2027_23:59 (2)"
    assert start_time(None) is None and start_time("soon") is None and start_time("2026-12-15T09:05:41") is None


def test_rename(client):
    c, store = client
    rid = make_run(store, "15\\12\\2026_09:05")
    r = c.patch(f"/api/runs/{rid}", json={"name": "  Session A, child 3  "})
    assert r.status_code == 200 and r.get_json()["name"] == "Session A, child 3"
    got = c.get(f"/api/runs/{rid}").get_json()
    assert got["display_name"] == "Session A, child 3" and got["id"] == rid      # the ID stays
    assert store.run_dir(rid).is_dir()

    assert c.patch(f"/api/runs/{rid}", json={"name": "   "}).status_code == 400
    assert c.patch(f"/api/runs/{rid}", json={"name": "x" * 121}).status_code == 400
    assert c.patch(f"/api/runs/{rid}", json={}).status_code == 400
    assert c.patch("/api/runs/20991231T000000.000000Z", json={"name": "a"}).status_code == 404
    assert c.get(f"/api/runs/{rid}").get_json()["name"] == "Session A, child 3"
    # a running analysis can be renamed too
    running = make_run(store, "busy", status="running")
    assert c.patch(f"/api/runs/{running}", json={"name": "still busy"}).get_json()["name"] == "still busy"


def test_delete_one(client):
    c, store = client
    keep, gone = make_run(store, "keep"), make_run(store, "gone")
    folder = store.run_dir(gone)
    assert folder.is_dir() and store.files(gone)

    r = c.delete(f"/api/runs/{gone}")
    assert r.status_code == 200 and r.get_json() == {"id": gone, "deleted": True}
    assert not folder.exists() and store.get_run(gone) is None and store.files(gone) == []
    assert c.get(f"/api/runs/{gone}").status_code == 404
    assert [x["id"] for x in c.get("/api/runs").get_json()["runs"]] == [keep]
    assert store.run_dir(keep).is_dir()
    assert c.delete(f"/api/runs/{gone}").status_code == 404                  # already gone
    assert c.delete("/api/runs/..").status_code == 404


def test_running_is_refused_queued_and_failed_are_deleted(client):
    c, store = client
    running = make_run(store, "running", status="running")
    queued = make_run(store, "queued", status="queued")
    failed = make_run(store, "failed", status="failed")

    r = c.delete(f"/api/runs/{running}")
    assert r.status_code == 409 and "Cancel it first" in r.get_json()["error"]
    assert store.get_run(running) and store.run_dir(running).is_dir()

    assert c.delete(f"/api/runs/{queued}").status_code == 200
    assert queued not in store.queued_ids()                                  # never starts
    assert c.delete(f"/api/runs/{failed}").status_code == 200
    assert [x["id"] for x in c.get("/api/runs").get_json()["runs"]] == [running]


def test_delete_several(client):
    c, store = client
    a, b, d = make_run(store, "a"), make_run(store, "b"), make_run(store, "d")
    busy = make_run(store, "busy", status="running")
    unknown = "20991231T000000.000000Z"
    r = c.post("/api/runs/delete", json={"ids": [a, busy, b, a, unknown]})
    assert r.status_code == 200
    body = r.get_json()
    assert body["deleted"] == [a, b] and body["warnings"] == []
    assert {s["id"]: s["error"] for s in body["skipped"]} == {
        busy: "This analysis is running. Cancel it first, then delete it.", unknown: "Unknown analysis."}
    left = sorted(x["id"] for x in c.get("/api/runs").get_json()["runs"])
    assert left == sorted([d, busy])
    assert not store.run_dir(a).exists() and not store.run_dir(b).exists() and store.run_dir(d).is_dir()

    for bad in ({}, {"ids": []}, {"ids": "abc"}, {"ids": [1, 2]}):
        assert c.post("/api/runs/delete", json=bad).status_code == 400


def test_folder_that_cannot_be_removed_is_reported(client, monkeypatch):
    """E.g. a file still open in another program on Windows: the run leaves the history and the
    answer names the folder to delete by hand."""
    import shutil
    c, store = client
    rid = make_run(store, "locked")
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
    monkeypatch.setattr("gazeplay.runs.time.sleep", lambda s: None)
    body = c.delete(f"/api/runs/{rid}").get_json()
    assert body["deleted"] is True and str(store.run_dir(rid).resolve()) in body["warning"]
    assert store.get_run(rid) is None

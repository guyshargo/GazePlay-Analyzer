"""Excel export columns, and the run history store (SQLite) with its month / year filters.

    pytest tests/test_export_and_library.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from gazeplay.runs import RunStore  # noqa: E402


# ---------------------------------------------------------------------------- Excel export
@pytest.fixture(scope="module")
def result():
    from test_synthetic import run
    return run(out=ROOT / "tests" / "out_export", make_review_video=False)


def test_workbook_sheets_and_columns(result):
    xl = pd.ExcelFile(result["files"]["excel"])
    assert xl.sheet_names == ["Play Bouts", "Per Object"]            # no Summary or Timeline sheet
    bouts = xl.parse("Play Bouts")
    assert list(bouts.columns) == ["Bout", "Start", "End", "Duration (s)", "Object(s) Played With",
                                   "% Time Looking at It", "Looked at It?", "Other Things Looked At"]
    # what the Summary sheet used to show is in the summary JSON ("details")
    saved = json.loads(Path(result["files"]["json"]).read_text())
    assert {"Synchronisation", "Input files", "Detection effort", "Warnings"} <= set(saved["details"])
    text = " ".join(f"{k} {v}" for rows in saved["details"].values() for k, v in rows)
    assert "Detector calls in total" in text and "tobii_scene.mp4" in text
    # one row per time point: only in memory, not saved anywhere
    tl = result["timeline"]
    assert not {"Interaction Confidence", "Gaze Confidence"} & set(tl.columns)
    assert list(tl.columns)[:6] == ["Timestamp", "Interacted Object", "Gazed-at Object", "Looking at Played Object",
                                    "Time (s)", "Room Video Time (s)"]
    assert "timeline" not in saved and len(tl) == result["metrics"]["samples"]


def test_no_standalone_timeline_file(result):
    out = Path(result["files"]["excel"]).parent
    assert "csv" not in result["files"]
    assert not list(out.glob("*.csv"))
    assert sorted(result["files"]) == ["excel", "json"]


def test_data_used_by_the_app_is_kept(result):
    """Bout fields kept in the data although the workbook leaves them out (click-to-seek uses Start (s))."""
    b = result["bouts"][0]
    for key in ("Start (s)", "Time to First Look (s)", "Gaze Data Coverage (%)"):
        assert key in b
    summary = json.loads(Path(result["files"]["json"]).read_text())
    assert "Start (s)" in summary["bouts"][0]


# ---------------------------------------------------------------------------- run history
TZ = timezone(timedelta(hours=2))


@pytest.fixture()
def store(tmp_path):
    s = RunStore(tmp_path / "data")
    dates = [(2025, 11, 3), (2025, 11, 28), (2025, 12, 1), (2026, 1, 15), (2026, 11, 2), (2026, 11, 30),
             (2026, 12, 1)]
    for i, (y, m, d) in enumerate(dates):
        s.create_run(f"run {y}-{m:02d}-{d:02d}", {}, created=datetime(y, m, d, 10, i, tzinfo=TZ))
    # created late on 30 November local time (already 1 December in some other time zones)
    s.create_run("late november", {}, created=datetime(2026, 11, 30, 23, 30, tzinfo=TZ))
    return s


def names(runs):
    return sorted(r["name"] for r in runs)


def test_database_created_automatically(tmp_path):
    s = RunStore(tmp_path / "fresh")
    assert s.db_path.exists()
    with sqlite3.connect(s.db_path) as c:
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "run_files"} <= tables


def test_month_alone_spans_all_years(store):
    runs, total = store.list_runs(month=11)
    assert total == 5
    assert names(runs) == ["late november", "run 2025-11-03", "run 2025-11-28", "run 2026-11-02", "run 2026-11-30"]


def test_year_alone(store):
    runs, total = store.list_runs(year=2025)
    assert total == 3 and names(runs) == ["run 2025-11-03", "run 2025-11-28", "run 2025-12-01"]


def test_month_and_year_together(store):
    runs, total = store.list_runs(month=11, year=2026)
    assert total == 3 and names(runs) == ["late november", "run 2026-11-02", "run 2026-11-30"]


def test_no_filters_is_the_whole_history_newest_first(store):
    runs, total = store.list_runs()
    assert total == 8
    assert runs[0]["name"] == "run 2026-12-01" and runs[-1]["name"] == "run 2025-11-03"


def test_filters_apply_to_the_whole_history_before_paging(store):
    page1, total = store.list_runs(month=11, page=1, page_size=2)
    page2, _ = store.list_runs(month=11, page=2, page_size=2)
    page3, _ = store.list_runs(month=11, page=3, page_size=2)
    assert total == 5 and [len(page1), len(page2), len(page3)] == [2, 2, 1]
    assert names(page1 + page2 + page3) == names(store.list_runs(month=11)[0])


def test_years_and_statuses(store):
    assert store.years() == [2026, 2025]
    rid = store.list_runs()[0][0]["id"]
    store.set_status(rid, "running")
    store.set_status(rid, "failed", "boom")
    run = store.get_run(rid)
    assert run["status"] == "failed" and run["error"] == "boom" and run["finished_at"]
    with pytest.raises(ValueError):
        store.set_status(rid, "cancelled")


def test_files_stay_inside_their_run_folder(store, tmp_path):
    rid = store.list_runs()[0][0]["id"]
    f = store.run_dir(rid) / "output" / "report.xlsx"
    f.write_bytes(b"x")
    store.add_file(rid, "output", "excel", "report.xlsx", f)
    rec = store.files(rid)[0]
    assert rec["path"] == f"{rid}/output/report.xlsx" and rec["size_bytes"] == 1
    assert store.file_path(rid, rec["id"])[1] == f.resolve()
    other = store.list_runs()[0][1]["id"]
    assert store.file_path(other, rec["id"]) is None                 # not this run's file


def test_restart_recovery(store):
    a, b = (r["id"] for r in store.list_runs()[0][:2])
    store.set_status(a, "running")
    assert store.recover_after_restart() == 1
    assert store.get_run(a)["status"] == "failed" and "closed" in store.get_run(a)["error"]
    assert store.get_run(b)["status"] == "queued" and b in store.queued_ids()

"""End-to-end check of background runs against the real app (mock detector, temporary data folder):
concurrent runs, queueing, failure isolation, persistence across a restart, interrupted runs.

    pytest tests/test_background_runs.py        (about 1-2 minutes)
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gazeplay.run_manager import RunManager  # noqa: E402
from gazeplay.runs import RunStore  # noqa: E402
DATA = ROOT / "tests" / "synthetic"
SYNC = {"confirmed": True, "offset": 7.3, "ego_start": 5.0, "ego_end": 30.0, "audio_offset": 7.3}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_dispatcher_waits_for_input_staging(tmp_path):
    """A queued run must not be visible to the dispatcher until its files are recorded."""
    store = RunStore(tmp_path)
    manager = RunManager(store, max_concurrent=1)
    launched = []
    manager._launch = lambda run_id: launched.append(run_id)
    attempting_dispatch = threading.Event()

    def dispatch():
        attempting_dispatch.set()
        manager._dispatch()

    with manager.staging():
        run = store.create_run("being staged", {})
        thread = threading.Thread(target=dispatch)
        thread.start()
        assert attempting_dispatch.wait(timeout=2)
        time.sleep(0.05)
        assert launched == []
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert launched == [run["id"]]


class App:
    def __init__(self, data_dir: Path, max_runs: int):
        self.data_dir, self.max_runs = data_dir, max_runs
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def start(self):
        env = dict(os.environ, GAZEPLAY_BACKEND="mock", GAZEPLAY_DATA_DIR=str(self.data_dir),
                   GAZEPLAY_MAX_RUNS=str(self.max_runs))
        self.proc = subprocess.Popen([sys.executable, str(ROOT / "app.py"), "--no-browser", "--port", str(self.port)],
                                     env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for _ in range(100):
            try:
                self.get("/api/config")
                return self
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("app did not start")

    def kill(self):
        self.proc.kill()
        self.proc.wait(timeout=10)

    def get(self, path, raw=False):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            body = r.read()
        return body if raw else json.loads(body)

    def post(self, path, payload=None, data=None, headers=None):
        body = data if data is not None else json.dumps(payload or {}).encode()
        req = urllib.request.Request(self.base + path, data=body, method="POST",
                                     headers=headers or {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def upload(self, kind, path: Path):
        return self.post(f"/api/upload?kind={kind}", data=path.read_bytes(),
                         headers={"X-File-Name": path.name, "Content-Type": "application/octet-stream"})["id"]

    def start_run(self, ids, name, objects="ball, block, toy car"):
        return self.post("/api/run", {**ids, "objects": objects, "sync": SYNC, "name": name, "advanced": {}})["run_id"]

    def run(self, rid):
        return self.get(f"/api/runs/{rid}")

    def wait(self, rids, until=("completed", "failed"), timeout=300, watch=None):
        end = time.time() + timeout
        while time.time() < end:
            lst = {r["id"]: r for r in self.get("/api/runs?page_size=200")["runs"]}
            if watch:
                watch(lst)
            if all(lst[r]["status"] in until for r in rids):
                return lst
            time.sleep(0.3)
        raise TimeoutError({r: lst[r]["status"] for r in rids})


@pytest.fixture(scope="module")
def bad_gaze(tmp_path_factory):
    """A gaze export that passes the upload check but has too few valid samples to analyse."""
    p = tmp_path_factory.mktemp("bad") / "broken_gaze.tsv"
    p.write_text("Recording timestamp [ms]\tGaze point X [DACS px]\tGaze point Y [DACS px]\n"
                 + "".join(f"{i * 20}\t{500 + i}\t{400 + i}\n" for i in range(5)), encoding="utf-8")
    return p


def test_concurrent_queued_isolated_and_persistent(tmp_path, bad_gaze):
    if not (DATA / "gazedata.gz").exists():
        from make_synthetic import main as make_data
        make_data(DATA)
    app = App(tmp_path / "data", max_runs=2).start()
    try:
        ego, room = app.upload("ego", DATA / "tobii_scene.mp4"), app.upload("room", DATA / "room_camera.mp4")
        tsv, g3 = app.upload("gaze", DATA / "gaze_export.tsv"), app.upload("gaze", DATA / "gazedata.gz")
        bad = app.upload("gaze", bad_gaze)
        a = app.start_run({"ego": ego, "room": room, "gaze": tsv}, "Session A")
        b = app.start_run({"ego": ego, "room": room, "gaze": g3}, "Session B", objects="ball, block")
        c = app.start_run({"ego": ego, "room": room, "gaze": bad}, "Session C (broken gaze file)")
        seen = {"both_running": False, "c_queued_while_full": False}

        def watch(lst):
            running = [r for r in (a, b, c) if lst[r]["status"] == "running"]
            if lst[a]["status"] == lst[b]["status"] == "running":
                seen["both_running"] = True
            if len(running) == 2 and lst[c]["status"] == "queued":
                seen["c_queued_while_full"] = True
            assert len(running) <= 2                                  # never more than the limit

        final = app.wait([a, b, c], watch=watch)
        assert seen["both_running"], "two analyses processed at the same time"
        assert seen["c_queued_while_full"], "third analysis waited as Queued"
        assert final[a]["status"] == final[b]["status"] == "completed"
        assert final[c]["status"] == "failed" and "fewer than 10 valid gaze samples" in final[c]["error"]

        # each run has its own inputs and outputs
        ra, rb = app.run(a), app.run(b)
        assert ra["folder"] != rb["folder"]
        for r, gaze_name, objs in ((ra, "gaze_export.tsv", "ball, block, toy car"), (rb, "gazedata.gz", "ball, block")):
            kinds = {f["kind"]: f for f in r["files"]}
            assert {"pov_video", "room_video", "gaze_data", "excel", "review_video", "summary_json"} <= set(kinds)
            assert kinds["gaze_data"]["name"] == gaze_name
            xl = pd.ExcelFile(BytesIO(app.get(kinds["excel"]["url"], raw=True)))
            assert xl.sheet_names == ["Play Bouts", "Per Object"]          # no Summary / Timeline sheets
            details = " ".join(f"{k} {v}" for rows in r["result"]["details"].values() for k, v in rows)
            assert gaze_name in details and objs in details
        before = {r["id"]: (r["status"], r["finished_at"]) for r in app.get("/api/runs")["runs"]}

        # restart: history, original videos and outputs are still there, nothing is re-analysed
        app.kill()
        app.start()
        after = {r["id"]: (r["status"], r["finished_at"]) for r in app.get("/api/runs")["runs"]}
        assert after == before
        ra2 = app.run(a)
        assert ra2["result"]["metrics"] == ra["result"]["metrics"]
        for f in ra2["files"]:
            body = app.get(f["url"], raw=True)
            assert len(body) == f["size"], f["name"]
        video = next(f for f in ra2["files"] if f["kind"] == "pov_video")
        req = urllib.request.Request(app.base + video["inline_url"], headers={"Range": "bytes=0-99"})
        with urllib.request.urlopen(req) as r:                        # seekable playback in the browser
            assert r.status == 206 and len(r.read()) == 100
        lib = app.get("/api/runs?month=%d&year=%d" % (time.localtime().tm_mon, time.localtime().tm_year))
        assert lib["total"] == 3
    finally:
        app.kill()


def test_interrupted_and_queued_runs_after_a_restart(tmp_path):
    app = App(tmp_path / "data", max_runs=1).start()
    try:
        ids = {"ego": app.upload("ego", DATA / "tobii_scene.mp4"), "room": app.upload("room", DATA / "room_camera.mp4"),
               "gaze": app.upload("gaze", DATA / "gaze_export.tsv")}
        d = app.start_run(ids, "will be interrupted")
        e = app.start_run(ids, "waits in the queue")
        app.wait([d], until=("running",), timeout=60)
        assert app.run(e)["status"] == "queued"
        app.kill()                                                    # app closed mid-analysis
        app.start()
        final = app.wait([d, e], timeout=300)
        assert final[d]["status"] == "failed" and "closed while this analysis was running" in final[d]["error"]
        assert final[e]["status"] == "completed"                      # the queued run started after the restart
    finally:
        app.kill()


def test_second_copy_of_the_app_does_not_take_over(tmp_path):
    app = App(tmp_path / "data", max_runs=1).start()
    try:
        env = dict(os.environ, GAZEPLAY_BACKEND="mock", GAZEPLAY_DATA_DIR=str(app.data_dir))
        out = subprocess.run([sys.executable, str(ROOT / "app.py"), "--no-browser", "--port", str(free_port())],
                             env=env, capture_output=True, text=True, timeout=60)
        assert "already running" in out.stdout and app.base in out.stdout
    finally:
        app.kill()


def post_error(app, path, payload):
    """(status, error message) of a request that the app refuses."""
    import urllib.error
    try:
        app.post(path, payload)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())["error"]
    raise AssertionError("request was accepted")


def test_second_room_video_and_start_status(tmp_path):
    """The optional second room video through the app: required inputs, storage, analysis of both
    cameras, a lone second room video, and the started / queued answer shown in the popup."""
    if not (DATA / "room_camera_2.mp4").exists():
        sys.path.insert(0, str(ROOT / "tests"))
        from make_synthetic import make_multicam
        make_multicam(DATA)
    app = App(tmp_path / "data", max_runs=1).start()
    try:
        ego, gaze = app.upload("ego", DATA / "tobii_scene.mp4"), app.upload("gaze", DATA / "gaze_export.tsv")
        room = app.upload("room", DATA / "room_occluded.mp4")
        room2 = app.upload("room2", DATA / "room_camera_2.mp4")
        sync2 = {**SYNC, "room2": {"offset": 4.1, "audio_offset": 4.1, "audio_confidence": "high"}}
        base = {"objects": "ball, block, toy car", "name": "", "advanced": {"child_selection": "smallest"}}

        # at least one room video, the POV video and the gaze data are required
        assert post_error(app, "/api/run", {**base, "ego": ego, "gaze": gaze, "sync": SYNC}) == \
            (400, "Please add at least one room video first.")
        assert post_error(app, "/api/run", {**base, "room": room, "gaze": gaze, "sync": SYNC})[1] == \
            "Please add the eye-tracking video first."
        assert post_error(app, "/api/run", {**base, "ego": ego, "room": room, "sync": SYNC})[1] == \
            "Please add the gaze data file first."
        for objects in ("", " , ;"):                             # the object list is required (no default list)
            assert post_error(app, "/api/run", {**base, "objects": objects, "ego": ego, "room": room, "gaze": gaze,
                                                "sync": SYNC}) == (400, "Please type the objects (toys) used in the session first.")
        assert "room video 2" in post_error(app, "/api/run", {**base, "ego": ego, "room": room, "room2": room2,
                                                              "gaze": gaze, "sync": SYNC})[1]
        bad = {**sync2, "room2": {"offset": 60.0}}                # selected part outside room video 2
        assert "outside room video 2" in post_error(app, "/api/run", {**base, "ego": ego, "room": room,
                                                                      "room2": room2, "gaze": gaze, "sync": bad})[1]
        assert "same upload" in post_error(app, "/api/run", {**base, "ego": ego, "room": room, "room2": room,
                                                             "gaze": gaze, "sync": {**sync2, "room2": SYNC}})[1]
        assert app.get("/api/runs")["total"] == 0                 # nothing was created by refused requests

        first = app.post("/api/run", {**base, "ego": ego, "room": room, "room2": room2, "gaze": gaze,
                                      "sync": sync2, "name": "Two cameras"})
        assert first["run"]["status"] == "running"                # a slot was free: started at once
        only2 = app.post("/api/run", {**base, "ego": ego, "room2": room2, "gaze": gaze, "name": "Room 2 only",
                                      "sync": {k: v for k, v in sync2.items() if k not in ("offset", "audio_offset")}
                                      | {"room2": {"offset": 4.1}}})
        assert only2["run"]["status"] == "queued" and only2["run"]["progress"]["queue_position"] == 1
        final = app.wait([first["run_id"], only2["run_id"]], timeout=400)
        assert final[first["run_id"]]["status"] == final[only2["run_id"]]["status"] == "completed"

        r = app.run(first["run_id"])
        kinds = {f["kind"]: f for f in r["files"]}
        assert kinds["room2_video"]["name"] == "room_camera_2.mp4" and kinds["room2_video"]["label"] == "Room video 2"
        assert (Path(r["folder"]) / "input" / "room2" / "room_camera_2.mp4").exists()
        assert r["sync_used"]["room2"]["offset"] == 4.1
        assert [v["key"] for v in r["result"]["views"]] == ["room", "room2"]
        xl = pd.ExcelFile(BytesIO(app.get(kinds["excel"]["url"], raw=True)))
        assert "Room Detections" in xl.sheet_names
        lib = {x["id"]: x for x in app.get("/api/runs")["runs"]}
        assert lib[first["run_id"]]["inputs"]["room2_video"] == "room_camera_2.mp4"

        r2 = app.run(only2["run_id"])                             # a lone second room video is the room video
        kinds2 = {f["kind"]: f for f in r2["files"]}
        assert kinds2["room_video"]["name"] == "room_camera_2.mp4" and "room2_video" not in kinds2
        assert r2["sync_used"]["offset"] == 4.1 and "views" not in r2["result"]
    finally:
        app.kill()

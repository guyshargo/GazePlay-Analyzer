"""Local web interface (runs on http://127.0.0.1 only; nothing leaves the computer)."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import threading
import time
import urllib.parse
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_file

from ..config import (APP_NAME, APP_VERSION, DATA_DIR, WORKSPACE_DIR, Settings,
                      parse_object_list)
from ..gaze_data import summarize_gaze_file
from ..pipeline import STAGES
from ..run_manager import RunManager
from ..runs import RunStore
from ..sync import AUDIO_SR, extract_audio, ffmpeg_exe, offset_from_envelopes, onset_envelope  # noqa: F401
from ..video_io import probe_video

HERE = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(HERE / "templates"), static_folder=str(HERE / "static"))
app.config["MAX_CONTENT_LENGTH"] = None
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".webm", ".mts", ".mpg", ".mpeg"}
GAZE_EXT = {".tsv", ".csv", ".txt", ".xlsx", ".xls", ".xlsm", ".gz", ".json", ".jsonl", ".ndjson"}
UPLOAD_DIR = WORKSPACE_DIR / "uploads"
VIDEO_KINDS = ("ego", "room", "room2")     # room2: the optional second room camera

UPLOADS: dict[str, dict] = {}
_registry_lock = threading.Lock()
_AUDIO: dict[str, dict] = {}        # upload id -> {"env", "wave", "duration"} (sync window)
_THUMBS: dict[tuple, bytes] = {}
_PROXY: dict[str, dict] = {}        # upload id -> {"state", "progress", "path", "error"}
_SYNC_JOBS: dict[str, dict] = {}    # "ego_id|room_id" -> automatic audio-sync job (runs once per pair)
_media_locks: dict[str, threading.Lock] = {}


_RUNS: dict[str, object] = {}
_runs_lock = threading.Lock()


def runs() -> tuple[RunStore, RunManager]:
    """The run history (SQLite) and the background scheduler, created and started on first use.
    Never at import time: the worker processes import this package too."""
    with _runs_lock:
        if not _RUNS:
            store = RunStore(DATA_DIR)
            manager = RunManager(store)
            manager.start()
            _RUNS.update(store=store, manager=manager)
        return _RUNS["store"], _RUNS["manager"]


def _safe_name(name: str) -> str:
    name = Path(name).name
    keep = "".join(c if (c.isalnum() or c in "-_. ") else "_" for c in name).strip()
    return keep[:120] or "file"


def _fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


# ---------------------------------------------------------------------------
# Pages & config
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html", app_name=APP_NAME, version=APP_VERSION)


@app.get("/api/config")
def config():
    import importlib.util
    has_ultra = importlib.util.find_spec("ultralytics") is not None
    return jsonify({
        "app": APP_NAME, "version": APP_VERSION,
        "defaults": Settings().to_dict(),
        "stages": [{"id": k, "label": label} for k, label, _ in STAGES],
        "detector_ready": has_ultra or os.environ.get("GAZEPLAY_BACKEND") == "mock",
        "data_dir": str(DATA_DIR),
        "max_concurrent_runs": runs()[1].max_concurrent,
    })


# ---------------------------------------------------------------------------
# Uploads (raw streamed body, so multi-GB videos never sit in memory)
# ---------------------------------------------------------------------------
@app.post("/api/upload")
def upload():
    kind = request.args.get("kind", "")
    if kind not in ("ego", "room", "room2", "gaze"):
        return jsonify(error="Unknown file slot."), 400
    name = urllib.parse.unquote(request.headers.get("X-File-Name", "file"))
    ext = Path(name).suffix.lower()
    allowed = GAZE_EXT if kind == "gaze" else VIDEO_EXT
    if ext not in allowed:
        what = ("a gaze data file (Glasses 3 gazedata.gz, or a Pro Lab .tsv/.csv/.xlsx export)" if kind == "gaze"
                else "a video file (.mp4, .mov, .avi...)")
        return jsonify(error=f"'{Path(name).name}' is not {what}."), 400
    uid = uuid.uuid4().hex[:12]
    folder = UPLOAD_DIR / uid
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / _safe_name(name)
    size = 0
    try:
        with open(dest, "wb") as fh:
            while True:
                chunk = request.stream.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                size += len(chunk)
        if size == 0:
            raise ValueError("The file is empty.")
        if kind == "gaze":
            info = summarize_gaze_file(dest)
            if not info.get("ok"):
                raise ValueError(info.get("error", "Unrecognised gaze file."))
            rate = f" at {info['sampling_rate_hz']:.0f} Hz" if info.get("sampling_rate_hz") else ""
            source = "Glasses 3 | " if "Glasses 3" in info.get("format", "") else ""
            summary = (f"{source}{info['rows']:,} samples{rate} | {_fmt_dur(info.get('duration_s', 0))} | "
                       f"{info.get('valid_pct', 0):.0f}% valid gaze")
        else:
            vi = probe_video(str(dest))
            info = vi.to_dict()
            summary = f"{_fmt_dur(vi.duration)} | {vi.width}x{vi.height} | {vi.fps:.0f} fps"
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        return jsonify(error=str(exc)), 400
    UPLOADS[uid] = {"id": uid, "kind": kind, "name": Path(name).name, "path": str(dest), "size": size,
                    "info": info, "summary": summary}
    return jsonify({k: v for k, v in UPLOADS[uid].items() if k != "path"})


@app.delete("/api/upload/<uid>")
def delete_upload(uid):
    item = UPLOADS.pop(uid, None)
    _AUDIO.pop(uid, None)
    _PROXY.pop(uid, None)
    for key in [k for k in _SYNC_JOBS if uid in k.split("|")]:
        _SYNC_JOBS.pop(key, None)
    for key in [k for k in _THUMBS if k[0] == uid]:
        _THUMBS.pop(key, None)
    if item:
        shutil.rmtree(Path(item["path"]).parent, ignore_errors=True)
    return jsonify(ok=True)


# ---------------------------------------------------------------------------
# Sync window: streaming, thumbnails, waveform, sound-based suggestion, preview proxy
# ---------------------------------------------------------------------------
def _upload_or_404(uid: str) -> dict:
    item = UPLOADS.get(uid)
    if not item or item["kind"] not in VIDEO_KINDS or not Path(item["path"]).exists():
        abort(404)
    return item


def _lock_for(uid: str) -> threading.Lock:
    with _registry_lock:
        return _media_locks.setdefault(uid, threading.Lock())


@app.get("/api/media/<uid>")
def media(uid):
    item = _upload_or_404(uid)
    path = item["path"]
    if request.args.get("proxy") == "1":
        p = _PROXY.get(uid, {})
        if p.get("state") != "done":
            abort(404)
        path = p["path"]
    # MP4-family containers (.mp4/.mov/.m4v) are sniffed fine by browsers as video/mp4
    mime = {".webm": "video/webm", ".ogv": "video/ogg"}.get(Path(path).suffix.lower(), "video/mp4")
    return send_file(path, mimetype=mime, conditional=True)


@app.get("/api/thumbs/<uid>")
def thumbs(uid):
    item = _upload_or_404(uid)
    n = max(4, min(40, int(request.args.get("n", 12))))
    key = (uid, n)
    if key not in _THUMBS:
        with _lock_for(uid):
            if key not in _THUMBS:
                h = 72
                cap = cv2.VideoCapture(item["path"])
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or int(item["info"].get("frames", 1))
                w = max(2, int(round(h * item["info"]["width"] / max(1, item["info"]["height"]))))
                tiles = []
                for i in range(n):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n))
                    ok, fr = cap.read()
                    tiles.append(cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA) if ok
                                 else np.zeros((h, w, 3), np.uint8))
                cap.release()
                ok, buf = cv2.imencode(".jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 72])
                _THUMBS[key] = buf.tobytes()
    return Response(_THUMBS[key], mimetype="image/jpeg", headers={"Cache-Control": "max-age=3600"})


def _audio_info(uid: str) -> dict:
    if uid not in _AUDIO:
        with _lock_for(uid):
            if uid not in _AUDIO:
                audio = extract_audio(UPLOADS[uid]["path"])
                if audio is None:
                    _AUDIO[uid] = {"env": None, "wave": [], "duration": 0.0}
                else:
                    bins = 1200
                    n = len(audio) // bins * bins
                    peaks = np.abs(audio[:n]).reshape(bins, -1).max(axis=1) if n else np.zeros(bins)
                    ref = float(np.percentile(peaks, 99)) or 1.0
                    wave = np.sqrt(np.clip(peaks / ref, 0, 1))  # sqrt: quiet sounds stay visible
                    _AUDIO[uid] = {"env": onset_envelope(audio), "wave": [round(float(v), 3) for v in wave],
                                   "duration": len(audio) / AUDIO_SR}
    return _AUDIO[uid]


@app.get("/api/waveform/<uid>")
def waveform(uid):
    _upload_or_404(uid)
    info = _audio_info(uid)
    return jsonify(has_audio=info["env"] is not None, peaks=info["wave"], duration=info["duration"])


def _run_sync_job(key: str, ego_id: str, room_id: str):
    """Automatic audio synchronisation, in the background: read both sound tracks (in parallel),
    then cross-correlate them. Started once per video pair; never re-run by manual adjustments."""
    job = _SYNC_JOBS[key]
    try:
        job.update(step="Reading the sound tracks of both videos...", progress=0.1)
        done = {}

        def read(uid):
            done[uid] = _audio_info(uid)
            job["progress"] = round(job["progress"] + 0.35, 2)

        threads = [threading.Thread(target=read, args=(u,), daemon=True) for u in (ego_id, room_id)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        a, b = done.get(ego_id), done.get(room_id)
        job.update(step="Comparing the two sound tracks...", progress=0.85)
        if not a or not b or a["env"] is None or b["env"] is None:
            room_name = "room video 2" if UPLOADS.get(room_id, {}).get("kind") == "room2" else "room video"
            which = "eye-tracking video" if (not a or a["env"] is None) else room_name
            job.update(state="done", progress=1.0, available=False, offset_s=0.0, confidence="none",
                       message=f"The {which} has no usable sound track, so the videos could not be synchronised "
                               f"automatically. The offset starts at 0 s - align the videos by eye.")
            return
        offset, conf, z = offset_from_envelopes(a["env"], b["env"])
        job.update(state="done", progress=1.0, available=True, offset_s=round(float(offset), 3),
                   confidence=conf, score=round(float(z), 1), message="")
    except Exception as exc:  # report, never crash the server
        job.update(state="done", progress=1.0, available=False, offset_s=0.0, confidence="none",
                   message=f"Automatic synchronisation failed ({exc}). The offset starts at 0 s - align the videos by eye.")


@app.post("/api/sync/start")
def sync_start():
    data = request.get_json(force=True, silent=True) or {}
    ego, room = _upload_or_404(data.get("ego", "")), _upload_or_404(data.get("room", ""))
    key = f"{ego['id']}|{room['id']}"
    with _registry_lock:
        if key not in _SYNC_JOBS:
            _SYNC_JOBS[key] = {"id": key, "state": "running", "step": "Starting...", "progress": 0.0,
                               "started": time.time()}
            threading.Thread(target=_run_sync_job, args=(key, ego["id"], room["id"]), daemon=True).start()
    return jsonify(_SYNC_JOBS[key])


@app.get("/api/sync/status")
def sync_status():
    job = _SYNC_JOBS.get(request.args.get("key", ""))
    if not job:
        return jsonify(error="Unknown synchronisation job."), 404
    return jsonify(job)


def _make_proxy(uid: str):
    item = UPLOADS[uid]
    out = Path(item["path"]).parent / "preview_proxy.mp4"
    st = _PROXY[uid]
    exe = ffmpeg_exe()
    if not exe:
        st.update(state="error", error="ffmpeg is not available to convert this video.")
        return
    dur = float(item["info"].get("duration_s") or 1.0)
    cmd = [exe, "-y", "-v", "error", "-nostdin", "-i", item["path"], "-vf", "scale=-2:'min(540,ih)'",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-g", "25", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", "-progress", "pipe:1", str(out)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in proc.stdout:
            if line.startswith("out_time_ms="):
                try:
                    st["progress"] = min(0.99, int(line.split("=")[1]) / 1e6 / dur)
                except ValueError:
                    pass
        proc.wait()
        if proc.returncode == 0 and out.exists():
            st.update(state="done", progress=1.0, path=str(out))
        else:
            st.update(state="error", error=(proc.stderr.read() or "conversion failed")[-300:])
    except Exception as exc:
        st.update(state="error", error=str(exc))


@app.post("/api/proxy/<uid>")
def start_proxy(uid):
    _upload_or_404(uid)
    with _lock_for(uid):
        if uid not in _PROXY or _PROXY[uid]["state"] == "error":
            _PROXY[uid] = {"state": "running", "progress": 0.0}
            threading.Thread(target=_make_proxy, args=(uid,), daemon=True).start()
    return jsonify(_PROXY[uid])


@app.get("/api/proxy/<uid>")
def proxy_status(uid):
    _upload_or_404(uid)
    st = _PROXY.get(uid, {"state": "none"})
    return jsonify({k: v for k, v in st.items() if k != "path"})


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
def _settings_from_request(data: dict, items: dict, sync: dict | None) -> Settings:
    adv = data.get("advanced") or {}
    s = Settings()
    s.objects = parse_object_list(data.get("objects", ""))
    if not s.objects:                       # required: there is no automatic or default object list
        raise ValueError("Please type the objects (toys) used in the session first.")
    apply_confirmed_sync(s, sync, items["ego"]["info"], items["room"]["info"],
                         items["room2"]["info"] if "room2" in items else None)
    s.gaze_offset_s = float(adv.get("gaze_offset_s") or 0.0)
    if adv.get("child_selection") in ("only", "smallest", "largest"):
        s.child_selection = adv["child_selection"]
    s.contact_distance = {"strict": 0.20, "normal": 0.30, "lenient": 0.45}.get(adv.get("contact", "normal"), 0.30)
    if adv.get("gaze_tolerance_pct") not in (None, ""):
        s.gaze_tolerance = max(0.005, min(0.10, float(adv["gaze_tolerance_pct"]) / 100.0))
    s.include_people = bool(adv.get("include_people", False))
    s.fixations_only = bool(adv.get("fixations_only", False))
    s.make_review_video = True          # the side-by-side review video is always produced
    return s


SYNC_TOLERANCE_S = 0.06   # float rounding / container duration differences


def apply_confirmed_sync(s: Settings, sync: dict | None, ego_info: dict, room_info: dict,
                         room2_info: dict | None = None):
    """Use exactly the synchronisation the user confirmed: room time = eye-tracking time + offset,
    analysed part = [ego_start, ego_end] on the eye-tracking clock (and the same moments + offset
    on the room clock). With a second room video (room2_info), `sync["room2"]["offset"]` places it
    on the same clock (room 2 time = eye-tracking time + its own offset); the analysed part must
    lie inside every video."""
    if not sync or not sync.get("confirmed"):
        raise ValueError("Please confirm the video synchronisation first.")
    try:
        off = round(float(sync["offset"]), 6)
        e0, e1 = float(sync["ego_start"]), float(sync["ego_end"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("The confirmed synchronisation is incomplete - please confirm it again.")
    r2, off2 = None, None
    if room2_info is not None:
        r2 = sync.get("room2")
        if not isinstance(r2, dict):
            raise ValueError("Please confirm the synchronisation of room video 2 as well.")
        try:
            off2 = round(float(r2["offset"]), 6)
        except (KeyError, TypeError, ValueError):
            raise ValueError("The confirmed synchronisation of room video 2 is incomplete - please confirm it again.")
    d_ego, d_room = float(ego_info.get("duration_s") or 0), float(room_info.get("duration_s") or 0)
    if not (-SYNC_TOLERANCE_S <= e0 < e1 <= d_ego + SYNC_TOLERANCE_S):
        raise ValueError(f"The selected eye-tracking part ({e0:.2f}-{e1:.2f} s) is outside the video.")
    if not (e0 + off >= -SYNC_TOLERANCE_S and e1 + off <= d_room + SYNC_TOLERANCE_S):
        raise ValueError(f"With an offset of {off:+.3f} s the selected part falls outside the room video.")
    e0 = max(e0, 0.0, -off)
    e1 = min(e1, d_ego, d_room - off)
    if off2 is not None:
        d_room2 = float(room2_info.get("duration_s") or 0)
        if not (e0 + off2 >= -SYNC_TOLERANCE_S and e1 + off2 <= d_room2 + SYNC_TOLERANCE_S):
            raise ValueError(f"With an offset of {off2:+.3f} s the selected part falls outside room video 2.")
        e0 = max(e0, -off2)
        e1 = min(e1, d_room2 - off2)
    if e1 - e0 < 1.0:
        raise ValueError("The selected part is shorter than 1 second.")
    s.sync_mode = "segments"
    s.sync_offset_s = off
    s.ego_start_s, s.ego_end_s = e0, e1
    s.room_start_s, s.room_end_s = e0 + off, e1 + off
    if sync.get("audio_offset") is not None:
        s.audio_offset_s = float(sync["audio_offset"])
        s.audio_confidence = str(sync.get("audio_confidence") or "n/a")
    if off2 is not None:
        s.room2_offset_s = off2
        s.room2_start_s, s.room2_end_s = e0 + off2, e1 + off2
        if r2.get("audio_offset") is not None:
            s.room2_audio_offset_s = float(r2["audio_offset"])
            s.room2_audio_confidence = str(r2.get("audio_confidence") or "n/a")


ROOM_SYNC_KEYS = ("offset", "room_start", "room_end", "audio_offset", "audio_confidence")


def promote_room2_sync(sync):
    """Only the second room slot was filled: that video is the room video, with its own sync."""
    if not isinstance(sync, dict) or not isinstance(sync.get("room2"), dict):
        return sync
    out = {k: v for k, v in sync.items() if k != "room2" and k not in ROOM_SYNC_KEYS}
    out.update({k: v for k, v in sync["room2"].items() if k in ROOM_SYNC_KEYS})
    return out


INPUT_SLOTS = {"ego": "pov_video", "room": "room_video", "room2": "room2_video", "gaze": "gaze_data"}
INPUT_FOLDERS = {"ego": "pov", "room": "room", "room2": "room2", "gaze": "gaze"}
SLOT_KINDS = {"ego": ("ego",), "room": ("room", "room2"), "room2": ("room", "room2"), "gaze": ("gaze",)}
FILE_LABELS = {"pov_video": "POV / eye-tracking video", "room_video": "Room video",
               "room2_video": "Room video 2", "gaze_data": "Gaze data",
               "excel": "Excel report", "review_video": "Review video", "summary_json": "Summary (JSON)",
               "log": "Analysis log", "pov_preview": "POV video (browser preview copy)",
               "room_preview": "Room video (browser preview copy)",
               "room2_preview": "Room video 2 (browser preview copy)"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def default_run_name(when: datetime | None = None) -> str:
    r"""The name an analysis gets when none is typed: its date and time, DD\MM\YYYY_HH:MM."""
    return (when or datetime.now()).strftime("%d\\%m\\%Y_%H:%M")


def _place(src: Path, dest: Path):
    """Put an uploaded file into the run folder: a hard link when possible (instant, no extra disk
    space, and the run keeps its copy when the upload is removed), otherwise a copy."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _file_dict(run_id: str, f: dict) -> dict:
    url = f"/api/runs/{run_id}/files/{f['id']}"
    return {"id": f["id"], "role": f["role"], "kind": f["kind"], "name": f["name"], "size": f["size_bytes"],
            "label": FILE_LABELS.get(f["kind"], f["kind"]), "url": url,
            "inline_url": url + "?inline=1"}


def _run_payload(run: dict, detail: bool = False) -> dict:
    store, manager = runs()
    out = {k: run[k] for k in ("id", "name", "display_name", "created_at", "status", "started_at",
                               "finished_at", "error")}
    if "inputs" in run:
        out["inputs"] = run["inputs"]
    if run["status"] in ("queued", "running"):
        out["progress"] = manager.live(run["id"], run["status"])
    if detail:
        files = [_file_dict(run["id"], f) for f in run.get("files", [])]
        out["files"] = files
        params = store.params(run["id"])
        out["objects"] = params.get("objects") or []
        out["sync_used"] = params.get("sync_used")
        out["folder"] = str(store.run_dir(run["id"]))
        if run["status"] == "completed":
            out["result"] = _load_result(run, files)
    return out


def _load_result(run: dict, files: list[dict]) -> dict | None:
    """The results page data, from the run's saved summary (no re-analysis)."""
    store, _ = runs()
    by_kind = {f["kind"]: f for f in files}
    if "summary_json" not in by_kind:
        return None
    found = store.file_path(run["id"], by_kind["summary_json"]["id"])
    if not found:
        return None
    try:
        result = json.loads(found[1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    keys = {"excel": "excel", "review_video": "video", "summary_json": "json"}
    result["downloads"] = {keys[k]: by_kind[k]["url"] for k in keys if k in by_kind}
    result["file_names"] = {keys[k]: by_kind[k]["name"] for k in keys if k in by_kind}
    result["out_dir"] = str(store.run_dir(run["id"]) / "output")
    result["sync_used"] = store.params(run["id"]).get("sync_used")
    return result


def run_inputs(data: dict) -> tuple[dict, dict | None]:
    """The uploads of a run request and its confirmed sync. Required: the POV video, the gaze data
    and at least one room video; a second room video is optional. When only the second room slot
    was filled, that video is the room video."""
    items = {}
    for kind in ("ego", "room", "room2", "gaze"):
        uid = data.get(kind)
        if not uid:
            continue
        item = UPLOADS.get(uid)
        if not item or not Path(item["path"]).exists() or item["kind"] not in SLOT_KINDS[kind]:
            what = {"ego": "eye-tracking video", "room": "room video", "room2": "room video 2",
                    "gaze": "gaze data file"}[kind]
            raise ValueError(f"The {what} is no longer available - please add it again.")
        items[kind] = item
    if "ego" not in items:
        raise ValueError("Please add the eye-tracking video first.")
    if "room" not in items and "room2" not in items:
        raise ValueError("Please add at least one room video first.")
    if "gaze" not in items:
        raise ValueError("Please add the gaze data file first.")
    sync = data.get("sync")
    if "room" not in items:
        items["room"] = items.pop("room2")
        sync = promote_room2_sync(sync)
    if "room2" in items and items["room2"]["id"] == items["room"]["id"]:
        raise ValueError("Room video 2 is the same upload as the room video. Add a different video, or remove it.")
    return items, sync


@app.post("/api/run")
def run():
    data = request.get_json(force=True, silent=True) or {}
    try:
        items, sync = run_inputs(data)
        settings = _settings_from_request(data, items, sync)
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 400
    store, manager = runs()
    # the page sends the time of the Run analysis click as the default name (DD\MM\YYYY_HH:MM);
    # a request without a name gets the time it arrived, in the same format
    name = str(data.get("name") or "").strip()[:120] or default_run_name()
    sync_used = {"offset": settings.sync_offset_s, "ego_start": settings.ego_start_s,
                 "ego_end": settings.ego_end_s, "room_start": settings.room_start_s,
                 "room_end": settings.room_end_s}
    if "room2" in items:
        sync_used["room2"] = {"offset": settings.room2_offset_s, "room_start": settings.room2_start_s,
                              "room_end": settings.room2_end_s}
    params = {"settings": settings.to_dict(), "objects": settings.objects, "sync_used": sync_used}
    record = store.create_run(name, params)
    run_id = record["id"]
    try:
        for kind, item in items.items():
            # one subfolder per input keeps the original file names (outputs are named after them)
            dest = store.run_dir(run_id) / "input" / INPUT_FOLDERS[kind] / _safe_name(item["name"])
            _place(Path(item["path"]), dest)
            store.add_file(run_id, "input", INPUT_SLOTS[kind], item["name"], dest)
            proxy = _PROXY.get(item["id"], {})
            if kind in VIDEO_KINDS and proxy.get("state") == "done" and Path(proxy["path"]).exists():
                prev = store.run_dir(run_id) / "preview" / f"{INPUT_FOLDERS[kind]}_preview.mp4"
                _place(Path(proxy["path"]), prev)
                store.add_file(run_id, "preview", f"{INPUT_FOLDERS[kind]}_preview",
                               f"{Path(item['name']).stem}_preview.mp4", prev)
    except OSError as exc:
        store.set_status(run_id, "failed", f"Could not store the input files: {exc}")
        return jsonify(error=f"Could not store the input files: {exc}"), 500
    # wait (briefly) for the scheduler, so the answer says whether the analysis started or is queued
    manager.submit(run_id, wait_s=3.0)
    return jsonify(run_id=run_id, run=_run_payload(store.get_run(run_id)))


@app.get("/api/runs")
def list_runs():
    store, manager = runs()

    def as_int(name, lo, hi):
        v = request.args.get(name, "")
        try:
            v = int(v)
        except ValueError:
            return None
        return v if lo <= v <= hi else None

    month, year = as_int("month", 1, 12), as_int("year", 1900, 9999)
    status = request.args.get("status") or None
    page = as_int("page", 1, 10**6) or 1
    page_size = as_int("page_size", 1, 200) or 25
    items, total = store.list_runs(month=month, year=year, status=status, page=page, page_size=page_size)
    years = store.years()
    this_year = datetime.now().year
    if this_year not in years:
        years = sorted(set(years) | {this_year}, reverse=True)
    _, active = store.list_runs(status="active", page_size=1)
    return jsonify(runs=[_run_payload(r) for r in items], total=total, page=page, page_size=page_size,
                   years=years, months=MONTHS, active=active,
                   max_concurrent=manager.max_concurrent)


@app.get("/api/runs/<run_id>")
def get_run(run_id):
    store, _ = runs()
    run = store.get_run(run_id)
    if not run:
        return jsonify(error="Unknown analysis."), 404
    return jsonify(_run_payload(run, detail=True))


@app.patch("/api/runs/<run_id>")
def update_run(run_id):
    """Change a run's details: for now its name."""
    store, _ = runs()
    data = request.get_json(force=True, silent=True) or {}
    if "name" not in data:
        return jsonify(error="Nothing to change."), 400
    try:
        run = store.rename_run(run_id, str(data.get("name") or ""))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    if not run:
        return jsonify(error="Unknown analysis."), 404
    return jsonify(_run_payload(run))


def _delete_one(run_id: str) -> dict:
    _, manager = runs()
    try:
        left = manager.delete(run_id)
    except KeyError:
        return {"id": run_id, "deleted": False, "error": "Unknown analysis."}
    except RuntimeError as exc:
        return {"id": run_id, "deleted": False, "error": str(exc)}
    out = {"id": run_id, "deleted": True}
    if left:
        out["warning"] = f"Some files could not be removed (still in use?). Delete this folder by hand: {left}"
    return out


@app.delete("/api/runs/<run_id>")
def delete_run(run_id):
    """Delete a run and its folder: inputs and outputs. A running run must be cancelled first."""
    res = _delete_one(run_id)
    if not res["deleted"]:
        return jsonify(error=res["error"]), 404 if res["error"] == "Unknown analysis." else 409
    return jsonify(res)


@app.post("/api/runs/delete")
def delete_runs():
    """Delete several runs: {"ids": [...]}. Each one is deleted or skipped with its reason."""
    data = request.get_json(force=True, silent=True) or {}
    ids = data.get("ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        return jsonify(error="No analyses selected."), 400
    results = [_delete_one(i) for i in dict.fromkeys(ids)]
    return jsonify(deleted=[r["id"] for r in results if r["deleted"]],
                   skipped=[r for r in results if not r["deleted"]],
                   warnings=[r["warning"] for r in results if r.get("warning")])


@app.post("/api/runs/<run_id>/cancel")
def cancel_run(run_id):
    store, manager = runs()
    if not store.get_run(run_id):
        return jsonify(error="Unknown analysis."), 404
    return jsonify(ok=manager.cancel(run_id))


@app.get("/api/runs/<run_id>/files/<int:file_id>")
def run_file(run_id, file_id):
    store, _ = runs()
    found = store.file_path(run_id, file_id)
    if not found or not found[1].exists():
        abort(404)
    rec, path = found
    inline = request.args.get("inline") == "1"
    mime = None
    if inline and path.suffix.lower() in VIDEO_EXT:
        mime = {".webm": "video/webm"}.get(path.suffix.lower(), "video/mp4")
    return send_file(path, mimetype=mime, as_attachment=not inline, download_name=rec["name"], conditional=True)


@app.post("/api/runs/<run_id>/open-folder")
def open_run_folder(run_id):
    store, _ = runs()
    if not store.get_run(run_id):
        abort(404)
    folder = str(store.run_dir(run_id))
    try:
        if platform.system() == "Windows":
            os.startfile(folder)  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])
        return jsonify(ok=True, path=folder)
    except Exception as exc:
        return jsonify(ok=False, error=str(exc), path=folder)


def cleanup_old_uploads(max_age_h: float = 24):
    if not UPLOAD_DIR.exists():
        return
    cutoff = time.time() - max_age_h * 3600
    for d in UPLOAD_DIR.iterdir():
        try:
            if d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
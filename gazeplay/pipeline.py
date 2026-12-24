"""End-to-end analysis: files in -> Excel / CSV / review video out."""
from __future__ import annotations

import math
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from dataclasses import replace

from .config import NO_GAZE, OUTSIDE_VIEW, PERSON_LABEL, Settings
from . import multiview
from .gaze_analysis import GazeAnalyzer, GazeSample, draw_gaze, in_view, searched_area_contains
from .gaze_data import load_gaze
from .keyframes import KeyframeSelector
from .multiview import View
from .report import summary_rows, write_excel, write_json
from .review_video import FrameStore, compose
from .room_analysis import CHILD_NOT_VISIBLE, RoomAnalyzer, RoomSample, change_region, draw_room
from .sync import resolve_room2_sync, resolve_sync
from .timeline import (COL_GAZE, COL_INTER, COL_MATCH, COL_T, build_timeline, color_palette,
                       hex_to_bgr, per_object_stats, play_bouts, play_sections, segments,
                       summary_metrics)
from .video_io import SampledReader, probe_video

STAGES = [
    ("load", "Reading files"),
    ("objects", "Identifying objects in the room"),
    ("room", "Room video: what is the child playing with?"),
    ("gaze", "Eye-tracking video: what is the child looking at?"),
    ("report", "Combining results and exporting"),
]
STAGE_LABELS = dict(STAGES)


class Cancelled(Exception):
    pass


class Progress:
    """Progress based on completed work units, not fixed percentages assigned to stages."""

    def __init__(self, callback=None, cancel: threading.Event | None = None):
        self.callback = callback or (lambda **kw: None)
        self.cancel = cancel
        self.stage = None
        self.eta = None
        self.message = ""
        self.logs: list[str] = []
        self._last_emit = 0.0
        self.t0 = time.time()
        self.plan: dict[str, float] = {}
        self.done: dict[str, float] = {}
        self.total_work = 0.0

    def set_plan(self, plan: dict[str, int | float]):
        """Set the real work counts once the selected session range is known."""
        self.plan = {key: max(0.0, float(value)) for key, value in plan.items()}
        self.total_work = sum(self.plan.values())
        self.done = {key: min(value, self.plan[key]) for key, value in self.done.items() if key in self.plan}
        self.emit(force=True)

    def stage_fraction(self) -> float:
        total = self.plan.get(self.stage, 0.0)
        if total <= 0:
            return 0.0
        return min(1.0, max(0.0, self.done.get(self.stage, 0.0) / total))

    def overall(self) -> float:
        if self.total_work <= 0:
            return 0.0
        completed = sum(min(self.done.get(key, 0.0), total) for key, total in self.plan.items())
        return min(1.0, max(0.0, completed / self.total_work))

    def emit(self, force=False):
        now = time.time()
        if force or now - self._last_emit > 0.3:
            self._last_emit = now
            self.callback(stage=self.stage, stage_frac=self.stage_fraction(), overall=self.overall(),
                          message=self.message, eta_s=self.eta, logs=list(self.logs))

    def start(self, stage: str, message: str = ""):
        self.check()
        self.stage, self.message = stage, message or STAGE_LABELS[stage]
        self.eta = None
        self.emit(force=True)

    def update(self, frac: float | None = None, message: str | None = None, eta: float | None = None):
        self.check()
        if frac is not None and self.stage in self.plan:
            total = self.plan[self.stage]
            target = total * min(1.0, max(0.0, float(frac)))
            self.done[self.stage] = max(self.done.get(self.stage, 0.0), target)
        if message is not None:
            self.message = message
        self.eta = eta
        self.emit()

    def step(self, stage: str | None = None, message: str | None = None, eta: float | None = None):
        """Complete one indivisible task in the named stage."""
        self.check()
        key = stage or self.stage
        if key is not None:
            self.done[key] = self.done.get(key, 0.0) + 1.0
            if key in self.plan:
                self.done[key] = min(self.done[key], self.plan[key])
        if message is not None:
            self.message = message
        self.eta = eta
        self.emit()

    def complete(self, stage: str | None = None, message: str | None = None):
        key = stage or self.stage
        if key in self.plan:
            self.done[key] = self.plan[key]
        if message is not None:
            self.message = message
        self.eta = None
        self.emit(force=True)

    def log(self, msg: str):
        stamp = time.strftime("%H:%M:%S")
        self.logs.append(f"[{stamp}] {msg}")
        self.emit(force=True)

    def check(self):
        if self.cancel is not None and self.cancel.is_set():
            raise Cancelled("Analysis cancelled.")


def run_analysis(ego_video: str, room_video: str, gaze_file: str, out_dir: str | Path,
                 settings: Settings | None = None, progress_cb=None,
                 cancel: threading.Event | None = None, backend=None,
                 room2_video: str | None = None) -> dict:
    """Analyse one session. `room2_video` is an optional second room camera (another angle): it is
    analysed as well, placed on the same timeline by its own offset (Settings.room2_offset_s, or from
    the sound tracks), and combined with the room video at every time point (multiview.py)."""
    s = settings or Settings()
    if not s.objects:
        raise ValueError("No objects specified. Please enter the objects you want to track.")
    prog = Progress(progress_cb, cancel)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    timing: dict[str, float] = {}
    tmp = Path(tempfile.mkdtemp(prefix="gazeplay_"))
    t_all = time.time()

    try:
        # 1 ---------------------------------------------------------------- load
        prog.start("load")
        t_stage = time.time()
        ego_info = probe_video(ego_video)
        room_info = probe_video(room_video)
        prog.log(f"Eye-tracking video: {ego_info.width}x{ego_info.height}, {ego_info.fps:.2f} fps, "
                 f"{ego_info.duration:.1f} s")
        prog.log(f"Room video: {room_info.width}x{room_info.height}, {room_info.fps:.2f} fps, "
                 f"{room_info.duration:.1f} s")
        room2_info = probe_video(room2_video) if room2_video else None
        if room2_info:
            prog.log(f"Room video 2: {room2_info.width}x{room2_info.height}, {room2_info.fps:.2f} fps, "
                     f"{room2_info.duration:.1f} s")
        prog.step("load", "Video metadata loaded.")
        gaze = load_gaze(gaze_file, ego_info.width, ego_info.height, ego_info.duration,
                         fixations_only=s.fixations_only, time_offset_s=s.gaze_offset_s)
        prog.step("load", "Gaze data loaded.")
        warnings += gaze.info.get("warnings", [])
        prog.log(f"Gaze data: {gaze.info['valid_samples']} valid samples at ~{gaze.info['sampling_rate_hz']} Hz, "
                 f"time unit {gaze.info['time_unit']}, coordinates {gaze.info['coordinates']}")
        if gaze.end > ego_info.duration + 5:
            warnings.append(f"The gaze data ({gaze.end:.0f} s) is longer than the eye-tracking video "
                            f"({ego_info.duration:.0f} s). Check that the files belong together.")
        timing["load"] = time.time() - t_stage

        # synchronisation: in the app, the offset confirmed before the analysis (no work left, so no
        # step of its own); on the command line it may still be found from the sound tracks here
        t_stage = time.time()
        if s.sync_mode == "audio":
            prog.update(message="Synchronising the two videos from their sound tracks...")
        sync = resolve_sync(s, ego_video, room_video, prog.log)
        if sync.message:
            prog.log(sync.message)
        if sync.method == "none":
            warnings.append(sync.message)
        prog.step("load", "Video synchronisation resolved.")
        offset = sync.offset_s
        multi = room2_info is not None
        views = [View("room", "Room video", room_video, room_info, offset, sync,
                      "Room camera 1" if multi else "Room camera")]
        if multi:
            sync2 = resolve_room2_sync(s, ego_video, room2_video, prog.log)
            if sync2.message:
                prog.log("Room video 2: " + sync2.message)
            if sync2.method == "none":
                warnings.append("Room video 2: " + sync2.message)
            prog.step("load", "Second room video synchronisation resolved.")
            views.append(View("room2", "Room video 2", room2_video, room2_info, sync2.offset_s, sync2,
                              "Room camera 2"))
        timing["sync"] = time.time() - t_stage

        dt = 1.0 / s.sample_rate
        start = max(0.0, -offset, gaze.start)
        end = min(ego_info.duration, room_info.duration - offset, gaze.end)
        if s.sync_mode == "segments":
            seg_start = float(s.ego_start_s or 0.0)
            seg_end = float(s.ego_end_s) if s.ego_end_s is not None else ego_info.duration
            if s.room_start_s is not None and s.room_end_s is not None:
                seg_end = min(seg_end, seg_start + float(s.room_end_s) - float(s.room_start_s))
            start, end = max(start, seg_start), min(end, seg_end)
            prog.log(f"Selected segment: eye-tracking {_clock(start)}-{_clock(end)} = room "
                     f"{_clock(start + offset)}-{_clock(end + offset)}")
            if gaze.start > seg_start + 1:
                warnings.append(f"The gaze data starts at {gaze.start:.1f} s, after the selected start; "
                                f"the analysis starts there.")
        if s.max_duration_s:
            end = min(end, start + float(s.max_duration_s))
        if end - start < 2 * dt:
            raise ValueError(
                f"After synchronisation the videos and gaze data do not overlap in time "
                f"(offset {offset:+.2f} s). Check the files or set the offset manually.")
        times = list(np.round(np.arange(start, end - 1e-6, dt), 4))
        n = len(times)
        prog.log(f"Analysing {end - start:.1f} s at {s.sample_rate:g} samples/s ({n} time points); "
                 + ("detection at keyframes only." if s.keyframes else "detection at every time point."))
        for v in views[1:]:
            v_start, v_end = max(start, -v.offset_s), min(end, v.info.duration - v.offset_s)
            prog.log(f"{v.name}: offset {v.offset_s:+.3f} s, covers {_clock(v_start)}-{_clock(v_end)} of the "
                     f"analysed part (eye-tracking clock)" if v_end > v_start else
                     f"{v.name}: offset {v.offset_s:+.3f} s, does not overlap the analysed part")

        report_units = 3 + (n + 1 if s.make_review_video else 0)  # combine, Excel, summary; video frames + encode
        prog.step("load", "Analysis time range prepared.")
        prog.set_plan({
            "load": 3 + len(views),       # metadata, gaze file, per-camera sync, and the selected time range
            "objects": 3 if backend is None else 2,  # backend creation (if needed), configure, prepare
            "room": n * len(views),
            "gaze": n,
            "report": report_units,
        })
        prog.complete("load", "Input files and analysis range are ready.")

        # 3 ---------------------------------------------------------------- objects
        prog.start("objects")
        t_stage = time.time()
        if backend is None:
            from .detectors import UltralyticsBackend
            prog.update(message="Loading detection models (first run downloads them)...")
            backend = UltralyticsBackend(log=prog.log)
            prog.step("objects", "Detection backend loaded.")
        if hasattr(backend, "log"):
            backend.log = prog.log
        backend.configure(s)
        prog.step("objects", "Detection settings configured.")
        vocab, source = list(s.objects), "your list"
        prog.log("Objects to track (your list): " + ", ".join(vocab))
        model_vocab = list(vocab)
        if s.include_people and PERSON_LABEL not in model_vocab:
            model_vocab.append(PERSON_LABEL)
        prog.update(message="Preparing the object detector for: " + ", ".join(vocab))
        backend.prepare_objects(model_vocab)
        prog.step("objects", "Object detector prepared.")
        palette = color_palette(model_vocab)
        color_bgr = lambda lab: hex_to_bgr(palette.get(lab, "#888888"))  # noqa: E731
        timing["objects"] = time.time() - t_stage

        # 4 ---------------------------------------------------------------- room video(s)
        # Each room camera is analysed on its own (own frames, child tracks and keyframes), at the
        # same time points: time point t is looked up at t + that video's own offset (by timestamp).
        prog.start("room")
        t_stage = time.time()
        total_points = n * len(views)
        for vi, view in enumerate(views):
            backend.reset_tracking()                  # fresh person tracks for every camera
            room_an = RoomAnalyzer(backend, s)
            room_kf = KeyframeSelector(s, "room" if vi == 0 else view.key, s.keyframe_min_gap_room_s)
            room_reader = SampledReader(view.path, view.info)
            room_store = FrameStore(tmp / f"{view.key}.avi", s.sample_rate, view.info.width, view.info.height,
                                    view.title) if s.make_review_video else None
            room_samples: list[RoomSample] = []
            held: RoomSample | None = None          # result of the last keyframe of this camera
            for k, t in enumerate(times):
                tr = t + view.offset_s                # this room video's own timestamp of the time point
                fr = room_reader.read_at(tr)
                if fr is None:
                    smp = RoomSample(tr, CHILD_NOT_VISIBLE, detected=False, has_frame=False)
                else:
                    t_frame = room_reader.last_ts     # the frame's own timestamp (source of truth)
                    thumb = room_kf.thumb(fr)
                    roi = change_region(held, fr.shape[1], fr.shape[0])
                    reason = room_kf.reason(t, thumb, roi)
                    if reason:
                        smp = room_an.process(fr, tr)
                        smp.t_frame = smp.t_detected = t_frame
                        room_kf.mark(t, thumb, reason)
                        held = smp
                    else:                             # nothing changed: keep the last result
                        smp = replace(held, t_room=tr, detected=False, t_frame=t_frame)
                        room_kf.mark_reused()
                room_samples.append(smp)
                if room_store:
                    room_store.add(None if fr is None else draw_room(fr, smp, color_bgr),
                                   f"{view.lower} not started" if tr < 0 else f"{view.lower} ended",
                                   detected=smp.detected if fr is not None else None)
                done = vi * n + k + 1
                rate = (time.time() - t_stage) / done
                eta = rate * (total_points - done)
                prog.update(done / total_points, f"{view.name}: {k + 1}/{n} time points", eta)
            room_reader.close()
            if room_store:
                room_store.close()
            view.samples, view.analyzer, view.keyframes, view.store = room_samples, room_an, room_kf, room_store
        room_samples = views[0].samples
        timing["room"] = time.time() - t_stage

        # 5 ---------------------------------------------------------------- eye-tracking video
        prog.start("gaze")
        t_stage = time.time()
        gaze_an = GazeAnalyzer(backend, s)
        gaze_kf = KeyframeSelector(s, "eye-tracking", s.keyframe_min_gap_gaze_s)
        ego_reader = SampledReader(ego_video, ego_info)
        ego_store = FrameStore(tmp / "ego.avi", s.sample_rate, ego_info.width, ego_info.height,
                               "Eye-tracking camera") if s.make_review_video else None
        gaze_samples: list[GazeSample] = []
        held_dets, held_crop = None, None       # detections of the last eye-tracking keyframe
        for k, t in enumerate(times):
            g = gaze.at(t, s.gaze_window_s)
            need = g is not None or ego_store is not None
            fr = ego_reader.read_at(t, need_frame=need)
            if g is None or fr is None:
                smp = GazeSample(t, NO_GAZE, None if g is None else (g[0], g[1]), None if g is None else g[2])
            elif not in_view(g, fr.shape[1], fr.shape[0]):
                smp = GazeSample(t, OUTSIDE_VIEW, (g[0], g[1]), g[2])  # not visible in the scene camera
            else:
                h, w = fr.shape[:2]
                thumb = gaze_kf.thumb(fr)
                reason = "first detection" if held_dets is None and s.keyframes else None
                dx = dy = 0.0
                crop_now = None
                if reason is None and s.keyframes:
                    dx, dy = gaze_kf.shift(thumb)       # head movement since the last keyframe
                    crop_now = None if held_crop is None else (held_crop[0] + dx, held_crop[1] + dy,
                                                               held_crop[2] + dx, held_crop[3] + dy)
                    side = (min(w, h) if crop_now is None else min(crop_now[2] - crop_now[0], crop_now[3] - crop_now[1]))
                    margin = max(s.gaze_tolerance * w, 0.15 * side)
                    if not gaze_kf.too_soon(t) and not searched_area_contains(crop_now, g, w, h, margin):
                        reason = "gaze moved"
                if reason is None:
                    reason = gaze_kf.reason(t, thumb, crop_now, (dx, dy))
                if reason:
                    held_dets, held_crop = gaze_an.detect(fr, g)
                    gaze_kf.mark(t, thumb, reason)
                    smp = gaze_an.label(t, g, held_dets, held_crop, w, detected=True)
                else:                                   # same picture: re-check the gaze point only
                    dets = [d.shifted(dx, dy) for d in held_dets]
                    smp = gaze_an.label(t, g, dets, crop_now, w, detected=False)
                    gaze_kf.mark_reused()
            gaze_samples.append(smp)
            if ego_store:
                ego_store.add(None if fr is None else draw_gaze(fr, smp, color_bgr), "video ended",
                              detected=smp.detected if fr is not None and smp.label not in (NO_GAZE, OUTSIDE_VIEW) else None)
            el = time.time() - t_stage
            rate = el / (k + 1)
            prog.update((k + 1) / n, f"Eye-tracking video: {k + 1}/{n} time points",
                        rate * (n - k - 1))
        ego_reader.close()
        if ego_store:
            ego_store.close()
        timing["gaze"] = time.time() - t_stage

        # 6 ---------------------------------------------------------------- combine & export
        prog.start("report")
        t_stage = time.time()
        fused, view_stats = None, None
        if multi:
            # combine the room cameras at every time point (multiview.py); each camera's own result
            # stays in the timeline, and every detector run is listed (Room Detections) with its source and time
            fused = multiview.fuse_all(views, times)
            inter_samples = [f.sample for f in fused]
        else:
            inter_samples = room_samples
        timeline = build_timeline(times, inter_samples, gaze_samples, offset, s)
        bouts = play_bouts(timeline, dt)
        sections = play_sections(timeline, dt, vocab)
        per_obj = per_object_stats(timeline, bouts, dt, vocab, room_samples, gaze_samples)
        metrics = summary_metrics(timeline, bouts, dt)
        extra_sheets = []
        if multi:
            view_stats = multiview.agreement_stats(views, fused, timeline, dt)
            per_obj = multiview.extend_per_object(per_obj, timeline, views, fused, dt)
            bouts = multiview.extend_bouts(bouts, timeline, views, fused, dt)
            timeline = multiview.add_timeline_columns(timeline, views, fused)
            extra_sheets.append(("Room Detections", multiview.detections_table(views)))
            for v in views[1:]:
                frames_pct = view_stats.get(f"{v.key}_frames_pct") or 0.0
                if frames_pct < 1.0:
                    warnings.append(f"{v.name} has no frames in the analysed part (offset {v.offset_s:+.3f} s), "
                                    f"so only the other room camera was used.")
                elif frames_pct < 99.0:
                    warnings.append(f"{v.name} covers {frames_pct:.0f}% of the analysed part (offset "
                                    f"{v.offset_s:+.3f} s); elsewhere only the other room camera was used.")
            for v in views:
                off_time = view_stats.get(f"{v.key}_off_time_points") or 0
                if off_time > 0.02 * n:
                    warnings.append(f"{v.name}: at {off_time} time points the nearest frame was more than half "
                                    f"a frame away from the requested time (variable frame rate?); those "
                                    f"frames were not used for the combined result.")
            prog.log("Room cameras combined: " + "; ".join(
                f"{v.lower} hands visible {view_stats.get(v.key + '_hands_seen_pct')}%" for v in views)
                + f"; play seen by both: {view_stats.get('play_both_pct')}%.")

        prog.step("report", "Session results combined.")
        base = _safe_stem(Path(ego_video).stem) or "session"
        files = {}
        detection = {
            "keyframes_enabled": bool(s.keyframes),
            "time_points": n,
            "room": {"pose_calls": views[0].analyzer.pose_calls, "object_calls": views[0].analyzer.object_calls,
                     **views[0].keyframes.describe()},
            "gaze": {"object_calls": gaze_an.object_calls, **gaze_kf.describe()},
            "rule": {"min_gap_room_s": s.keyframe_min_gap_room_s, "min_gap_gaze_s": s.keyframe_min_gap_gaze_s,
                     "max_gap_s": s.keyframe_max_gap_s, "pixel_threshold": s.keyframe_pixel_threshold,
                     "min_change": s.keyframe_min_change},
        }
        for v in views[1:]:
            detection[v.key] = {"pose_calls": v.analyzer.pose_calls, "object_calls": v.analyzer.object_calls,
                                **v.keyframes.describe()}
        detection["model_calls"] = (sum(detection[v.key]["pose_calls"] + detection[v.key]["object_calls"]
                                        for v in views) + detection["gaze"]["object_calls"])
        room_calls = "; ".join(f"{v.lower if multi else 'room'}: {v.analyzer.pose_calls} person + "
                               f"{v.analyzer.object_calls} object" for v in views)
        prog.log(f"Detector calls: {detection['model_calls']} for {n} time points "
                 f"({room_calls}; eye-tracking: {gaze_an.object_calls} object).")
        prog.update(message="Writing Excel workbook...")
        context = _context_sections(s, ego_video, room_video, gaze_file, ego_info, room_info, gaze,
                                    sync, vocab, source, backend, warnings, timing, time.time() - t_all,
                                    (times[0], times[-1] + dt), detection, views, view_stats)
        # the workbook: Play Bouts, Per Object (+ Room Detections with two room cameras); the
        # details that used to be on a Summary sheet are in the summary JSON ("details")
        files["excel"] = str(write_excel(out_dir / f"{base}_gaze_play_results.xlsx", bouts, per_obj,
                                         extra_sheets))
        prog.step("report", "Excel workbook saved.")
        if s.make_review_video:
            prog.update(message="Rendering the side-by-side review video...")

            def report_progress(phase, fraction, message):
                if phase == "frames":
                    report_done = 2 + n * fraction
                else:  # review-video encoding is one additional work unit
                    report_done = 2 + n + fraction
                prog.update(report_done / report_units, message)

            vid = compose([v.store for v in views], ego_store, out_dir / f"{base}_review.mp4", timeline, palette,
                          s.sample_rate, prog.log, progress_cb=report_progress)
            files["video"] = str(vid) if vid else None
        timing["report"] = time.time() - t_stage
        timing["total"] = time.time() - t_all

        t_list = timeline[COL_T].tolist()
        result = {
            "metrics": metrics,
            "summary_rows": summary_rows(metrics),
            "sync": sync.to_dict(),
            "objects": vocab,
            "object_source": source,
            "colors": palette,
            "per_object": per_obj.to_dict("records"),
            "bouts": bouts.head(1000).to_dict("records"),
            "play_sections": sections,
            "details": {title: [[k, v] for k, v in rows] for title, rows in context.items()},
            "segments": {
                "interaction": segments(timeline[COL_INTER].tolist(), t_list, dt),
                "gaze": segments(timeline[COL_GAZE].tolist(), t_list, dt),
                "match": segments(timeline[COL_MATCH].tolist(), t_list, dt),
            },
            "t_start": float(times[0]),
            "t_end": float(times[-1] + dt),
            "dt": dt,
            "files": files,
            "warnings": warnings,
            "detection": detection,
            "timing": {k: round(v, 1) for k, v in timing.items()},
            "inputs": {"ego": ego_info.to_dict(), "room": room_info.to_dict(), "gaze": {
                k: v for k, v in gaze.info.items() if k != "warnings"}},
            "backend": backend.describe() if hasattr(backend, "describe") else {},
        }
        if multi:
            result["inputs"]["room2"] = room2_info.to_dict()
            result["views"] = multiview.view_dicts(views)
            result["view_agreement"] = view_stats
        result = clean_json(result)
        files["json"] = str(write_json(out_dir / f"{base}_summary.json", result))
        result["files"] = files
        result["timeline"] = timeline   # one row per time point: in memory only, not saved to a file
        prog.step("report", "Summary JSON saved.")
        prog.log(f"Finished in {timing['total'] / 60:.1f} min. Results saved to {out_dir}")
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def clean_json(obj):
    """NaN/inf -> None and numpy scalars -> Python, so browsers can parse the JSON."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _safe_stem(stem: str) -> str:
    keep = "".join(c if (c.isalnum() or c in "-_ ") else "_" for c in stem).strip()
    return keep[:60]


def _clock(t: float) -> str:
    from .sync import fmt_clock
    return fmt_clock(t)


def _detection_rows(d: dict | None) -> list[tuple[str, str]]:
    if not d:
        return []
    room, gz, rule = d["room"], d["gaze"], d["rule"]
    room2 = d.get("room2")
    if d["keyframes_enabled"]:
        how = (f"Keyframes: the detectors run when the watched area changed (pixels covering at least "
               f"{100 * rule['min_change']:.2g}% of the picture changed by more than "
               f"{rule['pixel_threshold']:g} grey levels), when the gaze left the area last searched, "
               f"and at least every {rule['max_gap_s']:g} s; never more often than every "
               f"{rule['min_gap_room_s']:g} s (room video) and {rule['min_gap_gaze_s']:g} s (eye-tracking video)")
    else:
        how = "At every time point (keyframes switched off)"
    return [
        ("When the detectors run", how),
        ("Time points analysed", f"{d['time_points']}"),
        ("Room video", f"{room['keyframes']} keyframes; {room['pose_calls']} person/pose + "
                       f"{room['object_calls']} object detector calls"),
    ] + ([
        ("Room video 2", f"{room2['keyframes']} keyframes; {room2['pose_calls']} person/pose + "
                         f"{room2['object_calls']} object detector calls"),
    ] if room2 else []) + [
        ("Eye-tracking video", f"{gz['keyframes']} keyframes; {gz['object_calls']} object detector calls "
                               f"(gaze labels at reused time points are re-checked against the last outlines)"),
        ("Detector calls in total", f"{d['model_calls']}"),
    ]


def _context_sections(s, ego_video, room_video, gaze_file, ego_info, room_info, gaze, sync, vocab,
                      source, backend, warnings, timing, elapsed, window=None, detection=None,
                      views=None, view_stats=None):
    gi = gaze.info
    extra = list(views or [])[1:]           # room videos after the first (multi-camera analyses only)
    desc = backend.describe() if hasattr(backend, "describe") else {}
    sync_rows = [
        ("Method", {"audio": "Automatic (sound tracks)", "manual": "Manual offset",
                    "none": "None (offset 0)", "segments": "Confirmed by the user in the app"
                    }.get(sync.method, sync.method)),
        ("Offset used (room time - eye-tracking time)", f"{sync.offset_s:+.3f} s"),
        ("Details", sync.message),
    ]
    if s.sync_mode == "segments" and s.audio_offset_s is not None:
        sync_rows += [
            ("Automatic audio sync result", f"{float(s.audio_offset_s):+.3f} s"),
            ("Manual adjustment", f"{sync.offset_s - float(s.audio_offset_s):+.3f} s"),
        ]
    if s.sync_mode == "segments":
        sync_rows += [
            ("Selected eye-tracking segment", f"{_clock(s.ego_start_s or 0)} - {_clock(s.ego_end_s or ego_info.duration)}"),
            ("Selected room segment", f"{_clock(s.room_start_s or 0)} - {_clock(s.room_end_s or room_info.duration)}"),
        ]
    if window:
        sync_rows.append(("Analysed (eye-tracking clock)", f"{_clock(window[0])} - {_clock(window[1])}  "
                                                           f"({window[1] - window[0]:.1f} s)"))
    for v in extra:
        vs = v.sync
        sync_rows += [
            (f"{v.name}: offset used ({v.lower} time - eye-tracking time)", f"{v.offset_s:+.3f} s"),
            (f"{v.name}: details", vs.message if vs is not None else ""),
        ]
        if s.sync_mode == "segments" and s.room2_audio_offset_s is not None and v.key == "room2":
            sync_rows.append((f"{v.name}: automatic audio sync result",
                              f"{float(s.room2_audio_offset_s):+.3f} s"))
        if window:
            sync_rows.append((f"{v.name}: analysed part on its own clock",
                              f"{_clock(window[0] + v.offset_s)} - {_clock(window[1] + v.offset_s)}"))
    inputs = [
        ("Eye-tracking video", f"{Path(ego_video).name}  ({ego_info.width}x{ego_info.height}, "
                               f"{ego_info.fps:.2f} fps, {ego_info.duration:.1f} s)"),
        ("Room video", f"{Path(room_video).name}  ({room_info.width}x{room_info.height}, "
                       f"{room_info.fps:.2f} fps, {room_info.duration:.1f} s)"),
    ] + [(v.name, f"{Path(v.path).name}  ({v.info.width}x{v.info.height}, {v.info.fps:.2f} fps, "
                  f"{v.info.duration:.1f} s)") for v in extra]
    sections = {
        "Synchronisation": sync_rows,
        "Input files": inputs + [
            ("Gaze file", f"{Path(gaze_file).name}  ({gi['valid_samples']} valid samples, "
                          f"~{gi['sampling_rate_hz']} Hz)"),
            ("Gaze columns used", f"time: {gi['time_column']} ({gi['time_unit']}); x: {gi['x_column']}; "
                                  f"y: {gi['y_column']}"),
            ("Gaze coordinates", gi["coordinates"]),
        ],
        "Method and settings": [
            ("Objects tracked", f"{', '.join(vocab)}  ({source})"),
            ("Analysis settings", f"{s.sample_rate:g} time points per second, "
                                  f"{desc.get('object_imgsz') or s.det_imgsz} px object detector input"),
            ("Models", f"objects: {desc.get('object_model', '-')}"
                       + (f" ({desc['object_model_kind']})" if desc.get("object_model_kind") else "")
                       + f"; people/pose: {desc.get('pose_model', '-')}; device: {desc.get('device', '-')}"),
            ("Interaction rule", f"an object counts as 'played with' when a hand is within "
                                 f"{s.contact_distance:.2f} torso lengths of its outline"),
            ("Gaze rule", f"the object whose outline contains the gaze point, or the nearest one within "
                          f"{100 * s.gaze_tolerance:.1f}% of the frame width"),
            ("Smoothing", f"interaction {s.smooth_interaction_s:g} s, gaze {s.smooth_gaze_s:g} s (majority vote)"),
            ("Child selection", {"smallest": "smallest person in view", "largest": "largest person in view",
                                 "only": "most confident person"}.get(s.child_selection, s.child_selection)),
            ("People as gaze targets", "yes" if s.include_people else "no"),
            ("Fixations only", "yes" if gi.get("fixations_only") else "no"),
            ("Processing time", f"{elapsed / 60:.1f} min"),
        ],
        "Detection effort": _detection_rows(detection),
        "Warnings": [(f"Warning {i + 1}", w) for i, w in enumerate(warnings)],
    }
    if extra and view_stats is not None:
        rebuilt = {}
        for k, val in sections.items():
            if k == "Detection effort":
                rebuilt["Room cameras"] = multiview.summary_rows(views, view_stats)
            rebuilt[k] = val
        sections = rebuilt
    return sections
"""Compare the previous workflow (detection at every time point) with keyframe detection, on the
same clips and under the same conditions, using the real detection models.

One clip (same synchronisation options as analyze.py):
    .venv/bin/python tools/compare_keyframes.py --ego scene.mp4 --room room.mp4 --gaze gazedata.gz \
        --objects "ball, teddy bear, blocks" --ego-start 12.4 --room-start 19.7 --ego-end 312.4

Several representative clips (CSV / Excel with columns ego, room, gaze and optionally objects,
offset, ego_start, room_start, ego_end, max_seconds):
    .venv/bin/python tools/compare_keyframes.py --clips clips.csv

Tuning the keyframe rule (then run the comparison again):
    --keyframe-max-gap 0.5  --keyframe-min-change 0.0005  --keyframe-threshold 15

For each clip both workflows run with identical settings, inputs and loaded models (the models are
loaded once before timing starts). The script writes keyframe_comparison.xlsx with:
  Summary       detector calls, processing time and label agreement per clip
  Differences   every stretch of time where the two workflows disagree (raw and smoothed labels),
                classified as a missed object, an extra object or a different object
  Objects       per object: play / gaze time and detection rates in both workflows
  Metrics       the report's key numbers side by side
  Bouts         play bouts of both workflows, matched by object and overlap, with start/end shifts
Windows: use .venv\\Scripts\\python instead of .venv/bin/python.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gazeplay.config import (NON_OBJECT_GAZE, NON_OBJECT_INTERACTION, Settings,  # noqa: E402
                             parse_object_list)
from gazeplay.pipeline import run_analysis  # noqa: E402
from gazeplay.timeline import row_durations  # noqa: E402

STREAMS = [("Interacted (unsmoothed)", "interaction, raw"), ("Gazed-at (unsmoothed)", "gaze, raw"),
           ("Interacted Object", "interaction, smoothed"), ("Gazed-at Object", "gaze, smoothed")]
NON_OBJECT = NON_OBJECT_INTERACTION | NON_OBJECT_GAZE


def build_settings(clip: dict, args, keyframes: bool) -> Settings:
    s = Settings.create(keyframes=keyframes, keyframe_max_gap_s=args.keyframe_max_gap,
                        keyframe_pixel_threshold=args.keyframe_threshold,
                        keyframe_min_change=args.keyframe_min_change)
    s.objects = parse_object_list(clip.get("objects") or "")
    s.make_review_video = bool(args.review_video)
    if clip.get("ego_start") is not None and clip.get("room_start") is not None:
        s.sync_mode = "segments"
        s.ego_start_s, s.room_start_s = float(clip["ego_start"]), float(clip["room_start"])
        s.sync_offset_s = s.room_start_s - s.ego_start_s
        if clip.get("ego_end") is not None:
            s.ego_end_s = float(clip["ego_end"])
            s.room_end_s = s.ego_end_s + s.sync_offset_s
    elif clip.get("offset") is not None:
        s.sync_mode, s.manual_offset_s = "manual", float(clip["offset"])
    if clip.get("max_seconds"):
        s.max_duration_s = float(clip["max_seconds"])
    return s


def clips_from_args(args) -> list[dict]:
    def val(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else v
    if args.clips:
        p = Path(args.clips)
        df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)
        df.columns = [c.strip().lower() for c in df.columns]
        return [{k: val(row.get(k)) for k in ("ego", "room", "gaze", "objects", "offset", "ego_start",
                                               "room_start", "ego_end", "max_seconds")}
                for _, row in df.iterrows()]
    if not (args.ego and args.room and args.gaze):
        raise SystemExit("give --ego, --room and --gaze (or --clips)")
    return [{"ego": args.ego, "room": args.room, "gaze": args.gaze, "objects": args.objects,
             "offset": args.offset, "ego_start": args.ego_start, "room_start": args.room_start,
             "ego_end": args.ego_end, "max_seconds": args.max_seconds}]


def warm_up(backend, settings: Settings):
    """Load both detection models before any timing, so neither workflow pays for loading."""
    backend.configure(settings)
    backend.prepare_objects(settings.objects or ["ball"])
    blank = np.zeros((480, 640, 3), np.uint8)
    backend.detect_objects(blank, settings.det_imgsz)
    backend.detect_people(blank, settings.pose_imgsz)


def disagreements(clip_name, a: pd.DataFrame, b: pd.DataFrame, dt: float) -> list[dict]:
    times = a["Time (s)"].tolist()
    dur = row_durations(times, dt)
    out = []
    for col, stream in STREAMS:
        cur, new = a[col].tolist(), b[col].tolist()
        i = 0
        while i < len(times):
            if cur[i] == new[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(times) and cur[j + 1] == cur[i] and new[j + 1] == new[i]:
                j += 1
            c_obj, n_obj = cur[i] not in NON_OBJECT, new[i] not in NON_OBJECT
            kind = ("missed object" if c_obj and not n_obj else "extra object" if n_obj and not c_obj
                    else "different object" if c_obj and n_obj else "different non-object label")
            out.append({"Clip": clip_name, "Stream": stream, "Start (s)": round(times[i], 3),
                        "End (s)": round(times[j] + dur[j], 3), "Duration (s)": round(times[j] + dur[j] - times[i], 3),
                        "Current workflow": cur[i], "Keyframes": new[i], "Kind": kind})
            i = j + 1
    return out


def agreement(a: pd.DataFrame, b: pd.DataFrame, col: str, dt: float) -> float:
    dur = np.array(row_durations(a["Time (s)"].tolist(), dt))
    same = (a[col].to_numpy() == b[col].to_numpy())
    return round(100.0 * float(dur[same].sum() / dur.sum()), 2) if len(dur) else 100.0


def match_bouts(clip_name, ba: pd.DataFrame, bb: pd.DataFrame) -> list[dict]:
    rows, used = [], set()
    for _, x in ba.iterrows():
        x0, x1 = x["Start (s)"], x["Start (s)"] + x["Duration (s)"]
        best, best_ov = None, 0.0
        for j, y in bb.iterrows():
            if j in used or y["Object(s) Played With"] != x["Object(s) Played With"]:
                continue
            ov = min(x1, y["Start (s)"] + y["Duration (s)"]) - max(x0, y["Start (s)"])
            if ov > best_ov:
                best, best_ov = j, ov
        row = {"Clip": clip_name, "Object": x["Object(s) Played With"], "Current start (s)": x0,
               "Current duration (s)": x["Duration (s)"]}
        if best is None:
            row.update({"Keyframes start (s)": None, "Keyframes duration (s)": None, "Start shift (s)": None,
                        "End shift (s)": None, "Note": "missing with keyframes"})
        else:
            used.add(best)
            y = bb.loc[best]
            y1 = y["Start (s)"] + y["Duration (s)"]
            row.update({"Keyframes start (s)": y["Start (s)"], "Keyframes duration (s)": y["Duration (s)"],
                        "Start shift (s)": round(y["Start (s)"] - x0, 3), "End shift (s)": round(y1 - x1, 3),
                        "Note": ""})
        rows.append(row)
    for j, y in bb.iterrows():
        if j not in used:
            rows.append({"Clip": clip_name, "Object": y["Object(s) Played With"], "Current start (s)": None,
                         "Current duration (s)": None, "Keyframes start (s)": y["Start (s)"],
                         "Keyframes duration (s)": y["Duration (s)"], "Start shift (s)": None,
                         "End shift (s)": None, "Note": "only with keyframes"})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Detection at every time point vs keyframes, same clips.")
    ap.add_argument("--clips", help="CSV/Excel: ego, room, gaze [, objects, offset, ego_start, room_start, ego_end, max_seconds]")
    ap.add_argument("--ego"), ap.add_argument("--room"), ap.add_argument("--gaze")
    ap.add_argument("--objects", default="")
    ap.add_argument("--offset", type=float, help="manual sync offset (room time - eye-tracking time)")
    ap.add_argument("--ego-start", type=float), ap.add_argument("--room-start", type=float)
    ap.add_argument("--ego-end", type=float)
    ap.add_argument("--max-seconds", type=float, help="analyse only the first N seconds of each clip")
    ap.add_argument("--keyframe-max-gap", type=float)
    ap.add_argument("--keyframe-threshold", type=float)
    ap.add_argument("--keyframe-min-change", type=float)
    ap.add_argument("--review-video", action="store_true", help="also render both review videos (slower)")
    ap.add_argument("--out", default=str(ROOT / "results" / f"keyframe_comparison_{time.strftime('%Y-%m-%d_%H%M%S')}"))
    ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)   # self-test with the test detector
    args = ap.parse_args()

    if args.mock:
        sys.path.insert(0, str(ROOT / "tests"))
        from mock_backend import MockBackend
        backend = MockBackend()
    else:
        from gazeplay.detectors import UltralyticsBackend
        backend = UltralyticsBackend(log=lambda m: None)

    out = Path(args.out)
    summary, diffs, objects, metrics, bouts = [], [], [], [], []
    for n, clip in enumerate(clips_from_args(args), 1):
        name = f"{n}: {Path(str(clip['ego'])).name}"
        print(f"\n=== Clip {name}")
        results = {}
        for label, kf in (("current", False), ("keyframes", True)):
            s = build_settings(clip, args, kf)
            warm_up(backend, s)
            t0 = time.time()
            res = run_analysis(str(clip["ego"]), str(clip["room"]), str(clip["gaze"]), out / f"clip{n}_{label}", s,
                               backend=backend)
            res["_seconds"] = time.time() - t0
            res["_timeline"] = pd.read_excel(res["files"]["excel"], sheet_name="Timeline", keep_default_na=False)
            res["_bouts"] = pd.DataFrame(res["bouts"])
            results[label] = res
            d = res["detection"]
            print(f"  {label:9s}: {d['model_calls']:6d} detector calls, {res['_seconds'] / 60:6.1f} min "
                  f"(room {d['room']['pose_calls']} pose + {d['room']['object_calls']} object, "
                  f"eye-tracking {d['gaze']['object_calls']} object)")
        a, b = results["current"], results["keyframes"]
        ta, tb = a["_timeline"], b["_timeline"]
        if len(ta) != len(tb) or not np.allclose(ta["Time (s)"], tb["Time (s)"]):
            raise RuntimeError("The two runs did not analyse the same time points.")
        dt = a["dt"]
        da, db = a["detection"], b["detection"]
        row = {"Clip": name, "Time points": len(ta), "Analysed (s)": round(a["t_end"] - a["t_start"], 1),
               "Detector calls, current": da["model_calls"], "Detector calls, keyframes": db["model_calls"],
               "Fewer calls (%)": round(100 * (1 - db["model_calls"] / max(1, da["model_calls"])), 1),
               "Processing time, current (min)": round(a["_seconds"] / 60, 2),
               "Processing time, keyframes (min)": round(b["_seconds"] / 60, 2),
               "Speed-up (x)": round(a["_seconds"] / max(1e-6, b["_seconds"]), 2),
               "Room keyframes": db["room"]["keyframes"], "Eye-tracking keyframes": db["gaze"]["keyframes"]}
        for col, stream in STREAMS:
            row[f"Same label, {stream} (% of time)"] = agreement(ta, tb, col, dt)
        summary.append(row)
        d_clip = disagreements(name, ta, tb, dt)
        diffs += d_clip
        pa = {o["Object"]: o for o in a["per_object"]}
        pb = {o["Object"]: o for o in b["per_object"]}
        for obj in dict.fromkeys(list(pa) + list(pb)):
            x, y = pa.get(obj, {}), pb.get(obj, {})
            objects.append({"Clip": name, "Object": obj,
                            **{f"{k}, current": x.get(k) for k in ("Play Time (s)", "Total Gaze Time (s)",
                                                                    "Detected in Room Video (% samples)",
                                                                    "Detected Around Gaze (% samples)")},
                            **{f"{k}, keyframes": y.get(k) for k in ("Play Time (s)", "Total Gaze Time (s)",
                                                                      "Detected in Room Video (% samples)",
                                                                      "Detected Around Gaze (% samples)")}})
        for k, v in a["metrics"].items():
            w = b["metrics"].get(k)
            diff = round(w - v, 2) if isinstance(v, (int, float)) and isinstance(w, (int, float)) else ""
            metrics.append({"Clip": name, "Metric": k, "Current": v, "Keyframes": w, "Difference": diff})
        bouts += match_bouts(name, a["_bouts"], b["_bouts"])
        missed = [d for d in d_clip if d["Kind"] == "missed object" and "raw" in d["Stream"]]
        print(f"  same raw labels: interaction {row['Same label, interaction, raw (% of time)']}% | "
              f"gaze {row['Same label, gaze, raw (% of time)']}% of the time; "
              f"{len(missed)} stretches where keyframes missed an object the current workflow found "
              f"(longest {max((d['Duration (s)'] for d in missed), default=0):.1f} s)")

    out.mkdir(parents=True, exist_ok=True)
    path = out / "keyframe_comparison.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        for sheet, rows in (("Summary", summary), ("Differences", diffs), ("Objects", objects),
                            ("Metrics", metrics), ("Bouts", bouts)):
            df = pd.DataFrame(rows)
            df.to_excel(xw, sheet_name=sheet, index=False)
            ws = xw.sheets[sheet]
            for j, c in enumerate(df.columns):
                ws.set_column(j, j, min(40, max(12, len(str(c)) + 2)))
            ws.freeze_panes(1, 1)
    print(f"\nComparison written to {path}")
    print("If the keyframe workflow misses objects the current workflow finds reliably, try a shorter "
          "--keyframe-max-gap, a smaller --keyframe-min-change or a lower --keyframe-threshold, and run again.")


if __name__ == "__main__":
    main()

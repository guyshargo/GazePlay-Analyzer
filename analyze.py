"""Command-line / batch version of GazePlay Analyzer.

One session:
    python analyze.py --ego scene.mp4 --room room.mp4 --gaze gaze.tsv --objects "ball, teddy bear"

With a second room camera (another angle; synchronised from its sound unless an offset is given):
    python analyze.py --ego scene.mp4 --room room.mp4 --room2 room_side.mp4 --gaze gaze.tsv

Many sessions (one row per session; columns ego, room, gaze and optionally room2, objects, offset,
room2_offset, out):
    python analyze.py --manifest sessions.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gazeplay.config import RESULTS_DIR, Settings, parse_object_list  # noqa: E402
from gazeplay.pipeline import STAGES, run_analysis  # noqa: E402

STAGE_NAMES = {k: label for k, label, _ in STAGES}


def console_progress():
    last = {"line": ""}

    def cb(stage=None, stage_frac=0.0, overall=0.0, message="", eta_s=None, logs=None):
        bar = "#" * int(30 * overall) + "-" * (30 - int(30 * overall))
        eta = f" | ~{eta_s / 60:.0f} min left" if eta_s and eta_s > 60 else ""
        line = f"\r[{bar}] {100 * overall:5.1f}%  {STAGE_NAMES.get(stage, '')[:48]:<48}{eta}"
        if line != last["line"]:
            sys.stdout.write(line)
            sys.stdout.flush()
            last["line"] = line
    return cb


def build_settings(args, objects=None, offset=None, room2_offset=None) -> Settings:
    s = Settings.create(keyframes=not args.every_time_point, keyframe_max_gap_s=args.keyframe_max_gap,
                        keyframe_pixel_threshold=args.keyframe_threshold,
                        keyframe_min_change=args.keyframe_min_change)
    s.objects = parse_object_list(objects if objects is not None else args.objects)
    if offset not in (None, ""):
        s.sync_mode, s.manual_offset_s = "manual", float(offset)
    elif args.offset is not None:
        s.sync_mode, s.manual_offset_s = "manual", float(args.offset)
    elif args.no_sync:
        s.sync_mode = "none"
    if args.ego_start is not None and args.room_start is not None:
        s.sync_mode = "segments"
        s.ego_start_s, s.room_start_s = args.ego_start, args.room_start
        s.ego_end_s, s.room_end_s = args.ego_end, args.room_end
    elif any(v is not None for v in (args.ego_start, args.room_start, args.ego_end, args.room_end)):
        raise SystemExit("--ego-start and --room-start must be given together")
    if room2_offset not in (None, ""):
        s.room2_offset_s = float(room2_offset)
    elif args.room2_offset is not None:
        s.room2_offset_s = float(args.room2_offset)
    elif args.room2_start is not None:
        if args.ego_start is None:
            raise SystemExit("--room2-start needs --ego-start (the two starts are the same moment)")
        s.room2_offset_s = float(args.room2_start) - float(args.ego_start)
    s.make_review_video = not args.no_video
    s.include_people = args.include_people
    s.fixations_only = args.fixations_only
    if args.max_seconds:
        s.max_duration_s = args.max_seconds
    return s


def run_one(ego, room, gaze, out, settings, backend=None, room2=None):
    t = time.time()
    ego, room, gaze, out = (str(Path(x).resolve()) for x in (ego, room, gaze, out))
    room2 = str(Path(room2).resolve()) if room2 else None
    res = run_analysis(ego, room, gaze, out, settings, progress_cb=console_progress(), backend=backend,
                       room2_video=room2)
    m = res["metrics"]
    print(f"\n  Done in {(time.time() - t) / 60:.1f} min.  Sync offset {res['sync']['offset_s']:+.2f} s "
          f"({res['sync']['confidence']}).")
    for v in (res.get("views") or [])[1:]:
        print(f"  {v['name']}: offset {v['offset_s']:+.2f} s ({(v.get('sync') or {}).get('confidence', 'n/a')}).")
    print(f"  Playing with objects: {m['playing_time_s']:.1f} s | looking at the played object: "
          f"{m['looking_at_played_pct'] if m['looking_at_played_pct'] is not None else '-'}%")
    d = res.get("detection") or {}
    if d:
        print(f"  Detector calls: {d['model_calls']} for {d['time_points']} time points "
              f"({'keyframes' if d['keyframes_enabled'] else 'every time point'}).")
    for w in res["warnings"]:
        print("  ! " + w)
    print(f"  Excel: {res['files']['excel']}")
    return res


def main():
    ap = argparse.ArgumentParser(description="Did the child look at the object they were playing with?")
    ap.add_argument("--ego", help="first-person video from the eye-tracking glasses")
    ap.add_argument("--room", help="external room-camera video")
    ap.add_argument("--room2", help="optional second room-camera video (another angle)")
    ap.add_argument("--room2-offset", type=float, help="sync offset of the second room video in s "
                    "(room 2 time - glasses time); default: found from the sound tracks")
    ap.add_argument("--room2-start", type=float, help="segment start in the second room video (s), "
                    "the same moment as --ego-start")
    ap.add_argument("--gaze", help="Tobii Pro Lab gaze export (.tsv/.csv/.xlsx)")
    ap.add_argument("--manifest", help="CSV/Excel with columns ego, room, gaze [, room2, objects, offset, "
                                       "room2_offset, out]")
    ap.add_argument("--objects", default="", help='comma-separated objects, e.g. "red ball, teddy bear"')
    ap.add_argument("--preset", help=argparse.SUPPRESS)   # removed: the analysis always runs in Accurate mode
    ap.add_argument("--every-time-point", action="store_true",
                    help="run the detectors at every time point instead of only at keyframes "
                         "(the previous workflow; slower, for comparisons)")
    ap.add_argument("--keyframe-max-gap", type=float, help="longest time between detections in s (default 1.0)")
    ap.add_argument("--keyframe-threshold", type=float,
                    help="grey-level change (0-255) that counts as a changed pixel (default 20)")
    ap.add_argument("--keyframe-min-change", type=float,
                    help="smallest change that triggers a detection, as a share of the whole picture "
                         "(default 0.001 = 0.1%%)")
    ap.add_argument("--offset", type=float, help="manual sync offset in s (room time - glasses time)")
    ap.add_argument("--no-sync", action="store_true", help="videos are already synchronised")
    ap.add_argument("--ego-start", type=float, help="segment start in the eye-tracking video (s); "
                    "with --room-start this sets the sync: both starts are the same moment")
    ap.add_argument("--ego-end", type=float, help="segment end in the eye-tracking video (s)")
    ap.add_argument("--room-start", type=float, help="segment start in the room video (s)")
    ap.add_argument("--room-end", type=float, help="segment end in the room video (s)")
    ap.add_argument("--no-video", action="store_true", help="skip the review video")
    ap.add_argument("--include-people", action="store_true", help="count people (e.g. a parent's face) as gaze targets")
    ap.add_argument("--fixations-only", action="store_true")
    ap.add_argument("--max-seconds", type=float, help="analyse only the first N seconds")
    ap.add_argument("--out", help="output folder")
    args = ap.parse_args()
    if args.preset:
        print("Note: --preset is no longer used; the analysis always runs in Accurate mode.")

    if args.manifest:
        import pandas as pd
        path = Path(args.manifest)
        df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        backend = None
        for i, row in df.iterrows():
            print(f"\n=== Session {i + 1}/{len(df)}: {row['ego']}")
            out = row.get("out") if isinstance(row.get("out"), str) else \
                RESULTS_DIR / f"{Path(str(row['ego'])).stem}_{datetime.now():%Y-%m-%d_%H%M%S}"
            s = build_settings(args, row.get("objects") if isinstance(row.get("objects"), str) else None,
                               row.get("offset") if "offset" in row and pd.notna(row.get("offset")) else None,
                               row.get("room2_offset") if "room2_offset" in row and pd.notna(row.get("room2_offset"))
                               else None)
            room2 = row.get("room2") if isinstance(row.get("room2"), str) and row.get("room2").strip() else None
            if backend is None:
                from gazeplay.detectors import UltralyticsBackend
                backend = UltralyticsBackend(log=lambda m: None)
            try:
                run_one(str(row["ego"]), str(row["room"]), str(row["gaze"]), out, s, backend, room2=room2)
            except Exception as exc:
                print(f"\n  FAILED: {exc}")
        return

    if not (args.ego and args.room and args.gaze):
        ap.error("give --ego, --room and --gaze (or --manifest)")
    out = args.out or RESULTS_DIR / f"{Path(args.ego).stem}_{datetime.now():%Y-%m-%d_%H%M%S}"
    run_one(args.ego, args.room, args.gaze, out, build_settings(args), room2=args.room2)


if __name__ == "__main__":
    main()

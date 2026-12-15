"""Several room cameras: each one analysed on its own, then combined at every time point.

Shared timeline
    The analysis visits time points t on the eye-tracking clock (10 per second). Every room video has
    its own offset (room video time = eye-tracking time + offset), so time point t is looked up in
    each room video at t + that video's offset: by timestamp, never by frame number, because the
    cameras may have started at different moments and may run at different frame rates. The gaze
    data is on the eye-tracking clock already.

Source and timestamp of every observation
    Each camera is analysed on its own (its own frames, child tracking and keyframes). A RoomSample
    keeps the time of the frame it looked at (`t_frame`) and of the frame the detector last ran on
    (`t_detected`), both on that video's own clock; `View` says which camera it came from.

Combining the views at one time point (`fuse`)
    * A view gives no evidence when it has no frame for this moment (not started yet, or ended),
      when its nearest frame is more than half a frame interval away from the moment (e.g. a
      variable frame rate), or when the child or the child's hands are hidden in it. A missing or
      hidden view never contradicts another view.
    * Contact (an object near one of the child's hands) is positive evidence. The same object name
      seen in contact in two views at the same moment is one finding confirmed by both views: the
      same moment and the same hand contact make it the same play event. Different object names
      are never merged: both are kept (up to two objects in hand, as with one camera), so an object
      hidden from one camera is recovered from the other. An object that one view sees in the hands
      and the other does not is kept as well: a missing detection is not a contradiction.
    * Without any contact, the label is the best one any view could see: "No object in hand" if a
      view saw the hands free, else "Hands not visible", else "Child not visible".
    Objects confirmed by more views rank first, then the one nearest to a hand (in torso lengths,
    which compare across cameras), then the most confident. A finding's confidence combines its
    views (1 - product of (1 - score)), so agreement raises it.

With a single room video none of this is used: the analysis is exactly the one-camera workflow.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .config import CHILD_NOT_VISIBLE, HANDS_NOT_VISIBLE, MULTI_SEP, NO_INTERACTION
from .room_analysis import RoomSample
from .timeline import COL_INTER, COL_T, fmt_ts, interaction_objects, row_durations

NO_FRAME = "no frame"          # view states: no evidence
OFF_TIME = "frame off time"
CHILD_HIDDEN = "child hidden"
HANDS_HIDDEN = "hands hidden"
FREE = "hands free"            # view states: evidence about the hands
CONTACT = "contact"
EVIDENCE = (CONTACT, FREE)
NO_FRAME_LABEL = "No video frame"
COL_SEEN_IN = "Interaction Seen In"


@dataclass
class View:
    """One room camera: its file, its offset to the eye-tracking clock and its observations."""
    key: str                  # "room", "room2"
    name: str                 # "Room video", "Room video 2"
    path: str
    info: object              # VideoInfo
    offset_s: float           # this video's time = eye-tracking time + offset_s
    sync: object = None       # SyncResult
    title: str = "Room camera"
    samples: list = field(default_factory=list)   # one RoomSample per time point
    analyzer: object = None
    keyframes: object = None
    store: object = None

    @property
    def tolerance_s(self) -> float:
        """How far a frame's own timestamp may be from the moment it stands for: half a frame."""
        return 0.5 / max(1e-6, float(self.info.fps)) + 1e-3

    @property
    def lower(self) -> str:
        return self.name[0].lower() + self.name[1:]

    @property
    def column(self) -> str:
        """The name as used in column headings: "Room Video", "Room Video 2"."""
        return " ".join(w[:1].upper() + w[1:] for w in self.name.split())


def view_state(smp: RoomSample | None, expected_t: float, tol: float) -> str:
    if smp is None or not smp.has_frame:
        return NO_FRAME
    if smp.t_frame is not None and abs(smp.t_frame - expected_t) > tol:
        return OFF_TIME
    if smp.contacts:
        return CONTACT
    if smp.label == NO_INTERACTION:
        return FREE
    if smp.label == HANDS_NOT_VISIBLE:
        return HANDS_HIDDEN
    return CHILD_HIDDEN


@dataclass
class Fused:
    sample: RoomSample        # the combined interaction at this time point
    states: dict              # view key -> view state
    labels: dict              # view key -> that view's own label (NO_FRAME_LABEL without a frame)
    seen: dict                # view key -> objects that view saw in the child's hands
    support: dict             # final label part -> view keys that saw it
    seen_in: str              # which camera(s) the combined label comes from (timeline)
    category: str             # "agree" | "differ" | "only <key>" | "none" (see agreement_stats)

    @property
    def confirmed(self) -> set:
        """Objects in hand that at least two views saw at this moment."""
        return {lab for lab in self.sample.objects_in_hand if len(set(self.support.get(lab, []))) >= 2}


def _who(keys: list[str], views: list[View]) -> str:
    keys = [v.key for v in views if v.key in set(keys)]
    if not keys:
        return "-"
    if len(keys) == len(views):
        return "both cameras" if len(views) == 2 else "all cameras"
    return " + ".join(v.lower for v in views if v.key in keys)


def fuse(views: list[View], i: int, t: float) -> Fused:
    """Combine the views' observations at time point i (time t on the eye-tracking clock)."""
    states, labels, seen = {}, {}, {}
    for v in views:
        smp = v.samples[i]
        st = view_state(smp, t + v.offset_s, v.tolerance_s)
        states[v.key] = st
        labels[v.key] = NO_FRAME_LABEL if st in (NO_FRAME, OFF_TIME) else smp.label
        seen[v.key] = {c[0] for c in smp.contacts} if st == CONTACT else set()

    agg: dict[str, dict] = {}
    for v in views:
        if states[v.key] != CONTACT:
            continue
        for lab, dist, score in v.samples[i].contacts:
            a = agg.setdefault(lab, {"views": [], "miss": 1.0, "dist": float("inf")})
            a["views"].append(v.key)
            a["miss"] *= 1.0 - float(score)
            a["dist"] = min(a["dist"], float(dist))
    t_room = t + views[0].offset_s
    if agg:
        ranked = sorted(agg.items(), key=lambda kv: (-len(kv[1]["views"]), kv[1]["dist"], kv[1]["miss"]))[:2]
        objs = tuple(sorted(lab for lab, _ in ranked))
        contacts = [(lab, a["dist"], 1.0 - a["miss"]) for lab, a in ranked]
        sample = RoomSample(t_room, MULTI_SEP.join(objs), objects_in_hand=objs,
                            confidence=float(max(c[2] for c in contacts)), contacts=contacts)
        support = {lab: list(a["views"]) for lab, a in ranked}
        groups = {tuple(sorted(set(support[o]))) for o in objs}
        seen_in = (_who(support[objs[0]], views) if len(groups) == 1
                   else "; ".join(f"{o}: {_who(support[o], views)}" for o in objs))
    else:
        label, who = CHILD_NOT_VISIBLE, []
        for lab, st in ((NO_INTERACTION, FREE), (HANDS_NOT_VISIBLE, HANDS_HIDDEN), (CHILD_NOT_VISIBLE, CHILD_HIDDEN)):
            who = [v.key for v in views if states[v.key] == st]
            if who:
                label = lab
                break
        conf = max((float(v.samples[i].confidence) for v in views if v.key in who), default=0.0)
        sample = RoomSample(t_room, label, confidence=conf, has_frame=bool(who))
        support = {label: who}
        seen_in = _who(who, views)

    evidence = [v.key for v in views if states[v.key] in EVIDENCE]
    if not evidence:
        category = "none"
    elif len(evidence) == 1:
        category = f"only {evidence[0]}"
    else:
        category = "agree" if len({labels[k] for k in evidence}) == 1 else "differ"
    return Fused(sample, states, labels, seen, support, seen_in, category)


def fuse_all(views: list[View], times) -> list[Fused]:
    return [fuse(views, i, float(t)) for i, t in enumerate(times)]


# ---------------------------------------------------------------------------- reporting
def room_time_column(view: View) -> str:
    return f"{view.column} Time (s)"


def add_timeline_columns(df: pd.DataFrame, views: list[View], fused: list[Fused]) -> pd.DataFrame:
    """Per-camera columns of the timeline (one row per time point): each extra room video's own time, what each camera
    saw (before combining), and which camera(s) the combined label comes from."""
    df = df.copy()
    cols = list(df.columns)
    pos = cols.index("Room Video Time (s)") + 1
    for v in views[1:]:
        df.insert(pos, room_time_column(v), (df[COL_T] + v.offset_s).round(3))
        pos += 1
    pos = list(df.columns).index("Interacted (unsmoothed)") + 1
    for v in views:
        df.insert(pos, f"Interacted ({v.lower})", [f.labels[v.key] for f in fused])
        pos += 1
    df.insert(pos, COL_SEEN_IN, [f.seen_in for f in fused])
    return df


def _views_seeing(fused: Fused, objs) -> list[str]:
    objs = set(objs)
    return [k for k, s in fused.seen.items() if s & objs]


def extend_per_object(per_obj: pd.DataFrame, df: pd.DataFrame, views: list[View], fused: list[Fused],
                      dt: float) -> pd.DataFrame:
    """Per Object sheet: detection rate in each extra room video, and play time seen by 2+ cameras."""
    if not len(per_obj):
        return per_obj
    per_obj = per_obj.copy()
    n = max(1, len(df))
    dur = row_durations(df[COL_T].tolist(), dt)
    inter = [set(interaction_objects(x)) for x in df[COL_INTER]]
    pos = list(per_obj.columns).index("Detected in Room Video (% samples)") + 1
    for v in views[1:]:
        rate = {}
        for lab in per_obj["Object"]:
            rate[lab] = round(100 * sum(1 for s in v.samples if lab in {d.label for d in s.objects}) / n, 1)
        per_obj.insert(pos, f"Detected in {v.column} (% samples)", per_obj["Object"].map(rate))
        pos += 1
    both = {lab: round(sum(dur[i] for i in range(len(df)) if lab in inter[i] and len(_views_seeing(fused[i], [lab])) >= 2), 1)
            for lab in per_obj["Object"]}
    per_obj.insert(list(per_obj.columns).index("Play Time (s)") + 1, "Play Time Seen by Both Cameras (s)",
                   per_obj["Object"].map(both))
    return per_obj


def extend_bouts(bouts: pd.DataFrame, df: pd.DataFrame, views: list[View], fused: list[Fused],
                 dt: float) -> pd.DataFrame:
    """Play Bouts sheet: how much of each bout each camera saw the object(s) in the hands."""
    bouts = bouts.copy()
    names = ["Seen by Both Cameras (%)"] + [f"{v.column} Only (%)" for v in views]
    if not len(bouts):
        for c in names:
            bouts[c] = pd.Series(dtype=float)
        return bouts
    times = df[COL_T].tolist()
    dur = row_durations(times, dt)
    rows = {c: [] for c in names}
    for _, b in bouts.iterrows():
        start, length = float(b["Start (s)"]), float(b["Duration (s)"])
        idx = [i for i, t in enumerate(times) if start - 1e-6 <= t < start + length - 1e-6]
        objs = interaction_objects(b["Object(s) Played With"])
        total = sum(dur[i] for i in idx) or 1.0
        who = [_views_seeing(fused[i], objs) for i in idx]
        rows[names[0]].append(round(100 * sum(dur[i] for i, w in zip(idx, who) if len(w) >= 2) / total, 1))
        for v, c in zip(views, names[1:]):
            rows[c].append(round(100 * sum(dur[i] for i, w in zip(idx, who) if w == [v.key]) / total, 1))
    pos = list(bouts.columns).index("Looked at It?") + 1
    for c in names:
        bouts.insert(pos, c, rows[c])
        pos += 1
    return bouts


def detections_table(views: list[View]) -> pd.DataFrame:
    """Every detector run in every room video, with its source and its timestamps."""
    rows = []
    for order, v in enumerate(views):
        for smp in v.samples:
            if not smp.detected or not smp.has_frame:
                continue
            t_vid = smp.t_detected if smp.t_detected is not None else smp.t_room
            t_eye = t_vid - v.offset_s
            rows.append({
                "Camera": v.name,
                "Timestamp": fmt_ts(t_eye),
                "Time (s)": round(t_eye, 3),
                "Video Time (s)": round(t_vid, 3),
                "Child": "not visible" if smp.child is None else "visible",
                "Hands": "" if smp.child is None else ("hidden" if not smp.hands else "visible"),
                "Objects Detected": ", ".join(f"{d.label} {d.conf:.2f}" for d in sorted(smp.objects, key=lambda d: -d.conf)),
                "Object(s) in Hand": smp.label if smp.contacts else "",
                "_order": order,
            })
    cols = ["Camera", "Timestamp", "Time (s)", "Video Time (s)", "Child", "Hands", "Objects Detected",
            "Object(s) in Hand"]
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows).sort_values(["Time (s)", "_order"], kind="stable")
    return out[cols].reset_index(drop=True)


def agreement_stats(views: list[View], fused: list[Fused], df: pd.DataFrame, dt: float) -> dict:
    """How the cameras compare over the analysed part (shares of time)."""
    dur = row_durations(df[COL_T].tolist(), dt)
    total = sum(dur) or 1.0
    pct = lambda a, b: round(100.0 * a / b, 1) if b else None  # noqa: E731
    out = {"views": [v.key for v in views]}
    for v in views:
        out[f"{v.key}_frames_pct"] = pct(sum(d for f, d in zip(fused, dur) if f.states[v.key] not in (NO_FRAME, OFF_TIME)), total)
        out[f"{v.key}_off_time_points"] = sum(1 for f in fused if f.states[v.key] == OFF_TIME)
        out[f"{v.key}_hands_seen_pct"] = pct(sum(d for f, d in zip(fused, dur) if f.states[v.key] in EVIDENCE), total)
        out[f"only_{v.key}_pct"] = pct(sum(d for f, d in zip(fused, dur) if f.category == f"only {v.key}"), total)
    out["all_frames_pct"] = pct(sum(d for f, d in zip(fused, dur)
                                    if all(s not in (NO_FRAME, OFF_TIME) for s in f.states.values())), total)
    several = sum(d for f, d in zip(fused, dur) if f.category in ("agree", "differ"))
    out["several_views_pct"] = pct(several, total)
    out["agree_pct_of_several"] = pct(sum(d for f, d in zip(fused, dur) if f.category == "agree"), several)
    inter = [interaction_objects(x) for x in df[COL_INTER]]
    play = sum(d for o, d in zip(inter, dur) if o)
    who = [_views_seeing(f, o) if o else [] for f, o in zip(fused, inter)]
    out["play_time_s"] = round(play, 1)
    out["play_both_pct"] = pct(sum(d for o, w, d in zip(inter, who, dur) if o and len(w) >= 2), play)
    for v in views:
        out[f"play_only_{v.key}_pct"] = pct(sum(d for o, w, d in zip(inter, who, dur) if o and w == [v.key]), play)
    return out


def summary_rows(views: list[View], stats: dict) -> list[tuple[str, str]]:
    def p(v):
        return "-" if v is None else f"{v:.1f}%"

    names = " and ".join(v.lower for v in views)
    rows = [
        ("Room cameras", f"{len(views)}: {names}. Each is analysed on its own and they are combined at every "
                         f"time point, matched by timestamp on the eye-tracking clock (each video's own offset)."),
        ("How the cameras are combined",
         "An object seen in the child's hands by one camera counts, also when another camera does not see it "
         "(it may be hidden from that angle). The same object seen in the hands by two cameras at the same "
         "moment is counted once, as confirmed by both. Different objects are never merged. A camera without "
         "a frame at that moment, or with the child or hands hidden, gives no evidence and never contradicts "
         "another camera. Without any object in hand, the clearest view decides (hands free > hands hidden > "
         "child not visible)."),
    ]
    for v in views:
        rows.append((f"{v.name}: frames at the time points", p(stats.get(f"{v.key}_frames_pct"))))
        rows.append((f"{v.name}: hands visible", p(stats.get(f"{v.key}_hands_seen_pct"))))
    rows += [
        ("Hands visible to two or more cameras", p(stats.get("several_views_pct"))
         + (f" of the time; the cameras agreed {p(stats.get('agree_pct_of_several'))} of that time"
            if stats.get("several_views_pct") else "")),
    ]
    for v in views:
        rows.append((f"Hands visible to {v.lower} only", p(stats.get(f"only_{v.key}_pct"))
                     + " of the time (the other camera(s) had no frame, or the child or hands were hidden)"))
    rows.append(("Play time with the object seen in the hands by two or more cameras", p(stats.get("play_both_pct"))))
    for v in views:
        rows.append((f"Play time seen by {v.lower} only", p(stats.get(f"play_only_{v.key}_pct"))))
    return rows


def view_dicts(views: list[View]) -> list[dict]:
    out = []
    for v in views:
        kf = v.keyframes.describe() if v.keyframes is not None else {}
        out.append({"key": v.key, "name": v.name, "file": v.path.replace("\\", "/").split("/")[-1],
                    "offset_s": round(float(v.offset_s), 6), "fps": v.info.fps,
                    "sync": v.sync.to_dict() if v.sync is not None else None,
                    "pose_calls": getattr(v.analyzer, "pose_calls", 0),
                    "object_calls": getattr(v.analyzer, "object_calls", 0), **kf})
    return out

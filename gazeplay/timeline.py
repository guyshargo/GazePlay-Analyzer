"""Combine both streams on one time axis: smoothing, matching, play bouts, statistics."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .config import (CHILD_NOT_VISIBLE, HANDS_NOT_VISIBLE, MULTI_SEP, NO_GAZE, NO_OBJECT, NON_OBJECT_GAZE,
                     NON_OBJECT_INTERACTION, OUTSIDE_VIEW)

COL_TS = "Timestamp"
COL_INTER = "Interacted Object"
COL_GAZE = "Gazed-at Object"
COL_MATCH = "Looking at Played Object"
COL_T = "Time (s)"
COL_TROOM = "Room Video Time (s)"


def fmt_ts(t: float) -> str:
    t = max(0.0, float(t))
    ms = int(round(t * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def row_durations(times, dt: float) -> list[float]:
    """Elapsed time each row stands for: from its own timestamp to the next row's (the last row: one
    sample interval). Durations always come from the real timestamps, never from counting rows."""
    t = [float(x) for x in times]
    if not t:
        return []
    return [round(t[i + 1] - t[i], 6) for i in range(len(t) - 1)] + [float(dt)]


def mode_filter(labels: list[str], win: int) -> list[str]:
    """Majority vote in a centred window; keeps the current label on ties."""
    n = len(labels)
    if win <= 1 or n == 0:
        return list(labels)
    half = win // 2
    out = []
    for i in range(n):
        cnt = Counter(labels[max(0, i - half): i + half + 1])
        top = max(cnt.values())
        out.append(labels[i] if cnt[labels[i]] == top else cnt.most_common(1)[0][0])
    return out


def interaction_objects(label: str) -> list[str]:
    if not label or label in NON_OBJECT_INTERACTION:
        return []
    return label.split(MULTI_SEP)


def match_status(inter: str, gaze: str) -> str:
    objs = interaction_objects(inter)
    if not objs or gaze in (NO_GAZE, OUTSIDE_VIEW):  # unknown: we cannot see what was looked at
        return "n/a"
    return "Yes" if gaze in objs else "No"


def build_timeline(times, room_samples, gaze_samples, offset_s: float, settings) -> pd.DataFrame:
    dt = 1.0 / settings.sample_rate
    raw_inter = [s.label for s in room_samples]
    raw_gaze = [s.label for s in gaze_samples]
    w_inter = max(1, int(round(settings.smooth_interaction_s / dt)) | 1)  # odd window
    w_gaze = max(1, int(round(settings.smooth_gaze_s / dt)) | 1)
    inter = mode_filter(raw_inter, w_inter)
    gaze = mode_filter(raw_gaze, w_gaze)
    rows = []
    for i, t in enumerate(times):
        rs, gs = room_samples[i], gaze_samples[i]
        rows.append({
            COL_TS: fmt_ts(t),
            COL_INTER: inter[i],
            COL_GAZE: gaze[i],
            COL_MATCH: match_status(inter[i], gaze[i]),
            COL_T: round(float(t), 3),
            COL_TROOM: round(float(t + offset_s), 3),
            "Gaze X (px)": None if gs.gaze is None else round(gs.gaze[0], 1),
            "Gaze Y (px)": None if gs.gaze is None else round(gs.gaze[1], 1),
            "Eye Movement": gs.movement or "",
            "Interaction Confidence": round(rs.confidence, 2),
            "Gaze Confidence": round(gs.confidence, 2),
            "Interacted (unsmoothed)": raw_inter[i],
            "Gazed-at (unsmoothed)": raw_gaze[i],
        })
    return pd.DataFrame(rows)


def segments(values: list[str], times: list[float], dt: float) -> list[dict]:
    """Run-length encode a label sequence -> [{start, end, label}] (each row lasts until the next)."""
    out = []
    dur = row_durations(times, dt)
    for i, v in enumerate(values):
        end = round(times[i] + dur[i], 3)
        if out and out[-1]["label"] == v and abs(out[-1]["end"] - times[i]) < 0.5 * dt:
            out[-1]["end"] = end
        else:
            out.append({"start": round(times[i], 3), "end": end, "label": v})
    return out


def play_bouts(df: pd.DataFrame, dt: float) -> pd.DataFrame:
    labels = df[COL_INTER].tolist()
    gazes = df[COL_GAZE].tolist()
    times = df[COL_T].tolist()
    dur = row_durations(times, dt)
    rows = []
    for n, (a, b) in enumerate(bout_ranges(labels), 1):
        objs = interaction_objects(labels[a])
        idx = range(a, b + 1)
        valid = [i for i in idx if gazes[i] not in (NO_GAZE, OUTSIDE_VIEW)]
        looking = [i for i in valid if gazes[i] in objs]
        t_valid = sum(dur[i] for i in valid)
        t_look = sum(dur[i] for i in looking)
        first = next((times[i] - times[a] for i in idx if gazes[i] in objs), None)
        others = Counter()
        for i in valid:
            if gazes[i] not in objs:
                others[gazes[i]] += dur[i]
        other_txt = ", ".join(f"{k} ({100 * v / t_valid:.0f}%)" for k, v in others.most_common(3)) if t_valid else ""
        end = times[b] + dur[b]
        rows.append({
            "Bout": n,
            "Start": fmt_ts(times[a]),
            "End": fmt_ts(end),
            "Duration (s)": round(end - times[a], 2),
            "Object(s) Played With": labels[a],
            "% Time Looking at It": round(100 * t_look / t_valid, 1) if t_valid else None,
            "Looked at It?": "Yes" if looking else ("No" if valid else "n/a"),
            "Time to First Look (s)": None if first is None else round(first, 2),
            "Gaze Data Coverage (%)": round(100 * t_valid / (end - times[a]), 1),  # gaze inside the camera view
            "Other Things Looked At": other_txt,
            "Start (s)": round(times[a], 3),
        })
    cols = ["Bout", "Start", "End", "Duration (s)", "Object(s) Played With", "% Time Looking at It",
            "Looked at It?", "Time to First Look (s)", "Gaze Data Coverage (%)",
            "Other Things Looked At", "Start (s)"]
    return pd.DataFrame(rows, columns=cols)


def bout_ranges(labels: list[str]) -> list[tuple[int, int]]:
    """(first, last) row of each play bout: a continuous run of the same object label."""
    bouts, start = [], None
    for i in range(len(labels) + 1):
        cur = labels[i] if i < len(labels) else None
        is_obj = bool(cur and interaction_objects(cur))
        if start is not None and (not is_obj or cur != labels[start]):
            bouts.append((start, i - 1))
            start = None
        if is_obj and start is None:
            start = i
    return bouts


def play_sections(df: pd.DataFrame, dt: float, vocabulary: list[str] | None = None) -> list[dict]:
    """For each object, its play sections (the play bouts with it) and, for each section:

    * what else the child looked at, with the seconds: other objects and "No object" (valid gaze on
      none of the listed objects). Moments without gaze data or with the gaze outside the camera
      picture are not counted: what was looked at cannot be seen;
    * how many times the gaze was on the played object and how many times off it ("in" and "out"
      of its outline, within the gaze accuracy margin): each continuous stretch counts once. The
      same unknown moments are skipped, so a blink does not split a look into two.

    Uses the smoothed labels, like the other statistics. A bout with two objects in hand
    ("ball + block") is a section of each of them; looking at either counts as on the played object.
    """
    labels = df[COL_INTER].tolist()
    gazes = df[COL_GAZE].tolist()
    times = df[COL_T].tolist()
    dur = row_durations(times, dt)
    by_object: dict[str, list[dict]] = {}
    for n, (a, b) in enumerate(bout_ranges(labels), 1):
        objs = interaction_objects(labels[a])
        others, states = Counter(), []
        for i in range(a, b + 1):
            g = gazes[i]
            if g in (NO_GAZE, OUTSIDE_VIEW):
                continue
            state = "in" if g in objs else "out"
            if state == "out":
                others[g] += dur[i]
            if not states or states[-1] != state:
                states.append(state)
        end = times[b] + dur[b]
        for obj in objs:
            by_object.setdefault(obj, []).append({
                "bout": n,
                "start": fmt_ts(times[a]), "end": fmt_ts(end),
                "start_s": round(times[a], 3), "end_s": round(end, 3),
                "duration_s": round(end - times[a], 2),
                "with": [o for o in objs if o != obj],
                "looked_at": [{"label": k, "seconds": round(v, 2)}
                              for k, v in sorted(others.items(), key=lambda kv: (-kv[1], kv[0] == NO_OBJECT, kv[0]))],
                "gaze_in": states.count("in"),
                "gaze_out": states.count("out"),
            })
    order = [o for o in (vocabulary or []) if o in by_object] + sorted(o for o in by_object if o not in (vocabulary or []))
    return [{"object": o, "sections": by_object[o]} for o in order]


def per_object_stats(df: pd.DataFrame, bouts: pd.DataFrame, dt: float, vocabulary: list[str],
                     room_samples, gaze_samples) -> pd.DataFrame:
    inter_sets = [set(interaction_objects(x)) for x in df[COL_INTER]]
    gazes = df[COL_GAZE].tolist()
    dur = row_durations(df[COL_T].tolist(), dt)
    total = sum(dur)
    seen = [lab for lab in vocabulary]
    for s in inter_sets:
        seen += [x for x in s if x not in seen]
    seen += [g for g in dict.fromkeys(gazes) if g not in seen and g not in NON_OBJECT_GAZE]
    n = max(1, len(df))
    room_det = Counter()
    for s in room_samples:
        for lab in {d.label for d in s.objects}:
            room_det[lab] += 1
    gaze_det = Counter()
    n_gaze_frames = max(1, sum(1 for s in gaze_samples if s.gaze is not None))
    for s in gaze_samples:
        for lab in {d.label for d in s.objects}:
            gaze_det[lab] += 1
    bout_counts = Counter()
    for lab in bouts.get("Object(s) Played With", []):
        for o in interaction_objects(lab):
            bout_counts[o] += 1
    rows = []
    for lab in seen:
        play = [i for i, s in enumerate(inter_sets) if lab in s]
        play_valid = [i for i in play if gazes[i] not in (NO_GAZE, OUTSIDE_VIEW)]
        look_play = [i for i in play_valid if gazes[i] == lab]
        t_play = sum(dur[i] for i in play)
        t_play_valid = sum(dur[i] for i in play_valid)
        t_look_play = sum(dur[i] for i in look_play)
        t_gaze = sum(d for g, d in zip(gazes, dur) if g == lab)
        rows.append({
            "Object": lab,
            "Play Time (s)": round(t_play, 1),
            "Play Bouts": bout_counts.get(lab, 0),
            "Looking-While-Playing Time (s)": round(t_look_play, 1),
            "% of Play Time Looking at It": round(100 * t_look_play / t_play_valid, 1) if t_play_valid else None,
            "Total Gaze Time (s)": round(t_gaze, 1),
            "% of Session Gazed": round(100 * t_gaze / total, 1) if total else 0.0,
            "Detected in Room Video (% samples)": round(100 * room_det.get(lab, 0) / n, 1),
            "Detected Around Gaze (% samples)": round(100 * gaze_det.get(lab, 0) / n_gaze_frames, 1),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["Play Time (s)", "Total Gaze Time (s)"], ascending=False).reset_index(drop=True)
    return out


def summary_metrics(df: pd.DataFrame, bouts: pd.DataFrame, dt: float) -> dict:
    n = len(df)
    inter = df[COL_INTER].tolist()
    gaze = df[COL_GAZE].tolist()
    times = df[COL_T].tolist()
    dur = row_durations(times, dt)
    total = sum(dur)

    def span(pred) -> float:   # elapsed time of the rows where pred(i) holds
        return sum(dur[i] for i in range(n) if pred(i))

    playing = {i for i, x in enumerate(inter) if interaction_objects(x)}
    playing_valid = {i for i in playing if gaze[i] not in (NO_GAZE, OUTSIDE_VIEW)}
    child_vis = span(lambda i: inter[i] != CHILD_NOT_VISIBLE)
    hands_vis = span(lambda i: inter[i] not in (CHILD_NOT_VISIBLE, HANDS_NOT_VISIBLE))
    t_playing = span(lambda i: i in playing)
    t_playing_valid = span(lambda i: i in playing_valid)
    yes = span(lambda i: i in playing_valid and gaze[i] in interaction_objects(inter[i]))
    gaze_valid = span(lambda i: gaze[i] != NO_GAZE)
    on_obj = span(lambda i: gaze[i] not in NON_OBJECT_GAZE)
    outside = span(lambda i: gaze[i] == OUTSIDE_VIEW)
    play_counter = Counter()
    gaze_counter = Counter()
    for i in range(n):
        for o in interaction_objects(inter[i]):
            play_counter[o] += dur[i]
        if gaze[i] not in NON_OBJECT_GAZE:
            gaze_counter[gaze[i]] += dur[i]
    pct = lambda a, b: round(100.0 * a / b, 1) if b else None  # noqa: E731
    return {
        "analysed_from": fmt_ts(times[0]) if n else "",
        "analysed_to": fmt_ts(times[-1] + dur[-1]) if n else "",
        "duration_s": round(total, 1),
        "samples": n,
        "child_visible_pct": pct(child_vis, total),
        "hands_visible_pct": pct(hands_vis, total),
        "playing_time_s": round(t_playing, 1),
        "playing_pct": pct(t_playing, total),
        "gaze_valid_pct": pct(gaze_valid, total),
        "gaze_on_object_pct": pct(on_obj, gaze_valid),
        "gaze_outside_view_pct": pct(outside, gaze_valid),
        "looking_at_played_pct": pct(yes, t_playing_valid),
        "looking_at_played_time_s": round(yes, 1),
        "play_bouts": int(len(bouts)),
        "mean_bout_s": round(float(bouts["Duration (s)"].mean()), 2) if len(bouts) else None,
        "bouts_with_look_pct": pct(int((bouts["Looked at It?"] == "Yes").sum()), int((bouts["Looked at It?"] != "n/a").sum())) if len(bouts) else None,
        "most_played": play_counter.most_common(1)[0][0] if play_counter else None,
        "most_looked": gaze_counter.most_common(1)[0][0] if gaze_counter else None,
    }


# Validated categorical palette (colour-blind safe in this fixed order). Objects beyond the
# eighth share a neutral "other" colour rather than receiving generated hues.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER_COLOR = "#8a8984"


def color_palette(labels: list[str]) -> dict[str, str]:
    """Stable colour per object, in list order (hex), shared by charts and the review video."""
    return {lab: (CATEGORICAL[i] if i < len(CATEGORICAL) else OTHER_COLOR) for i, lab in enumerate(labels)}


def hex_to_bgr(h: str):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)

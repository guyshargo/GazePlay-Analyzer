"""Side-by-side review video: room camera | eye-tracking camera, with the final labels."""
from __future__ import annotations

import queue
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .sync import ffmpeg_exe
from .timeline import hex_to_bgr

PANEL_H = 360
BANNER_H = 64


class FrameStore:
    """Keeps one small annotated frame per sample in a temporary MJPG file."""

    def __init__(self, path: Path, fps: float, src_w: int, src_h: int, title: str):
        self.path = Path(path)
        self.size = (max(2, int(round(src_w * PANEL_H / src_h)) // 2 * 2), PANEL_H)
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), fps, self.size)
        self.title = title
        self.count = 0

    def add(self, img: np.ndarray | None, note: str | None = None, detected: bool | None = None):
        """detected: True = the detector ran on this frame (filled dot next to the title),
        False = the last detection was reused (hollow dot), None = no dot."""
        if img is None:
            frame = np.full((self.size[1], self.size[0], 3), 40, np.uint8)
            cv2.putText(frame, note or "no frame", (20, self.size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (180, 180, 180), 1, cv2.LINE_AA)
        else:
            frame = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        (tw, _), _ = cv2.getTextSize(self.title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (0, 0), (tw + 16 + (22 if detected is not None else 0), 26), (30, 30, 30), -1)
        cv2.putText(frame, self.title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if detected is not None:
            cv2.circle(frame, (tw + 22, 13), 5, (80, 200, 80), -1 if detected else 1, cv2.LINE_AA)
        self.writer.write(frame)
        self.count += 1

    def close(self):
        self.writer.release()


def _chip(img, x, y, text, color_bgr, fg=(255, 255, 255), scale=0.55):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 14, y + 6), color_bgr, -1)
    cv2.putText(img, text, (x + 7, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)
    return x + tw + 14


def compose(room_store, ego_store: FrameStore, out_path: Path, timeline, colors: dict,
            fps: float, log=lambda m: None, progress_cb=None) -> Path | None:
    """Room camera(s) | eye-tracking camera, side by side, with the final labels underneath.
    `room_store` is one FrameStore, or a list of them (one per room camera, left to right)."""
    stores = (list(room_store) if isinstance(room_store, (list, tuple)) else [room_store]) + [ego_store]
    caps = [cv2.VideoCapture(str(st.path)) for st in stores]
    w = sum(st.size[0] for st in stores)
    h = PANEL_H + BANNER_H
    raw_path = Path(out_path).with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    grey = (110, 110, 110)
    total_frames = max(1, len(timeline))
    report_every = max(1, total_frames // 100)
    for frame_no, row in enumerate(timeline.itertuples(index=False), start=1):
        panels = []
        for st, cap in zip(stores, caps):
            ok, fr = cap.read()
            panels.append(fr if ok else np.zeros((PANEL_H, st.size[0], 3), np.uint8))
        banner = np.full((BANNER_H, w, 3), 250, np.uint8)
        ts, inter, gaze, match = row[0], row[1], row[2], row[3]
        cv2.putText(banner, ts, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
        x = 190
        cv2.putText(banner, "Playing with:", (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        x = _chip(banner, x + 112, 40, inter, hex_to_bgr(colors[inter]) if inter in colors else grey) + 24
        cv2.putText(banner, "Looking at:", (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        x = _chip(banner, x + 98, 40, gaze, hex_to_bgr(colors[gaze]) if gaze in colors else grey) + 24
        if match == "Yes":
            _chip(banner, max(x, w - 230), 40, "LOOKING AT IT", (64, 160, 43))
        elif match == "No":
            _chip(banner, max(x, w - 230), 40, "LOOKING ELSEWHERE", (60, 60, 200))
        writer.write(np.vstack([np.hstack(panels), banner]))
        if progress_cb and (frame_no % report_every == 0 or frame_no == total_frames):
            progress_cb("frames", frame_no / total_frames,
                        f"Rendering review video: {frame_no:,}/{total_frames:,} frames")
    writer.release()
    for cap in caps:
        cap.release()

    # Re-encode to H.264 so the browser can play it inline (and files stay small).
    exe = ffmpeg_exe()
    if exe:
        cmd = [exe, "-y", "-v", "error", "-i", str(raw_path), "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               "-progress", "pipe:1", "-nostats", str(out_path)]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            lines = queue.Queue()

            def drain_progress():
                for line in proc.stdout:
                    lines.put(line)
                lines.put(None)

            reader = threading.Thread(target=drain_progress, daemon=True)
            reader.start()
            duration_s = total_frames / max(float(fps), 1e-6)
            deadline = time.monotonic() + 1800
            ffmpeg_messages = []
            finished = False
            while not finished:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    proc.kill()
                    proc.wait()
                    raise subprocess.TimeoutExpired(cmd, 1800)
                try:
                    line = lines.get(timeout=min(0.25, remaining))
                except queue.Empty:
                    if proc.poll() is not None and not reader.is_alive():
                        break
                    continue
                if line is None:
                    finished = True
                    continue
                key, _, value = line.strip().partition("=")
                if key not in ("out_time_us", "out_time_ms"):
                    if line.strip():
                        ffmpeg_messages.append(line.strip())
                    continue
                try:
                    fraction = min(1.0, max(0.0, int(value) / 1_000_000 / duration_s))
                except (TypeError, ValueError):
                    continue
                if progress_cb:
                    progress_cb("encode", fraction, f"Encoding review video: {round(fraction * 100)}%")
            try:
                proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            reader.join(timeout=1)
            error_text = "\n".join(ffmpeg_messages)
            if proc.returncode == 0 and Path(out_path).exists():
                raw_path.unlink(missing_ok=True)
                if progress_cb:
                    progress_cb("encode", 1.0, "Review video saved.")
                return Path(out_path)
            log("Could not convert the review video to H.264; kept the MPEG-4 version. "
                + error_text[-200:].strip())
        except Exception as exc:
            log(f"Could not convert the review video to H.264 ({exc}); kept the MPEG-4 version.")
    Path(out_path).unlink(missing_ok=True)
    raw_path.rename(out_path)
    if progress_cb:
        progress_cb("encode", 1.0, "Review video finalized.")
    return Path(out_path)

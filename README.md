# GazePlay Analyzer

**Was the child looking at the object they were playing with?**

GazePlay Analyzer takes three inputs from one play session:

1. the **first-person video** from Tobii Pro Glasses,
2. a **room video** from an external camera (optionally a **second room video** from another camera angle), and
3. the **gaze data**: either the `gazedata.gz` file from the Glasses 3 recording folder, or a Tobii Pro Lab data export (TSV, CSV or Excel).

It then works out, moment by moment, **which object the child is holding** (from the room video, or both room videos) and **which object the child is looking at** (from the eye-tracking video and the gaze points). Everything runs on an ordinary computer; no GPU is needed.

---

## Quick start

| | Windows | macOS / Linux |
|---|---|---|
| **Install and start** | Double-click `setup_and_run.bat` | Run `./setup_and_run.sh` in a terminal |

* The **first start** installs everything into a private folder (`.venv`) and downloads the detection models, about 600–800 MB in total. It takes 5–15 minutes and needs internet. Later starts open in seconds and work offline. (An installation from before version 1.1 downloads the larger Accurate-mode models once at its next start.)
* Python 3.10–3.12 is needed ([python.org](https://www.python.org/downloads/); on Windows tick *"Add python.exe to PATH"*).
* The app opens in your web browser at `http://127.0.0.1:8765`. It runs only on your own computer, and **no data leaves the machine**. Keep the black console window open while you work.

## Using it

1. **Add the videos** to the boxes side by side: *POV / Eye-tracking video*, *Room video* and, if you filmed the session from a second angle, *Room video 2* (optional). Each file is checked right away (duration, resolution, frame rate). An analysis needs the POV video and at least one room video.
2. **Synchronisation starts by itself.** As soon as the POV video and a room video are in, the app synchronises them from their sound in the background, with a loading indicator. Each room video is synchronised with the POV video on its own. The timelines under the videos stay grey until it finishes, then turn blue, green (and purple for room video 2) and become active.
3. **Check, fine-tune and confirm** with the timelines and *Play both* / *Play all* (see below), then click **Confirm synchronisation**.
4. **Add the gaze data** in the box below the videos.
5. **Type the toys used in the session** (required), e.g. `red ball, teddy bear, blocks, toy car`. At least one object is needed: there is no automatic or default object list in the app. Colours help tell similar toys apart. The list is remembered for the next session.
6. *(Optional)* **Give the analysis a name**, e.g. `Child 12, session 2`, and click **Run analysis**. Without a name it is named after the date and time you clicked, as `DD\MM\YYYY_HH:MM` in your computer's local time (e.g. `15\12\2026_09:05`); you can rename it later. The button is enabled once the POV video, at least one room video and the gaze data are added, at least one object is named, and the synchronisation is confirmed (the server checks the same). The analysis always runs in **Accurate** mode.
7. **A popup confirms the start** once the server has started the analysis, or queued it when the maximum number of analyses is already running. It shows the analysis name (and its timestamp ID, when you typed your own name) and a **Follow this analysis** button that opens its page. Closing the popup (Close, ×, Esc or a click outside it) only hides it: the analysis keeps running. If the analysis cannot be started, the popup shows the reason instead, and nothing is started.

Each box also takes files dragged onto it (several files dropped on one box are sorted into the right boxes; room videos fill *Room video* first, then *Room video 2*). Files dropped elsewhere on the page are ignored. If only the *Room video 2* box is filled, that video is used as the room video.

**Analyses run in the background.** After *Run analysis* the setup page stays usable: you can replace the files and start another analysis straight away. **Clear all inputs**, next to *Run analysis*, empties the page for the next session after a confirmation: videos and synchronisation, gaze data, objects and name (advanced settings stay; analyses already started are not affected). Up to two analyses process at the same time; further ones wait as *Queued* and start in order. Follow them in the **Library** (the tab shows how many are active). Each analysis has its own page with its progress, current step and time remaining, and a *Cancel* button. When it finishes:

* a **notification appears in the bottom right corner** when an analysis started from the open page finishes or fails (it stays until you close it with ×), and every input and output, including the Excel report, is kept in the run's own folder (see *Library and run history*);
* the analysis page shows the key numbers, a **session timeline** (hover for details, click to jump the review video to that moment), a per-object table (play time, time spent looking at the object while playing with it, in seconds, and total gaze time), the play bouts, the **play sections by object**, the **original videos** and **download links** for every input and output file. *Rename* and *Delete* buttons sit next to the title.

**Play sections by object** lists, for every object, each section of play with it (a play bout; a bout with two objects in hand appears under both). For each section it shows what else the child looked at and for how many seconds, including **No object** (valid gaze on nothing listed). Moments with *No gaze data* or *Outside camera view* are not counted, since what was looked at can't be known. **Gaze in / out** counts how many separate times the gaze was on the played object and how many times it was off it during the section (on, off, on = 2 in, 1 out). It uses the smoothed labels, so a single-frame flicker does not count, and an unknown moment (blink, gaze outside the picture) neither counts nor splits a look in two. Click a section to jump the review video to it. This table is on the analysis page only (and in `*_summary.json`), not in the Excel report.

### Library and run history

Every analysis's **ID is the date and time you clicked *Run analysis***, in your computer's local time: the same timestamp it is named after when you don't type a name, written `DD-MM-YYYY_HH-MM` (e.g. `24-12-2026_14-05`) because `\\` and `:` can't be used in folder names or links. A second analysis in the same minute gets `24-12-2026_14-05_2` (named `24\12\2026_14:05 (2)`), and so on. The app shows the ID, in the name's format, only under analyses you gave your own name. Analyses created by earlier versions keep their old IDs, and their links keep working.

The **Library** lists every analysis, current and past, with its name (or ID), creation date (`DD\MM\YYYY_HH:MM`, local time) and status: **Queued**, **Running**, **Completed** or **Failed** (with the reason; a cancelled analysis is shown as Failed, "Cancelled by the user"). Open one to play the original videos and download its inputs and outputs without running it again.

* **Rename** (pencil button on a row, or *Rename* on the analysis page) changes the name only; the ID, folder and files stay the same. Names can't be empty and have at most 120 characters.
* **Delete** (bin button on a row, or *Delete* on the analysis page) removes the analysis from the history together with its folder: the copies of the input files (videos and gaze data) and every result. A popup asks first; this can't be undone. To delete several, tick their boxes (the box in the header ticks every analysis on the page) and click **Delete selected**. A **running** analysis can't be deleted: cancel it first. A **queued** one is deleted and never starts. If a file is still open in another program (e.g. the review video in a media player on Windows), the analysis still leaves the history and a message names the folder to delete by hand.
* **Month** and **Year** filters use the date the analysis was *created*. They default to *All months* and *All years* and work alone or together: *November* alone shows November analyses of every year; *November* + *2026* shows only November 2026. The filters apply to the whole history, not only to the page shown. *Clear filters* shows everything again.
* The history is a **SQLite database** created automatically on the backend; nothing needs to be installed or configured. The files themselves are stored next to it, one folder per analysis:

  ```
  data/
    gazeplay.db                    runs and run_files tables (IDs, names, dates, statuses, errors, file references)
    runs/<run_id>/input/pov/       the original POV / eye-tracking video
                 input/room/      the original room video
                 input/room2/     the second room video (when one was added)
                 input/gaze/      the gaze data file
                 output/          Excel report, review video, summary JSON, analysis log
  ```
* Everything survives closing and restarting the app. An analysis that was **running** when the app was closed is marked *Failed* (it cannot be resumed; start it again from the same files in the Library). **Queued** analyses start again automatically.
* Set `GAZEPLAY_DATA_DIR` to keep the history somewhere else, e.g. on another drive, or on a mounted volume if the app runs in a container, so that reinstalling or replacing it keeps the history and its files. `GAZEPLAY_MAX_RUNS` changes how many analyses process at the same time (default 2; on a CPU-only computer they share the processor cores).
* Only one copy of the app can use a data folder at a time. Starting it a second time opens the running copy in the browser.

### Synchronising the videos

Everything is based on one number per room video, its **synchronisation offset**: *room video time = eye-tracking time + offset*. A positive offset means the room camera started first. With a second room video, it has its own offset in the same way (*room video 2 time = eye-tracking time + its offset*), so the two room cameras may start at different moments and run at different frame rates: every video is placed on the eye-tracking clock by its timestamps, never by frame numbers. Each video has a timeline under it, showing thumbnails, the sound waveform (claps show up as spikes) and two markers, **START** and **END**, for the part to analyse. The part to analyse has to lie inside every video.

* **Automatic audio sync.** This runs once for each room video, as soon as it and the POV video are uploaded. It finds the offset from the sound tracks and places the markers to cover the whole part where all the videos overlap. The result and its confidence are shown above the controls.
* **Linked markers.** The markers on all timelines are always linked through the offsets. Moving START or END on any video, by dragging, typing a time, or using the arrow keys on a focused marker, moves the matching markers on the other videos. All videos then show that moment, so you can see at once whether they match.
* **Check the alignment.** The playback controls sit under the timelines. *Play both* (*Play all* with two room videos) plays the videos locked together at the current offsets. You can also step frame by frame, or jump to the START / END markers.
* **Correct an offset by eye.** *Move the videos separately* lets you find the same event (e.g. a clap) in each video on its own. *Use the current frames as the same moment* (one button per room video) then sets that video's offset from the frames shown. This is the way to change an offset found from the sound, and to set one when a video has no sound. Offsets that would leave the videos without at least 1 s of overlap are refused, with a message below the button.
* **Confirm synchronisation** locks the offsets and markers, and the button becomes **Edit**. Edit unlocks them for further changes; *Cancel changes* returns to the last confirmed settings. Adding, replacing or removing a video asks for a new confirmation; the other videos keep their offsets.

Manual changes never restart the automatic audio sync and never overwrite what you set. It runs again only for a video you replace (or add). The analysis only starts with a confirmed synchronisation, and it uses exactly the confirmed offset and part. The summary JSON (`*_summary.json`, under `details` → *Synchronisation*) lists both the audio result and the confirmed values.

If a video has no usable sound, the offset starts at 0 s and the message says so; align it by eye as above. Video formats the browser can't play (e.g. some `.avi`, `.mts` or HEVC files) are converted automatically into a small preview copy with the same timing.

### Preparing the files

**Straight from a Glasses 3 recording folder (simplest).** Use `scenevideo.mp4` as the eye-tracking video and `gazedata.gz` as the gaze data, exactly as they come off the glasses. The gaze file is read directly: timestamps in seconds share a clock with the scene video, and the normalised `gaze2d` coordinates are scaled to the video size. This raw format has no fixation classification, so *Use fixation samples only* does not apply.

**Or from Tobii Pro Lab:**

* **Gaze data:** *Analyze → Data Export*. Include at least **Recording timestamp** and **Gaze point X / Y**. **Eye movement type** is optional but useful. Export one recording per file. The default `.tsv` format works as is, including European decimal commas.
* **Eye-tracking video:** export the scene-camera video *without* the gaze overlay if you can. The overlay circle can hide small objects.
* Both videos should have their **sound track**, which is used to synchronise them automatically.

---

## Output

### Excel workbook (`*_gaze_play_results.xlsx`)

| Sheet | Contents |
|---|---|
| **Play Bouts** | Each continuous period of play with one object: start, end, duration, % of the bout spent looking at the object, whether the child looked at it at all, and what else the child looked at |
| **Per Object** | Play time, looking-while-playing time, % of play time looking at the object, total gaze time, detection rates, and a chart |

`*_review.mp4` (always produced) is a side-by-side video (room camera | eye-tracking camera, or room camera 1 | room camera 2 | eye-tracking camera) with the detections, hands, gaze point and final labels drawn on it. The dot next to each camera name is filled on frames where the detector ran (a keyframe) and hollow where the last detection was reused. `*_summary.json` is a machine-readable summary: the key numbers, the per-object table, the play bouts, the play sections by object, and under `details` what the former *Summary* sheet held (synchronisation, input files, settings, detection effort, warnings).

The workbook no longer has the *Summary* and *Timeline* sheets, and the one-row-per-time-point data (10 per second) is no longer saved to a file; the session timeline on the analysis page shows the same labels. Reports made by earlier versions are not changed.

**With a second room video** the workbook has a few more columns and one more sheet (an analysis with one room video is unchanged):

| Sheet | Added |
|---|---|
| **Play Bouts** | **Seen by Both Cameras (%)**, **Room Video Only (%)**, **Room Video 2 Only (%)** of each bout |
| **Per Object** | **Play Time Seen by Both Cameras (s)** and **Detected in Room Video 2 (% samples)** |
| **Room Detections** | Every detector run in each room video: camera, time on the shared (eye-tracking) clock, the frame's own **Video Time** in that video, whether the child and hands were visible, the objects detected (with confidence) and the object(s) in hand |

In `*_summary.json`, `details` also gets room video 2 in *Input files*, its offset, audio-sync result and analysed part in *Synchronisation*, and a **Room cameras** section: how the cameras are combined, how often each one saw the hands, how often they agreed, and how much of the play each camera saw alone.

### What the labels mean

These labels appear in the session timeline, the play bouts and the play sections.

| Column | Label | Meaning |
|---|---|---|
| Interacted Object | *object name* | A hand is on or holding this object |
| | `ball + block` | Two objects in the hands at once |
| | `No object in hand` | Child and hands visible, nothing held |
| | `Hands not visible` | Child visible, both hands hidden |
| | `Child not visible` | No child in the room video |
| Gazed-at Object | *object name* | The gaze point is on the object, or within the accuracy margin |
| | `No object` | Valid gaze, but not on a listed object |
| | `Outside camera view` | Valid gaze outside the scene camera's picture, typically looking down at the lap or hands. What was looked at can't be seen |
| | `No gaze data` | Blink, looking away or tracking lost |
| Looking at Played Object | `Yes` / `No` | Whether the gazed-at object is the one in hand |
| | `n/a` | Not playing, no gaze data, or gaze outside the camera view (unknown rather than "No") |

---

## How it works

```
 Room video ──► people + 17 body keypoints (YOLO26 pose) ──► pick the child ──► hand positions
            └─► objects in a zoomed crop around the child (YOLOE) ───────────┐
                                                                             ├─► "Interacted object"
 Eye-tracking video + gaze points ──► objects in a crop around the gaze ─────┼─► "Gazed-at object"
                                      point (YOLOE, outlines/masks)          │
 Sound tracks of both videos ──► cross-correlation ──► time offset ──────────┘
                                                                             ▼
             one common time axis ─► smoothing ─► Yes/No match ─► Excel / JSON / review video
```

1. **Synchronisation.** The automatic step works from the sound, then you check and confirm the result in the app, and the analysis uses the confirmed offset and part. Both cameras hear the same room (voices, toys, a clap), so the app turns each sound track into a "loudness onset" signal and cross-correlates the two. The best match gives the offset between the recordings, usually to within a few hundredths of a second, with a confidence rating. Gaze timestamps are already aligned with the scene video.
2. **Objects in the room.** The toys you name are used as YOLOE *text prompts*. The list is required, in the app and on the command line (`--objects`); there is no automatic discovery and no default toy list. **The same name list is used for both videos**, so the labels can be compared directly.
3. **Interaction (room video).** A pose model finds each person's shoulders, hips, elbows and wrists. By default the child is assumed to be the only person in view, so the most confidently detected person is used. When an adult is also present, choose *the smallest person in view*: the person with the smallest typical torso length, which still works when people sit or stand. Hand centres are placed slightly beyond the wrists along the forearm. An object counts as *played with* when a hand is within 0.3 torso lengths of its segmentation outline. That measure scales with the child's size and distance from the camera.
4. **Gaze (eye-tracking video).** The gaze point is the median of the samples within ±50 ms of each time point. Objects are detected in a crop around the gaze point, which gives small objects more resolution. The gazed-at object is the one whose **outline** contains the gaze point (the smallest one if several do, e.g. a toy in front of a person). Otherwise it is the nearest object within an accuracy margin of 2% of the frame width, about 1.5° of visual angle.
5. **Combining.** Both streams are put on the eye-tracking time axis (with two room videos, the room cameras are combined first; see below). Short flickers are removed with a majority vote over 11 time points = 1.1 s (interaction) and 5 time points = 0.5 s (gaze), and the Yes / No match, play bouts and statistics are computed. All durations are elapsed time between the time points' real timestamps.

### Two room cameras

A second room camera films the same play from another angle, so it can see what the first one cannot (a hand turned away, a toy behind the child), and confirm what both see.

* **Shared timeline, by timestamp.** The analysis visits time points on the eye-tracking clock. Each room video is looked up at *that time + its own offset*, using its own frame rate, so the cameras may start at different moments and record at different frame rates. Each frame's own timestamp is checked: a frame more than half a frame interval away from the time point is not used. The gaze data is on the eye-tracking clock already.
* **Each camera on its own first.** Each room video is analysed separately, with its own child tracking and keyframes. Every observation keeps its source camera and timestamps (listed in the *Room Detections* sheet).
* **Combining, at each time point:**
  * A camera with no frame at that moment (not started yet, or already ended), or with the child or the hands hidden, gives no evidence. **It never contradicts the other camera.**
  * An object seen in the child's hand by one camera counts, even when the other camera does not see it there. That camera may not see the object from its angle: **a missing detection is not a contradiction.**
  * The same object seen in the hand by both cameras at the same moment is **merged into one finding, confirmed by both**, with a higher confidence. **Different objects are never merged**; both are kept (as with one camera, up to two objects in hand), so an object hidden from one camera is recovered from the other.
  * Without any object in hand, the clearest view decides: *No object in hand* if a camera saw the hands free, otherwise *Hands not visible*, otherwise *Child not visible*.
* Smoothing, matching, play bouts and statistics then work on the combined labels as with one camera. Play bouts are continuous periods with the same object, so a bout that one camera saw at the start and the other at the end is one bout.
* With only one room video, none of this is used and the analysis is the same as before.

### Keyframes: fewer detector calls

The videos are looked at every 0.1 s, but the detection models run only at **keyframes**, separately for each video. A time point is a keyframe when, compared with that video's last keyframe:

* **the picture changed** in the area that matters: on a small blurred grayscale copy of the frame, pixels covering at least 0.1 % of the picture (about a 30×30 px object at 1280×720) changed by more than 20 grey levels. For the room video, that's the area around the child (the whole frame while no child is found). For the eye-tracking video, it's the area last searched around the gaze point, after allowing for head movement;
* **the gaze moved** outside the area last searched (eye-tracking video);
* **1 second has passed** (a regular check that also catches slow changes).

In between, the room video keeps its last result, and the eye-tracking video checks the *current* gaze point against the last object outlines (moved with the head). So the gaze labels keep the full 0.1 s resolution without detector calls. Anything that visibly changes those areas triggers a detection at the next time point. In a still scene the detectors run about once per second per video, and in constant motion as often as before. *Detection effort* in `*_summary.json` (under `details`) shows how many keyframes and detector calls an analysis used. The keyframes are chosen from the picture content and have nothing to do with the video codec's I-frames.

**Limits.** A change too small or too subtle to cross the threshold (e.g. a tiny object, or one changing slowly) is seen at the next regular check, at most 1 s later. Its start or end time can then be up to 1 s late. To compare with detection at every time point on your own recordings, use `tools/compare_keyframes.py` (see *Batch / command line*).

### Efficiency choices (CPU only)

* **Frame sampling** at 10 time points per second, instead of all 25 frames per second, and **keyframes** (above): the detectors run only where something changed.
* **Focused crops:** objects are detected only around the child (room video) and around the gaze point (eye-tracking video). That is faster and more accurate for small toys than processing the full frame.
* **Skipping:** frames with no gaze sample (blinks) or with the gaze outside the camera view skip detection, and the room video skips object detection when no child or no hands are visible.
* **Sequential decoding**, without random seeking. Recent models (YOLOE-26m and YOLO26s-pose), which Ultralytics designed for fast CPU inference.

The analysis always uses the **Accurate** settings: 10 time points per second, YOLOE-26m and YOLO26s-pose at 800 px. (The Fast and Balanced presets were removed.) Processing time depends on how much happens in the videos, because still periods need far fewer detector calls. The app shows the real remaining time while it runs. If an NVIDIA GPU with CUDA PyTorch is present, it is used automatically and runs much faster.

---

## Getting the most reliable results

* **Name the toys precisely.** The list you type is what the detector looks for, in all videos. Labs usually reuse a fixed toy set, and the list is remembered.
* **Two identical toys** (two red balls) cannot be told apart by name. Add distinguishing words if possible (`red ball`, `blue ball`).
* **Camera placement:** the room camera should see the child's hands and the toys, without the child's back to the camera.
* **Check the review video** for a few minutes of each session, especially the first time you use a new room or camera setup. Also check it whenever the analysis page reports low sync confidence.
* If an adult is also in the room, set *Which person is the child?* to *the smallest person in view* under Advanced settings. The default assumes only the child is visible.

### Known limitations

* The *interaction* label is based on hand–object proximity. Holding or touching is detected well, while "playing without touching" (e.g. watching a rolling ball) is not counted as interaction.
* The tracker can confuse the child and an adult when they overlap closely for a long time.
* An object held up to the face may be partly hidden in the room video, so detection relies on smoothing over short gaps.
* With *Count people as gaze targets* turned on, gaze on the child's own hands appears as `person`.

---

## Batch / command line

```bash
# one session
.venv/bin/python analyze.py --ego scene.mp4 --room room.mp4 --gaze gaze.tsv --objects "ball, teddy bear"

# with a confirmed synchronisation, as in the app (the two starts are the same moment)
.venv/bin/python analyze.py --ego scene.mp4 --room room.mp4 --gaze gazedata.gz --ego-start 12.4 --room-start 19.7 --ego-end 604.8

# with a second room camera (its offset is found from the sound unless --room2-offset or --room2-start is given)
.venv/bin/python analyze.py --ego scene.mp4 --room room.mp4 --room2 room_side.mp4 --gaze gazedata.gz \
    --ego-start 12.4 --room-start 19.7 --room2-start 16.5 --ego-end 604.8

# many sessions: CSV/Excel with columns ego, room, gaze (optional: room2, objects, offset, room2_offset, out)
.venv/bin/python analyze.py --manifest sessions.csv

# the previous workflow, detecting at every time point (slower; for comparisons)
.venv/bin/python analyze.py --ego scene.mp4 --room room.mp4 --gaze gazedata.gz --every-time-point

# compare both workflows on the same clips: detector calls, processing time, missed or different labels
.venv/bin/python tools/compare_keyframes.py --ego scene.mp4 --room room.mp4 --gaze gazedata.gz \
    --objects "ball, teddy bear" --ego-start 12.4 --room-start 19.7 --ego-end 312.4
.venv/bin/python tools/compare_keyframes.py --clips clips.csv      # several representative clips
```

On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`. Run `python analyze.py --help` for all options. The keyframe rule can be tuned with `--keyframe-max-gap` (seconds), `--keyframe-min-change` (share of the picture) and `--keyframe-threshold` (grey levels), in both scripts. The command line writes to `results/` and does not add runs to the app's Library.

## Advanced settings (in the app)

| Setting | Default | When to change it |
|---|---|---|
| Which person is the child? | There is only one person | Choose *the smallest person in view* when an adult is also in the room |
| Hand–object contact | Normal (0.3 torso lengths) | *Strict* (0.2) or *Lenient* (0.45) |
| Gaze accuracy margin | 2% of frame width | Increase if calibration was poor; decrease for tightly packed objects |
| Gaze time offset | 0 s | Only if the gaze export does not start with the scene video |
| Count people as gaze targets | Off | Turn on so that "looking at the parent" shows up as `person` |
| Use fixation samples only | Off | Uses only Pro Lab "Fixation" samples (needs *Eye movement type*; not available in `gazedata.gz`) |

## Project structure

```
app.py                 start the web interface
analyze.py             command line / batch processing
tools/compare_keyframes.py   every time point vs keyframes on the same clips
setup_and_run.bat/.sh  one-click install + start
setup_models.py        downloads the models (run by the setup scripts)
gazeplay/
  config.py            settings (Accurate mode, keyframe rule), label names, vocabularies
  gaze_data.py         gaze loader: Glasses 3 gazedata.gz and Pro Lab TSV/CSV/Excel
  sync.py              audio-based synchronisation
  video_io.py          fast sampled frame reading
  detectors.py         YOLOE + YOLO pose back-end
  room_analysis.py     child selection, hands, hand-object contact
  gaze_analysis.py     gaze-point-to-object mapping
  timeline.py          smoothing, matching, bouts, play sections, statistics
  report.py            Excel / JSON writers
  review_video.py      side-by-side annotated video
  pipeline.py          runs all steps with progress reporting
  multiview.py         second room camera: combining the cameras' observations, with source and timestamps
  keyframes.py         when the detectors run (keyframe selection)
  runs.py              run history in SQLite (runs, run_files), timestamp analysis IDs, rename / delete, one-copy lock
  run_manager.py       background analyses: queue, concurrency limit, statuses
  worker.py            one analysis in its own process
  web/                 local web interface (Flask + plain HTML/CSS/JS; videosync.js = video boxes, timelines, sync)
tests/                 synthetic end-to-end tests (mock detector), two room cameras, keyframes, export columns,
                       play sections, run history and IDs, rename / delete, background runs, browser checks
                       (sync workflow, two cameras and start popup, library, drag-and-drop, library management)
```

## Testing

`./run_tests.sh` runs all automated tests (`python -m pytest tests`). `tests/test_synthetic.py` generates a 70-second synthetic session: two videos with a shared sound track and a 7.3 s offset, plus the gaze data in both formats: a Pro Lab-style TSV (decimal commas, blinks, 1920×1080 coordinates) and a Glasses 3 `gazedata.gz` (including a stretch of gaze below the camera view). It then runs the full pipeline with a colour-based stand-in for YOLO and checks the synchronisation and the labels against the ground truth. It needs no models or internet. `tests/test_confirmed_sync.py` checks that the confirmed synchronisation is validated and used exactly. `tests/test_keyframes.py` checks the keyframe rule (still scene, a brief small object, head movement) and that the synthetic session gives the same labels with far fewer detector calls. `tests/test_export_and_library.py` checks the Excel sheets and columns and the Month / Year filters. `tests/test_play_sections.py` checks the play sections by object (seconds per thing looked at, *No object* counted, unknown moments skipped, gaze in / out counts, two-object bouts). `tests/test_library_manage.py` checks renaming and deleting analyses (one or several, a running one refused, a queued one removed from the queue) and the default name format. `tests/test_multicam.py` checks the rules for combining two room cameras, then analyses a synthetic two-camera session (`room_occluded.mp4` at 25 fps and `room_camera_2.mp4` at 30 fps, mirrored and started at another moment), in which each camera has stretches where the hands are hidden or a toy is not recognised: the combined result recovers them, keeps each camera's own labels and timestamps, and reports partial coverage. `tests/test_run_ids.py` checks the timestamp IDs (same as the default name, no duplicates within a minute or under concurrent requests) and that older IDs still work. `tests/test_background_runs.py` starts the real app and checks concurrent and queued runs, a failing run next to good ones, the history after a restart, and the second room video (required inputs, storage, a lone second room video, and the started/queued answer shown in the popup). To try the interface with that stand-in: `GAZEPLAY_BACKEND=mock GAZEPLAY_DATA_DIR=/tmp/gp python app.py`. With the stand-in server running, `tests/ui_sync_check.py` runs about 50 browser checks of the synchronisation workflow, `GAZEPLAY_DATA_DIR=/tmp/gp python tests/ui_multicam_check.py` checks the second room video, the start popup and the analysis IDs in the browser, `GAZEPLAY_DATA_DIR=/tmp/gp python tests/ui_library_check.py` checks drag-and-drop and the Library, and `GAZEPLAY_DATA_DIR=/tmp/gp python tests/ui_manage_check.py` checks renaming, deleting (one, several, from the analysis page), the default name taken at the *Run analysis* click and the analysis page tables (all require Playwright; run the last three on a fresh data folder).

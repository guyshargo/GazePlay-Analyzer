# GazePlay Analyzer

**Was the child looking at the object they were playing with?**

GazePlay Analyzer analyses recordings of a child's play session, filmed by eye-tracking glasses and by one or two room cameras. It synchronises the videos, then works out moment by moment:

- **which toy the child is holding**, by detecting the child's hands and the toys in the room video;
- **which toy the child is looking at**, by matching the gaze point to the toys in the glasses video;
- **whether the two are the same**.

The results show how much of the play time the child spent looking at each toy they played with, on a timeline, in an Excel report and on an annotated review video.

It runs in your browser, entirely on your computer. No data leaves the machine and no GPU is needed.

## Quick start

Requires Python 3.10–3.12.

- **Windows:** double-click `setup_and_run.bat`
- **macOS / Linux:** run `./setup_and_run.sh`

The first start installs the dependencies and models (about 600–800 MB, needs internet). Later starts work offline. The app opens at `http://127.0.0.1:8765`; keep the terminal window open while you use it.

## Inputs

| Input | Description |
|---|---|
| POV video | Scene video from the eye-tracking glasses (`scenevideo.mp4` on Glasses 3) |
| Room video | External camera that sees the child's hands and the toys |
| Room video 2 | Optional second camera from another angle |
| Gaze data | `gazedata.gz` from Glasses 3, or a Tobii Pro Lab export (TSV, CSV, Excel) |
| Toy names | For example `red ball, teddy bear, toy car` |

A Pro Lab export needs *Recording timestamp* and *Gaze point X / Y*.

## Usage

1. Add the videos. They are synchronised automatically by their sound.
2. Check the alignment, set START and END for the part to analyse, and click **Confirm synchronisation**.
3. Add the gaze data and type the toy names.
4. Click **Run analysis**.

Analyses run in the background, and a notification appears when one finishes. All past analyses are kept in the **Library**.

## Results

Each analysis page shows a session timeline, per-object statistics, play bouts and the review video. Its files are saved in `data/runs/<run_id>/output/`:

- `*_gaze_play_results.xlsx`: play bouts and per-object statistics
- `*_review.mp4`: the videos side by side with detections and gaze point
- `*_summary.json`: machine-readable summary

## Tips and limitations

- Give similar toys distinct names, such as `red ball` and `blue ball`.
- If an adult is in the room, set *Which person is the child?* under **Advanced settings**.
- Play is detected from hand–object proximity, so playing without touching is not counted.
- Check the review video when using a new room or camera setup.

## Command line

```bash
.venv/bin/python analyze.py --ego scene.mp4 --room room.mp4 --gaze gazedata.gz --objects "ball, teddy bear"
```

Results are written to `results/`. On Windows use `.venv\Scripts\python`. Run with `--help` for all options, including batch processing.

## Configuration

| Environment variable | Purpose | Default |
|---|---|---|
| `GAZEPLAY_DATA_DIR` | Where analyses are stored | `data/` |
| `GAZEPLAY_MAX_RUNS` | Analyses processed at the same time | `2` |

## Tests

```bash
./run_tests.sh
```
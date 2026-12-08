"""Settings, models and object vocabularies."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

APP_NAME = "GazePlay Analyzer"
APP_VERSION = "1.1.0"
APP_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = APP_DIR / "models"
WORKSPACE_DIR = APP_DIR / "workspace"
RESULTS_DIR = APP_DIR / "results"          # command-line runs (the app keeps its runs in DATA_DIR)
# Run history: SQLite database + one folder per run. Point GAZEPLAY_DATA_DIR at persistent storage
# (e.g. a Docker volume) to keep the history when the application is reinstalled or replaced.
DATA_DIR = Path(os.environ.get("GAZEPLAY_DATA_DIR") or APP_DIR / "data").resolve()

# ---------------------------------------------------------------------------
# Labels written to the output file
# ---------------------------------------------------------------------------
NO_INTERACTION = "No object in hand"     # child visible, hands free
CHILD_NOT_VISIBLE = "Child not visible"  # no child found in room video
HANDS_NOT_VISIBLE = "Hands not visible"  # child found, wrists occluded
NO_GAZE = "No gaze data"                 # blink / tracking loss / no sample
NO_OBJECT = "No object"                  # valid gaze, but not on a known object
OUTSIDE_VIEW = "Outside camera view"     # valid gaze outside the scene camera (e.g. looking down at the lap)
PERSON_LABEL = "person"
MULTI_SEP = " + "                        # joins several objects held at once

NON_OBJECT_INTERACTION = {NO_INTERACTION, CHILD_NOT_VISIBLE, HANDS_NOT_VISIBLE}
NON_OBJECT_GAZE = {NO_GAZE, NO_OBJECT, OUTSIDE_VIEW}

# Tags from the prompt-free model that are never "play objects".
DISCOVERY_STOPLIST = {
    # people & body parts
    "person", "people", "man", "woman", "boy", "girl", "child", "kid", "baby",
    "toddler", "infant", "family", "mother", "father", "parent", "adult",
    "face", "human face", "hand", "arm", "leg", "foot", "finger", "head",
    "hair", "eye", "body", "skin", "smile", "sit", "play", "crawl",
    # clothing & worn items
    "shirt", "t-shirt", "pants", "jeans", "dress", "sock", "shoe", "clothing",
    "sweater", "jacket", "hat", "glasses", "eyeglasses", "sunglasses", "diaper",
    "headband", "eyewear", "goggles",
    # room structure & furniture
    "floor", "wall", "ceiling", "room", "window", "door", "carpet", "rug",
    "mat", "floor mat", "play mat", "curtain", "light", "lamp", "ceiling light",
    "lighting", "wood", "wood floor", "hardwood", "laminate", "tile", "home",
    "house", "interior", "living room", "bedroom", "playroom", "play room",
    "kindergarten", "nursery", "table", "desk", "chair", "couch", "sofa", "bed",
    "shelf", "bookshelf", "cabinet", "cupboard", "drawer", "stool", "bench",
    "crib", "high chair", "radiator", "outlet", "cable", "wire", "mirror",
    "plant", "houseplant", "flower pot", "picture frame", "poster", "painting",
    "camera", "tripod", "pillow", "cushion", "blanket",
    # too generic to separate two objects
    "toy", "toys", "object", "item", "thing", "plaything", "stuff", "game",
    "plastic", "fabric", "white", "black", "red", "blue", "green", "yellow",
    "pink", "orange", "purple", "color", "colorful", "pattern", "design",
    "logo", "text", "sign", "stripe", "circle", "square", "shape",
}

# Collapse near-synonyms so both camera views use the same name.
DISCOVERY_SYNONYMS = {
    "toy block": "block", "building block": "block", "cube": "block",
    "lego": "block", "wooden block": "block", "brick": "block",
    "stuffed animal": "stuffed toy", "plush": "stuffed toy",
    "soft toy": "stuffed toy", "plush toy": "stuffed toy",
    "teddy": "teddy bear",
    "toy ball": "ball", "football": "ball", "soccer ball": "ball",
    "sports ball": "ball", "beach ball": "ball", "basketball": "ball",
    "car": "toy car", "toy vehicle": "toy car", "model car": "toy car",
    "truck": "toy truck", "picture book": "book", "mug": "cup",
    "plastic cup": "cup", "phone": "toy phone", "mobile phone": "toy phone",
    "cellphone": "toy phone", "telephone": "toy phone",
    "jigsaw puzzle": "puzzle", "jigsaw": "puzzle",
}

# ---------------------------------------------------------------------------
# Detection: 10 time points per second; the models run only at keyframes (keyframes.py).
# One small model per task; all object detection runs at 640 px:
# ---------------------------------------------------------------------------
POSE_MODEL = "yolo26s-pose.pt"              # people and body keypoints (room video)
GENERAL_OBJECT_MODEL = "yoloe-26s-seg.pt"   # finds objects from their names (any object list)
DISCOVERY_MODEL = "yoloe-26s-seg-pf.pt"     # suggests object names when the object list is left empty

# Object detector trained on the study's own objects: a YOLO26s-seg model.
# Put the trained weights file (Ultralytics' best.pt, renamed) in the models folder under this
# name, or point the GAZEPLAY_OBJECT_MODEL environment variable at it. Its class names must match
# the objects typed in the app (capitals and extra spaces are ignored). While the file is missing,
# or when an analysis lists an object the model was not trained on, the general YOLOE model above
# is used instead, which works with any object names.
TRAINED_OBJECT_MODEL = os.environ.get("GAZEPLAY_OBJECT_MODEL", "gazeplay_objects_s.pt")


@dataclass
class Settings:
    # Objects to look for. Empty list = discover automatically from the videos.
    objects: list[str] = field(default_factory=list)

    # Sampling and models
    sample_rate: float = 10.0
    object_model: str = GENERAL_OBJECT_MODEL
    trained_object_model: str | None = TRAINED_OBJECT_MODEL     # used instead when the file exists (see above)
    det_imgsz: int = 640                                        # object detector input size (either model)
    pose_model: str = POSE_MODEL
    pose_imgsz: int = 800
    discovery_model: str = DISCOVERY_MODEL
    det_conf: float = 0.25
    pose_conf: float = 0.30

    # Keyframes (keyframes.py): the models run only where the picture or the gaze point changed,
    # or at least every keyframe_max_gap_s seconds. keyframes=False runs them at every time point
    # (the previous behaviour), for comparisons.
    keyframes: bool = True
    keyframe_min_gap_room_s: float = 0.1       # at most one detection per 0.1 s in the room video
    keyframe_min_gap_gaze_s: float = 0.1       # ... and per 0.1 s in the eye-tracking video
    keyframe_max_gap_s: float = 1.0
    keyframe_pixel_threshold: float = 20.0     # grey-level change (0-255) that counts as "changed"
    keyframe_min_change: float = 0.001         # smallest change that triggers a detection, as a share of
                                               # the whole picture (0.1 % ~ a 30x30 px object at 1280x720)

    # Synchronisation
    sync_mode: str = "audio"        # "audio" | "manual" | "none" | "segments"
    manual_offset_s: float = 0.0    # room-video time at which the eye-tracking video starts
    gaze_offset_s: float = 0.0      # added to gaze timestamps
    # Segments chosen in the sync window (sync_mode="segments"), each on its own video's clock.
    # The two start points mark the same moment, so offset = room_start_s - ego_start_s.
    ego_start_s: float | None = None
    ego_end_s: float | None = None
    room_start_s: float | None = None
    room_end_s: float | None = None
    sync_offset_s: float | None = None     # the offset the user confirmed (room = ego + offset)
    audio_offset_s: float | None = None    # what the automatic audio sync found (for the report)
    audio_confidence: str | None = None
    # Optional second room video (another camera angle), on its own clock: room2 = ego + room2_offset_s.
    # None = find it from the sound tracks (command line, sync_mode "audio"); the app always sends
    # the offset the user confirmed. The analysed part is the one above, on the eye-tracking clock.
    room2_offset_s: float | None = None
    room2_audio_offset_s: float | None = None
    room2_audio_confidence: str | None = None
    room2_start_s: float | None = None     # the analysed part on the room-video-2 clock (for the report)
    room2_end_s: float | None = None

    # Interaction (room video)
    child_selection: str = "only"       # "only" | "smallest" | "largest"
    contact_distance: float = 0.30      # hand-object distance, in child torso lengths
    room_crop: bool = True              # detect objects in a zoomed crop around the child

    # Gaze (eye-tracking video)
    gaze_tolerance: float = 0.02        # fraction of frame width (~1.5 deg of visual angle)
    gaze_window_s: float = 0.05         # +/- window for averaging gaze samples
    fixations_only: bool = False
    include_people: bool = False        # "person" can be a gaze target (e.g. parent's face)
    gaze_crop: bool = True              # detect objects in a zoomed crop around the gaze point
    gaze_crop_frac: float = 0.67        # crop side, fraction of the shorter frame side

    # Temporal smoothing
    smooth_interaction_s: float = 1.0
    smooth_gaze_s: float = 0.4

    # Output
    make_review_video: bool = True
    max_duration_s: float | None = None  # analyse only the first N seconds (testing)

    @classmethod
    def create(cls, **overrides) -> "Settings":
        """The analysis settings with the given overrides (None values are ignored)."""
        return cls(**{k: v for k, v in overrides.items() if v is not None})

    def to_dict(self) -> dict:
        return asdict(self)


def parse_object_list(text: str | list | None) -> list[str]:
    """'Red ball, teddy bear; blocks' -> ['red ball', 'teddy bear', 'blocks'] (deduplicated)."""
    if not text:
        return []
    if isinstance(text, (list, tuple)):
        items = [str(t) for t in text]
    else:
        items = str(text).replace(";", ",").replace("\n", ",").split(",")
    seen, out = set(), []
    for item in items:
        name = " ".join(item.strip().lower().split())
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out
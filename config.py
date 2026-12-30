"""Central configuration for the AI Lost Object Recovery System.

All tunable values live here so application logic never hard-codes paths or
thresholds. Every value can be overridden with an environment variable (see
``.env.example``). Paths are always resolved relative to this file, so the
project works from any checkout location.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    if not raw:
        return default
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
DATA_DIR: Path = _env_path("LOR_DATA_DIR", BASE_DIR / "data")
UPLOAD_DIR: Path = DATA_DIR / "uploads"
OUTPUT_DIR: Path = _env_path("LOR_OUTPUT_DIR", BASE_DIR / "outputs")
CROPS_DIR: Path = OUTPUT_DIR / "crops"
FRAMES_DIR: Path = OUTPUT_DIR / "frames"
CLIPS_DIR: Path = OUTPUT_DIR / "clips"
EXPORTS_DIR: Path = OUTPUT_DIR / "exports"
MODELS_DIR: Path = _env_path("LOR_MODELS_DIR", BASE_DIR / "models")
DB_PATH: Path = _env_path("LOR_DB_PATH", DATA_DIR / "lost_object_recovery.db")

# --------------------------------------------------------------------------- #
# Upload validation
# --------------------------------------------------------------------------- #
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_IMAGE_SIZE_MB: int = _env_int("LOR_MAX_IMAGE_MB", 10)
MAX_VIDEO_SIZE_MB: int = _env_int("LOR_MAX_VIDEO_MB", 500)
MAX_REFERENCE_IMAGES: int = _env_int("LOR_MAX_REFERENCE_IMAGES", 5)
MAX_VIDEOS: int = _env_int("LOR_MAX_VIDEOS", 10)
MIN_IMAGE_SIDE_PX: int = 32

# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
YOLO_MODEL_NAME: str = _env_str("LOR_YOLO_MODEL", "yolov8n.pt")
DETECTION_CONFIDENCE: float = _env_float("LOR_DETECTION_CONF", 0.30)
DETECTION_IOU: float = _env_float("LOR_DETECTION_IOU", 0.50)
DETECTION_IMAGE_SIZE: int = _env_int("LOR_DETECTION_IMGSZ", 640)
MIN_CROP_SIDE_PX: int = _env_int("LOR_MIN_CROP_SIDE", 24)
DEVICE: str = _env_str("LOR_DEVICE", "auto")  # auto | cpu | cuda | mps

# Object categories offered in the UI (COCO class names understood by YOLOv8).
# NOTE: COCO has no "wallet" or "keys" class; use "All objects" for those.
CATEGORY_PRESETS: dict[str, list[str] | None] = {
    "All objects": None,
    "Mobile phone": ["cell phone"],
    "Bag (handbag / backpack / suitcase)": ["handbag", "backpack", "suitcase"],
    "Laptop": ["laptop"],
    "Bottle / cup": ["bottle", "cup", "wine glass"],
    "Umbrella": ["umbrella"],
    "Book": ["book"],
    "Electronics (phone / laptop / remote / keyboard)": [
        "cell phone",
        "laptop",
        "remote",
        "keyboard",
        "mouse",
    ],
}
# People are never embedded or stored unless the user explicitly picks "person".
EXCLUDED_CLASSES_BY_DEFAULT: tuple[str, ...] = ("person",)

# --------------------------------------------------------------------------- #
# Video processing
# --------------------------------------------------------------------------- #
DEFAULT_SAMPLE_FPS: float = _env_float("LOR_SAMPLE_FPS", 2.0)
MAX_FRAMES_PER_VIDEO: int = _env_int("LOR_MAX_FRAMES", 20000)
CLIP_SECONDS_BEFORE: float = _env_float("LOR_CLIP_BEFORE", 3.0)
CLIP_SECONDS_AFTER: float = _env_float("LOR_CLIP_AFTER", 3.0)
BLUR_PEOPLE_DEFAULT: bool = _env_bool("LOR_BLUR_PEOPLE", True)

# --------------------------------------------------------------------------- #
# Tracking & de-duplication
# --------------------------------------------------------------------------- #
TRACKER_BACKEND: str = _env_str("LOR_TRACKER", "iou")  # iou | bytetrack
TRACK_IOU_THRESHOLD: float = _env_float("LOR_TRACK_IOU", 0.30)
TRACK_MAX_AGE_FRAMES: int = _env_int("LOR_TRACK_MAX_AGE", 4)  # in sampled frames

# --------------------------------------------------------------------------- #
# Embeddings & similarity search
# --------------------------------------------------------------------------- #
EMBEDDING_BACKEND: str = _env_str("LOR_EMBEDDER", "clip")  # clip | histogram
CLIP_MODEL_NAME: str = _env_str("LOR_CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED: str = _env_str("LOR_CLIP_PRETRAINED", "laion2b_s34b_b79k")
EMBEDDING_BATCH_SIZE: int = _env_int("LOR_EMBED_BATCH", 32)
DEFAULT_SIMILARITY_THRESHOLD: float = _env_float("LOR_SIM_THRESHOLD", 0.65)
DEFAULT_TOP_K: int = _env_int("LOR_TOP_K", 20)
MAX_RESULTS_PER_TRACK: int = _env_int("LOR_MAX_PER_TRACK", 1)

# --------------------------------------------------------------------------- #
# Privacy
# --------------------------------------------------------------------------- #
# Delete uploaded videos / reference images as soon as a search finishes.
DELETE_UPLOADS_AFTER_SEARCH: bool = _env_bool("LOR_DELETE_UPLOADS", True)


def ensure_directories() -> None:
    """Create every runtime directory (idempotent)."""
    for directory in (
        DATA_DIR,
        UPLOAD_DIR,
        OUTPUT_DIR,
        CROPS_DIR,
        FRAMES_DIR,
        CLIPS_DIR,
        EXPORTS_DIR,
        MODELS_DIR,
        DB_PATH.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)

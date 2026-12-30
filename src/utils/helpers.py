"""Small, dependency-light helper functions shared across modules."""

from __future__ import annotations

import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels


def new_id(prefix: str = "") -> str:
    """Return a short unique identifier, optionally prefixed."""
    token = uuid.uuid4().hex[:12]
    return f"{prefix}{token}" if prefix else token


def now_iso() -> str:
    """Current local time as an ISO-8601 string (seconds precision)."""
    return datetime.now().isoformat(timespec="seconds")


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS.mmm``."""
    if seconds < 0 or not np.isfinite(seconds):
        seconds = 0.0
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def sanitize_filename(name: str) -> str:
    """Strip directory parts and unsafe characters from a user-supplied name."""
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "file"


def clamp_bbox(bbox: Sequence[float], width: int, height: int) -> BBox:
    """Clamp a box to image bounds and return integer ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(round(x1), width - 1)))
    y1 = int(max(0, min(round(y1), height - 1)))
    x2 = int(max(0, min(round(x2), width)))
    y2 = int(max(0, min(round(y2), height)))
    return x1, y1, x2, y2


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-union of two ``(x1, y1, x2, y2)`` boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def safe_rmtree(path: Path) -> None:
    """Remove a directory tree, ignoring missing paths."""
    shutil.rmtree(path, ignore_errors=True)


def safe_unlink(path: Path | str | None) -> None:
    """Delete a file if it exists; never raises."""
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def relative_to_base(path: Path | str, base: Path) -> str:
    """Store paths relative to ``base`` so the database stays portable."""
    p = Path(path)
    try:
        return p.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_stored_path(stored: str | None, base: Path) -> Path | None:
    """Inverse of :func:`relative_to_base`."""
    if not stored:
        return None
    p = Path(stored)
    return p if p.is_absolute() else (base / p)

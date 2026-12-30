"""Upload validation and safe file storage.

Validation works on *bytes + filename* (not Streamlit objects) so it is easy to
unit-test and reusable from any front end.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

import config
from src.utils.helpers import new_id, sanitize_filename


class ValidationError(ValueError):
    """Raised when an uploaded file is rejected."""


@dataclass(frozen=True)
class VideoInfo:
    """Basic properties read from a video container."""

    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def _extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def validate_image_bytes(
    data: bytes,
    filename: str,
    max_size_mb: int | None = None,
    allowed_extensions: tuple[str, ...] | None = None,
) -> Image.Image:
    """Validate an uploaded image and return it as an RGB ``PIL.Image``.

    Raises:
        ValidationError: bad extension, empty/oversized file, corrupt data or
            image smaller than ``config.MIN_IMAGE_SIDE_PX``.
    """
    max_size_mb = config.MAX_IMAGE_SIZE_MB if max_size_mb is None else max_size_mb
    allowed = allowed_extensions or config.ALLOWED_IMAGE_EXTENSIONS

    if _extension(filename) not in allowed:
        raise ValidationError(
            f"Unsupported image type '{_extension(filename) or 'none'}'. "
            f"Allowed: {', '.join(allowed)}"
        )
    if not data:
        raise ValidationError("The image file is empty.")
    if len(data) > max_size_mb * 1024 * 1024:
        raise ValidationError(f"Image exceeds the {max_size_mb} MB limit.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValidationError(f"The file is not a valid image: {exc}") from exc

    img = img.convert("RGB")
    if min(img.size) < config.MIN_IMAGE_SIDE_PX:
        raise ValidationError(
            f"Image is too small ({img.size[0]}x{img.size[1]}); "
            f"minimum side is {config.MIN_IMAGE_SIDE_PX}px."
        )
    return img


def read_video_info(path: Path | str) -> VideoInfo:
    """Open a video with OpenCV and return its properties.

    Raises:
        ValidationError: if the file cannot be decoded.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValidationError("The video could not be opened (corrupt or unsupported codec).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        raise ValidationError("The video has no readable frames or invalid metadata.")
    return VideoInfo(fps=fps, frame_count=frames, width=width, height=height)


def validate_video_metadata(
    filename: str,
    size_bytes: int,
    max_size_mb: int | None = None,
    allowed_extensions: tuple[str, ...] | None = None,
) -> None:
    """Validate a video by name and size (before it is written to disk)."""
    max_size_mb = config.MAX_VIDEO_SIZE_MB if max_size_mb is None else max_size_mb
    allowed = allowed_extensions or config.ALLOWED_VIDEO_EXTENSIONS

    if _extension(filename) not in allowed:
        raise ValidationError(
            f"Unsupported video type '{_extension(filename) or 'none'}'. "
            f"Allowed: {', '.join(allowed)}"
        )
    if size_bytes <= 0:
        raise ValidationError("The video file is empty.")
    if size_bytes > max_size_mb * 1024 * 1024:
        raise ValidationError(f"Video exceeds the {max_size_mb} MB limit.")


def save_upload(data: bytes, filename: str, directory: Path) -> Path:
    """Write bytes into ``directory`` under a unique, sanitised file name."""
    directory.mkdir(parents=True, exist_ok=True)
    safe = sanitize_filename(filename)
    target = directory / f"{new_id()}_{safe}"
    target.write_bytes(data)
    return target


def save_and_validate_video(
    data: bytes, filename: str, directory: Path
) -> tuple[Path, VideoInfo]:
    """Validate, store and probe an uploaded video.

    The file is deleted again if OpenCV cannot decode it.
    """
    validate_video_metadata(filename, len(data))
    path = save_upload(data, filename, directory)
    try:
        info = read_video_info(path)
    except ValidationError:
        path.unlink(missing_ok=True)
        raise
    return path, info


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL RGB image to an OpenCV BGR ``uint8`` array."""
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR array to a PIL RGB image."""
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

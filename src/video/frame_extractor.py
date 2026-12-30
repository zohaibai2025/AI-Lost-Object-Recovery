"""Frame sampling and random access for video files (OpenCV)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

import config
from src.utils.file_handler import ValidationError, VideoInfo, read_video_info


@dataclass
class SampledFrame:
    """A frame selected for analysis."""

    frame_number: int  # 0-based index in the source video
    timestamp: float  # seconds
    image: np.ndarray  # BGR


def compute_stride(fps: float, sample_fps: float) -> int:
    """Number of source frames between two analysed frames (>= 1)."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    return max(1, int(round(fps / sample_fps)))


def iter_sampled_frames(
    video_path: Path | str,
    sample_fps: float | None = None,
    max_frames: int | None = None,
) -> Iterator[SampledFrame]:
    """Yield roughly ``sample_fps`` frames per second of video.

    Uses ``grab()`` to skip unwanted frames without decoding them, which is
    considerably faster than decoding everything.
    """
    sample_fps = config.DEFAULT_SAMPLE_FPS if sample_fps is None else sample_fps
    max_frames = config.MAX_FRAMES_PER_VIDEO if max_frames is None else max_frames
    info = read_video_info(video_path)
    stride = compute_stride(info.fps, sample_fps)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValidationError("The video could not be opened.")
    try:
        index = 0
        yielded = 0
        while yielded < max_frames:
            if index % stride == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield SampledFrame(index, index / info.fps, frame)
                yielded += 1
            else:
                if not cap.grab():
                    break
            index += 1
    finally:
        cap.release()


def estimate_sampled_frames(info: VideoInfo, sample_fps: float, max_frames: int | None = None) -> int:
    """How many frames :func:`iter_sampled_frames` will yield (approximately)."""
    max_frames = config.MAX_FRAMES_PER_VIDEO if max_frames is None else max_frames
    stride = compute_stride(info.fps, sample_fps)
    return min(max_frames, (info.frame_count + stride - 1) // stride)


def read_frame_at(video_path: Path | str, frame_number: int) -> np.ndarray | None:
    """Return a single BGR frame by index, or ``None`` if it cannot be read."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_number)))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()

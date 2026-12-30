"""Video analysis (detect -> track -> crop -> embed) and clip generation."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

import config
from src.detection.detector import Detection, ObjectDetector, crop_detection
from src.detection.tracker import ByteTrackDetector, IoUTracker, create_tracker
from src.matching.embeddings import Embedder
from src.utils.file_handler import read_video_info
from src.utils.helpers import BBox, safe_unlink
from src.video.frame_extractor import estimate_sampled_frames, iter_sampled_frames

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


@dataclass
class Candidate:
    """A detected object crop that may match the reference image."""

    video_name: str
    frame_number: int
    timestamp: float
    bbox: BBox
    detection_confidence: float
    class_name: str
    track_id: int | None
    crop_path: str
    embedding_row: int = -1  # row in the embedding matrix


@dataclass
class VideoAnalysis:
    """Everything produced by analysing one video."""

    video_name: str
    candidates: list[Candidate] = field(default_factory=list)
    embeddings: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    frames_analyzed: int = 0
    detections_total: int = 0
    duration_seconds: float = 0.0
    fps: float = 0.0
    skipped_frames: int = 0


class VideoProcessor:
    """Runs the detection / tracking / embedding stage for a single video."""

    def __init__(
        self,
        detector: ObjectDetector,
        embedder: Embedder,
        crops_dir: Path,
        sample_fps: float | None = None,
        tracker_backend: str | None = None,
        exclude_classes: tuple[str, ...] | None = None,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.crops_dir = crops_dir
        self.sample_fps = config.DEFAULT_SAMPLE_FPS if sample_fps is None else sample_fps
        self.tracker_backend = (tracker_backend or config.TRACKER_BACKEND).lower()
        self.exclude_classes = {
            c.lower()
            for c in (
                config.EXCLUDED_CLASSES_BY_DEFAULT if exclude_classes is None else exclude_classes
            )
        }

    def analyze(
        self,
        video_path: Path,
        display_name: str | None = None,
        progress: ProgressCallback | None = None,
        batch_size: int = 16,
    ) -> VideoAnalysis:
        """Detect objects in sampled frames and embed every crop.

        Crops are written to ``crops_dir`` as JPEG files; only embeddings are
        kept in memory, so long videos do not exhaust RAM.
        """
        video_path = Path(video_path)
        name = display_name or video_path.name
        info = read_video_info(video_path)
        total = max(1, estimate_sampled_frames(info, self.sample_fps))
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        iou_tracker: IoUTracker | None = None
        byte_tracker: ByteTrackDetector | None = None
        if self.tracker_backend == "bytetrack":
            byte_tracker = ByteTrackDetector(self.detector)
        else:
            iou_tracker = create_tracker(self.tracker_backend)

        analysis = VideoAnalysis(
            video_name=name, duration_seconds=info.duration_seconds, fps=info.fps
        )
        pending_crops: list[np.ndarray] = []
        pending: list[Candidate] = []
        embedding_chunks: list[np.ndarray] = []
        row_counter = 0

        def flush() -> None:
            nonlocal row_counter, pending_crops, pending
            if not pending:
                return
            vecs = self.embedder.embed(pending_crops)
            for offset, cand in enumerate(pending):
                cand.embedding_row = row_counter + offset
            row_counter += len(pending)
            embedding_chunks.append(vecs)
            analysis.candidates.extend(pending)
            pending_crops, pending = [], []

        for n, sampled in enumerate(iter_sampled_frames(video_path, self.sample_fps), start=1):
            try:
                if byte_tracker is not None:
                    detections = byte_tracker.update(sampled.image)
                else:
                    detections = self.detector.detect(sampled.image)
                    if iou_tracker is not None:
                        iou_tracker.update(detections)
            except ImportError as exc:  # missing optional dependency: fail loudly, not per-frame
                raise RuntimeError(
                    f"A required package is missing for tracker '{self.tracker_backend}': {exc}. "
                    "For ByteTrack run: pip install lapx"
                ) from exc
            except Exception:  # one bad frame must not abort the whole video
                logger.exception("Detection failed on frame %s", sampled.frame_number)
                analysis.skipped_frames += 1
                continue

            analysis.frames_analyzed += 1
            analysis.detections_total += len(detections)
            for det in detections:
                if det.class_name.lower() in self.exclude_classes:
                    continue
                crop = crop_detection(sampled.image, det.bbox)
                if crop.size == 0:
                    continue
                crop_file = self.crops_dir / f"f{sampled.frame_number:08d}_{len(pending)}_{det.class_id}.jpg"
                cv2.imwrite(str(crop_file), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                pending.append(
                    Candidate(
                        video_name=name,
                        frame_number=sampled.frame_number,
                        timestamp=sampled.timestamp,
                        bbox=det.bbox,
                        detection_confidence=det.confidence,
                        class_name=det.class_name,
                        track_id=det.track_id,
                        crop_path=str(crop_file),
                    )
                )
                pending_crops.append(crop)
            if len(pending) >= batch_size:
                flush()
            if progress:
                progress(min(1.0, n / total), f"{name}: frame {n}/{total}")
        flush()

        if embedding_chunks:
            analysis.embeddings = np.concatenate(embedding_chunks, axis=0)
        return analysis


# ---------------------------------------------------------------------- #
# Clip generation & drawing
# ---------------------------------------------------------------------- #
def blur_regions(frame: np.ndarray, boxes: list[BBox]) -> np.ndarray:
    """Return a copy of ``frame`` with each box heavily Gaussian-blurred."""
    out = frame.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        k = max(3, ((x2 - x1) // 3) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def draw_box(
    frame: np.ndarray, bbox: BBox, label: str | None = None, color: tuple[int, int, int] = (0, 200, 0)
) -> np.ndarray:
    """Draw a labelled rectangle on a copy of ``frame``."""
    out = frame.copy()
    x1, y1, x2, y2 = bbox
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(0, y1 - th - 8)
        cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + 8), color, -1)
        cv2.putText(out, label, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out


def _person_boxes(detector: ObjectDetector | None, frame: np.ndarray) -> list[BBox]:
    if detector is None:
        return []
    return [d.bbox for d in detector.detect(frame) if d.class_name.lower() == "person"]


def render_preview_frame(
    video_path: Path,
    frame_number: int,
    bbox: BBox,
    label: str,
    out_path: Path,
    detector: ObjectDetector | None = None,
) -> Path | None:
    """Save the full frame with the match box drawn (people blurred if a
    ``detector`` is supplied). Returns the written path or ``None``."""
    from src.video.frame_extractor import read_frame_at

    frame = read_frame_at(video_path, frame_number)
    if frame is None:
        return None
    if detector is not None:
        frame = blur_regions(frame, _person_boxes(detector, frame))
    frame = draw_box(frame, bbox, label)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path if cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]) else None


def _reencode_h264(src: Path, dst: Path) -> bool:
    """Re-encode to browser-friendly H.264 with ffmpeg. Returns success."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=300)
        return dst.exists() and dst.stat().st_size > 0
    except (subprocess.SubprocessError, OSError):
        return False


def extract_clip(
    video_path: Path,
    center_timestamp: float,
    out_path: Path,
    bbox: BBox | None = None,
    label: str | None = None,
    seconds_before: float | None = None,
    seconds_after: float | None = None,
    detector: ObjectDetector | None = None,
    max_clip_fps: float = 15.0,
) -> Path | None:
    """Write a short clip around ``center_timestamp``.

    If ``bbox`` is given it is drawn on every frame (a static box is a
    simplification: the object may move inside the clip). If ``detector`` is
    given, people are blurred. The output is H.264 when ffmpeg is installed;
    otherwise ``mp4v`` (which many browsers cannot play inline).
    """
    before = config.CLIP_SECONDS_BEFORE if seconds_before is None else seconds_before
    after = config.CLIP_SECONDS_AFTER if seconds_after is None else seconds_after
    info = read_video_info(video_path)
    start = max(0.0, center_timestamp - before)
    end = min(info.duration_seconds, center_timestamp + after)
    start_frame, end_frame = int(start * info.fps), int(end * info.fps)
    keep_every = max(1, int(round(info.fps / max_clip_fps)))
    out_fps = info.fps / keep_every

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(
        str(raw), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (info.width, info.height)
    )
    cap = cv2.VideoCapture(str(video_path))
    if not writer.isOpened() or not cap.isOpened():
        writer.release()
        cap.release()
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for idx in range(start_frame, end_frame + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - start_frame) % keep_every:
                continue
            if detector is not None:
                frame = blur_regions(frame, _person_boxes(detector, frame))
            if bbox is not None:
                frame = draw_box(frame, bbox, label)
            writer.write(frame)
    finally:
        writer.release()
        cap.release()

    if not raw.exists() or raw.stat().st_size == 0:
        safe_unlink(raw)
        return None
    if _reencode_h264(raw, out_path):
        safe_unlink(raw)
    else:
        raw.replace(out_path)
    return out_path

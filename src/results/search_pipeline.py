"""End-to-end search: reference images + videos -> ranked, de-duplicated matches."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

import config
from src.database.db_manager import DatabaseManager
from src.detection.detector import ObjectDetector
from src.detection.tracker import group_by_track
from src.matching.embeddings import Embedder
from src.matching.vector_search import VectorIndex
from src.utils.helpers import (
    bbox_iou, new_id, now_iso, relative_to_base, safe_unlink,
)
from src.video.processor import (
    Candidate, VideoAnalysis, VideoProcessor, extract_clip, render_preview_frame,
)

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[float, str], None]


@dataclass
class SearchSettings:
    """User-adjustable search parameters."""

    similarity_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD
    top_k: int = config.DEFAULT_TOP_K
    sample_fps: float = config.DEFAULT_SAMPLE_FPS
    detection_confidence: float = config.DETECTION_CONFIDENCE
    categories: list[str] | None = None  # YOLO class names, None = all
    tracker: str = config.TRACKER_BACKEND
    make_clips: bool = True
    blur_people: bool = config.BLUR_PEOPLE_DEFAULT
    max_per_track: int = config.MAX_RESULTS_PER_TRACK
    max_clips: int = 10

    def to_dict(self) -> dict[str, Any]:
        return {
            "similarity_threshold": self.similarity_threshold,
            "top_k": self.top_k,
            "sample_fps": self.sample_fps,
            "detection_confidence": self.detection_confidence,
            "categories": self.categories,
            "tracker": self.tracker,
            "make_clips": self.make_clips,
            "blur_people": self.blur_people,
        }


@dataclass
class SearchOutcome:
    search_id: str
    results: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def suppress_duplicates(
    matches: list[dict[str, Any]],
    max_per_track: int = 1,
    time_window: float = 1.0,
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Remove repeated detections of the same object.

    1. Keep at most ``max_per_track`` best matches for each
       ``(reference, video, track_id)``.
    2. Drop matches in the same video whose box overlaps a better match
       (IoU >= ``iou_threshold``) within ``time_window`` seconds.

    Input need not be sorted; output is sorted by descending similarity.
    """
    ordered = sorted(matches, key=lambda m: m["similarity"], reverse=True)
    per_track: dict[tuple, int] = {}
    kept: list[dict[str, Any]] = []
    for m in ordered:
        tid = m.get("track_id")
        if tid is not None:
            key = (m["reference_image"], m["video_name"], tid)
            if per_track.get(key, 0) >= max_per_track:
                continue
        duplicate = any(
            k["reference_image"] == m["reference_image"]
            and k["video_name"] == m["video_name"]
            and abs(k["timestamp_sec"] - m["timestamp_sec"]) <= time_window
            and bbox_iou(k["bbox"], m["bbox"]) >= iou_threshold
            for k in kept
        )
        if duplicate:
            continue
        if tid is not None:
            per_track[key] = per_track.get(key, 0) + 1
        kept.append(m)
    return kept


def build_matches(
    analyses: Sequence[VideoAnalysis],
    reference_embeddings: np.ndarray,
    reference_names: Sequence[str],
    threshold: float,
    top_k: int,
    max_per_track: int = 1,
) -> list[dict[str, Any]]:
    """Core matching step (no models needed): FAISS search + dedup + ranking.

    Returns result dictionaries (without preview/clip paths), ranked per
    reference image. ``rank`` restarts at 1 for each reference image.
    """
    all_cands: list[Candidate] = []
    all_vecs: list[np.ndarray] = []
    for a in analyses:
        if len(a.candidates):
            all_cands.extend(a.candidates)
            all_vecs.append(a.embeddings)
    if not all_cands:
        return []

    vectors = np.concatenate(all_vecs, axis=0)
    index = VectorIndex(vectors.shape[1])
    index.add(vectors, all_cands)

    results: list[dict[str, Any]] = []
    for ref_name, ref_vec in zip(reference_names, reference_embeddings):
        # Over-fetch so duplicate suppression still leaves top_k distinct matches.
        hits = index.search(ref_vec, top_k=max(top_k * 10, 50), min_score=threshold)
        raw = [
            {
                "reference_image": ref_name,
                "video_name": h.metadata.video_name,
                "similarity": h.score,
                "timestamp_sec": h.metadata.timestamp,
                "frame_number": h.metadata.frame_number,
                "bbox": h.metadata.bbox,
                "class_name": h.metadata.class_name,
                "track_id": h.metadata.track_id,
                "detection_conf": h.metadata.detection_confidence,
                "crop_path": h.metadata.crop_path,
                "frame_path": None,
                "clip_path": None,
            }
            for h in hits
        ]
        deduped = suppress_duplicates(raw, max_per_track=max_per_track)[:top_k]
        for rank, item in enumerate(deduped, start=1):
            item["rank"] = rank
        results.extend(deduped)
    return results


def compute_statistics(
    analyses: Sequence[VideoAnalysis], results: Sequence[dict[str, Any]], raw_candidates: int
) -> dict[str, Any]:
    """Detection and matching statistics for the dashboard."""
    class_counts: dict[str, int] = {}
    track_ids: set[tuple[str, int]] = set()
    for a in analyses:
        for c in a.candidates:
            class_counts[c.class_name] = class_counts.get(c.class_name, 0) + 1
            if c.track_id is not None:
                track_ids.add((c.video_name, c.track_id))
    scores = [r["similarity"] for r in results]
    return {
        "videos": len(analyses),
        "frames_analyzed": sum(a.frames_analyzed for a in analyses),
        "detections_total": sum(a.detections_total for a in analyses),
        "candidates_embedded": raw_candidates,
        "unique_tracks": len(track_ids),
        "class_counts": class_counts,
        "matches": len(results),
        "best_score": max(scores) if scores else None,
        "mean_score": float(np.mean(scores)) if scores else None,
        "video_seconds": sum(a.duration_seconds for a in analyses),
        "skipped_frames": sum(a.skipped_frames for a in analyses),
    }


class SearchPipeline:
    """Orchestrates detection, embedding, FAISS search, rendering and storage."""

    def __init__(
        self,
        detector: ObjectDetector,
        embedder: Embedder,
        db: DatabaseManager,
        crops_root: Path | None = None,
        frames_root: Path | None = None,
        clips_root: Path | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.db = db
        self.crops_root = crops_root or config.CROPS_DIR
        self.frames_root = frames_root or config.FRAMES_DIR
        self.clips_root = clips_root or config.CLIPS_DIR
        self.base_dir = base_dir or config.BASE_DIR

    def run(
        self,
        references: Sequence[tuple[str, Image.Image]],
        videos: Sequence[tuple[str, Path]],
        settings: SearchSettings | None = None,
        progress: ProgressCallback | None = None,
    ) -> SearchOutcome:
        """Run a complete search.

        Args:
            references: ``(filename, PIL image)`` pairs.
            videos: ``(display name, path on disk)`` pairs.
        """
        if not references:
            raise ValueError("At least one reference image is required.")
        if not videos:
            raise ValueError("At least one video is required.")
        settings = settings or SearchSettings()
        search_id = new_id("s_")
        ref_names = [n for n, _ in references]
        vid_names = [n for n, _ in videos]
        self.db.create_search(search_id, now_iso(), ref_names, vid_names, settings.to_dict())

        def report(frac: float, msg: str) -> None:
            if progress:
                progress(max(0.0, min(1.0, frac)), msg)

        try:
            self.detector.allowed_classes = (
                {c.lower() for c in settings.categories} if settings.categories else None
            )
            self.detector.confidence = settings.detection_confidence

            report(0.01, "Embedding reference image(s)...")
            ref_vecs = self.embedder.embed([img for _, img in references])

            crops_dir = self.crops_root / search_id
            processor = VideoProcessor(
                self.detector, self.embedder, crops_dir,
                sample_fps=settings.sample_fps, tracker_backend=settings.tracker,
                # People are only embedded when explicitly requested as a category.
                exclude_classes=() if settings.categories and "person" in
                [c.lower() for c in settings.categories] else None,
            )
            analyses: list[VideoAnalysis] = []
            n_videos = len(videos)
            for v_idx, (name, path) in enumerate(videos):
                lo, hi = 0.05 + 0.80 * v_idx / n_videos, 0.05 + 0.80 * (v_idx + 1) / n_videos
                analyses.append(
                    processor.analyze(
                        path, display_name=name,
                        progress=lambda f, m, lo=lo, hi=hi: report(lo + f * (hi - lo), m),
                    )
                )

            report(0.86, "Searching FAISS index...")
            raw_candidates = sum(len(a.candidates) for a in analyses)
            results = build_matches(
                analyses, ref_vecs, ref_names, settings.similarity_threshold,
                settings.top_k, settings.max_per_track,
            )

            report(0.90, "Rendering previews and clips...")
            path_by_name = dict(videos)
            self._render_outputs(search_id, results, path_by_name, settings, report)

            stats = compute_statistics(analyses, results, raw_candidates)
            stats["embedder"] = self.embedder.name
            stats["detector"] = self.detector.model_name
            stats["group_sizes"] = _track_group_sizes(analyses)

            # Store paths relative to the project so the DB remains portable.
            stored = []
            for r in results:
                s = dict(r)
                for key in ("crop_path", "frame_path", "clip_path"):
                    if s.get(key):
                        s[key] = relative_to_base(s[key], self.base_dir)
                stored.append(s)
            self.db.add_results(search_id, stored)
            best = max((r["similarity"] for r in results), default=None)
            self.db.finish_search(search_id, best, len(results), stats)
            report(1.0, "Done")
            return SearchOutcome(search_id, results, stats)
        except Exception:
            self.db.finish_search(search_id, None, 0, {}, status="failed")
            raise

    # ------------------------------------------------------------------ #
    def _render_outputs(
        self,
        search_id: str,
        results: list[dict[str, Any]],
        path_by_name: dict[str, Path],
        settings: SearchSettings,
        report: ProgressCallback,
    ) -> None:
        blur_detector = self.detector if settings.blur_people else None
        frames_dir = self.frames_root / search_id
        clips_dir = self.clips_root / search_id
        total = max(1, len(results))
        clips_made = 0
        for i, r in enumerate(results):
            video_path = path_by_name.get(r["video_name"])
            if video_path is None:
                continue
            label = f"{r['similarity']:.2f}"
            try:
                frame_file = frames_dir / f"r{i:03d}.jpg"
                # The detector for blurring must see persons, so temporarily lift class filter.
                with _AllClasses(self.detector, enabled=blur_detector is not None):
                    out = render_preview_frame(
                        video_path, r["frame_number"], r["bbox"], label, frame_file, blur_detector
                    )
                r["frame_path"] = str(out) if out else None
                if settings.make_clips and clips_made < settings.max_clips:
                    with _AllClasses(self.detector, enabled=blur_detector is not None):
                        clip = extract_clip(
                            video_path, r["timestamp_sec"], clips_dir / f"r{i:03d}.mp4",
                            bbox=r["bbox"], label=label, detector=blur_detector,
                        )
                    r["clip_path"] = str(clip) if clip else None
                    clips_made += 1
            except Exception:
                logger.exception("Could not render outputs for result %d", i)
            report(0.90 + 0.09 * (i + 1) / total, f"Rendering result {i + 1}/{total}")


class _AllClasses:
    """Context manager that disables the detector's class filter (for blurring people)."""

    def __init__(self, detector: ObjectDetector, enabled: bool) -> None:
        self.detector, self.enabled = detector, enabled
        self._saved: set[str] | None = None

    def __enter__(self) -> None:
        self._saved = self.detector.allowed_classes
        if self.enabled:
            self.detector.allowed_classes = {"person"}

    def __exit__(self, *exc: object) -> None:
        self.detector.allowed_classes = self._saved


def _track_group_sizes(analyses: Sequence[VideoAnalysis]) -> dict[str, int]:
    """Summary of how many detections each track group holds."""
    sizes: dict[str, int] = {}
    for a in analyses:
        for tid, g in group_by_track(a.candidates).items():
            sizes[f"{a.video_name}#{tid}"] = g.size
    return sizes


def delete_result_files(paths: Sequence[str], base_dir: Path | None = None) -> None:
    """Delete stored crops/frames/clips (paths as stored in the database)."""
    base = base_dir or config.BASE_DIR
    for p in paths:
        safe_unlink(Path(p) if Path(p).is_absolute() else base / p)

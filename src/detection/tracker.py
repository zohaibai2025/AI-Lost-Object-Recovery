"""Object tracking over sampled frames.

Two backends are available:

* ``iou`` (default): a light-weight greedy IoU tracker implemented here. It is
  robust to *sparse* frame sampling (e.g. 2 frames per second) because the
  ``max_age`` and IoU gate are expressed in sampled frames.
* ``bytetrack``: Ultralytics' ByteTrack, run through ``model.track``. It works
  best on (almost) consecutive frames, so use it with a high sampling rate.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

import config
from src.detection.detector import Detection
from src.utils.helpers import bbox_iou


@dataclass
class _Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    class_name: str
    last_frame_idx: int
    hits: int = 1


class IoUTracker:
    """Greedy IoU tracker with class consistency and a maximum age."""

    def __init__(
        self,
        iou_threshold: float | None = None,
        max_age: int | None = None,
    ) -> None:
        self.iou_threshold = config.TRACK_IOU_THRESHOLD if iou_threshold is None else iou_threshold
        self.max_age = config.TRACK_MAX_AGE_FRAMES if max_age is None else max_age
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._step = 0

    def update(self, detections: Sequence[Detection]) -> list[Detection]:
        """Assign ``track_id`` to every detection (in place) and return them."""
        self._step += 1
        # Drop stale tracks.
        self._tracks = {
            tid: t for tid, t in self._tracks.items() if self._step - t.last_frame_idx <= self.max_age
        }

        pairs: list[tuple[float, int, int]] = []  # (iou, det_idx, track_id)
        for d_idx, det in enumerate(detections):
            for tid, trk in self._tracks.items():
                if trk.class_name != det.class_name:
                    continue
                iou = bbox_iou(det.bbox, trk.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, d_idx, tid))
        pairs.sort(reverse=True)

        used_dets: set[int] = set()
        used_tracks: set[int] = set()
        for _iou, d_idx, tid in pairs:
            if d_idx in used_dets or tid in used_tracks:
                continue
            det = detections[d_idx]
            det.track_id = tid
            trk = self._tracks[tid]
            trk.bbox, trk.last_frame_idx, trk.hits = det.bbox, self._step, trk.hits + 1
            used_dets.add(d_idx)
            used_tracks.add(tid)

        for d_idx, det in enumerate(detections):
            if d_idx in used_dets:
                continue
            det.track_id = self._next_id
            self._tracks[self._next_id] = _Track(
                self._next_id, det.bbox, det.class_name, self._step
            )
            self._next_id += 1
        return list(detections)


class ByteTrackDetector:
    """Runs Ultralytics ByteTrack through ``YOLO.track`` and returns detections.

    Requires the ``lap``/``lapx`` package (installed with ``ultralytics`` extras
    or automatically on first use).
    """

    def __init__(self, detector: Any) -> None:
        self.detector = detector

    def update(self, frame_bgr: np.ndarray) -> list[Detection]:
        results = self.detector.model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.detector.confidence,
            iou=self.detector.iou,
            imgsz=self.detector.image_size,
            device=self.detector.device,
            verbose=False,
        )
        detections = self.detector.parse_results(
            results, frame_bgr.shape[1], frame_bgr.shape[0]
        )
        # parse_results drops filtered boxes, so re-read ids defensively.
        ids: list[int | None] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            raw = getattr(boxes, "id", None)
            if raw is None:
                ids.extend([None] * len(boxes))
            else:
                arr = raw.cpu().numpy() if hasattr(raw, "cpu") else np.asarray(raw)
                ids.extend(int(i) for i in arr)
        # Match ids back by IoU with the surviving detections is unnecessary when
        # no filtering happened; otherwise fall back to ordered assignment.
        if len(ids) == len(detections):
            for det, tid in zip(detections, ids):
                det.track_id = tid
        return detections


def create_tracker(backend: str | None = None) -> IoUTracker | None:
    """Factory for the frame-by-frame tracker. ``bytetrack`` is handled by
    :class:`ByteTrackDetector`, so it returns ``None`` here."""
    backend = (backend or config.TRACKER_BACKEND).lower()
    if backend == "iou":
        return IoUTracker()
    if backend == "bytetrack":
        return None
    raise ValueError(f"Unknown tracker backend '{backend}'. Use 'iou' or 'bytetrack'.")


@dataclass
class TrackGroup:
    """All detections that belong to the same tracked object."""

    track_id: int
    class_name: str
    members: list[Any] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.members)


def group_by_track(items: Sequence[Any]) -> dict[int, TrackGroup]:
    """Group objects that expose ``track_id`` and ``class_name`` attributes.

    Items without a track id each become their own single-member group
    (negative ids), so nothing is silently dropped.
    """
    groups: dict[int, TrackGroup] = {}
    synthetic = 0
    for item in items:
        tid = getattr(item, "track_id", None)
        if tid is None:
            synthetic -= 1
            tid = synthetic
        group = groups.setdefault(tid, TrackGroup(tid, getattr(item, "class_name", "")))
        group.members.append(item)
    return groups

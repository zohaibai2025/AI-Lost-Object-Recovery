"""YOLO-based object detector (Ultralytics)."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

import config
from src.utils.helpers import BBox, clamp_bbox

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single detected object in one frame."""

    bbox: BBox  # (x1, y1, x2, y2) pixels
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(requested: str = "auto") -> str:
    """Pick ``cuda``/``mps``/``cpu`` according to availability."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except ImportError:  # pragma: no cover - torch is a hard dependency
        pass
    return "cpu"


class ObjectDetector:
    """Thin wrapper around an Ultralytics YOLO model.

    The model is loaded lazily on first use so importing this module is cheap
    and unit tests can inject a fake model via the ``model`` argument.
    """

    def __init__(
        self,
        model_name: str | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        image_size: int | None = None,
        device: str | None = None,
        allowed_classes: Iterable[str] | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name or config.YOLO_MODEL_NAME
        self.confidence = config.DETECTION_CONFIDENCE if confidence is None else confidence
        self.iou = config.DETECTION_IOU if iou is None else iou
        self.image_size = image_size or config.DETECTION_IMAGE_SIZE
        self.device = resolve_device(device or config.DEVICE)
        self.allowed_classes = (
            {c.lower() for c in allowed_classes} if allowed_classes else None
        )
        self._model = model

    # ------------------------------------------------------------------ #
    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self) -> Any:
        from ultralytics import YOLO

        local = config.MODELS_DIR / self.model_name
        source = str(local) if local.exists() else self.model_name
        logger.info("Loading YOLO model %s on %s", source, self.device)
        try:
            model = YOLO(source)
        except Exception as exc:  # network failure, corrupt weights, ...
            raise RuntimeError(
                f"Could not load YOLO model '{source}'. If you are offline, download the "
                f"weights manually and place them in '{config.MODELS_DIR}'. ({exc})"
            ) from exc
        # Ultralytics downloads into the CWD; keep the repo clean by moving into models/.
        downloaded = Path(self.model_name)
        if not local.exists() and downloaded.exists() and downloaded.is_file():
            try:
                config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
                downloaded.replace(local)
            except OSError:
                pass
        return model

    @property
    def class_names(self) -> dict[int, str]:
        names = getattr(self.model, "names", {})
        return dict(names) if isinstance(names, dict) else dict(enumerate(names))

    # ------------------------------------------------------------------ #
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect objects in one BGR frame."""
        results = self.model.predict(
            frame_bgr,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        return self.parse_results(results, frame_bgr.shape[1], frame_bgr.shape[0])

    def detect_batch(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Detect objects in several frames with one model call."""
        if not frames:
            return []
        results = self.model.predict(
            list(frames),
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        return [
            self.parse_results([r], f.shape[1], f.shape[0])
            for r, f in zip(results, frames)
        ]

    # ------------------------------------------------------------------ #
    def parse_results(self, results: Sequence[Any], width: int, height: int) -> list[Detection]:
        """Convert Ultralytics ``Results`` into :class:`Detection` objects.

        Detections outside ``allowed_classes`` and boxes smaller than
        ``config.MIN_CROP_SIDE_PX`` are dropped.
        """
        detections: list[Detection] = []
        names = self.class_names
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = _to_numpy(boxes.xyxy)
            confs = _to_numpy(boxes.conf)
            clss = _to_numpy(boxes.cls).astype(int)
            for box, conf, cls in zip(xyxy, confs, clss):
                name = str(names.get(int(cls), str(int(cls))))
                if self.allowed_classes is not None and name.lower() not in self.allowed_classes:
                    continue
                x1, y1, x2, y2 = clamp_bbox(box.tolist(), width, height)
                if (x2 - x1) < config.MIN_CROP_SIDE_PX or (y2 - y1) < config.MIN_CROP_SIDE_PX:
                    continue
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(conf),
                        class_id=int(cls),
                        class_name=name,
                    )
                )
        return detections


def _to_numpy(value: Any) -> np.ndarray:
    """Accept torch tensors or arrays."""
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value)


def crop_detection(frame_bgr: np.ndarray, bbox: BBox, padding: float = 0.05) -> np.ndarray:
    """Crop ``bbox`` from a frame, with a small relative padding."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = int((x2 - x1) * padding)
    pad_y = int((y2 - y1) * padding)
    x1, y1, x2, y2 = clamp_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), w, h)
    return frame_bgr[y1:y2, x1:x2].copy()

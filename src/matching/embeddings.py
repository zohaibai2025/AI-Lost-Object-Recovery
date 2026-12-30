"""Image embedding backends.

* :class:`ClipEmbedder` - OpenCLIP vision tower (default, semantic, recommended).
* :class:`HistogramEmbedder` - classical HSV-colour + gradient-orientation
  descriptor. Needs no model download, so it works offline and in CI, but it is
  far less discriminative than CLIP. It is a *fallback*, not a replacement.

All embedders return **L2-normalised float32** arrays of shape ``(n, dim)``.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image

import config
from src.detection.detector import resolve_device
from src.matching.similarity import l2_normalize

logger = logging.getLogger(__name__)

ImageLike = Image.Image | np.ndarray  # PIL RGB image or OpenCV BGR array


class Embedder(Protocol):
    """Interface every embedding backend implements."""

    name: str
    dim: int

    def embed(self, images: Sequence[ImageLike]) -> np.ndarray: ...


def _to_rgb_pil(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(arr)


def _to_bgr(image: ImageLike) -> np.ndarray:
    if isinstance(image, Image.Image):
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr


class ClipEmbedder:
    """OpenCLIP image encoder (CPU or GPU).

    Args:
        model_name: OpenCLIP architecture, e.g. ``ViT-B-32``.
        pretrained: pretrained tag, e.g. ``laion2b_s34b_b79k`` or ``openai``.
        pretrained_path: optional local checkpoint (skips the download).
        model / preprocess: inject pre-built objects (used by unit tests).
    """

    def __init__(
        self,
        model_name: str | None = None,
        pretrained: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        pretrained_path: str | None = None,
        model: Any | None = None,
        preprocess: Any | None = None,
    ) -> None:
        self.model_name = model_name or config.CLIP_MODEL_NAME
        self.pretrained = pretrained or config.CLIP_PRETRAINED
        self.pretrained_path = pretrained_path
        self.device = resolve_device(device or config.DEVICE)
        self.batch_size = batch_size or config.EMBEDDING_BATCH_SIZE
        self.name = f"clip:{self.model_name}:{self.pretrained}"
        self._model = model
        self._preprocess = preprocess
        self._dim: int | None = None

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if self._model is not None and self._preprocess is not None:
            return
        import open_clip
        import torch

        source = self.pretrained_path or self.pretrained
        logger.info("Loading CLIP %s (%s) on %s", self.model_name, source, self.device)
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=source,
                device=self.device,
                cache_dir=str(config.MODELS_DIR / "clip"),
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not load the CLIP model. The first run must download the "
                "weights (~600 MB for ViT-B-32). Check your internet connection / "
                "firewall, or set LOR_EMBEDDER=histogram for the offline fallback. "
                f"Details: {exc}"
            ) from exc
        model.eval()
        self._model, self._preprocess = model, preprocess
        self._torch = torch

    @property
    def dim(self) -> int:
        if self._dim is None:
            probe = self.embed([Image.new("RGB", (64, 64), (127, 127, 127))])
            self._dim = int(probe.shape[1])
        return self._dim

    def embed(self, images: Sequence[ImageLike]) -> np.ndarray:
        """Embed images; returns ``(n, dim)`` L2-normalised float32."""
        if len(images) == 0:
            return np.zeros((0, self._dim or 0), dtype=np.float32)
        self._load()
        import torch

        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                chunk = images[start : start + self.batch_size]
                batch = torch.stack([self._preprocess(_to_rgb_pil(i)) for i in chunk])
                batch = batch.to(self.device)
                feats = self._model.encode_image(batch)
                outputs.append(feats.float().cpu().numpy())
        result = l2_normalize(np.concatenate(outputs, axis=0))
        self._dim = int(result.shape[1])
        return result


class HistogramEmbedder:
    """Offline fallback: HSV colour histogram + gradient-orientation histogram."""

    name = "histogram:hsv+hog-lite"
    HSV_BINS = (12, 4, 4)  # H, S, V
    ORIENT_BINS = 12

    @property
    def dim(self) -> int:
        h, s, v = self.HSV_BINS
        return h * s * v + self.ORIENT_BINS * 4  # 2x2 spatial grid for gradients

    def _describe(self, image: ImageLike) -> np.ndarray:
        bgr = _to_bgr(image)
        bgr = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, list(self.HSV_BINS), [0, 180, 0, 256, 0, 256])
        hist = hist.flatten().astype(np.float32)
        hist /= max(float(hist.sum()), 1e-12)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=False)
        ang = np.mod(ang, np.pi)  # unsigned orientation
        cells: list[np.ndarray] = []
        for ys in (slice(0, 48), slice(48, 96)):
            for xs in (slice(0, 48), slice(48, 96)):
                h, _ = np.histogram(
                    ang[ys, xs], bins=self.ORIENT_BINS, range=(0, np.pi), weights=mag[ys, xs]
                )
                h = h.astype(np.float32)
                cells.append(h / max(float(h.sum()), 1e-12))
        # Weight so colour and shape contribute comparably after normalisation.
        return np.concatenate([np.sqrt(hist), np.sqrt(np.concatenate(cells))])

    def embed(self, images: Sequence[ImageLike]) -> np.ndarray:
        if len(images) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._describe(i) for i in images]))


def get_embedder(backend: str | None = None, **kwargs: Any) -> Embedder:
    """Factory: ``clip`` (default) or ``histogram``."""
    backend = (backend or config.EMBEDDING_BACKEND).lower()
    if backend == "clip":
        return ClipEmbedder(**kwargs)
    if backend == "histogram":
        return HistogramEmbedder()
    raise ValueError(f"Unknown embedding backend '{backend}'. Use 'clip' or 'histogram'.")

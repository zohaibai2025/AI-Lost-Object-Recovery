"""Cosine-similarity utilities for embedding vectors."""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise a vector or a matrix of row vectors (float32)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        return arr / max(float(np.linalg.norm(arr)), _EPS)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, _EPS)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two 1-D vectors, in ``[-1, 1]``."""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def cosine_matrix(queries: np.ndarray, items: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity, shape ``(n_queries, n_items)``."""
    q = np.atleast_2d(queries)
    i = np.atleast_2d(items)
    if q.shape[1] != i.shape[1]:
        raise ValueError(f"Dimension mismatch: {q.shape[1]} vs {i.shape[1]}")
    return l2_normalize(q) @ l2_normalize(i).T


def similarity_label(score: float) -> str:
    """Human-readable band for a similarity score.

    These bands are *heuristics for display only*. A cosine similarity is not a
    probability that two images show the same physical object.
    """
    if score >= 0.85:
        return "Very similar"
    if score >= 0.75:
        return "Similar"
    if score >= 0.65:
        return "Possibly similar"
    return "Weak"

"""FAISS-backed nearest-neighbour search over L2-normalised embeddings.

With unit-length vectors, inner product equals cosine similarity, so an
``IndexFlatIP`` gives exact cosine-similarity search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import faiss
import numpy as np

from src.matching.similarity import l2_normalize


@dataclass
class SearchHit:
    """One nearest-neighbour result."""

    index: int
    score: float
    metadata: Any


class VectorIndex:
    """Exact cosine-similarity index with attached per-vector metadata."""

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._metadata: list[Any] = []

    def __len__(self) -> int:
        return int(self._index.ntotal)

    def add(self, embeddings: np.ndarray, metadata: Sequence[Any]) -> None:
        """Add vectors and their metadata (lengths must match)."""
        arr = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        if arr.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {arr.shape[1]}")
        if arr.shape[0] != len(metadata):
            raise ValueError("Number of embeddings and metadata entries must match.")
        if arr.shape[0] == 0:
            return
        self._index.add(np.ascontiguousarray(l2_normalize(arr)))
        self._metadata.extend(metadata)

    def search(
        self, query: np.ndarray, top_k: int = 10, min_score: float | None = None
    ) -> list[SearchHit]:
        """Return the ``top_k`` most similar vectors (descending score)."""
        if len(self) == 0:
            return []
        q = np.atleast_2d(np.asarray(query, dtype=np.float32))
        if q.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {q.shape[1]}")
        k = max(1, min(int(top_k), len(self)))
        scores, ids = self._index.search(np.ascontiguousarray(l2_normalize(q)), k)
        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            if min_score is not None and score < min_score:
                continue
            hits.append(SearchHit(int(idx), float(score), self._metadata[int(idx)]))
        return hits

    def search_many(
        self, queries: np.ndarray, top_k: int = 10, min_score: float | None = None
    ) -> list[list[SearchHit]]:
        """Search several query vectors; one hit list per query."""
        q = np.atleast_2d(queries)
        return [self.search(row, top_k=top_k, min_score=min_score) for row in q]

"""FAISS vector store of historical defect embeddings.

One inner-product index per product category (embeddings are L2-normalised,
so inner product = cosine similarity; each category has its own PCA space).
The database is the source of truth: indexes are rebuilt from it at start-up
and every new inspection is added as it is saved.
"""
from __future__ import annotations

import threading

import faiss
import numpy as np
from sqlalchemy import select

from ..core.database import Inspection, SessionLocal


class VectorStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._index: dict[str, faiss.IndexIDMap] = {}

    def _get(self, category: str, dim: int) -> faiss.IndexIDMap:
        if category not in self._index:
            self._index[category] = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
        return self._index[category]

    def rebuild(self) -> int:
        with self._lock, SessionLocal() as db:
            self._index.clear()
            rows = db.execute(select(Inspection.id, Inspection.category, Inspection.embedding)
                              .where(Inspection.embedding.is_not(None))).all()
            for rid, cat, emb in rows:
                v = np.frombuffer(emb, np.float32)[None]
                self._get(cat, v.shape[1]).add_with_ids(v, np.array([rid], np.int64))
        return len(rows)

    def add(self, category: str, inspection_id: int, embedding: np.ndarray) -> None:
        v = np.ascontiguousarray(embedding, np.float32)[None]
        with self._lock:
            self._get(category, v.shape[1]).add_with_ids(v, np.array([inspection_id], np.int64))

    def search(self, category: str, embedding: np.ndarray, k: int = 5,
               exclude: set[int] | None = None) -> list[tuple[int, float]]:
        with self._lock:
            idx = self._index.get(category)
            if idx is None or idx.ntotal == 0:
                return []
            q = np.ascontiguousarray(embedding, np.float32)[None]
            sims, ids = idx.search(q, min(idx.ntotal, k + len(exclude or ())))
        out = [(int(i), float(s)) for i, s in zip(ids[0], sims[0]) if i >= 0 and int(i) not in (exclude or set())]
        return out[:k]

    def size(self) -> dict[str, int]:
        return {c: int(i.ntotal) for c, i in self._index.items()}


store = VectorStore()

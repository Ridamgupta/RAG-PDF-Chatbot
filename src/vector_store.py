"""
Step 4 of the pipeline: INDEXING & RETRIEVAL.

A thin wrapper around FAISS - a free, open-source vector database. We use an
HNSW index (an Approximate Nearest Neighbour graph) which gives millisecond
search even over hundreds of thousands of chunks.

The chunk text + provenance metadata is stored alongside the index so a
search returns not just "which vector" but "which file, which page".
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np

import config


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        # HNSW graph index. METRIC_INNER_PRODUCT + normalised vectors = cosine.
        self.index = faiss.IndexHNSWFlat(dim, config.HNSW_M, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = 200  # build quality
        self.index.hnsw.efSearch = 64         # search quality
        self.metadata: List[Dict[str, Any]] = []

    # -- build -------------------------------------------------------------
    def add(self, embeddings: np.ndarray, metas: List[Dict[str, Any]]) -> None:
        assert embeddings.shape[0] == len(metas)
        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metas)

    # -- search ------------------------------------------------------------
    def search(self, query_emb: np.ndarray, k: int) -> List[Tuple[float, Dict[str, Any]]]:
        q = query_emb.astype(np.float32).reshape(1, -1)
        scores, ids = self.index.search(q, k)
        results: List[Tuple[float, Dict[str, Any]]] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            results.append((float(score), self.metadata[idx]))
        return results

    # -- persistence -------------------------------------------------------
    def save(self, index_dir: Path = config.INDEX_DIR) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "faiss.index"))
        with open(index_dir / "metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)
        with open(index_dir / "info.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dim": self.dim,
                    "num_chunks": len(self.metadata),
                    "embedding_model": config.EMBEDDING_MODEL,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, index_dir: Path = config.INDEX_DIR) -> "VectorStore":
        index_path = index_dir / "faiss.index"
        if not index_path.exists():
            raise FileNotFoundError(
                f"No index found at {index_path}. Run scripts/2_build_index.py first."
            )
        vs = cls.__new__(cls)
        vs.index = faiss.read_index(str(index_path))
        vs.index.hnsw.efSearch = 64
        vs.dim = vs.index.d
        with open(index_dir / "metadata.pkl", "rb") as f:
            vs.metadata = pickle.load(f)
        return vs

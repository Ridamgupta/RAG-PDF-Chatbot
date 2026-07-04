"""
Step 5 of the pipeline: RERANKING (optional but recommended).

The ANN search is fast but approximate. A cross-encoder reads the *question
and each candidate chunk together* and scores how well they actually match.
It is slower per pair, so we only run it on the ~20 candidates from FAISS and
keep the best few. This noticeably improves answer quality.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import config


class Reranker:
    def __init__(
        self,
        model_name: str = config.RERANKER_MODEL,
        device: str = config.DEVICE,
    ):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=512)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[float, Dict[str, Any]]],
        top_n: int,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        if not candidates:
            return []
        pairs = [[query, c[1]["text"]] for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

        out: List[Tuple[float, Dict[str, Any]]] = []
        for rerank_score, (ann_score, meta) in ranked[:top_n]:
            m = dict(meta)
            m["rerank_score"] = float(rerank_score)
            m["ann_score"] = float(ann_score)
            out.append((float(rerank_score), m))
        return out

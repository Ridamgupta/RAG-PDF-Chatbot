"""
The RAG orchestrator - ties every step together.

    question
       |> embed (Embedder)
       |> ANN search (VectorStore / FAISS)      -> top_k candidates
       |> rerank (Reranker / cross-encoder)      -> top_n best chunks
       |> generate (LocalLLM)                    -> grounded answer + citations

`answer()` also records the time spent in each stage so the UI and the
evaluation script can report latency (the 2-5s requirement).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import config
from src.embedder import Embedder
from src.llm import LocalLLM
from src.reranker import Reranker
from src.vector_store import VectorStore


class RAGPipeline:
    def __init__(self, use_reranker: bool = config.USE_RERANKER, load_llm: bool = True):
        self.embedder = Embedder()
        self.store = VectorStore.load()
        self.reranker = Reranker() if use_reranker else None
        self.llm = LocalLLM() if load_llm else None
        if self.llm is not None:
            self.llm.warmup()  # first query then hits full speed

    def _use_reranker(self, override: Optional[bool]) -> bool:
        if override is None:
            return self.reranker is not None
        return bool(override) and self.reranker is not None

    # -- retrieval only (used by the evaluation script) --------------------
    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K,
        top_n: int = config.RERANK_TOP_N,
        use_reranker: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        q_emb = self.embedder.embed_query(query)
        candidates = self.store.search(q_emb, top_k)
        if self._use_reranker(use_reranker):
            return [m for _, m in self.reranker.rerank(query, candidates, top_n)]
        return [m for _, m in candidates[:top_n]]

    # -- full question -> answer -------------------------------------------
    def answer(
        self,
        query: str,
        top_k: int = config.TOP_K,
        top_n: int = config.RERANK_TOP_N,
        use_reranker: Optional[bool] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q_emb = self.embedder.embed_query(query)
        t1 = time.perf_counter()
        candidates = self.store.search(q_emb, top_k)
        t2 = time.perf_counter()

        if self._use_reranker(use_reranker):
            chunks = [m for _, m in self.reranker.rerank(query, candidates, top_n)]
        else:
            chunks = [m for _, m in candidates[:top_n]]
        t3 = time.perf_counter()

        answer_text = self.llm.generate(query, chunks) if self.llm else ""
        t4 = time.perf_counter()

        return {
            "answer": answer_text,
            "sources": self._collect_sources(chunks),
            "chunks": chunks,
            "timings": {
                "embed_s": round(t1 - t0, 3),
                "search_s": round(t2 - t1, 3),
                "rerank_s": round(t3 - t2, 3),
                "generate_s": round(t4 - t3, 3),
                "total_s": round(t4 - t0, 3),
            },
        }

    @staticmethod
    def _collect_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = []
        for c in chunks:
            key = (c["filename"], c["page_start"], c["page_end"])
            if key not in seen:
                seen.append(key)
        return [
            {"filename": f, "page_start": s, "page_end": e} for f, s, e in seen
        ]

    # Public alias used by the streaming UI.
    collect_sources = _collect_sources

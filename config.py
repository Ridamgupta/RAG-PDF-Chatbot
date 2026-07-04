"""
Central configuration for the RAG PDF Chatbot.

Everything you might want to tweak (models, chunk sizes, retrieval settings,
paths) lives here so the rest of the code stays clean and the demo is easy
to explain. All models below are FREE / open-source and run locally.
"""
from __future__ import annotations

import os
from pathlib import Path


def _detect_device() -> str:
    """Use the NVIDIA GPU if available, otherwise fall back to CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"        # downloaded source PDFs live here
INDEX_DIR = DATA_DIR / "index"     # FAISS index + chunk metadata live here

for _d in (PDF_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# "cuda" (NVIDIA GPU) or "cpu". Override with:  set RAG_DEVICE=cpu
DEVICE = os.environ.get("RAG_DEVICE", _detect_device())

# ---------------------------------------------------------------------------
# Models  (all downloaded automatically from the free Hugging Face Hub)
# ---------------------------------------------------------------------------
# Embedding model: turns text into vectors. Small, fast, strong retrieval.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"          # 384-dim, ~130 MB
# Reranker: a cross-encoder that re-scores the top candidates for accuracy.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# LLM that writes the final answer. Qwen2.5-1.5B gives the best answer quality
# and runs comfortably on a 6 GB laptop GPU (interactive latency ~3-5 s).
# Faster alternatives (set the RAG_LLM environment variable):
#   Qwen/Qwen2.5-0.5B-Instruct  -> ~2-3 s answers, reliably under 5 s
#   google/flan-t5-base         -> best for CPU-only machines
LLM_MODEL = os.environ.get("RAG_LLM", "Qwen/Qwen2.5-1.5B-Instruct")

# BGE embedding models expect this prefix on the *query* (not the passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---------------------------------------------------------------------------
# Chunking (token-based). bge-small can read at most 512 tokens per chunk,
# so we keep chunks under that and add overlap so context isn't cut mid-idea.
# ---------------------------------------------------------------------------
CHUNK_TOKENS = 400        # target size of each passage
CHUNK_OVERLAP = 80        # 20% overlap between consecutive chunks
MIN_CHUNK_TOKENS = 40     # ignore tiny trailing fragments

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = 20                # candidate chunks pulled from the ANN index
RERANK_TOP_N = 5          # chunks kept after reranking -> fed to the LLM
USE_RERANKER = True
HNSW_M = 32               # HNSW graph connectivity (quality vs. speed)

# ---------------------------------------------------------------------------
# OCR (for scanned pages / image-only pages)
# ---------------------------------------------------------------------------
OCR_ENABLED = True
OCR_MIN_CHARS = 40        # if native text < this, treat the page as scanned
OCR_DPI = 200             # render resolution before running OCR

# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------
MAX_NEW_TOKENS = 180      # cap on answer length (keeps latency in the 2-5s band)
MAX_CONTEXT_CHARS = 6000  # cap on how much retrieved text we feed the LLM

# ---------------------------------------------------------------------------
# Ingestion limit. None = read every page. Set to e.g. 60 for a quick test
# run:  set RAG_MAX_PAGES=60
# ---------------------------------------------------------------------------
_mp = os.environ.get("RAG_MAX_PAGES")
MAX_PAGES_PER_DOC = int(_mp) if _mp else None

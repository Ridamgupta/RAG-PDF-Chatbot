"""
Step 2 of the pipeline: CHUNKING & METADATA.

Long pages are split into overlapping token windows ("chunks"). We keep a
token->page map so every chunk knows exactly which page(s) it came from,
which is what lets the chatbot cite "filename p.42" later.

We count tokens with tiktoken so chunk sizes are deterministic and
reproducible (same input -> same chunks every time).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import tiktoken

import config
from src.ingest import PageText

_enc = None


def _encoder():
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding("cl100k_base")
    return _enc


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page_start: int
    page_end: int
    text: str
    token_count: int


def chunk_document(pages: List[PageText]) -> List[Chunk]:
    """Turn a document's pages into overlapping, page-aware chunks."""
    if not pages:
        return []

    enc = _encoder()

    # Build one continuous token stream, remembering each token's page.
    tokens: List[int] = []
    token_pages: List[int] = []
    for p in pages:
        t = enc.encode(p.text)
        tokens.extend(t)
        token_pages.extend([p.page_number] * len(t))

    if not tokens:
        return []

    size = config.CHUNK_TOKENS
    step = max(1, size - config.CHUNK_OVERLAP)
    doc_id = pages[0].doc_id
    filename = pages[0].filename

    chunks: List[Chunk] = []
    idx = 0
    i = 0
    while i < len(tokens):
        window = tokens[i : i + size]
        # Skip a tiny trailing fragment (already covered by the overlap).
        if len(window) < config.MIN_CHUNK_TOKENS and chunks:
            break
        wpages = token_pages[i : i + size]
        text = enc.decode(window).strip()
        if text:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::chunk{idx}",
                    doc_id=doc_id,
                    filename=filename,
                    page_start=min(wpages),
                    page_end=max(wpages),
                    text=text,
                    token_count=len(window),
                )
            )
            idx += 1
        i += step

    return chunks

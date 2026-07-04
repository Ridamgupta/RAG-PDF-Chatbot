"""
Builds the searchable index from every PDF in data/pdfs/.

Pipeline:  PDF  ->  extract + OCR  ->  chunk  ->  embed  ->  FAISS index

Run:  python scripts/2_build_index.py
Quick test on a subset of pages:  set RAG_MAX_PAGES=60  &&  python scripts/2_build_index.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.chunking import chunk_document  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.ingest import extract_document  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402


def main() -> None:
    pdfs = sorted(config.PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {config.PDF_DIR}. Run scripts/1_download_pdfs.py first.")
        return

    print(f"Building index from {len(pdfs)} PDF(s) on device='{config.DEVICE}'")
    if config.MAX_PAGES_PER_DOC:
        print(f"(quick mode: only first {config.MAX_PAGES_PER_DOC} pages per PDF)\n")

    embedder = Embedder()
    store = VectorStore(embedder.dim)

    total_pages = total_ocr = total_chunks = 0
    t_start = time.perf_counter()

    for pdf in pdfs:
        t0 = time.perf_counter()
        pages = extract_document(pdf, max_pages=config.MAX_PAGES_PER_DOC)
        chunks = chunk_document(pages)
        if not chunks:
            print(f"  - {pdf.name}: no extractable text, skipped")
            continue

        embeddings = embedder.embed_passages(
            [c.text for c in chunks], show_progress=False
        )
        metas = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "filename": c.filename,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "text": c.text,
                "token_count": c.token_count,
            }
            for c in chunks
        ]
        store.add(embeddings, metas)

        ocr_pages = sum(1 for p in pages if p.source_type == "ocr")
        total_pages += len(pages)
        total_ocr += ocr_pages
        total_chunks += len(chunks)
        print(
            f"  - {pdf.name:<48} {len(pages):>4} pages "
            f"({ocr_pages} OCR) -> {len(chunks):>4} chunks "
            f"[{time.perf_counter() - t0:5.1f}s]"
        )

    store.save()
    print(
        f"\nIndexed {total_chunks} chunks from {total_pages} pages "
        f"({total_ocr} via OCR) in {time.perf_counter() - t_start:.1f}s."
    )
    print(f"Saved to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()

"""
Step 1 of the pipeline: INGESTION & PREPROCESSING.

For every PDF we:
  * extract native text with PyMuPDF (fast, keeps page numbers),
  * fall back to OCR (RapidOCR) for scanned / image-only pages,
  * clean the text (join hyphenated words, normalise whitespace),
  * strip repeating headers / footers,
  * detect the document language.

The output is a list of `PageText` records - one per page - which the
chunking step turns into retrievable passages.
"""
from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF

import config

# The OCR engine is heavy, so we create it lazily (only if a scanned page
# actually shows up) and reuse the same instance afterwards.
_ocr_engine = None


def _get_ocr():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


@dataclass
class PageText:
    """Text extracted from a single PDF page, with provenance metadata."""

    doc_id: str
    filename: str
    page_number: int      # 1-based, matches what a human sees in a reader
    text: str
    source_type: str      # "native" (PDF text layer) or "ocr" (scanned)
    lang: str


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
_WS = re.compile(r"[ \t]+")
_MULTINL = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise raw extracted text into clean, readable passages."""
    text = text.replace("\u00ad", "")          # remove soft hyphens
    text = re.sub(r"-\n(?=\w)", "", text)       # join words split across lines
    text = text.replace("\r", "\n")
    lines = [_WS.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTINL.sub("\n\n", text)           # collapse blank-line runs
    return text.strip()


# ---------------------------------------------------------------------------
# OCR for scanned pages
# ---------------------------------------------------------------------------
def _ocr_page(page: "fitz.Page") -> str:
    """Render a page to an image and read it with OCR."""
    import numpy as np
    from PIL import Image

    engine = _get_ocr()
    pix = page.get_pixmap(dpi=config.OCR_DPI)
    img = np.array(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
    result, _ = engine(img)
    if not result:
        return ""
    # RapidOCR returns [ [box, text, score], ... ] in reading order
    return "\n".join(line[1] for line in result)


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------
def _detect_lang(text: str) -> str:
    try:
        from langdetect import detect

        sample = text[:3000].strip()
        if len(sample) < 20:
            return "unknown"
        return detect(sample)
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Header / footer removal
# ---------------------------------------------------------------------------
_DIGITS = re.compile(r"\d{1,4}")


def _norm_hf(line: str) -> str:
    """Normalise a candidate header/footer line (page numbers -> '#')."""
    return _DIGITS.sub("#", line.strip().lower())


def _remove_headers_footers(pages: List[PageText]) -> None:
    """Detect the first/last lines that repeat across many pages and drop them.

    Running heads and page-number footers add noise to every chunk, so we
    remove lines that appear (after normalising digits) on >30% of pages.
    """
    if len(pages) < 6:
        return

    firsts: Counter = Counter()
    lasts: Counter = Counter()
    for p in pages:
        lines = [ln for ln in p.text.split("\n") if ln.strip()]
        if not lines:
            continue
        firsts[_norm_hf(lines[0])] += 1
        lasts[_norm_hf(lines[-1])] += 1

    threshold = max(3, int(0.30 * len(pages)))
    bad = {k for k, v in firsts.items() if v >= threshold and k}
    bad |= {k for k, v in lasts.items() if v >= threshold and k}
    if not bad:
        return

    for p in pages:
        kept = [ln for ln in p.text.split("\n") if _norm_hf(ln) not in bad]
        p.text = "\n".join(kept).strip()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def extract_document(pdf_path: Path, max_pages: Optional[int] = None) -> List[PageText]:
    """Extract clean, per-page text (with OCR fallback) from one PDF."""
    doc_id = pdf_path.stem
    pages: List[PageText] = []

    with fitz.open(pdf_path) as doc:
        n = doc.page_count if max_pages is None else min(max_pages, doc.page_count)
        for i in range(n):
            page = doc[i]
            raw = page.get_text("text") or ""
            source = "native"

            # Very little native text usually means a scanned / image page.
            if config.OCR_ENABLED and len(raw.strip()) < config.OCR_MIN_CHARS:
                try:
                    ocr_text = _ocr_page(page)
                    if len(ocr_text.strip()) > len(raw.strip()):
                        raw, source = ocr_text, "ocr"
                except Exception:
                    pass  # keep whatever native text we had

            text = clean_text(raw)
            if not text:
                continue
            pages.append(
                PageText(
                    doc_id=doc_id,
                    filename=pdf_path.name,
                    page_number=i + 1,
                    text=text,
                    source_type=source,
                    lang="",
                )
            )

    _remove_headers_footers(pages)

    lang = _detect_lang(" ".join(p.text for p in pages[:5]))
    for p in pages:
        p.lang = lang

    # Some pages may be empty after header/footer stripping.
    return [p for p in pages if p.text.strip()]

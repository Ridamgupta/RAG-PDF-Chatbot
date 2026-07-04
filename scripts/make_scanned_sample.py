"""
(Optional) Create an image-only "scanned" PDF to demonstrate the OCR path.

Most academic PDFs have a native text layer, so the OCR code never triggers.
This helper rasterises the first few pages of an existing PDF into an
image-only PDF (no text layer). When you index it, the pipeline detects there
is no extractable text and runs OCR - proving the scanned-page support works.

Run (after downloading PDFs):
    python scripts/make_scanned_sample.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fitz  # noqa: E402  (PyMuPDF)

import config  # noqa: E402

NUM_PAGES = 8   # how many pages to turn into a scanned sample


def main() -> None:
    pdfs = sorted(config.PDF_DIR.glob("*.pdf"))
    pdfs = [p for p in pdfs if not p.name.startswith("scanned_")]
    if not pdfs:
        print("No source PDFs found. Run scripts/1_download_pdfs.py first.")
        return

    src = pdfs[0]
    out = config.PDF_DIR / f"scanned_sample_{src.stem}.pdf"

    with fitz.open(src) as doc:
        new = fitz.open()
        n = min(NUM_PAGES, doc.page_count)
        for i in range(n):
            pix = doc[i].get_pixmap(dpi=150)          # render page -> image
            page = new.new_page(width=pix.width, height=pix.height)
            page.insert_image(page.rect, stream=pix.tobytes("png"))  # image only
        new.save(out)
        new.close()

    print(f"Created image-only (scanned) sample: {out.name} ({n} pages).")
    print("Re-run scripts/2_build_index.py to see the OCR path handle it.")


if __name__ == "__main__":
    main()

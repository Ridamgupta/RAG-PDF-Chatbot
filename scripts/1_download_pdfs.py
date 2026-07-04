"""
Downloads the PDF knowledge base (Challenge 1 needs >=10 PDFs, each >=200 pages).

We use a coherent, genuinely FREE / openly-licensed corpus of classic
Machine-Learning & AI textbooks. A themed corpus makes the live demo far more
impressive - you can ask real questions like "What is the bias-variance
tradeoff?" and get grounded, cited answers.

Each download is verified: we open the PDF and check it really has >=200
pages, so you know the corpus meets the requirement before indexing.

Run:  python scripts/1_download_pdfs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

import config  # noqa: E402

# (output filename, url)  - all free to download for personal/educational use.
BOOKS = [
    ("mathematics_for_machine_learning.pdf",
     "https://mml-book.github.io/book/mml-book.pdf"),
    ("reinforcement_learning_sutton_barto.pdf",
     "http://incompleteideas.net/book/RLbook2020.pdf"),
    ("understanding_machine_learning.pdf",
     "https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/"
     "understanding-machine-learning-theory-algorithms.pdf"),
    ("course_in_machine_learning.pdf",
     "http://ciml.info/dl/v0_99/ciml-v0_99-all.pdf"),
    ("information_theory_inference_mackay.pdf",
     "https://www.inference.org.uk/itprnn/book.pdf"),
    ("convex_optimization_boyd.pdf",
     "https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf"),
    ("foundations_of_data_science.pdf",
     "https://www.cs.cornell.edu/jeh/book.pdf"),
    ("speech_and_language_processing.pdf",
     "https://web.stanford.edu/~jurafsky/slp3/ed3book.pdf"),
    ("dive_into_deep_learning.pdf",
     "https://d2l.ai/d2l-en.pdf"),
    ("bishop_pattern_recognition_ml.pdf",
     "https://www.microsoft.com/en-us/research/uploads/prod/2006/01/"
     "Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf"),
    ("gaussian_processes_rasmussen_williams.pdf",
     "https://gaussianprocess.org/gpml/chapters/RW.pdf"),
    ("introduction_to_statistical_learning.pdf",
     "https://www.statlearning.com/s/ISLRSeventhPrinting.pdf"),
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def page_count(path: Path) -> int:
    try:
        import fitz

        with fitz.open(path) as doc:
            return doc.page_count
    except Exception:
        return -1


def download(name: str, url: str, dest_dir: Path) -> tuple[str, int]:
    dest = dest_dir / name

    # Skip if we already have a valid copy (reproducible re-runs).
    if dest.exists() and page_count(dest) >= 200:
        return ("cached", page_count(dest))

    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dest)
    except Exception as e:
        return (f"FAILED ({type(e).__name__}: {e})", -1)

    pages = page_count(dest)
    if pages < 0:
        dest.unlink(missing_ok=True)
        return ("FAILED (not a valid PDF)", -1)
    return ("downloaded", pages)


def main() -> None:
    print(f"Downloading {len(BOOKS)} PDFs into {config.PDF_DIR}\n")
    ok = 0
    ok_200 = 0
    for name, url in BOOKS:
        status, pages = download(name, url, config.PDF_DIR)
        size_mb = (config.PDF_DIR / name).stat().st_size / 1e6 if (config.PDF_DIR / name).exists() else 0
        flag = "OK " if pages >= 200 else ("!! " if pages >= 0 else "XX ")
        print(f"  {flag}{name:<48} {status:<14} pages={pages:<5} {size_mb:6.1f} MB")
        if status in ("downloaded", "cached"):
            ok += 1
            if pages >= 200:
                ok_200 += 1

    print(f"\nDone. {ok} PDFs available, {ok_200} of them have >=200 pages.")
    if ok_200 < 10:
        print("WARNING: fewer than 10 PDFs with >=200 pages. Some URLs may have "
              "moved - re-run, or replace the failed entries in BOOKS.")


if __name__ == "__main__":
    main()

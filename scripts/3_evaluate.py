"""
Step 8: EVALUATION & MONITORING.

Reports the metrics the challenge asks for:
  * Latency p50 / p95 (target: 2-5 s end to end)
  * Recall@k and MRR (did we retrieve the right document?)
  * Citation accuracy (did the answer cite the expected source?)

The evaluation set lives in eval/eval_questions.json. Each entry has a
question and the filename (or a substring of it) we expect the answer to come
from.

Run:  python scripts/3_evaluate.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.rag import RAGPipeline  # noqa: E402

EVAL_PATH = config.ROOT / "eval" / "eval_questions.json"


def _hits(chunks, expected: str) -> bool:
    exp = expected.lower()
    return any(exp in c["filename"].lower() for c in chunks)


def _first_rank(chunks, expected: str) -> int:
    exp = expected.lower()
    for i, c in enumerate(chunks, start=1):
        if exp in c["filename"].lower():
            return i
    return 0


def main() -> None:
    if not EVAL_PATH.exists():
        print(f"Missing eval set: {EVAL_PATH}")
        return

    questions = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(questions)} eval questions. Loading pipeline...\n")
    rag = RAGPipeline()

    latencies, recalls, rr, citation_ok = [], [], [], []

    for q in questions:
        question = q["question"]
        expected = q.get("expected_doc", "")

        t0 = time.perf_counter()
        result = rag.answer(question)
        latencies.append(time.perf_counter() - t0)

        chunks = result["chunks"]
        recalls.append(1.0 if _hits(chunks, expected) else 0.0)
        rank = _first_rank(chunks, expected)
        rr.append(1.0 / rank if rank else 0.0)

        cited = expected.lower() in result["answer"].lower() or any(
            expected.lower() in s["filename"].lower() for s in result["sources"]
        )
        citation_ok.append(1.0 if cited else 0.0)

        mark = "OK" if recalls[-1] else "  "
        print(f"  [{mark}] {latencies[-1]:4.2f}s  {question[:60]}")

    n = len(questions)
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(n - 1, int(0.95 * n))]

    print("\n================ RESULTS ================")
    print(f"Questions            : {n}")
    print(f"Latency  p50 / p95   : {statistics.median(latencies):.2f}s / {p95:.2f}s")
    print(f"Latency  min / max   : {min(latencies):.2f}s / {max(latencies):.2f}s")
    print(f"Recall@{config.RERANK_TOP_N}            : {sum(recalls) / n:.2%}")
    print(f"MRR                  : {sum(rr) / n:.3f}")
    print(f"Citation accuracy    : {sum(citation_ok) / n:.2%}")
    print("=========================================")


if __name__ == "__main__":
    main()

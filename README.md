# 📚 RAG PDF Chatbot

> Ask natural-language questions over a library of large PDFs and get fast,
> accurate answers **with page-level citations** — using a **100% free,
> open-source, locally-run** stack.

This project is a solution to **Challenge 1: RAG Chatbot** — a
Retrieval-Augmented Generation system over a corpus of **12 Machine-Learning
textbooks** (every one ≥ 200 pages, ~6,000 pages total).

---

## 🧠 What is RAG? (30-second explanation for the demo)

A normal chatbot answers from memory and often makes things up
("hallucinates"). **RAG** fixes this in two steps:

1. **Retrieve** — find the few paragraphs in our PDFs most relevant to the
   question (like a super-smart Ctrl-F).
2. **Generate** — hand *only those paragraphs* to a language model and ask it
   to write the answer **and cite where each fact came from**.

So every answer is grounded in the actual documents, and you can click through
to the exact page.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Ingestion["① One-time Ingestion (offline)"]
        A[PDFs] --> B[Extract text<br/>PyMuPDF]
        B --> C{Scanned<br/>page?}
        C -- yes --> D[OCR<br/>RapidOCR]
        C -- no --> E[Clean &<br/>remove headers]
        D --> E
        E --> F[Chunk<br/>~400 tokens]
        F --> G[Embed<br/>BGE-small]
        G --> H[(FAISS<br/>HNSW index)]
    end

    subgraph Query["② Live Query (2–5 s)"]
        Q[User question] --> QE[Embed query]
        QE --> S[ANN search<br/>top-20]
        H --> S
        S --> R[Rerank<br/>cross-encoder<br/>top-5]
        R --> L[LLM answer<br/>Qwen2.5-1.5B]
        L --> ANS[Answer +<br/>citations]
    end
```

---

## ✅ How it meets the challenge requirements

| Requirement | How it's done |
|---|---|
| ≥10 PDFs, each ≥200 pages | 12 free ML textbooks, auto-downloaded & page-count verified |
| Native text extraction | PyMuPDF |
| OCR for scanned pages | RapidOCR (auto-triggers on image-only pages) |
| Clean / remove headers-footers / language detect | `src/ingest.py` |
| Chunking 500–1000 tok + overlap | Token-based, 400 tok + 20% overlap (fits embedder's 512 limit) |
| Metadata per chunk | doc id, filename, **page range**, token count |
| **Free** embedding model | `BAAI/bge-small-en-v1.5` (Hugging Face) |
| **Free** vector DB | FAISS (HNSW ANN index) |
| Top-K retrieval + scores | `src/vector_store.py` |
| Reranking | Cross-encoder `ms-marco-MiniLM-L-6-v2` |
| Generation with provenance | Local `Qwen2.5-1.5B-Instruct`, cites `[file p.N]` |
| Latency 2–5 s | Per-stage timing shown in UI; GPU generation |
| Evaluation (p95, R@k, MRR, citations) | `scripts/3_evaluate.py` |
| Explainability | Every answer shows sources + the retrieved chunks |
| Reproducibility | Deterministic chunking + greedy decoding |

---

## 📊 Measured results (on an RTX 4050 laptop GPU)

Corpus: **12 PDFs · 6,654 pages · 13,632 chunks** indexed in ~3 min.

| Metric | Value |
|---|---|
| Retrieval (embed + FAISS + rerank) | ~0.1 s per query |
| Answer generation (1.5B LLM) | ~3–5 s (streamed, so first words appear instantly) |
| **End-to-end latency (interactive)** | **~3–5 s** ✅ within target |
| Recall@5 | 83% |
| MRR | 0.49 |
| Citation / source accuracy | 83% |
| Pages read via OCR | 8 (auto-detected scanned/low-text pages) |

> Numbers from `scripts/3_evaluate.py`. Firing many questions back-to-back can
> warm up a laptop GPU and slow generation; spaced (interactive) queries stay in
> the 2–5 s band. Use `RAG_LLM=Qwen/Qwen2.5-0.5B-Instruct` for guaranteed ~2–3 s.

---

## 🧰 Tech stack (all free / open-source)

| Layer | Tool |
|---|---|
| PDF parsing | PyMuPDF |
| OCR | RapidOCR (ONNX, no system install) |
| Embeddings | sentence-transformers · `bge-small-en-v1.5` |
| Vector DB | FAISS (HNSW) |
| Reranker | sentence-transformers CrossEncoder |
| LLM | Hugging Face Transformers · `Qwen2.5-1.5B-Instruct` |
| UI | Streamlit |

No API keys. No paid services. Everything downloads once and runs on your machine.

---

## 🚀 Setup

**Requires:** Python 3.10+ (tested on 3.11).

```powershell
# 1. (Recommended) create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2a. GPU (NVIDIA) — install CUDA build of PyTorch FIRST for fast answers
pip install torch --index-url https://download.pytorch.org/whl/cu121

#     ...or 2b. CPU-only — skip the line above; plain torch is fine

# 3. Install everything else
pip install -r requirements.txt
```

> **CPU-only tip:** a 1.5B LLM is slow on CPU. Switch to a lighter model to
> keep answers snappy:
> `setx RAG_LLM google/flan-t5-base` (new terminal) — retrieval is unchanged.

> **Want guaranteed sub-5s answers?** Use the smaller LLM:
> `setx RAG_LLM Qwen/Qwen2.5-0.5B-Instruct` (new terminal). Slightly simpler
> answers, but ~2-3 s each even under rapid-fire questioning.

---

## ▶️ Run it (3 steps)

```powershell
# 1. Download the PDF corpus (verifies each has >=200 pages)
python scripts/1_download_pdfs.py

# 2. Build the vector index (extract -> OCR -> chunk -> embed -> FAISS)
python scripts/2_build_index.py

# 3. Launch the chat UI
python -m streamlit run app.py
```

Then open the browser tab Streamlit prints and start asking questions.

**Optional extras**
```powershell
python scripts/make_scanned_sample.py   # add an image-only PDF to prove OCR works
python scripts/3_evaluate.py            # print latency p95, Recall@k, MRR, citations
```

**Quick test run** (index only 60 pages/book to try things fast):
```powershell
$env:RAG_MAX_PAGES=60 ; python scripts/2_build_index.py
```

---

## 🎤 Demo talk-track (for presenting)

1. **Open the app.** Point at the sidebar: *"Everything here is free and
   local — these are the exact open-source models, and it's running on my
   laptop GPU."*
2. **Ask:** *"What is the bias-variance tradeoff?"*
3. When the answer appears: *"Notice the citation `[elements_of_statistical_learning p.X]`."*
4. **Expand "Retrieved context"**: *"These are the actual passages the model was
   given — this is the 'retrieval' half of RAG, and it's why the answer can't
   just make things up."*
5. **Point at the latency row**: *"End-to-end under ~3 seconds — embed, search,
   rerank, generate, all shown separately."*
6. **Ask a follow-up** the docs don't cover to show it says *"I could not find
   this in the documents"* instead of hallucinating.

---

## 📂 Project structure

```
rag_chatbot/
├── app.py                     # Streamlit chat UI (the demo)
├── config.py                  # all settings & model choices in one place
├── requirements.txt
├── scripts/
│   ├── 1_download_pdfs.py     # fetch + verify the >=200-page PDF corpus
│   ├── 2_build_index.py       # ingest -> chunk -> embed -> FAISS
│   ├── 3_evaluate.py          # latency / Recall@k / MRR / citation metrics
│   └── make_scanned_sample.py # optional: create a scanned PDF to demo OCR
├── src/
│   ├── ingest.py              # PDF text extraction + OCR + cleaning
│   ├── chunking.py            # page-aware token chunking
│   ├── embedder.py            # embedding model wrapper
│   ├── vector_store.py        # FAISS HNSW index + metadata
│   ├── reranker.py            # cross-encoder reranking
│   ├── llm.py                 # local LLM answer generation
│   └── rag.py                 # orchestrates the whole pipeline
├── eval/eval_questions.json   # evaluation set
└── data/                      # pdfs/ + index/ (created at runtime, git-ignored)
```

---

## 🔧 Tuning knobs (all in `config.py`)

| Setting | Effect |
|---|---|
| `LLM_MODEL` | Swap the answer model (quality vs. speed) |
| `TOP_K` / `RERANK_TOP_N` | More candidates = better recall, a bit slower |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | Passage granularity |
| `USE_RERANKER` | Turn reranking on/off |
| `MAX_PAGES_PER_DOC` | Limit pages for fast test runs |

---

## ❓ Troubleshooting

- **"No index found"** — run steps 1 and 2 above first.
- **A PDF failed to download** — a university URL may have moved; re-run the
  download script or replace that entry in `scripts/1_download_pdfs.py`. You
  only need 10 successful downloads.
- **Answers are slow on CPU** — set `RAG_LLM=google/flan-t5-base` (see setup).
- **First run is slow** — models download once from Hugging Face, then cache.

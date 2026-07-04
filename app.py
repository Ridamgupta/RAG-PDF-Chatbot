"""
Streamlit chat UI for the RAG PDF Chatbot (the live demo).

Shows everything worth demonstrating:
  * a chat interface,
  * the final answer with inline [filename p.PAGE] citations,
  * the exact source chunks that were retrieved (retrieval visualisation),
  * a per-stage latency breakdown (proving the 2-5 s target).

Run:  python -m streamlit run app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

import config
from src.rag import RAGPipeline

st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading models (embedder + reranker + LLM)...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline(use_reranker=True, load_llm=True)


def index_stats() -> dict:
    import json

    info_path = config.INDEX_DIR / "info.json"
    if info_path.exists():
        return json.loads(info_path.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# Sidebar - configuration + what makes this "open-source & local"
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    stats = index_stats()

    st.caption("**Everything runs locally & free / open-source.**")
    st.markdown(
        f"""
- **Embedding:** `{config.EMBEDDING_MODEL}`
- **Reranker:** `{config.RERANKER_MODEL}`
- **LLM:** `{config.LLM_MODEL}`
- **Vector DB:** FAISS (HNSW)
- **Device:** `{config.DEVICE.upper()}`
"""
    )
    if stats:
        st.metric("Indexed chunks", f"{stats.get('num_chunks', 0):,}")

    st.divider()
    top_k = st.slider("ANN candidates (top-k)", 5, 50, config.TOP_K, 5)
    top_n = st.slider("Chunks sent to LLM (top-n)", 1, 10, config.RERANK_TOP_N, 1)
    use_reranker = st.checkbox("Use cross-encoder reranker", value=True)
    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("📚 RAG PDF Chatbot")
st.caption(
    "Ask questions about a corpus of Machine-Learning textbooks. "
    "Answers are grounded in the PDFs with page-level citations."
)

# Guard: index must exist.
if not (config.INDEX_DIR / "faiss.index").exists():
    st.error(
        "No index found. Build it first:\n\n"
        "```\npython scripts/1_download_pdfs.py\npython scripts/2_build_index.py\n```"
    )
    st.stop()

rag = load_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_result(result: dict) -> None:
    """Show sources, retrieved chunks and latency for one answer."""
    sources = result["sources"]
    if sources:
        src_line = "  •  ".join(
            f"`{s['filename']}` p.{s['page_start']}"
            + (f"-{s['page_end']}" if s["page_end"] != s["page_start"] else "")
            for s in sources
        )
        st.markdown(f"**📎 Sources:** {src_line}")

    t = result["timings"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Retrieve", f"{t.get('retrieve_s', 0) * 1000:.0f} ms")
    c2.metric("Generate", f"{t.get('generate_s', 0):.2f} s")
    c3.metric("TOTAL", f"{t.get('total_s', 0):.2f} s")

    with st.expander(f"🔍 Retrieved context ({len(result['chunks'])} chunks)"):
        for i, c in enumerate(result["chunks"], 1):
            score = c.get("rerank_score", c.get("ann_score", 0.0))
            st.markdown(
                f"**{i}. `{c['filename']}` — page {c['page_start']}"
                + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
                + f"**  (score: {score:.3f})"
            )
            st.caption(c["text"][:600] + ("..." if len(c["text"]) > 600 else ""))
            st.divider()


# Example questions to make the demo effortless.
with st.expander("💡 Example questions to try"):
    st.markdown(
        "- What is the bias-variance tradeoff?\n"
        "- Explain how gradient descent works.\n"
        "- What is a Markov decision process?\n"
        "- Define entropy in information theory.\n"
        "- How does a convolutional neural network work?"
    )

# Replay chat history (including sources / latency for each answer).
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("result"):
            render_result(msg["result"])


# Chat input.
if prompt := st.chat_input("Ask a question about the documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        t0 = time.perf_counter()
        with st.spinner("Retrieving relevant passages..."):
            chunks = rag.retrieve(
                prompt, top_k=top_k, top_n=top_n, use_reranker=use_reranker
            )
        t1 = time.perf_counter()
        # Stream the answer token-by-token so it appears instantly.
        answer = st.write_stream(rag.llm.generate_stream(prompt, chunks))
        t2 = time.perf_counter()
        result = {
            "answer": answer,
            "sources": rag.collect_sources(chunks),
            "chunks": chunks,
            "timings": {
                "retrieve_s": round(t1 - t0, 3),
                "generate_s": round(t2 - t1, 3),
                "total_s": round(t2 - t0, 3),
            },
        }
        render_result(result)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "result": result}
    )

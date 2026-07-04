"""
Step 6 of the pipeline: GENERATION / ANSWERING (the "G" in RAG).

A small, local Hugging Face language model writes the final answer using ONLY
the retrieved chunks as context. The system prompt forces it to:
  * answer strictly from the provided context (reduces hallucination),
  * cite sources as [filename p.PAGE],
  * admit when the answer isn't in the documents.

Works with both instruction chat models (e.g. Qwen2.5-1.5B-Instruct) and
seq2seq models (e.g. google/flan-t5-base) - it auto-detects which kind it is.
"""
from __future__ import annotations

from typing import Any, Dict, List

import config

SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided context from PDF documents.\n"
    "Each context passage starts with a bracketed source tag like "
    "[filename p.PAGE].\n"
    "Rules:\n"
    "1. Base the answer strictly on the context. If the context does not "
    "directly answer the question (even if it covers a related topic), reply "
    'exactly: "I could not find this in the documents."\n'
    "2. After each claim, add its source tag, e.g. ... is X [filename p.PAGE].\n"
    "3. Answer in 2-5 sentences or a short list. Be factual; never invent "
    "information."
)


def build_context(chunks: List[Dict[str, Any]], max_chars: int = config.MAX_CONTEXT_CHARS) -> str:
    """Concatenate retrieved chunks into a labelled context block."""
    parts: List[str] = []
    total = 0
    for c in chunks:
        if c["page_end"] != c["page_start"]:
            tag = f"[{c['filename']} p.{c['page_start']}-{c['page_end']}]"
        else:
            tag = f"[{c['filename']} p.{c['page_start']}]"
        block = f"{tag}\n{c['text']}"
        if total + len(block) > max_chars and parts:
            break
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts)


class LocalLLM:
    def __init__(self, model_name: str = config.LLM_MODEL, device: str = config.DEVICE):
        import torch
        from transformers import AutoConfig, AutoTokenizer

        self.device = device
        self.model_name = model_name

        cfg = AutoConfig.from_pretrained(model_name)
        self.is_seq2seq = bool(getattr(cfg, "is_encoder_decoder", False))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        loader = self._model_loader()
        self.model = loader.from_pretrained(model_name, dtype=dtype)

        self.model.to(device)
        self.model.eval()
        self.pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

    def _model_loader(self):
        if self.is_seq2seq:
            from transformers import AutoModelForSeq2SeqLM

            return AutoModelForSeq2SeqLM
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM

    def _build_inputs(self, query: str, context: str):
        if self.is_seq2seq:
            prompt = (
                f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\n"
                f"Question: {query}\nAnswer:"
            )
            return self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=1024
            ).to(self.device)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(text, return_tensors="pt").to(self.device)

    def generate(self, query: str, chunks: List[Dict[str, Any]]) -> str:
        import torch

        context = build_context(chunks)
        inputs = self._build_inputs(query, context)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=False,   # deterministic -> reproducible answers
                num_beams=1,
                pad_token_id=self.pad_id,
            )

        if self.is_seq2seq:
            return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        # For causal models, drop the prompt tokens and keep only the new ones.
        generated = out[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_stream(self, query: str, chunks: List[Dict[str, Any]]):
        """Yield the answer token-by-token (used for a responsive live demo)."""
        from threading import Thread

        from transformers import TextIteratorStreamer

        context = build_context(chunks)
        inputs = self._build_inputs(query, context)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=not self.is_seq2seq,
            skip_special_tokens=True,
        )
        kwargs = dict(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.pad_id,
            streamer=streamer,
        )
        thread = Thread(target=self.model.generate, kwargs=kwargs)
        thread.start()
        for piece in streamer:
            yield piece
        thread.join()

    def warmup(self) -> None:
        """Run one tiny generation so the first real query isn't slowed by
        CUDA kernel compilation."""
        import torch

        try:
            inputs = self._build_inputs("hello", "warmup context")
            with torch.no_grad():
                self.model.generate(
                    **inputs, max_new_tokens=2, do_sample=False,
                    pad_token_id=self.pad_id,
                )
        except Exception:
            pass

"""
Step 3 of the pipeline: EMBEDDING.

Wraps a free Hugging Face sentence-transformer. It converts text into
normalised vectors so that semantically similar text ends up close together
in vector space. We normalise the vectors so that an inner-product search in
FAISS is equivalent to cosine similarity.
"""
from __future__ import annotations

from typing import List

import numpy as np

import config


class Embedder:
    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL,
        device: str = config.DEVICE,
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        # Method was renamed across sentence-transformers versions.
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = self.model.get_embedding_dimension()
        else:
            self.dim = self.model.get_sentence_embedding_dimension()

    def embed_passages(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Embed document chunks (used when building the index)."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a user question (BGE models want a short instruction prefix)."""
        q = config.QUERY_PREFIX + query
        return self.model.encode(
            [q], convert_to_numpy=True, normalize_embeddings=True
        )[0]

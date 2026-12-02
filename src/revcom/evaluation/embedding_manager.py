
"""Sentence-BERT embedding manager for RevCom evaluation.

Uses the exact model specified in the paper:
    sentence-transformers/stsb-roberta-large

Features:
- CPU inference
- Small-batch encoding
- In-memory embedding cache
- Duplicate-text elimination
- Cosine similarity calculation
"""

from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingManager:

    MODEL_NAME = "stsb-roberta-large"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "cpu",
        batch_size: int = 2,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        self.model = None
        self.embedding_cache = {}

    def load_model(self):
        """Load Sentence-BERT only when first required."""

        if self.model is None:
            print(f"Loading Sentence-BERT model: {self.model_name}")
            print(f"Execution device: {self.device}")

            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )

            print("Sentence-BERT model loaded successfully.")

        return self.model

    def encode_texts(
        self,
        texts: Iterable[str],
    ) -> np.ndarray:
        """Encode texts and reuse previously cached embeddings."""

        texts = [
            "" if text is None else str(text)
            for text in texts
        ]

        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        unique_missing = list(dict.fromkeys(
            text for text in texts
            if text not in self.embedding_cache
        ))

        if unique_missing:

            model = self.load_model()

            embeddings = model.encode(
                unique_missing,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )

            embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            )

            for text, embedding in zip(
                unique_missing,
                embeddings,
            ):
                self.embedding_cache[text] = embedding

        return np.stack([
            self.embedding_cache[text]
            for text in texts
        ]).astype(np.float32, copy=False)

    @staticmethod
    def cosine_similarity(
        embedding_a: np.ndarray,
        embedding_b: np.ndarray,
    ) -> float:
        """Calculate cosine similarity between two embeddings."""

        embedding_a = np.asarray(
            embedding_a,
            dtype=np.float32,
        )

        embedding_b = np.asarray(
            embedding_b,
            dtype=np.float32,
        )

        if embedding_a.shape != embedding_b.shape:
            raise ValueError(
                "Embedding dimensions do not match."
            )

        norm_a = np.linalg.norm(embedding_a)
        norm_b = np.linalg.norm(embedding_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = np.dot(
            embedding_a,
            embedding_b,
        ) / (norm_a * norm_b)

        return float(similarity)

    def similarity(
        self,
        text_a: str,
        text_b: str,
    ) -> float:
        """Calculate semantic similarity between two texts."""

        embeddings = self.encode_texts([
            text_a,
            text_b,
        ])

        return self.cosine_similarity(
            embeddings[0],
            embeddings[1],
        )

    def cache_info(self) -> dict:
        """Return embedding cache statistics."""

        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "cached_embeddings": len(self.embedding_cache),
            "model_loaded": self.model is not None,
        }

    def clear_cache(self):
        """Clear cached embeddings."""

        self.embedding_cache.clear()

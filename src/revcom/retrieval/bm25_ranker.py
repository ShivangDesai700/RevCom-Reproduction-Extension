
"""BM25Okapi-compatible implementation using NumPy and the standard library."""

import math
from collections import Counter
from typing import Sequence

import numpy as np


class BM25Ranker:
    def __init__(
        self,
        documents: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ):
        if not documents:
            raise ValueError("BM25 requires at least one document.")
        if k1 < 0 or not 0 <= b <= 1 or epsilon < 0:
            raise ValueError("Invalid BM25 parameters.")

        self.documents = [list(doc) for doc in documents]
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.doc_count = len(self.documents)
        self.doc_lengths = np.array(
            [len(doc) for doc in self.documents], dtype=np.float64
        )
        self.avg_doc_length = float(self.doc_lengths.mean())
        self.term_frequencies = [Counter(doc) for doc in self.documents]

        document_frequency = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())

        # BM25Okapi computes IDF from document frequency.
        raw_idf = {
            term: math.log(
                self.doc_count - frequency + 0.5
            ) - math.log(frequency + 0.5)
            for term, frequency in document_frequency.items()
        }

        average_idf = (
            sum(raw_idf.values()) / len(raw_idf) if raw_idf else 0.0
        )

        self.idf = {
            term: (
                epsilon * average_idf if value < 0 else value
            )
            for term, value in raw_idf.items()
        }

    def score(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.doc_count, dtype=np.float64)

        if not query_tokens:
            return scores

        for index, frequencies in enumerate(self.term_frequencies):
            length = self.doc_lengths[index]

            for term in query_tokens:
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue

                norm = self.k1 * (
                    1.0 - self.b
                    + self.b * length / self.avg_doc_length
                    if self.avg_doc_length > 0
                    else 1.0
                )

                scores[index] += self.idf.get(term, 0.0) * (
                    frequency * (self.k1 + 1.0)
                    / (frequency + norm)
                )

        return scores

    def top_k(self, query_tokens: Sequence[str], k: int = 10) -> list[tuple[int, float]]:
        if k < 1:
            raise ValueError("k must be at least 1.")

        scores = self.score(query_tokens)
        indices = np.arange(self.doc_count)
        ranked = np.lexsort((indices, -scores))[:k]

        return [(int(i), float(scores[i])) for i in ranked]

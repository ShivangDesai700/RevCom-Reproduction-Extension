
"""Structured BM25 ranking and patch-based reranking for RevCom."""

from difflib import SequenceMatcher
from typing import Any, Sequence

import numpy as np

from src.revcom.retrieval.bm25_ranker import BM25Ranker
from src.revcom.retrieval.tokenization import (
    process_patch,
    process_path,
    tokenize,
)

PATCH_WEIGHT = 0.5
PATH_WEIGHT = 0.3
IMPORT_WEIGHT = 0.2
CANDIDATE_POOL_SIZE = 10


def prepare_field(values, field: str) -> list[list[str]]:
    """Preprocess and tokenize a structured retrieval field."""
    prepared = []

    for value in values:
        if field == "patch":
            text = process_patch(value)
        elif field == "path":
            text = process_path(value)
        elif field == "import_tokens":
            text = "" if value is None else str(value)
        else:
            raise ValueError(f"Unsupported field: {field}")

        prepared.append(tokenize(text))

    return prepared


def combine_scores(
    patch_scores: np.ndarray,
    path_scores: np.ndarray,
    import_scores: np.ndarray,
) -> np.ndarray:
    """Combine raw BM25 scores using the reference weights."""
    if not (
        patch_scores.shape == path_scores.shape == import_scores.shape
    ):
        raise ValueError("All field-score arrays must have the same shape.")

    return (
        PATCH_WEIGHT * patch_scores
        + PATH_WEIGHT * path_scores
        + IMPORT_WEIGHT * import_scores
    )


def rerank_candidates(
    query_patch: str,
    candidate_indices: list[int],
    candidate_patches: Sequence[str],
) -> list[tuple[int, float]]:
    """Rerank BM25 candidates by SequenceMatcher patch similarity."""
    scored = []

    for index in candidate_indices:
        similarity = SequenceMatcher(
            None, query_patch, candidate_patches[index]
        ).ratio()

        scored.append((index, similarity))

    # Preserve the existing stable descending sort.
    scored.sort(key=lambda item: item[1], reverse=True)

    return scored


def rank_query(
    query: dict[str, Any],
    corpus: list[dict[str, Any]],
    patch_index: BM25Ranker,
    path_index: BM25Ranker,
    import_index: BM25Ranker,
    top_k: int = 10,
    candidate_patches: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve using structured BM25 and rerank using patch similarity.

    Diagnostic fields expose individual BM25 contributions without
    changing candidate selection or reranking.
    """

    if not corpus:
        raise ValueError("Corpus cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if len(patch_index.documents) != len(corpus):
        raise ValueError("Patch index size does not match corpus size.")

    if len(path_index.documents) != len(corpus):
        raise ValueError("Path index size does not match corpus size.")

    if len(import_index.documents) != len(corpus):
        raise ValueError("Import index size does not match corpus size.")

    if candidate_patches is None:
        candidate_patches = [
            process_patch(row.get("patch", ""))
            for row in corpus
        ]
    elif len(candidate_patches) != len(corpus):
        raise ValueError("Preprocessed patch count does not match corpus.")

    # Process query fields exactly as before.
    query_patch = process_patch(query.get("patch", ""))
    query_path = process_path(query.get("path", ""))

    query_imports = (
        "" if query.get("import_tokens") is None
        else str(query.get("import_tokens"))
    )

    # Calculate individual BM25 scores.
    patch_scores = patch_index.score(tokenize(query_patch))
    path_scores = path_index.score(tokenize(query_path))
    import_scores = import_index.score(tokenize(query_imports))

    # Existing weighted combination.
    combined = combine_scores(
        patch_scores,
        path_scores,
        import_scores,
    )

    # Preserve the original candidate-selection operation.
    candidate_indices = (
        np.argsort(combined)[::-1][:CANDIDATE_POOL_SIZE].tolist()
    )

    # Preserve the original SequenceMatcher reranking.
    reranked = rerank_candidates(
        query_patch,
        candidate_indices,
        candidate_patches,
    )

    results = []

    for rank, (index, patch_similarity) in enumerate(
        reranked[:top_k], start=1
    ):
        candidate = corpus[index]
        combined_score = float(combined[index])

        results.append({
            # Existing output fields: retained for evaluator compatibility.
            "rank": rank,
            "candidate_id": str(candidate["id"]),
            "candidate_project": str(candidate["project_name"]),
            "recommended_comment": str(candidate.get("msg", "")),
            "bm25_score": combined_score,
            "patch_similarity": float(patch_similarity),

            # New diagnostic fields.
            "patch_bm25_score": float(patch_scores[index]),
            "path_bm25_score": float(path_scores[index]),
            "import_bm25_score": float(import_scores[index]),
            "combined_bm25_score": combined_score,
            "candidate_patch": str(candidate.get("patch", "")),
        })

    return results

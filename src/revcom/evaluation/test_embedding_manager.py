
"""Synthetic tests for the RevCom embedding manager."""

import numpy as np

from src.revcom.evaluation.embedding_manager import (
    EmbeddingManager,
)


def run_tests():

    print("=" * 60)
    print("EMBEDDING MANAGER VALIDATION")
    print("=" * 60)

    # Test 1: Identical vectors
    vector_a = np.array([1.0, 0.0, 0.0])
    vector_b = np.array([1.0, 0.0, 0.0])

    score = EmbeddingManager.cosine_similarity(
        vector_a,
        vector_b,
    )

    assert abs(score - 1.0) < 1e-6

    print("Test 1 PASS: Identical vectors produce similarity 1.")

    # Test 2: Orthogonal vectors
    vector_a = np.array([1.0, 0.0, 0.0])
    vector_b = np.array([0.0, 1.0, 0.0])

    score = EmbeddingManager.cosine_similarity(
        vector_a,
        vector_b,
    )

    assert abs(score) < 1e-6

    print("Test 2 PASS: Orthogonal vectors produce similarity 0.")

    # Test 3: Opposite vectors
    vector_a = np.array([1.0, 0.0, 0.0])
    vector_b = np.array([-1.0, 0.0, 0.0])

    score = EmbeddingManager.cosine_similarity(
        vector_a,
        vector_b,
    )

    assert abs(score + 1.0) < 1e-6

    print("Test 3 PASS: Opposite vectors produce similarity -1.")

    # Test 4: Embedding cache
    manager = EmbeddingManager()

    manager.embedding_cache["first"] = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32,
    )

    manager.embedding_cache["second"] = np.array(
        [0.0, 1.0, 0.0],
        dtype=np.float32,
    )

    embeddings = manager.encode_texts([
        "first",
        "second",
        "first",
    ])

    assert embeddings.shape == (3, 3)
    assert len(manager.embedding_cache) == 2

    print("Test 4 PASS: Cached embeddings are reused.")

    # Test 5: Cache clearing
    manager.clear_cache()

    assert len(manager.embedding_cache) == 0

    print("Test 5 PASS: Embedding cache clears correctly.")

    # Test 6: Dimension validation
    try:
        EmbeddingManager.cosine_similarity(
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
        )
    except ValueError:
        print("Test 6 PASS: Dimension mismatch detected.")
    else:
        raise AssertionError(
            "Dimension mismatch was not detected."
        )

    print()
    print("=" * 60)
    print("ALL EMBEDDING MANAGER TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()


"""Synthetic tests for RevCom structured retrieval and diagnostics."""

import numpy as np

from difflib import SequenceMatcher

from src.revcom.retrieval.tokenization import (
    process_patch,
    process_path,
    tokenize,
)

from src.revcom.retrieval.bm25_ranker import BM25Ranker

from src.revcom.retrieval.structured_ranker import (
    PATCH_WEIGHT,
    PATH_WEIGHT,
    IMPORT_WEIGHT,
    CANDIDATE_POOL_SIZE,
    combine_scores,
    prepare_field,
    rank_query,
)


def build_test_data():
    """Create a small synthetic corpus."""

    corpus = [
        {
            "id": "101",
            "project_name": "demo",
            "patch": "fix authentication token validation",
            "path": "src/auth.py",
            "import_tokens": "auth token security",
            "msg": "Validate authentication tokens",
        },
        {
            "id": "102",
            "project_name": "demo",
            "patch": "update database connection settings",
            "path": "src/database.py",
            "import_tokens": "database connection",
            "msg": "Update database connection settings",
        },
        {
            "id": "103",
            "project_name": "demo",
            "patch": "fix authentication token expiration",
            "path": "src/auth.py",
            "import_tokens": "auth token security",
            "msg": "Handle token expiration",
        },
    ]

    return corpus


def build_indexes(corpus):
    """Build the three structured BM25 indexes."""

    patch_docs = prepare_field(
        [row["patch"] for row in corpus],
        "patch",
    )

    path_docs = prepare_field(
        [row["path"] for row in corpus],
        "path",
    )

    import_docs = prepare_field(
        [row["import_tokens"] for row in corpus],
        "import_tokens",
    )

    return (
        BM25Ranker(patch_docs),
        BM25Ranker(path_docs),
        BM25Ranker(import_docs),
    )


def original_reference_ranking(
    query,
    corpus,
    patch_index,
    path_index,
    import_index,
    candidate_patches,
):
    """
    Reproduce the previous ranking procedure independently.

    This is used to verify that adding diagnostics does not change
    candidate selection or reranking.
    """

    query_patch = process_patch(query.get("patch", ""))
    query_path = process_path(query.get("path", ""))

    query_imports = (
        ""
        if query.get("import_tokens") is None
        else str(query.get("import_tokens"))
    )

    patch_scores = patch_index.score(tokenize(query_patch))
    path_scores = path_index.score(tokenize(query_path))
    import_scores = import_index.score(tokenize(query_imports))

    combined = (
        PATCH_WEIGHT * patch_scores
        + PATH_WEIGHT * path_scores
        + IMPORT_WEIGHT * import_scores
    )

    candidate_indices = (
        np.argsort(combined)[::-1][:CANDIDATE_POOL_SIZE].tolist()
    )

    scored = []

    for index in candidate_indices:
        similarity = SequenceMatcher(
            None,
            query_patch,
            candidate_patches[index],
        ).ratio()

        scored.append((index, similarity))

    scored.sort(key=lambda item: item[1], reverse=True)

    return [
        {
            "candidate_id": str(corpus[index]["id"]),
            "bm25_score": float(combined[index]),
            "patch_similarity": float(similarity),
        }
        for index, similarity in scored
    ]


def test_weighted_score_combination():
    """Verify the weighted BM25 formula."""

    patch_scores = np.array([10.0, 20.0, 30.0])
    path_scores = np.array([5.0, 10.0, 15.0])
    import_scores = np.array([2.0, 4.0, 6.0])

    combined = combine_scores(
        patch_scores,
        path_scores,
        import_scores,
    )

    expected = (
        0.5 * patch_scores
        + 0.3 * path_scores
        + 0.2 * import_scores
    )

    assert np.allclose(combined, expected)

    print("Weighted BM25 combination test: PASS")


def test_diagnostic_fields():
    """Verify all diagnostic fields are returned."""

    corpus = build_test_data()

    patch_index, path_index, import_index = build_indexes(corpus)

    query = {
        "id": "201",
        "project_name": "demo",
        "patch": "fix authentication token validation",
        "path": "src/auth.py",
        "import_tokens": "auth token security",
    }

    results = rank_query(
        query=query,
        corpus=corpus,
        patch_index=patch_index,
        path_index=path_index,
        import_index=import_index,
        top_k=3,
    )

    required_fields = [
        "rank",
        "candidate_id",
        "candidate_project",
        "recommended_comment",
        "bm25_score",
        "patch_similarity",
        "patch_bm25_score",
        "path_bm25_score",
        "import_bm25_score",
        "combined_bm25_score",
        "candidate_patch",
    ]

    assert len(results) == 3

    for result in results:
        for field in required_fields:
            assert field in result, f"Missing field: {field}"

        expected_combined = (
            PATCH_WEIGHT * result["patch_bm25_score"]
            + PATH_WEIGHT * result["path_bm25_score"]
            + IMPORT_WEIGHT * result["import_bm25_score"]
        )

        assert np.isclose(
            result["combined_bm25_score"],
            expected_combined,
        )

        assert result["bm25_score"] == result["combined_bm25_score"]

    print("Diagnostic fields test: PASS")


def test_original_ranking_unchanged():
    """Verify diagnostic output preserves the original ranking."""

    corpus = build_test_data()

    patch_index, path_index, import_index = build_indexes(corpus)

    query = {
        "id": "201",
        "project_name": "demo",
        "patch": "fix authentication token validation",
        "path": "src/auth.py",
        "import_tokens": "auth token security",
    }

    candidate_patches = [
        process_patch(row["patch"])
        for row in corpus
    ]

    original_results = original_reference_ranking(
        query=query,
        corpus=corpus,
        patch_index=patch_index,
        path_index=path_index,
        import_index=import_index,
        candidate_patches=candidate_patches,
    )

    diagnostic_results = rank_query(
        query=query,
        corpus=corpus,
        patch_index=patch_index,
        path_index=path_index,
        import_index=import_index,
        top_k=3,
        candidate_patches=candidate_patches,
    )

    original_ids = [
        result["candidate_id"]
        for result in original_results
    ]

    diagnostic_ids = [
        result["candidate_id"]
        for result in diagnostic_results
    ]

    assert original_ids == diagnostic_ids

    for original, diagnostic in zip(
        original_results,
        diagnostic_results,
    ):
        assert original["bm25_score"] == diagnostic["bm25_score"]

        assert (
            original["patch_similarity"]
            == diagnostic["patch_similarity"]
        )

    print("Original ranking equivalence test: PASS")


def test_preprocessed_patch_reuse():
    """Verify preprocessed patch reuse preserves ranking."""

    corpus = build_test_data()

    patch_index, path_index, import_index = build_indexes(corpus)

    query = {
        "id": "201",
        "project_name": "demo",
        "patch": "fix authentication token validation",
        "path": "src/auth.py",
        "import_tokens": "auth token security",
    }

    normal_results = rank_query(
        query=query,
        corpus=corpus,
        patch_index=patch_index,
        path_index=path_index,
        import_index=import_index,
        top_k=3,
    )

    preprocessed_patches = [
        process_patch(row["patch"])
        for row in corpus
    ]

    reused_results = rank_query(
        query=query,
        corpus=corpus,
        patch_index=patch_index,
        path_index=path_index,
        import_index=import_index,
        top_k=3,
        candidate_patches=preprocessed_patches,
    )

    assert [
        item["candidate_id"] for item in normal_results
    ] == [
        item["candidate_id"] for item in reused_results
    ]

    assert [
        item["bm25_score"] for item in normal_results
    ] == [
        item["bm25_score"] for item in reused_results
    ]

    print("Preprocessed patch reuse test: PASS")


def test_empty_optional_fields():
    """Verify empty path and import fields are handled."""

    corpus = build_test_data()

    patch_index, path_index, import_index = build_indexes(corpus)

    query = {
        "id": "202",
        "project_name": "demo",
        "patch": "fix authentication",
        "path": "",
        "import_tokens": "",
    }

    results = rank_query(
        query=query,
        corpus=corpus,
        patch_index=patch_index,
        path_index=path_index,
        import_index=import_index,
        top_k=3,
    )

    assert len(results) == 3

    assert all(
        np.isfinite(result["combined_bm25_score"])
        for result in results
    )

    print("Empty optional fields test: PASS")


def test_rank_order_and_comments():
    """Verify rank sequence and recommendation fields."""

    corpus = build_test_data()

    patch_index, path_index, import_index = build_indexes(corpus)

    query = {
        "id": "203",
        "project_name": "demo",
        "patch": "fix authentication token",
        "path": "src/auth.py",
        "import_tokens": "auth token",
    }

    results = rank_query(
        query=query,
        corpus=corpus,
        patch_index=patch_index,
        path_index=path_index,
        import_index=import_index,
        top_k=3,
    )

    assert len(results) == 3

    assert [
        item["rank"] for item in results
    ] == [1, 2, 3]

    assert all(
        item["candidate_id"] in {"101", "102", "103"}
        for item in results
    )

    assert all(
        isinstance(item["recommended_comment"], str)
        for item in results
    )

    assert all(
        isinstance(item["candidate_patch"], str)
        for item in results
    )

    print("Rank order and comments test: PASS")


def main():
    print("=" * 60)
    print("REVCOM STRUCTURED RANKER TESTS")
    print("=" * 60)

    test_weighted_score_combination()
    test_diagnostic_fields()
    test_original_ranking_unchanged()
    test_preprocessed_patch_reuse()
    test_empty_optional_fields()
    test_rank_order_and_comments()

    print("=" * 60)
    print("ALL STRUCTURED RANKER TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

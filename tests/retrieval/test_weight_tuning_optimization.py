"""Equivalence tests for the execution-optimized weight-tuning path."""

from src.revcom.retrieval.structured_ranker import rank_query
from src.revcom.retrieval.run_weight_tuning import (
    EXPERIMENTS,
    build_project_index,
    calculate_field_scores,
    rank_with_configuration,
)


def test_optimized_raw_baseline_matches_original_rank_query():
    corpus = []
    for i in range(15):
        corpus.append({
            "id": str(1000 + i),
            "project_name": "synthetic-project",
            "patch": (
                f"@@ method_{i} @@\n"
                f"+ public int calculate_value_{i}(int input) {{\n"
                f"+   return input + {i};\n"
                f"+ }}"
            ),
            "path": f"src/module_{i % 3}/Calculator.java",
            "import_tokens": "java.util.List java.util.ArrayList",
            "msg": f"Update calculation behavior {i}",
        })

    query = {
        "id": "query-1",
        "project_name": "synthetic-project",
        "patch": (
            "@@ method_query @@\n"
            "+ public int calculate_value(int input) {\n"
            "+   return input + 4;\n"
            "+ }"
        ),
        "path": "src/module_1/Calculator.java",
        "import_tokens": "java.util.List java.util.ArrayList",
        "msg": "Update calculation",
    }

    index = build_project_index(corpus)
    field_scores = calculate_field_scores(query, index)

    optimized = rank_with_configuration(
        query,
        index,
        "baseline_raw",
        EXPERIMENTS["baseline_raw"],
        field_scores,
    )

    reference = rank_query(
        query=query,
        corpus=index["corpus"],
        patch_index=index["patch"],
        path_index=index["path"],
        import_index=index["imports"],
        top_k=10,
        candidate_patches=index["candidate_patches"],
    )

    assert [row["candidate_id"] for row in optimized] == [
        row["candidate_id"] for row in reference
    ]
    assert [row["bm25_score"] for row in optimized] == [
        row["bm25_score"] for row in reference
    ]
    assert [row["patch_similarity"] for row in optimized] == [
        row["patch_similarity"] for row in reference
    ]
    assert len(optimized) == 10

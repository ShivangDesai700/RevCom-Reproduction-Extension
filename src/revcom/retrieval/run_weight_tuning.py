
"""Reproducible RevCom weight-tuning experiment.

The original raw-BM25 baseline is retained as a control.
Alternative weight configurations use per-query min-max normalized
BM25 field scores so that the weights have a meaningful influence.

Supports both sampled validation and full-split execution. The full-split
mode evaluates every record in the selected corpus/query split; it is still
an implementation experiment and should not be described as an exact paper
reproduction unless all paper protocol details are independently verified.
"""

import argparse
import json
import logging
import time

from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from src.revcom.retrieval.data_loader import load_data
from src.revcom.retrieval.bm25_ranker import BM25Ranker
from src.revcom.retrieval.structured_ranker import (
    prepare_field,
    rank_query,
)
from src.revcom.retrieval.tokenization import (
    process_patch,
    process_path,
    tokenize,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = ROOT / "results" / "retrieval" / "weight_tuning"
LOG_DIR = ROOT / "experiments" / "logs"

RANDOM_SEED = 8

CORPUS_SAMPLE_PER_PROJECT = 200
QUERY_SAMPLE_PER_PROJECT = 25

CANDIDATE_POOL_SIZE = 10
TOP_K = 10

# Small batches bound temporary memory while sharing BM25 scores.
QUERY_BATCH_SIZE = 16
BASELINE_CHECK_QUERIES = 20

ORIGINAL_WEIGHTS = {
    "patch": 0.50,
    "path": 0.30,
    "imports": 0.20,
}

# First configuration is the original implementation.
EXPERIMENTS = {
    "baseline_raw": {
        "weights": ORIGINAL_WEIGHTS,
        "normalization": "none",
    },
    "normalized_baseline": {
        "weights": ORIGINAL_WEIGHTS,
        "normalization": "minmax",
    },
    "patch_focused": {
        "weights": {
            "patch": 0.70,
            "path": 0.20,
            "imports": 0.10,
        },
        "normalization": "minmax",
    },
    "balanced": {
        "weights": {
            "patch": 0.40,
            "path": 0.40,
            "imports": 0.20,
        },
        "normalization": "minmax",
    },
    "path_focused": {
        "weights": {
            "patch": 0.30,
            "path": 0.50,
            "imports": 0.20,
        },
        "normalization": "minmax",
    },
    "import_focused": {
        "weights": {
            "patch": 0.40,
            "path": 0.20,
            "imports": 0.40,
        },
        "normalization": "minmax",
    },
    "patch_dominant": {
        "weights": {
            "patch": 0.60,
            "path": 0.30,
            "imports": 0.10,
        },
        "normalization": "minmax",
    },
    "equal_weights": {
        "weights": {
            "patch": 0.333,
            "path": 0.333,
            "imports": 0.334,
        },
        "normalization": "minmax",
    },
}


# ============================================================
# 2. BASIC HELPERS
# ============================================================

def safe_text(value) -> str:
    """Convert missing values to empty strings."""
    if pd.isna(value):
        return ""
    return str(value)


def dataframe_to_records(df: pd.DataFrame) -> list[dict]:
    """Convert rows to dictionaries while preserving string IDs."""

    required = [
        "id",
        "project_name",
        "patch",
        "path",
        "import_tokens",
        "msg",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing)}"
        )

    records = []

    for row in df[required].to_dict(orient="records"):
        item = {
            key: safe_text(value)
            for key, value in row.items()
        }

        if not item["id"]:
            raise ValueError("A record has a missing ID.")

        records.append(item)

    return records


def configure_logging(timestamp: str, split: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = (
        LOG_DIR
        / f"weight_tuning_{split}_{timestamp}.log"
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                log_path,
                encoding="utf-8",
            ),
            logging.StreamHandler(),
        ],
        force=True,
    )

    return log_path


# ============================================================
# 3. REPRODUCIBLE SAMPLING
# ============================================================

def sample_by_project(
    df: pd.DataFrame,
    sample_size: int,
    label: str,
) -> pd.DataFrame:
    """Sample the same fixed number of records per project."""

    sampled_groups = []

    for project, group in sorted(
        df.groupby("project_name"),
        key=lambda item: str(item[0]),
    ):
        if len(group) < sample_size:
            raise ValueError(
                f"{label}: project '{project}' has only "
                f"{len(group)} records; {sample_size} required."
            )

        sampled = group.sample(
            n=sample_size,
            random_state=RANDOM_SEED,
        )

        sampled_groups.append(sampled)

        logging.info(
            "%s sample: %s = %d records",
            label,
            project,
            len(sampled),
        )

    if not sampled_groups:
        raise ValueError(f"No {label.lower()} records were sampled.")

    return pd.concat(
        sampled_groups,
        ignore_index=True,
    )


def save_sample_manifest(
    corpus: list[dict],
    queries: list[dict],
    timestamp: str,
    split: str,
) -> Path:
    """Save the exact IDs used in this experiment."""

    rows = []

    for record in corpus:
        rows.append({
            "record_type": "corpus",
            "id": record["id"],
            "project_name": record["project_name"],
        })

    for record in queries:
        rows.append({
            "record_type": "query",
            "id": record["id"],
            "project_name": record["project_name"],
        })

    path = (
        OUTPUT_DIR
        / f"sample_manifest_{split}_{timestamp}.csv"
    )

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    return path


# ============================================================
# 4. PROJECT-SPECIFIC BM25 INDEXES
# ============================================================

def build_project_index(project_corpus: list[dict]) -> dict:

    if not project_corpus:
        raise ValueError("Cannot index an empty project corpus.")

    patch_docs = prepare_field(
        [row["patch"] for row in project_corpus],
        "patch",
    )

    path_docs = prepare_field(
        [row["path"] for row in project_corpus],
        "path",
    )

    import_docs = prepare_field(
        [row["import_tokens"] for row in project_corpus],
        "import_tokens",
    )

    return {
        "corpus": project_corpus,
        "patch": BM25Ranker(patch_docs),
        "path": BM25Ranker(path_docs),
        "imports": BM25Ranker(import_docs),
        "candidate_patches": [
            process_patch(row["patch"])
            for row in project_corpus
        ],
    }


# ============================================================
# 5. SCORE NORMALIZATION
# ============================================================

def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize one query's field scores to the range [0, 1]."""

    scores = np.asarray(scores, dtype=np.float64)

    if scores.ndim != 1:
        raise ValueError("Score array must be one-dimensional.")

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite BM25 score detected.")

    minimum = float(np.min(scores))
    maximum = float(np.max(scores))

    if maximum == minimum:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


# ============================================================
# 6. QUERY FIELD SCORES
# ============================================================

def calculate_field_scores(
    query: dict,
    index: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Calculate the three independent BM25 score arrays."""

    query_patch = process_patch(query["patch"])
    query_path = process_path(query["path"])
    query_imports = query["import_tokens"]

    patch_scores = index["patch"].score(
        tokenize(query_patch)
    )

    path_scores = index["path"].score(
        tokenize(query_path)
    )

    import_scores = index["imports"].score(
        tokenize(query_imports)
    )

    return (
        patch_scores,
        path_scores,
        import_scores,
        query_patch,
    )


# ============================================================
# 7. RANKING
# ============================================================

def rank_with_configuration(
    query: dict,
    index: dict,
    experiment_name: str,
    config: dict,
    field_scores: tuple,
) -> list[dict]:
    """Rank candidates using one weight configuration."""

    patch_scores, path_scores, import_scores, query_patch = (
        field_scores
    )

    weights = config["weights"]

    if config["normalization"] == "minmax":
        patch_used = minmax_normalize(patch_scores)
        path_used = minmax_normalize(path_scores)
        imports_used = minmax_normalize(import_scores)

    elif config["normalization"] == "none":
        patch_used = patch_scores
        path_used = path_scores
        imports_used = import_scores

    else:
        raise ValueError(
            f"Unknown normalization: {config['normalization']}"
        )

    combined = (
        weights["patch"] * patch_used
        + weights["path"] * path_used
        + weights["imports"] * imports_used
    )

    if not np.isfinite(combined).all():
        raise ValueError(
            f"Non-finite combined score in {experiment_name}."
        )

    candidate_indices = (
        np.argsort(combined)[::-1][:CANDIDATE_POOL_SIZE].tolist()
    )

    reranked = []

    for candidate_index in candidate_indices:
        similarity = SequenceMatcher(
            None,
            query_patch,
            index["candidate_patches"][candidate_index],
        ).ratio()

        reranked.append(
            (candidate_index, similarity)
        )

    reranked.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    results = []

    for rank, (candidate_index, similarity) in enumerate(
        reranked[:TOP_K],
        start=1,
    ):
        candidate = index["corpus"][candidate_index]

        results.append({
            "query_id": query["id"],
            "query_project": query["project_name"],
            "query_gold_comment": query["msg"],
            "rank": rank,
            "candidate_id": candidate["id"],
            "candidate_project": candidate["project_name"],
            "recommended_comment": candidate["msg"],
            "bm25_score": float(combined[candidate_index]),
            "patch_similarity": float(similarity),
            "experiment": experiment_name,
        })

    return results


# ============================================================
# 8. VALIDATION
# ============================================================

def validate_predictions(
    predictions: pd.DataFrame,
    queries: list[dict],
    corpus: list[dict],
) -> dict:
    """Validate all generated recommendations."""

    expected_rows = len(queries) * TOP_K

    if len(predictions) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} predictions, "
            f"received {len(predictions)}."
        )

    if predictions.duplicated(
        subset=["query_id", "candidate_id"]
    ).any():
        raise ValueError("Duplicate query-candidate pairs detected.")

    if not predictions["rank"].between(1, TOP_K).all():
        raise ValueError("Invalid ranking positions detected.")

    if not np.isfinite(
        predictions["bm25_score"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid ranking scores detected.")

    if not np.isfinite(
        predictions["patch_similarity"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid patch similarity values detected.")

    query_projects = {
        row["id"]: row["project_name"]
        for row in queries
    }

    candidate_projects = {
        row["id"]: row["project_name"]
        for row in corpus
    }

    for row in predictions.to_dict(orient="records"):

        if row["query_project"] != query_projects[row["query_id"]]:
            raise ValueError("Query project mismatch.")

        if row["candidate_id"] not in candidate_projects:
            raise ValueError("Candidate not found in selected corpus.")

        if (
            row["candidate_project"]
            != candidate_projects[row["candidate_id"]]
        ):
            raise ValueError("Candidate project mismatch.")

        if row["query_project"] != row["candidate_project"]:
            raise ValueError("Cross-project candidate detected.")

    counts = predictions.groupby("query_id")["rank"].apply(
        lambda values: sorted(values.tolist())
    )

    expected_ranks = list(range(1, TOP_K + 1))

    if not counts.map(
        lambda values: values == expected_ranks
    ).all():
        raise ValueError("A query has missing or invalid ranks.")

    if set(predictions["query_id"]) != {
        row["id"] for row in queries
    }:
        raise ValueError("Query coverage mismatch.")

    return {
        "status": "PASS",
        "prediction_rows": int(len(predictions)),
        "unique_queries": int(predictions["query_id"].nunique()),
        "unique_candidates": int(predictions["candidate_id"].nunique()),
        "duplicate_pairs": 0,
        "same_project_only": True,
        "ten_recommendations_per_query": True,
    }


# ============================================================
# 9. MAIN EXPERIMENT
# ============================================================

def main(split: str, mode: str = "sampled"):

    started = time.perf_counter()

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_path = configure_logging(timestamp, split)

    logging.info("=" * 65)
    logging.info("REVCOM LARGER-SCALE WEIGHT TUNING")
    logging.info("=" * 65)

    logging.info("Split: %s", split)
    logging.info("Mode: %s", mode)
    logging.info("Random seed: %d", RANDOM_SEED)

    # --------------------------------------------------------
    # Load validated split
    # --------------------------------------------------------

    corpus_df, query_df = load_data(split_type=split)

    logging.info("Full corpus rows: %d", len(corpus_df))
    logging.info("Full query rows: %d", len(query_df))

    # --------------------------------------------------------
    # Select sampled or full split
    # --------------------------------------------------------

    if mode == "sampled":
        logging.info("Running sampled validation mode.")

        corpus_selected_df = sample_by_project(
            corpus_df,
            CORPUS_SAMPLE_PER_PROJECT,
            "CORPUS",
        )

        query_selected_df = sample_by_project(
            query_df,
            QUERY_SAMPLE_PER_PROJECT,
            "QUERY",
        )

    elif mode == "full":
        logging.info("Running FULL-SPLIT mode; no sampling will be applied.")

        # Keep every row supplied by the validated split loader.
        corpus_selected_df = corpus_df.copy()
        query_selected_df = query_df.copy()

    else:
        raise ValueError(
            f"Unsupported mode '{mode}'. Choose 'sampled' or 'full'."
        )

    corpus = dataframe_to_records(corpus_selected_df)
    queries = dataframe_to_records(query_selected_df)

    corpus_ids = {row["id"] for row in corpus}
    query_ids = {row["id"] for row in queries}

    if corpus_ids.intersection(query_ids):
        raise ValueError("Corpus and query IDs overlap.")

    logging.info("Selected corpus records: %d", len(corpus))
    logging.info("Selected query records: %d", len(queries))

    corpus_counts_by_project = (
        corpus_selected_df.groupby("project_name").size().to_dict()
    )
    query_counts_by_project = (
        query_selected_df.groupby("project_name").size().to_dict()
    )

    logging.info("Corpus records by project: %s", corpus_counts_by_project)
    logging.info("Query records by project: %s", query_counts_by_project)

    sample_manifest = save_sample_manifest(
        corpus,
        queries,
        timestamp,
        split,
    )

    logging.info("Sample manifest: %s", sample_manifest)

    # --------------------------------------------------------
    # Build project indexes once
    # --------------------------------------------------------

    logging.info("Building project-specific BM25 indexes.")

    project_indexes = {}

    for project in sorted(
        {row["project_name"] for row in queries}
    ):
        project_corpus = [
            row for row in corpus
            if row["project_name"] == project
        ]

        if len(project_corpus) < CANDIDATE_POOL_SIZE:
            raise ValueError(
                f"Not enough corpus candidates for {project}."
            )

        project_indexes[project] = build_project_index(
            project_corpus
        )

        logging.info(
            "Index ready: %s (%d records)",
            project,
            len(project_corpus),
        )

    # --------------------------------------------------------
    # Run all configurations on identical queries
    # --------------------------------------------------------

    # Exact-preserving execution optimizations:
    # 1. Calculate patch/path/import BM25 scores once per query.
    # 2. Reuse those arrays across all eight configurations.
    # 3. Process a small query batch at a time to bound temporary RAM.
    # 4. Stream predictions to CSV and validate one configuration at a time.
    #
    # BM25Ranker, BM25 formula, weights, normalization, np.argsort candidate
    # selection, candidate pool size, and SequenceMatcher reranking are
    # intentionally unchanged.

    experiment_reports = []
    partial_paths = {}
    final_paths = {}

    for experiment_name in EXPERIMENTS:
        final_path = (
            OUTPUT_DIR
            / f"weight_tuning_{split}_{experiment_name}_{timestamp}.csv"
        )
        partial_path = final_path.with_suffix(".partial.csv")
        if partial_path.exists():
            partial_path.unlink()
        partial_paths[experiment_name] = partial_path
        final_paths[experiment_name] = final_path
        logging.info("Prepared output for experiment: %s", experiment_name)

    baseline_checks_passed = 0
    total_queries = len(queries)

    for batch_start in range(0, total_queries, QUERY_BATCH_SIZE):
        batch = queries[batch_start:batch_start + QUERY_BATCH_SIZE]
        batch_field_scores = []

        # One BM25 scoring pass per query, shared by all configurations.
        for query in batch:
            index = project_indexes[query["project_name"]]
            batch_field_scores.append(
                calculate_field_scores(query, index)
            )

        for experiment_name, config in EXPERIMENTS.items():
            batch_prediction_rows = []

            for offset, query in enumerate(batch):
                index = project_indexes[query["project_name"]]
                field_scores = batch_field_scores[offset]

                custom_results = rank_with_configuration(
                    query,
                    index,
                    experiment_name,
                    config,
                    field_scores,
                )

                # Keep an independent check against the original
                # structured_ranker implementation for the first 20
                # baseline queries. The scoring implementation is unchanged.
                global_query_number = batch_start + offset + 1
                if (
                    experiment_name == "baseline_raw"
                    and global_query_number <= BASELINE_CHECK_QUERIES
                ):
                    reference_results = rank_query(
                        query=query,
                        corpus=index["corpus"],
                        patch_index=index["patch"],
                        path_index=index["path"],
                        import_index=index["imports"],
                        top_k=TOP_K,
                        candidate_patches=index["candidate_patches"],
                    )

                    reference_ids = [
                        str(item["candidate_id"])
                        for item in reference_results
                    ]
                    optimized_ids = [
                        str(item["candidate_id"])
                        for item in custom_results
                    ]

                    if reference_ids != optimized_ids:
                        raise RuntimeError(
                            "Optimized baseline ranking differs from "
                            "structured_ranker.rank_query for query "
                            f"{query['id']}."
                        )
                    baseline_checks_passed += 1

                batch_prediction_rows.extend(custom_results)

            batch_df = pd.DataFrame(batch_prediction_rows)
            partial_path = partial_paths[experiment_name]
            first_write = not partial_path.exists()
            batch_df.to_csv(
                partial_path,
                mode="a",
                header=first_write,
                index=False,
                encoding="utf-8-sig" if first_write else "utf-8",
            )
            del batch_df
            del batch_prediction_rows

        completed = min(batch_start + len(batch), total_queries)
        if completed % 100 < QUERY_BATCH_SIZE or completed == total_queries:
            logging.info(
                "Shared BM25 scoring and all configurations: processed "
                "%d/%d queries",
                completed,
                total_queries,
            )

        del batch_field_scores
        del batch

    # Validate and summarize one configuration at a time, rather than
    # retaining eight complete prediction tables in memory.
    for experiment_name, config in EXPERIMENTS.items():
        partial_path = partial_paths[experiment_name]
        prediction_path = final_paths[experiment_name]

        if not partial_path.exists():
            raise RuntimeError(
                f"No prediction output was produced for {experiment_name}."
            )

        predictions = pd.read_csv(
            partial_path,
            dtype={
                "query_id": "string",
                "candidate_id": "string",
                "query_project": "string",
                "candidate_project": "string",
            },
        )

        validation = validate_predictions(predictions, queries, corpus)
        top1 = predictions[predictions["rank"] == 1]

        experiment_reports.append({
            "experiment": experiment_name,
            "weights": config["weights"],
            "normalization": config["normalization"],
            **validation,
            "mean_patch_similarity": float(
                predictions["patch_similarity"].mean()
            ),
            "top1_mean_patch_similarity": float(
                top1["patch_similarity"].mean()
            ),
            "prediction_file": str(prediction_path),
        })

        # Rename only after validation succeeds.
        partial_path.replace(prediction_path)

        logging.info("Saved predictions: %s", prediction_path)
        logging.info("Validation: %s", validation["status"])

        del predictions
        del top1

    expected_baseline_checks = min(BASELINE_CHECK_QUERIES, total_queries)
    if baseline_checks_passed != expected_baseline_checks:
        raise RuntimeError(
            "Independent baseline equivalence check incomplete: "
            f"{baseline_checks_passed}/{expected_baseline_checks} passed."
        )

    # --------------------------------------------------------
    # Save final report
    # --------------------------------------------------------

    elapsed = time.perf_counter() - started

    report = {
        "experiment": "revcom_weight_tuning",
        "mode": mode,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "split": split,
        "random_seed": RANDOM_SEED,
        "sampling": {
            "mode": mode,
            "sampled": mode == "sampled",
            "corpus_sample_per_project_requested": (
                CORPUS_SAMPLE_PER_PROJECT if mode == "sampled" else None
            ),
            "query_sample_per_project_requested": (
                QUERY_SAMPLE_PER_PROJECT if mode == "sampled" else None
            ),
            "total_corpus_records": len(corpus),
            "total_queries": len(queries),
            "project_count": len(project_indexes),
            "corpus_records_by_project": {
                str(project): int(count)
                for project, count in corpus_counts_by_project.items()
            },
            "query_records_by_project": {
                str(project): int(count)
                for project, count in query_counts_by_project.items()
            },
        },
        "retrieval": {
            "candidate_pool_size": CANDIDATE_POOL_SIZE,
            "top_k": TOP_K,
            "project_restricted": True,
            "reranker": "SequenceMatcher",
        },
        "baseline_implementation_check": {
            "status": "PASS",
            "queries_checked": baseline_checks_passed,
            "description": (
                "Raw baseline rankings matched structured_ranker.rank_query "
                f"for the first {baseline_checks_passed} queries."
            ),
        },
        "execution_optimization": {
            "query_batch_size": QUERY_BATCH_SIZE,
            "bm25_field_scores_calculated_once_per_query": True,
            "field_scores_reused_across_configurations": True,
            "prediction_outputs_streamed_to_csv": True,
            "bm25_scoring_implementation_changed": False,
            "ranking_methodology_changed": False,
        },
        "experiments": experiment_reports,
        "sample_manifest": str(sample_manifest),
        "elapsed_seconds": round(elapsed, 3),
        "status": "PASS",
        "note": (
            (
                "Full selected split evaluated without sampling. "
                if mode == "full"
                else "Sampled weight-tuning validation experiment. "
            )
            + "Normalized scoring is experimental and is not "
            "part of the original RevCom baseline."
        ),
    }

    report_path = (
        OUTPUT_DIR
        / f"weight_tuning_report_{split}_{timestamp}.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logging.info("=" * 65)
    logging.info("WEIGHT TUNING COMPLETED")
    logging.info("Report: %s", report_path)
    logging.info("Elapsed seconds: %.2f", elapsed)
    logging.info("Status: PASS")
    logging.info("Log: %s", log_path)


# ============================================================
# 10. COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run RevCom weight-tuning experiment."
    )

    parser.add_argument(
        "--split",
        choices=["primary", "secondary"],
        default="primary",
        help="Validated data split to evaluate.",
    )

    parser.add_argument(
        "--mode",
        choices=["sampled", "full"],
        default="sampled",
        help=(
            "Use the existing per-project sample, or evaluate every row "
            "in the selected split."
        ),
    )

    args = parser.parse_args()

    main(
        split=args.split,
        mode=args.mode,
    )

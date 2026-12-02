"""
Full-scale RevCom baseline retrieval runner.

Uses the existing structured_ranker.rank_query implementation directly.
No changes to BM25, scoring weights, candidate selection, or reranking.

This script generates full retrieval predictions for a selected split.
"""

import argparse
import csv
import logging
import math
import time

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.revcom.retrieval.data_loader import load_data
from src.revcom.retrieval.bm25_ranker import BM25Ranker
from src.revcom.retrieval.structured_ranker import (
    prepare_field,
    rank_query,
)
from src.revcom.retrieval.tokenization import process_patch


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = ROOT / "results" / "retrieval"
LOG_DIR = ROOT / "experiments" / "logs"

TOP_K = 10
CANDIDATE_POOL_SIZE = 10

FIELD_WEIGHTS = {
    "patch": 0.50,
    "path": 0.30,
    "import_tokens": 0.20,
}

FLUSH_INTERVAL = 100

OUTPUT_COLUMNS = [
    "query_id",
    "query_project",
    "query_gold_comment",
    "rank",
    "candidate_id",
    "candidate_project",
    "recommended_comment",
    "bm25_score",
    "patch_similarity",
]


# ============================================================
# LOGGING
# ============================================================

def configure_logging(timestamp: str, split: str) -> Path:

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = LOG_DIR / f"full_retrieval_{split}_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )

    return log_path


# ============================================================
# DATA PREPARATION
# ============================================================

def safe_text(value) -> str:

    if pd.isna(value):
        return ""

    return str(value)


def dataframe_to_records(df: pd.DataFrame) -> list[dict]:

    required_columns = [
        "id",
        "project_name",
        "patch",
        "path",
        "import_tokens",
        "msg",
    ]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    records = []

    for row in df[required_columns].to_dict(orient="records"):

        record = {
            key: safe_text(value)
            for key, value in row.items()
        }

        if not record["id"]:
            raise ValueError("Missing record ID encountered.")

        records.append(record)

    return records

def select_balanced_queries(
    queries: list[dict],
    max_queries: int,
    seed: int = 42,
) -> list[dict]:

    import random

    if max_queries < 1:
        raise ValueError("--max-queries must be greater than zero.")

    rng = random.Random(seed)

    # Group queries by project
    project_queries = {}

    for query in queries:
        project = query["project_name"]
        project_queries.setdefault(project, []).append(query)

    # Shuffle queries within each project deterministically
    for project in project_queries:
        rng.shuffle(project_queries[project])

    # Randomize project order deterministically
    projects = list(project_queries.keys())
    rng.shuffle(projects)

    selected = []

    # Round-robin selection ensures balanced representation
    while len(selected) < max_queries:

        added_in_round = False

        for project in projects:

            if project_queries[project]:

                selected.append(project_queries[project].pop())

                added_in_round = True

                if len(selected) >= max_queries:
                    break

        if not added_in_round:
            break

    # Shuffle final query order deterministically
    rng.shuffle(selected)

    return selected
# ============================================================
# PROJECT-SPECIFIC INDEX CONSTRUCTION
# ============================================================

def build_project_index(project_corpus: list[dict]) -> dict:

    if not project_corpus:
        raise ValueError("Cannot build index for empty corpus.")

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


def build_all_project_indexes(
    corpus: list[dict],
    queries: list[dict],
) -> dict:

    query_projects = sorted({
        row["project_name"]
        for row in queries
    })

    project_indexes = {}

    for project in query_projects:

        project_corpus = [
            row for row in corpus
            if row["project_name"] == project
        ]

        if len(project_corpus) < CANDIDATE_POOL_SIZE:
            raise ValueError(
                f"Project {project} has only "
                f"{len(project_corpus)} corpus rows."
            )

        logging.info(
            "Building index for project: %s | Corpus: %d",
            project,
            len(project_corpus),
        )

        project_indexes[project] = build_project_index(
            project_corpus
        )

    return project_indexes


# ============================================================
# VALIDATION
# ============================================================

def validate_prediction_row(
    result: dict,
    query: dict,
    corpus_ids: set,
    corpus_project_lookup: dict,
):

    if result["candidate_id"] not in corpus_ids:
        raise ValueError(
            f"Candidate {result['candidate_id']} is not in corpus."
        )

    if result["query_project"] != result["candidate_project"]:
        raise ValueError(
            "Cross-project candidate detected: "
            f"{result['query_id']} -> {result['candidate_id']}"
        )

    if result["query_project"] != query["project_name"]:
        raise ValueError("Query project mismatch.")

    if (
        corpus_project_lookup[result["candidate_id"]]
        != result["candidate_project"]
    ):
        raise ValueError("Candidate project mismatch.")

    if not math.isfinite(result["bm25_score"]):
        raise ValueError("Non-finite BM25 score.")

    if not math.isfinite(result["patch_similarity"]):
        raise ValueError("Non-finite patch similarity.")

    if not 0 <= result["patch_similarity"] <= 1:
        raise ValueError("Patch similarity is outside [0, 1].")


# ============================================================
# FULL RETRIEVAL
# ============================================================

def run_retrieval(
    split: str,
    max_queries: int | None = None,
    verify_queries: int = 20,
):

    start_time = time.perf_counter()

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_path = configure_logging(timestamp, split)

    logging.info("=" * 70)
    logging.info("REVCOM FULL BASELINE RETRIEVAL")
    logging.info("=" * 70)

    logging.info("Split: %s", split)
    logging.info("Top K: %d", TOP_K)
    logging.info("Candidate pool: %d", CANDIDATE_POOL_SIZE)
    logging.info("Field weights: %s", FIELD_WEIGHTS)
    logging.info("Verification queries: %d", verify_queries)

    # --------------------------------------------------------
    # Load split
    # --------------------------------------------------------

    logging.info("Loading dataset split.")

    corpus_df, query_df = load_data(split_type=split)

    logging.info("Corpus size: %d", len(corpus_df))
    logging.info("Query size: %d", len(query_df))

    # --------------------------------------------------------
    # Convert to records
    # --------------------------------------------------------

    corpus = dataframe_to_records(corpus_df)
    queries = dataframe_to_records(query_df)

    if max_queries is not None:

        queries = select_balanced_queries(
            queries,
            max_queries=max_queries,
            seed=42,
        )

        project_counts = {}

        for query in queries:
            project = query["project_name"]
            project_counts[project] = project_counts.get(project, 0) + 1

        logging.info(
            "Balanced testing mode enabled. Queries selected: %d",
            len(queries),
        )

        logging.info(
            "Project distribution in selected queries: %s",
            project_counts,
        )
    corpus_ids = {
        row["id"]
        for row in corpus
    }

    query_ids = {
        row["id"]
        for row in queries
    }

    corpus_project_lookup = {
        row["id"]: row["project_name"]
        for row in corpus
    }

    if len(corpus_ids) != len(corpus):
        raise ValueError("Duplicate corpus IDs detected.")

    if len(query_ids) != len(queries):
        raise ValueError("Duplicate query IDs detected.")

    if corpus_ids.intersection(query_ids):
        raise ValueError("Corpus and query IDs overlap.")

    logging.info(
        "Unique corpus IDs: %d",
        len(corpus_ids),
    )

    logging.info(
        "Unique query IDs: %d",
        len(query_ids),
    )

    # --------------------------------------------------------
    # Project distribution
    # --------------------------------------------------------

    logging.info("Corpus distribution:")

    for project, count in sorted(
        corpus_df["project_name"].value_counts().items()
    ):
        logging.info("  %s: %d", project, count)

    logging.info("Query distribution:")

    query_distribution = {}

    for project, count in sorted(
        pd.Series(
            [row["project_name"] for row in queries]
        ).value_counts().items()
    ):
        query_distribution[project] = int(count)

        logging.info(
            "  %s: %d",
            project,
            count,
        )

    # --------------------------------------------------------
    # Build indexes once
    # --------------------------------------------------------

    logging.info("Building project-specific indexes.")

    project_indexes = build_all_project_indexes(
        corpus,
        queries,
    )

    logging.info(
        "Completed building %d project indexes.",
        len(project_indexes),
    )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    output_name = (
        f"full_predictions_{split}_{timestamp}.csv"
    )

    final_output_path = OUTPUT_DIR / output_name

    partial_output_path = OUTPUT_DIR / (
        output_name + ".partial"
    )

    if final_output_path.exists():
        raise FileExistsError(
            f"Output already exists: {final_output_path}"
        )

    if partial_output_path.exists():
        raise FileExistsError(
            f"Partial output already exists: {partial_output_path}"
        )

    # --------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------

    logging.info("Starting retrieval.")

    completed_queries = 0
    prediction_rows = 0

    query_rank_counts = {}

    with open(
        partial_output_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=OUTPUT_COLUMNS,
        )

        writer.writeheader()

        for query_number, query in enumerate(
            queries,
            start=1,
        ):

            project = query["project_name"]

            if project not in project_indexes:
                raise ValueError(
                    f"No project index available for {project}."
                )

            index = project_indexes[project]

            # Use the existing original ranking implementation.
            results = rank_query(
                query=query,
                corpus=index["corpus"],
                patch_index=index["patch"],
                path_index=index["path"],
                import_index=index["imports"],
                top_k=TOP_K,
                candidate_patches=index["candidate_patches"],
            )

            if len(results) != TOP_K:
                raise ValueError(
                    f"Query {query['id']} produced "
                    f"{len(results)} results instead of {TOP_K}."
                )

            ranks = [
                result["rank"]
                for result in results
            ]

            if ranks != list(range(1, TOP_K + 1)):
                raise ValueError(
                    f"Invalid ranks for query {query['id']}: {ranks}"
                )

            # Ranking verification.
            # The runner uses rank_query() directly, so this verifies
            # deterministic execution of the canonical ranker.
            if query_number <= verify_queries:

                verification_results = rank_query(
                    query=query,
                    corpus=index["corpus"],
                    patch_index=index["patch"],
                    path_index=index["path"],
                    import_index=index["imports"],
                    top_k=TOP_K,
                    candidate_patches=index["candidate_patches"],
                )

                first_ids = [
                    result["candidate_id"]
                    for result in results
                ]

                verification_ids = [
                    result["candidate_id"]
                    for result in verification_results
                ]

                if first_ids != verification_ids:
                    raise RuntimeError(
                        "Ranking verification failed for query "
                        f"{query['id']}."
                    )

            for result in results:

                result_row = {
                    "query_id": query["id"],
                    "query_project": query["project_name"],
                    "query_gold_comment": query["msg"],
                    **result,
                }

                validate_prediction_row(
                    result_row,
                    query,
                    corpus_ids,
                    corpus_project_lookup,
                )

                writer.writerow({
                    column: result_row.get(column, "")
                    for column in OUTPUT_COLUMNS
                })

                prediction_rows += 1

            completed_queries += 1

            query_rank_counts[query["id"]] = len(results)

            # Periodic flush for safer long-running experiments.
            if (
                completed_queries % FLUSH_INTERVAL == 0
                or completed_queries == len(queries)
            ):

                output_file.flush()

                elapsed = time.perf_counter() - start_time

                avg_per_query = (
                    elapsed / completed_queries
                    if completed_queries
                    else 0
                )

                remaining_queries = (
                    len(queries) - completed_queries
                )

                estimated_remaining = (
                    avg_per_query * remaining_queries
                )

                logging.info(
                    "Progress: %d/%d queries | %d rows | "
                    "elapsed %.1f min | ETA %.1f min",
                    completed_queries,
                    len(queries),
                    prediction_rows,
                    elapsed / 60,
                    estimated_remaining / 60,
                )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    logging.info("Retrieval generation finished.")
    logging.info("Validating generated file.")

    if completed_queries != len(queries):
        raise RuntimeError(
            f"Expected {len(queries)} queries, "
            f"processed {completed_queries}."
        )

    expected_rows = len(queries) * TOP_K

    if prediction_rows != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows, "
            f"generated {prediction_rows}."
        )

    if len(query_rank_counts) != len(queries):
        raise RuntimeError("Query coverage validation failed.")

    if any(
        count != TOP_K
        for count in query_rank_counts.values()
    ):
        raise RuntimeError(
            "Some queries do not have exactly 10 recommendations."
        )

    # Validate the saved CSV itself.
    saved_predictions = pd.read_csv(
        partial_output_path,
        dtype={
            "query_id": str,
            "candidate_id": str,
        },
    )

    if len(saved_predictions) != expected_rows:
        raise RuntimeError(
            "Saved CSV row count does not match expected count."
        )

    if saved_predictions.duplicated(
        subset=["query_id", "rank"]
    ).any():
        raise RuntimeError(
            "Duplicate query/rank combinations found."
        )

    saved_rank_counts = (
        saved_predictions.groupby("query_id")["rank"]
        .apply(lambda values: sorted(values.tolist()))
    )

    expected_ranks = list(range(1, TOP_K + 1))

    if not saved_rank_counts.map(
        lambda ranks: ranks == expected_ranks
    ).all():
        raise RuntimeError(
            "Saved CSV rank validation failed."
        )

    if set(saved_predictions["query_id"]) != query_ids:
        raise RuntimeError(
            "Saved CSV query coverage mismatch."
        )

    # Rename only after every validation succeeds.
    partial_output_path.replace(final_output_path)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    elapsed = time.perf_counter() - start_time

    logging.info("=" * 70)
    logging.info("FULL RETRIEVAL COMPLETED SUCCESSFULLY")
    logging.info("=" * 70)

    logging.info("Split: %s", split)
    logging.info("Queries processed: %d", completed_queries)
    logging.info("Corpus size: %d", len(corpus))
    logging.info("Prediction rows: %d", prediction_rows)
    logging.info("Predictions/query: %d", TOP_K)
    logging.info("Field weights: %s", FIELD_WEIGHTS)
    logging.info("Candidate pool: %d", CANDIDATE_POOL_SIZE)
    logging.info("Top K: %d", TOP_K)
    logging.info("Ranking verification: PASS")
    logging.info("CSV validation: PASS")
    logging.info("Output: %s", final_output_path)
    logging.info("Elapsed time: %.2f minutes", elapsed / 60)
    logging.info("Log file: %s", log_path)

    return final_output_path


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run full RevCom baseline retrieval."
    )

    parser.add_argument(
        "--split",
        choices=["primary", "secondary"],
        default="primary",
    )

    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional query limit for testing.",
    )

    parser.add_argument(
        "--verify-queries",
        type=int,
        default=20,
        help="Number of queries to verify deterministically.",
    )

    args = parser.parse_args()

    if args.verify_queries < 0:
        parser.error("--verify-queries cannot be negative.")

    run_retrieval(
        split=args.split,
        max_queries=args.max_queries,
        verify_queries=args.verify_queries,
    )
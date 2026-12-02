
"""Controlled component-ablation experiment for RevCom retrieval.

Experiments:
1. baseline_structured: original 0.5/0.3/0.2 raw BM25 combination
2. patch_only
3. path_only
4. imports_only
5. normalized_structured: per-query min-max normalized field scores

All variants use the same sampled data, project restriction, candidate
pool size, patch preprocessing, and SequenceMatcher reranking.
"""

import argparse
import json
import logging
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.revcom.retrieval.data_loader import load_data
from src.revcom.retrieval.bm25_ranker import BM25Ranker
from src.revcom.retrieval.structured_ranker import prepare_field
from src.revcom.retrieval.tokenization import (
    process_patch,
    process_path,
    tokenize,
)
from difflib import SequenceMatcher


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "results" / "retrieval" / "ablation"
LOG_DIR = ROOT / "experiments" / "logs"

CORPUS_SAMPLE_PER_PROJECT = 100
QUERY_SAMPLE_SIZE = 20
RANDOM_SEED = 8

CANDIDATE_POOL_SIZE = 10
TOP_K = 10

FIELD_WEIGHTS = {
    "patch": 0.5,
    "path": 0.3,
    "imports": 0.2,
}

EXPERIMENTS = [
    "baseline_structured",
    "patch_only",
    "path_only",
    "imports_only",
    "normalized_structured",
]


def safe_text(value):
    if pd.isna(value):
        return ""
    return str(value)


def dataframe_to_records(df):
    columns = [
        "id",
        "project_name",
        "patch",
        "path",
        "import_tokens",
        "msg",
    ]

    records = []

    for row in df.to_dict(orient="records"):
        item = {
            key: safe_text(row.get(key))
            for key in columns
        }

        if not item["id"]:
            raise ValueError("Missing record ID encountered.")

        records.append(item)

    return records


def sample_corpus_by_project(corpus_df):
    sampled_groups = []

    for _, group in corpus_df.groupby("project_name"):
        sampled = group.sample(
            n=min(CORPUS_SAMPLE_PER_PROJECT, len(group)),
            random_state=RANDOM_SEED,
        )
        sampled_groups.append(sampled)

    if not sampled_groups:
        raise ValueError("No corpus records available.")

    return pd.concat(sampled_groups, ignore_index=True)


def configure_logging(split_type, timestamp):
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = (
        LOG_DIR
        / f"ablation_{split_type}_{timestamp}.log"
    )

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


def minmax_normalize(scores):
    """Normalize one query's document scores to [0, 1]."""
    scores = np.asarray(scores, dtype=np.float64)

    if scores.ndim != 1:
        raise ValueError("Scores must be a one-dimensional array.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores contain non-finite values.")

    minimum = float(scores.min())
    maximum = float(scores.max())

    if maximum == minimum:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


def build_project_index(project_corpus):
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


def score_query(query, index):
    """Calculate the three original BM25 field-score arrays."""

    patch_text = process_patch(query["patch"])
    path_text = process_path(query["path"])
    import_text = query["import_tokens"]

    patch_scores = index["patch"].score(tokenize(patch_text))
    path_scores = index["path"].score(tokenize(path_text))
    import_scores = index["imports"].score(tokenize(import_text))

    return {
        "patch": patch_scores,
        "path": path_scores,
        "imports": import_scores,
        "query_patch": patch_text,
    }


def combine_for_experiment(field_scores, experiment):
    patch_scores = field_scores["patch"]
    path_scores = field_scores["path"]
    import_scores = field_scores["imports"]

    if experiment == "baseline_structured":
        # Exact original raw-score combination.
        return (
            0.5 * patch_scores
            + 0.3 * path_scores
            + 0.2 * import_scores
        )

    if experiment == "patch_only":
        return patch_scores.copy()

    if experiment == "path_only":
        return path_scores.copy()

    if experiment == "imports_only":
        return import_scores.copy()

    if experiment == "normalized_structured":
        # Experimental variant: normalize each field across the
        # current project's sampled corpus for this query.
        normalized_patch = minmax_normalize(patch_scores)
        normalized_path = minmax_normalize(path_scores)
        normalized_imports = minmax_normalize(import_scores)

        return (
            0.5 * normalized_patch
            + 0.3 * normalized_path
            + 0.2 * normalized_imports
        )

    raise ValueError(f"Unknown experiment: {experiment}")


def rank_one_query(query, index, experiment):
    field_scores = score_query(query, index)

    combined_scores = combine_for_experiment(
        field_scores,
        experiment,
    )

    # Preserve the original NumPy descending argsort behavior.
    candidate_indices = (
        np.argsort(combined_scores)[::-1]
        [:CANDIDATE_POOL_SIZE]
        .tolist()
    )

    # Preserve the original SequenceMatcher reranking.
    reranked = []

    for candidate_index in candidate_indices:
        similarity = SequenceMatcher(
            None,
            field_scores["query_patch"],
            index["candidate_patches"][candidate_index],
        ).ratio()

        reranked.append((candidate_index, similarity))

    reranked.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    rows = []

    for rank, (candidate_index, similarity) in enumerate(
        reranked[:TOP_K],
        start=1,
    ):
        candidate = index["corpus"][candidate_index]

        rows.append({
            "rank": rank,
            "candidate_id": str(candidate["id"]),
            "candidate_project": str(candidate["project_name"]),
            "recommended_comment": str(candidate["msg"]),
            "candidate_patch": candidate["patch"],
            "patch_similarity": float(similarity),
            "patch_bm25_score": float(
                field_scores["patch"][candidate_index]
            ),
            "path_bm25_score": float(
                field_scores["path"][candidate_index]
            ),
            "import_bm25_score": float(
                field_scores["imports"][candidate_index]
            ),
            "ranking_score": float(
                combined_scores[candidate_index]
            ),
            "bm25_score": float(
                combined_scores[candidate_index]
            ),
        })

    return rows


def compare_baseline_with_previous(
    baseline_predictions,
    previous_csv,
):
    """Check whether new baseline candidate order matches old diagnostics."""

    if previous_csv is None:
        return {
            "performed": False,
            "status": "NOT_REQUESTED",
        }

    previous_path = Path(previous_csv)

    if not previous_path.exists():
        return {
            "performed": False,
            "status": "FILE_NOT_FOUND",
            "file": str(previous_path),
        }

    previous = pd.read_csv(
        previous_path,
        dtype={
            "query_id": "string",
            "candidate_id": "string",
        },
    )

    current = baseline_predictions.copy()

    previous = previous.sort_values(
        ["query_id", "rank"]
    )
    current = current.sort_values(
        ["query_id", "rank"]
    )

    previous_map = {
        str(query_id): group["candidate_id"].astype(str).tolist()
        for query_id, group in previous.groupby("query_id")
    }

    current_map = {
        str(query_id): group["candidate_id"].astype(str).tolist()
        for query_id, group in current.groupby("query_id")
    }

    same_queries = set(previous_map) == set(current_map)

    matching_queries = sum(
        previous_map.get(query_id) == current_map.get(query_id)
        for query_id in set(previous_map).intersection(current_map)
    )

    total_queries = len(current_map)

    all_match = (
        same_queries
        and previous_map == current_map
    )

    return {
        "performed": True,
        "status": "PASS" if all_match else "MISMATCH",
        "same_query_ids": same_queries,
        "matching_query_rankings": matching_queries,
        "total_queries": total_queries,
        "file": str(previous_path),
    }


def main(split_type, previous_csv=None):
    if split_type not in {"primary", "secondary"}:
        raise ValueError("Split must be primary or secondary.")

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = configure_logging(split_type, timestamp)

    started = time.perf_counter()

    logging.info("=" * 65)
    logging.info("REVCOM COMPONENT ABLATION EXPERIMENT")
    logging.info("=" * 65)
    logging.info("Split: %s", split_type)

    corpus_df, query_df = load_data(split_type=split_type)

    logging.info("Original corpus rows: %d", len(corpus_df))
    logging.info("Original query rows: %d", len(query_df))

    corpus_sample_df = sample_corpus_by_project(corpus_df)

    query_sample_df = query_df.sample(
        n=min(QUERY_SAMPLE_SIZE, len(query_df)),
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    corpus = dataframe_to_records(corpus_sample_df)
    queries = dataframe_to_records(query_sample_df)

    corpus_ids = {row["id"] for row in corpus}
    query_ids = {row["id"] for row in queries}

    if corpus_ids.intersection(query_ids):
        raise ValueError("Sampled corpus and query IDs overlap.")

    logging.info("Sampled corpus: %d", len(corpus))
    logging.info("Sampled queries: %d", len(queries))

    projects_to_index = sorted({
        query["project_name"] for query in queries
    })

    project_indexes = {}

    for project in projects_to_index:
        project_corpus = [
            row for row in corpus
            if row["project_name"] == project
        ]

        if len(project_corpus) < CANDIDATE_POOL_SIZE:
            raise ValueError(
                f"Project {project} has fewer than "
                f"{CANDIDATE_POOL_SIZE} sampled corpus records."
            )

        logging.info(
            "Building indexes: %s (%d records)",
            project,
            len(project_corpus),
        )

        project_indexes[project] = build_project_index(
            project_corpus
        )

    all_predictions = {}
    comparison_rows = []

    for experiment in EXPERIMENTS:
        logging.info("-" * 60)
        logging.info("Running experiment: %s", experiment)

        prediction_rows = []

        for query_number, query in enumerate(queries, start=1):
            index = project_indexes[query["project_name"]]

            results = rank_one_query(
                query,
                index,
                experiment,
            )

            for result in results:
                prediction_rows.append({
                    "experiment": experiment,
                    "split": split_type,
                    "query_id": query["id"],
                    "query_project": query["project_name"],
                    "query_gold_comment": query["msg"],
                    "query_patch": query["patch"],
                    **result,
                })

        predictions = pd.DataFrame(prediction_rows)

        if len(predictions) != len(queries) * TOP_K:
            raise RuntimeError(
                f"{experiment}: unexpected prediction row count."
            )

        if predictions[
            ["query_id", "candidate_id"]
        ].duplicated().any():
            raise RuntimeError(
                f"{experiment}: duplicate query-candidate pairs."
            )

        if not (
            predictions["query_project"]
            == predictions["candidate_project"]
        ).all():
            raise RuntimeError(
                f"{experiment}: cross-project candidate detected."
            )

        output_path = (
            OUTPUT_DIR
            / f"ablation_{split_type}_{experiment}_{timestamp}.csv"
        )

        predictions.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )

        all_predictions[experiment] = predictions

        logging.info(
            "Saved %d predictions: %s",
            len(predictions),
            output_path,
        )

        comparison_rows.append({
            "experiment": experiment,
            "prediction_rows": len(predictions),
            "unique_queries": predictions["query_id"].nunique(),
            "unique_candidates": predictions["candidate_id"].nunique(),
            "mean_patch_similarity": float(
                predictions["patch_similarity"].mean()
            ),
            "top1_mean_patch_similarity": float(
                predictions.loc[
                    predictions["rank"] == 1,
                    "patch_similarity",
                ].mean()
            ),
            "mean_ranking_score": float(
                predictions["ranking_score"].mean()
            ),
            "prediction_file": str(output_path),
        })

    baseline_check = compare_baseline_with_previous(
        all_predictions["baseline_structured"],
        previous_csv,
    )

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_path = (
        OUTPUT_DIR
        / f"ablation_comparison_{split_type}_{timestamp}.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "experiment": "revcom_component_ablation",
        "split_type": split_type,
        "random_seed": RANDOM_SEED,
        "sampling": {
            "corpus_sample_per_project": CORPUS_SAMPLE_PER_PROJECT,
            "sampled_corpus_records": len(corpus),
            "sampled_query_records": len(queries),
        },
        "retrieval": {
            "candidate_pool_size": CANDIDATE_POOL_SIZE,
            "top_k": TOP_K,
            "patch_weight": FIELD_WEIGHTS["patch"],
            "path_weight": FIELD_WEIGHTS["path"],
            "import_weight": FIELD_WEIGHTS["imports"],
            "project_restricted": True,
            "reranker": "SequenceMatcher",
        },
        "experiments": comparison_rows,
        "baseline_reproduction_check": baseline_check,
        "elapsed_seconds": round(
            time.perf_counter() - started,
            3,
        ),
        "status": (
            "PASS"
            if baseline_check["status"] in {
                "PASS",
                "NOT_REQUESTED",
                "FILE_NOT_FOUND",
            }
            else "BASELINE_MISMATCH"
        ),
        "note": (
            "Ablation is a sampled diagnostic experiment, not a full "
            "paper evaluation. Normalized scores are experimental and "
            "are not part of the original baseline."
        ),
    }

    report_path = (
        OUTPUT_DIR
        / f"ablation_report_{split_type}_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    logging.info("=" * 65)
    logging.info("ABLATION SUMMARY")
    logging.info("=" * 65)

    for row in comparison_rows:
        logging.info(
            "%s | Top-1 mean patch similarity: %.4f",
            row["experiment"],
            row["top1_mean_patch_similarity"],
        )

    logging.info(
        "Baseline reproduction check: %s",
        baseline_check["status"],
    )
    logging.info("Comparison CSV: %s", comparison_path)
    logging.info("Report JSON: %s", report_path)
    logging.info("Log: %s", log_path)
    logging.info("Elapsed seconds: %.2f", report["elapsed_seconds"])

    if baseline_check["status"] == "MISMATCH":
        logging.error(
            "Baseline predictions differ from the previous run. "
            "Do not interpret the ablation results until investigated."
        )
        raise RuntimeError("Baseline reproduction check failed.")

    logging.info("Ablation experiment completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run RevCom component ablation experiments."
    )

    parser.add_argument(
        "--split",
        choices=["primary", "secondary"],
        default="primary",
    )

    parser.add_argument(
        "--baseline-csv",
        default=None,
        help="Previous diagnostic prediction CSV for exact comparison.",
    )

    args = parser.parse_args()

    main(
        split_type=args.split,
        previous_csv=args.baseline_csv,
    )

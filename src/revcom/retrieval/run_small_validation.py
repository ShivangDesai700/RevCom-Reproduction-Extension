
"""Run reproducible small-scale RevCom retrieval validation with diagnostics.

Supports:
    primary   - Official-style global shuffled row-level split.
    secondary - Patch-group leakage-controlled split.

This is a debugging validation, not the paper's full evaluation.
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
from src.revcom.retrieval.structured_ranker import (
    prepare_field,
    rank_query,
)
from src.revcom.retrieval.tokenization import process_patch


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = ROOT / "results" / "retrieval"
LOG_DIR = ROOT / "experiments" / "logs"

CORPUS_SAMPLE_PER_PROJECT = 100
QUERY_SAMPLE_SIZE = 20
RANDOM_SEED = 8

TOP_K = 10
CANDIDATE_POOL_SIZE = 10

FIELD_WEIGHTS = {
    "patch": 0.5,
    "path": 0.3,
    "import_tokens": 0.2,
}


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def safe_text(value) -> str:
    """Convert missing values to empty strings."""
    if pd.isna(value):
        return ""
    return str(value)


def dataframe_to_records(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows while preserving IDs as strings."""

    records = []

    columns = [
        "id",
        "project_name",
        "patch",
        "path",
        "import_tokens",
        "msg",
    ]

    for row in df.to_dict(orient="records"):
        item = {
            key: safe_text(row.get(key))
            for key in columns
        }

        if not item["id"]:
            raise ValueError("Missing record ID encountered.")

        records.append(item)

    return records


def configure_logging(timestamp: str, split_type: str) -> Path:
    """Configure console and timestamped file logging."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = (
        LOG_DIR
        / f"small_validation_{split_type}_{timestamp}.log"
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


def sample_corpus_by_project(
    corpus_df: pd.DataFrame,
) -> pd.DataFrame:
    """Sample up to 100 corpus records independently per project."""

    sampled_groups = []

    for project, group in corpus_df.groupby("project_name"):
        sampled_group = group.sample(
            n=min(CORPUS_SAMPLE_PER_PROJECT, len(group)),
            random_state=RANDOM_SEED,
        )
        sampled_groups.append(sampled_group)

    if not sampled_groups:
        raise ValueError("No corpus records available for sampling.")

    return pd.concat(
        sampled_groups,
        ignore_index=True,
    )


def score_statistics(series: pd.Series) -> dict:
    """Calculate descriptive statistics for a score column."""

    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
        }

    return {
        "count": int(values.count()),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()) if len(values) > 1 else 0.0,
    }


def create_diagnostic_summary(
    predictions: pd.DataFrame,
) -> dict:
    """Create score distributions and missing-value diagnostics."""

    score_columns = [
        "patch_bm25_score",
        "path_bm25_score",
        "import_bm25_score",
        "combined_bm25_score",
        "patch_similarity",
    ]

    statistics = {}

    for column in score_columns:
        statistics[column] = score_statistics(predictions[column])

    missing_values = {
        column: int(predictions[column].isna().sum())
        for column in predictions.columns
    }

    top_rank_predictions = predictions[
        predictions["rank"] == 1
    ]

    top_rank_statistics = {
        column: score_statistics(top_rank_predictions[column])
        for column in score_columns
    }

    return {
        "score_statistics": statistics,
        "top_1_score_statistics": top_rank_statistics,
        "missing_values": missing_values,
    }


def write_markdown_report(
    report: dict,
    report_path: Path,
) -> None:
    """Write a human-readable diagnostic report."""

    lines = [
        "# RevCom Retrieval Diagnostic Report",
        "",
        f"- Created UTC: {report['created_at_utc']}",
        f"- Split: {report['split_type']}",
        f"- Status: {report['status']}",
        "",
        "## Experiment configuration",
        "",
        f"- Random seed: {report['random_seed']}",
        f"- Sampled corpus records: {report['sampling']['sampled_corpus_records']}",
        f"- Sampled query records: {report['sampling']['sampled_query_records']}",
        f"- Candidate pool size: {report['retrieval']['candidate_pool_size']}",
        f"- Top K: {report['retrieval']['top_k']}",
        "",
        "## Score distributions",
        "",
        "| Score | Count | Minimum | Maximum | Mean | Median |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for column, stats in report["diagnostics"]["score_statistics"].items():
        lines.append(
            f"| {column} | {stats['count']} | "
            f"{stats['min']} | {stats['max']} | "
            f"{stats['mean']} | {stats['median']} |"
        )

    lines.extend([
        "",
        "## Top-1 score distributions",
        "",
        "| Score | Mean | Median | Minimum | Maximum |",
        "|---|---:|---:|---:|---:|",
    ])

    for column, stats in report["diagnostics"]["top_1_score_statistics"].items():
        lines.append(
            f"| {column} | {stats['mean']} | {stats['median']} | "
            f"{stats['min']} | {stats['max']} |"
        )

    lines.extend([
        "",
        "## Missing values",
        "",
        "| Column | Missing values |",
        "|---|---:|",
    ])

    for column, count in report["diagnostics"]["missing_values"].items():
        lines.append(f"| {column} | {count} |")

    lines.extend([
        "",
        "## Validation checks",
        "",
    ])

    for check, passed in report["checks"].items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"- {check}: **{status}**")

    lines.extend([
        "",
        "## Project distribution",
        "",
        "| Project | Corpus records | Query records |",
        "|---|---:|---:|",
    ])

    for project, values in report["projects"].items():
        lines.append(
            f"| {project} | {values['corpus_records']} | "
            f"{values['query_records']} |"
        )

    lines.extend([
        "",
        "## Output files",
        "",
        f"- Predictions: `{report['prediction_file']}`",
        f"- JSON report: `{report['json_report_file']}`",
        f"- Log: `{report['log_file']}`",
        "",
        "## Important note",
        "",
        "This is a sampled debugging experiment. "
        "It is not comparable to the paper's full evaluation results.",
        "",
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ---------------------------------------------------------
# PROJECT-SPECIFIC INDEX CONSTRUCTION
# ---------------------------------------------------------

def build_project_index(project_corpus: list[dict]) -> dict:
    """Build independent BM25 indexes for one project's corpus."""

    if not project_corpus:
        raise ValueError("Cannot build an index from an empty corpus.")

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


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main(split_type: str = "primary"):

    if split_type not in {"primary", "secondary"}:
        raise ValueError(
            "split_type must be either 'primary' or 'secondary'."
        )

    started = time.perf_counter()

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    log_path = configure_logging(timestamp, split_type)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("=" * 60)
    logging.info("REVCOM SMALL REAL-DATA VALIDATION")
    logging.info("=" * 60)

    logging.info("Split type: %s", split_type)

    # -----------------------------------------------------
    # 1. LOAD AND VALIDATE DATA
    # -----------------------------------------------------

    logging.info("Loading validated corpus and query splits.")

    corpus_df, query_df = load_data(split_type=split_type)

    logging.info("Original corpus size: %d", len(corpus_df))
    logging.info("Original query size: %d", len(query_df))

    if corpus_df.empty:
        raise ValueError("Corpus split is empty.")

    if query_df.empty:
        raise ValueError("Query split is empty.")

    # -----------------------------------------------------
    # 2. REPRODUCIBLE SAMPLING
    # -----------------------------------------------------

    logging.info("Sampling corpus independently by project.")

    corpus_sample_df = sample_corpus_by_project(corpus_df)

    logging.info("Sampling query records.")

    query_sample_df = query_df.sample(
        n=min(QUERY_SAMPLE_SIZE, len(query_df)),
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    corpus = dataframe_to_records(corpus_sample_df)
    queries = dataframe_to_records(query_sample_df)

    corpus_ids = {row["id"] for row in corpus}
    query_ids = {row["id"] for row in queries}

    if corpus_ids.intersection(query_ids):
        raise ValueError(
            "Corpus and query samples share record IDs."
        )

    corpus_projects = sorted(
        {row["project_name"] for row in corpus}
    )

    query_projects = sorted(
        {row["project_name"] for row in queries}
    )

    logging.info("Sampled corpus records: %d", len(corpus))
    logging.info("Sampled query records: %d", len(queries))
    logging.info("Corpus projects: %s", corpus_projects)
    logging.info("Query projects: %s", query_projects)

    # -----------------------------------------------------
    # 3. BUILD PROJECT-SPECIFIC INDEXES
    # -----------------------------------------------------

    logging.info("Building project-specific BM25 indexes.")

    index_start = time.perf_counter()

    project_indexes = {}

    projects_to_index = sorted(
        {query["project_name"] for query in queries}
    )

    for project in projects_to_index:

        project_corpus = [
            row for row in corpus
            if row["project_name"] == project
        ]

        if len(project_corpus) < CANDIDATE_POOL_SIZE:
            raise ValueError(
                f"Project '{project}' has only "
                f"{len(project_corpus)} sampled corpus records. "
                f"At least {CANDIDATE_POOL_SIZE} are required."
            )

        logging.info(
            "Building index for %s: %d records.",
            project,
            len(project_corpus),
        )

        project_indexes[project] = build_project_index(
            project_corpus
        )

    index_seconds = time.perf_counter() - index_start

    logging.info(
        "Project-specific index construction completed in %.3f seconds.",
        index_seconds,
    )

    # -----------------------------------------------------
    # 4. RANK QUERIES WITHIN THEIR OWN PROJECT
    # -----------------------------------------------------

    logging.info("Starting project-specific retrieval.")

    ranking_start = time.perf_counter()

    prediction_rows = []

    for query_number, query in enumerate(queries, start=1):

        project = query["project_name"]

        if project not in project_indexes:
            raise ValueError(
                f"No retrieval index found for project: {project}"
            )

        index = project_indexes[project]

        results = rank_query(
            query=query,
            corpus=index["corpus"],
            patch_index=index["patch"],
            path_index=index["path"],
            import_index=index["imports"],
            top_k=TOP_K,
            candidate_patches=index["candidate_patches"],
        )

        for result in results:

            prediction_rows.append({
                "query_id": query["id"],
                "query_project": project,
                "query_gold_comment": query["msg"],
                "query_patch": query["patch"],
                **result,
            })

        if (
            query_number % 5 == 0
            or query_number == len(queries)
        ):
            logging.info(
                "Processed %d/%d queries.",
                query_number,
                len(queries),
            )

    ranking_seconds = time.perf_counter() - ranking_start

    # -----------------------------------------------------
    # 5. SAVE DIAGNOSTIC PREDICTIONS
    # -----------------------------------------------------

    predictions = pd.DataFrame(prediction_rows)

    prediction_path = (
        OUTPUT_DIR
        / f"diagnostic_predictions_{split_type}_{timestamp}.csv"
    )

    predictions.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig",
    )

    logging.info("Diagnostic predictions saved: %s", prediction_path)

    # -----------------------------------------------------
    # 6. VALIDATE PREDICTIONS
    # -----------------------------------------------------

    expected_per_query = {
        q["id"]: min(
            TOP_K,
            len(project_indexes[q["project_name"]]["corpus"]),
        )
        for q in queries
    }

    expected_predictions = sum(expected_per_query.values())

    row_count_valid = (
        len(predictions) == expected_predictions
    )

    ranks_valid = (
        not predictions.empty
        and predictions["rank"].between(1, TOP_K).all()
    )

    diagnostic_columns = [
        "patch_bm25_score",
        "path_bm25_score",
        "import_bm25_score",
        "combined_bm25_score",
        "patch_similarity",
    ]

    diagnostic_values_finite = (
        not predictions.empty
        and all(
            np.isfinite(
                pd.to_numeric(predictions[column], errors="coerce")
            ).all()
            for column in diagnostic_columns
        )
    )

    combined_score_consistent = (
        np.allclose(
            predictions["combined_bm25_score"].to_numpy(dtype=float),
            predictions["bm25_score"].to_numpy(dtype=float),
            rtol=0,
            atol=0,
        )
        if not predictions.empty
        else False
    )

    candidate_ids_valid = (
        not predictions.empty
        and predictions["candidate_id"].isin(corpus_ids).all()
    )

    project_valid = (
        not predictions.empty
        and (
            predictions["query_project"]
            == predictions["candidate_project"]
        ).all()
    )

    duplicate_pairs = predictions.duplicated(
        ["query_id", "candidate_id"]
    ).sum()

    no_duplicate_pairs = duplicate_pairs == 0

    per_query_counts = predictions.groupby("query_id").size()

    all_queries_ranked = (
        len(per_query_counts) == len(queries)
        and all(
            per_query_counts.get(query_id, 0) == expected_count
            for query_id, expected_count in expected_per_query.items()
        )
    )

    missing_comments = (
        int(predictions["recommended_comment"].isna().sum())
        if not predictions.empty
        else -1
    )

    comments_valid = missing_comments == 0

    required_columns = [
        "query_id",
        "query_project",
        "query_gold_comment",
        "query_patch",
        "candidate_id",
        "candidate_project",
        "recommended_comment",
        "candidate_patch",
        "rank",
        "patch_bm25_score",
        "path_bm25_score",
        "import_bm25_score",
        "combined_bm25_score",
        "bm25_score",
        "patch_similarity",
    ]

    required_columns_valid = all(
        column in predictions.columns
        for column in required_columns
    )

    checks = {
        "expected_row_count": bool(row_count_valid),
        "valid_ranks": bool(ranks_valid),
        "finite_diagnostic_scores": bool(diagnostic_values_finite),
        "combined_score_matches_legacy_bm25_score": bool(
            combined_score_consistent
        ),
        "candidate_ids_belong_to_sampled_corpus": bool(
            candidate_ids_valid
        ),
        "same_project_retrieval": bool(project_valid),
        "no_duplicate_query_candidate_pairs": bool(
            no_duplicate_pairs
        ),
        "all_queries_have_expected_predictions": bool(
            all_queries_ranked
        ),
        "no_missing_recommended_comments": bool(comments_valid),
        "required_diagnostic_columns_present": bool(
            required_columns_valid
        ),
    }

    status = (
        "PASS"
        if all(checks.values())
        else "FAIL"
    )

    # -----------------------------------------------------
    # 7. PROJECT-LEVEL SUMMARY
    # -----------------------------------------------------

    project_summary = {}

    for project in projects_to_index:

        project_queries = [
            query for query in queries
            if query["project_name"] == project
        ]

        project_summary[project] = {
            "corpus_records": len(
                project_indexes[project]["corpus"]
            ),
            "query_records": len(project_queries),
        }

    # -----------------------------------------------------
    # 8. DIAGNOSTIC STATISTICS
    # -----------------------------------------------------

    diagnostics = create_diagnostic_summary(predictions)

    # -----------------------------------------------------
    # 9. SAVE EXPERIMENT REPORT
    # -----------------------------------------------------

    total_seconds = time.perf_counter() - started

    report_path = (
        OUTPUT_DIR
        / f"diagnostic_report_{split_type}_{timestamp}.json"
    )

    markdown_path = (
        OUTPUT_DIR
        / f"diagnostic_summary_{split_type}_{timestamp}.md"
    )

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "project_specific_retrieval_diagnostics",
        "split_type": split_type,
        "random_seed": RANDOM_SEED,

        "sampling": {
            "corpus_sample_per_project": CORPUS_SAMPLE_PER_PROJECT,
            "query_sample_size": QUERY_SAMPLE_SIZE,
            "sampled_corpus_records": len(corpus),
            "sampled_query_records": len(queries),
        },

        "projects": project_summary,

        "retrieval": {
            "method": "Structured BM25 with patch-based reranking",
            "patch_weight": FIELD_WEIGHTS["patch"],
            "path_weight": FIELD_WEIGHTS["path"],
            "import_weight": FIELD_WEIGHTS["import_tokens"],
            "candidate_pool_size": CANDIDATE_POOL_SIZE,
            "top_k": TOP_K,
            "project_restricted_retrieval": True,
        },

        "diagnostics": diagnostics,

        "prediction_integrity": {
            "expected_prediction_rows": expected_predictions,
            "actual_prediction_rows": len(predictions),
            "unique_query_ids": len(query_ids),
            "unique_corpus_ids": len(corpus_ids),
            "corpus_query_id_overlap": len(
                corpus_ids.intersection(query_ids)
            ),
            "duplicate_query_candidate_pairs": int(
                duplicate_pairs
            ),
            "missing_recommended_comments": missing_comments,
        },

        "timing_seconds": {
            "index_construction": round(index_seconds, 3),
            "ranking": round(ranking_seconds, 3),
            "total": round(total_seconds, 3),
        },

        "checks": checks,

        "prediction_file": str(prediction_path),
        "json_report_file": str(report_path),
        "markdown_report_file": str(markdown_path),
        "log_file": str(log_path),
        "status": status,

        "note": (
            "Diagnostic sampled experiment only. "
            "This is not comparable to the paper's full evaluation. "
            "Ranking logic is intended to remain unchanged."
        ),
    }

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    write_markdown_report(report, markdown_path)

    # -----------------------------------------------------
    # 10. FINAL LOGGING
    # -----------------------------------------------------

    logging.info("=" * 60)
    logging.info("DIAGNOSTIC VALIDATION SUMMARY")
    logging.info("=" * 60)

    logging.info("Split type: %s", split_type)
    logging.info("Expected prediction rows: %d", expected_predictions)
    logging.info("Actual prediction rows: %d", len(predictions))

    for check, passed in checks.items():
        logging.info("%s: %s", check, "PASS" if passed else "FAIL")

    logging.info("JSON report saved: %s", report_path)
    logging.info("Markdown report saved: %s", markdown_path)
    logging.info("Validation status: %s", status)

    if status != "PASS":
        raise RuntimeError(
            "Diagnostic validation failed. "
            "Inspect the generated report and log."
        )

    logging.info("All diagnostic validation checks passed.")


# ---------------------------------------------------------
# COMMAND-LINE ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run RevCom retrieval diagnostics."
    )

    parser.add_argument(
        "--split",
        choices=["primary", "secondary"],
        default="primary",
        help="Choose the data split protocol.",
    )

    args = parser.parse_args()

    main(split_type=args.split)

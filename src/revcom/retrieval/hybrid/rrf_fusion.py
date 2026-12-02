
"""Reciprocal Rank Fusion for BM25 and dense RevCom retrieval."""

import argparse
import logging
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[4]

BM25_PATH = (
    ROOT
    / "results"
    / "retrieval"
    / "full_predictions_secondary_normalized.csv"
)

DENSE_DIR = ROOT / "results" / "hybrid" / "dense"
OUTPUT_DIR = ROOT / "results" / "hybrid" / "fusion"


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def load_predictions(path, label):
    """Load and validate retrieval predictions."""

    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")

    logging.info("Loading %s predictions.", label)

    frame = pd.read_csv(
        path,
        dtype={
            "query_id": str,
            "candidate_id": str,
        },
    )

    required = {
        "query_id",
        "candidate_id",
        "rank",
        "query_project",
        "candidate_project",
        "recommended_comment",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"{label} predictions missing columns: {sorted(missing)}"
        )

    if frame.duplicated(["query_id", "candidate_id"]).any():
        raise ValueError(
            f"Duplicate query-candidate pairs in {label} predictions."
        )

    if frame[["query_id", "candidate_id", "rank"]].isna().any().any():
        raise ValueError(
            f"Missing IDs or ranks in {label} predictions."
        )

    frame["rank"] = pd.to_numeric(
        frame["rank"],
        errors="raise",
    ).astype(int)

    if (frame["rank"] < 1).any():
        raise ValueError(f"Invalid ranks in {label} predictions.")

    return frame


def calculate_rrf(
    bm25,
    dense,
    rrf_k=60,
    top_k=10,
):
    """Fuse rankings using Reciprocal Rank Fusion."""

    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    bm25_queries = set(bm25["query_id"])
    dense_queries = set(dense["query_id"])

    if bm25_queries != dense_queries:
        raise ValueError(
            "BM25 and dense query sets do not match. "
            f"BM25={len(bm25_queries)}, dense={len(dense_queries)}, "
            f"missing from dense={len(bm25_queries - dense_queries)}, "
            f"missing from BM25={len(dense_queries - bm25_queries)}."
        )

    logging.info("Calculating RRF scores with k=%d.", rrf_k)

    bm25_rank = bm25[
        ["query_id", "candidate_id", "rank"]
    ].rename(columns={"rank": "bm25_rank"})

    dense_rank = dense[
        ["query_id", "candidate_id", "rank"]
    ].rename(columns={"rank": "dense_rank"})

    # Outer join retains candidates found by either retrieval system.
    fused = bm25_rank.merge(
        dense_rank,
        on=["query_id", "candidate_id"],
        how="outer",
        validate="one_to_one",
    )

    fused["bm25_contribution"] = (
        1.0 / (rrf_k + fused["bm25_rank"])
    ).fillna(0.0)

    fused["dense_contribution"] = (
        1.0 / (rrf_k + fused["dense_rank"])
    ).fillna(0.0)

    fused["rrf_score"] = (
        fused["bm25_contribution"]
        + fused["dense_contribution"]
    )

    fused["retrieval_source"] = "both"

    fused.loc[
        fused["bm25_rank"].isna(),
        "retrieval_source",
    ] = "dense_only"

    fused.loc[
        fused["dense_rank"].isna(),
        "retrieval_source",
    ] = "bm25_only"

    fused = fused.sort_values(
        ["query_id", "rrf_score", "candidate_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    fused["rank"] = (
        fused.groupby("query_id").cumcount() + 1
    )

    fused = fused.loc[
        fused["rank"] <= top_k
    ].copy()

    return fused


def main():
    parser = argparse.ArgumentParser(
        description="Fuse BM25 and dense rankings using RRF."
    )

    parser.add_argument(
        "--split",
        default="secondary",
        choices=["primary", "secondary"],
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    configure_logging()

    bm25_path = (
        BM25_PATH
        if args.split == "secondary"
        else ROOT
        / "results"
        / "retrieval"
        / "full_predictions_primary_normalized.csv"
    )

    dense_path = (
        DENSE_DIR
        / f"dense_predictions_{args.split}_full.csv"
    )

    bm25 = load_predictions(bm25_path, "BM25")
    dense = load_predictions(dense_path, "Dense")

    logging.info(
        "BM25 rows: %d | queries: %d",
        len(bm25),
        bm25["query_id"].nunique(),
    )

    logging.info(
        "Dense rows: %d | queries: %d",
        len(dense),
        dense["query_id"].nunique(),
    )

    fused = calculate_rrf(
        bm25=bm25,
        dense=dense,
        rrf_k=args.rrf_k,
        top_k=args.top_k,
    )

    # Restore candidate and query metadata.
    metadata_columns = [
        "query_id",
        "query_project",
        "query_gold_comment",
        "candidate_id",
        "candidate_project",
        "recommended_comment",
    ]

    metadata = pd.concat(
        [
            bm25[metadata_columns],
            dense[metadata_columns],
        ],
        ignore_index=True,
    ).drop_duplicates(
        subset=["query_id", "candidate_id"],
        keep="first",
    )

    fused = fused.merge(
        metadata,
        on=["query_id", "candidate_id"],
        how="left",
        validate="one_to_one",
    )

    if fused["recommended_comment"].isna().any():
        raise ValueError("Missing candidate comments after metadata merge.")

    fused = fused[
        [
            "query_id",
            "query_project",
            "query_gold_comment",
            "rank",
            "candidate_id",
            "candidate_project",
            "recommended_comment",
            "rrf_score",
            "bm25_rank",
            "dense_rank",
            "bm25_contribution",
            "dense_contribution",
            "retrieval_source",
        ]
    ]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"hybrid_rrf_predictions_{args.split}_k{args.rrf_k}_top{args.top_k}.csv"
    )

    fused.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    logging.info("Saved hybrid predictions: %s", output_path)
    logging.info("Output rows: %d", len(fused))
    logging.info("Unique queries: %d", fused["query_id"].nunique())

    logging.info("Retrieval source distribution:")
    logging.info(
        "\n%s",
        fused["retrieval_source"].value_counts().to_string(),
    )

    logging.info("=" * 60)
    logging.info("RRF FUSION COMPLETED")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()

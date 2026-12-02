
"""Run RevCom evaluation on saved retrieval predictions.

Metrics:
- Perfect Prediction (PP)
- Official BLEU
- Word-tokenized BLEU (diagnostic)
- Official Semantic Similarity
- Corrected Semantic Similarity

Cutoffs: Top-1, Top-3, Top-5, Top-10
"""

import argparse
import json
import logging
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.revcom.evaluation.embedding_manager import EmbeddingManager
from src.revcom.evaluation.metrics import (
    evaluate_query_bleu_pp,
    official_semantic_similarity,
    corrected_semantic_similarity,
)


ROOT = Path(__file__).resolve().parents[3]

OUTPUT_ROOT = ROOT / "results" / "evaluation"

CUTOFFS = [1, 3, 5, 10]

REQUIRED_COLUMNS = [
    "query_id",
    "query_gold_comment",
    "rank",
    "candidate_id",
    "recommended_comment",
]


def configure_logging(log_path: Path):
    """Configure console and file logging."""

    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def load_predictions(input_path: Path) -> list[dict]:
    """Load, validate and group predictions by query ID."""

    if not input_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {input_path}"
        )

    df = pd.read_csv(
        input_path,
        dtype={
            "query_id": "string",
            "candidate_id": "string",
        },
        keep_default_na=False,
    )

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Prediction file is empty.")

    df["rank"] = pd.to_numeric(
        df["rank"],
        errors="raise",
    ).astype(int)

    if (df["rank"] < 1).any():
        raise ValueError("Ranks must be positive integers.")

    if df["query_id"].eq("").any():
        raise ValueError("Missing query IDs detected.")

    if df["candidate_id"].eq("").any():
        raise ValueError("Missing candidate IDs detected.")

    if df["recommended_comment"].eq("").any():
        raise ValueError("Empty recommended comments detected.")

    if df["query_gold_comment"].eq("").any():
        raise ValueError("Empty gold comments detected.")

    if df.duplicated(["query_id", "rank"]).any():
        raise ValueError(
            "Duplicate query/rank combinations detected."
        )

    if df.duplicated(["query_id", "candidate_id"]).any():
        raise ValueError(
            "Duplicate query/candidate pairs detected."
        )

    grouped = []

    for query_id, group in df.groupby(
        "query_id",
        sort=False,
    ):

        group = group.sort_values("rank")

        gold_comments = group["query_gold_comment"].unique()

        if len(gold_comments) != 1:
            raise ValueError(
                f"Inconsistent gold comments for query {query_id}."
            )

        ranks = group["rank"].tolist()

        expected_ranks = list(range(1, len(ranks) + 1))

        if ranks != expected_ranks:
            raise ValueError(
                f"Non-contiguous ranks for query {query_id}: {ranks}"
            )

        grouped.append({
            "query_id": str(query_id),
            "gold": str(gold_comments[0]),
            "predictions": group[
                "recommended_comment"
            ].astype(str).tolist(),
        })

    return grouped


def preload_embeddings(
    groups: list[dict],
    embedding_manager: EmbeddingManager,
):
    """Encode all unique comments once, using small batches."""

    texts = []

    for group in groups:
        texts.append(group["gold"])
        texts.extend(group["predictions"])

    unique_texts = list(dict.fromkeys(texts))

    logging.info(
        "Unique comments requiring embeddings: %d",
        len(unique_texts),
    )

    logging.info("Precomputing Sentence-BERT embeddings.")

    start = time.perf_counter()

    embedding_manager.encode_texts(unique_texts)

    elapsed = time.perf_counter() - start

    logging.info(
        "Embedding generation completed in %.2f seconds.",
        elapsed,
    )

    return {
        "unique_text_count": len(unique_texts),
        "embedding_generation_seconds": round(elapsed, 3),
    }


def evaluate_groups(
    groups: list[dict],
    embedding_manager: EmbeddingManager,
) -> tuple[list[dict], list[dict]]:
    """Evaluate every query at all requested cutoffs."""

    metric_rows = []
    query_rows = []

    for query_number, group in enumerate(groups, start=1):

        gold = group["gold"]
        predictions = group["predictions"]

        if len(predictions) < max(CUTOFFS):
            raise ValueError(
                f"Query {group['query_id']} has only "
                f"{len(predictions)} predictions; "
                f"at least {max(CUTOFFS)} are required."
            )

        for k in CUTOFFS:

            bleu_pp = evaluate_query_bleu_pp(
                gold,
                predictions,
                k,
            )

            ss_official = official_semantic_similarity(
                gold,
                predictions,
                k,
                embedding_manager,
            )

            ss_corrected = corrected_semantic_similarity(
                gold,
                predictions,
                k,
                embedding_manager,
            )

            query_rows.append({
                "query_id": group["query_id"],
                "k": k,
                "pp": bleu_pp["pp"],
                "bleu_official": bleu_pp["bleu_official"],
                "bleu_word_tokenized": bleu_pp[
                    "bleu_word_tokenized"
                ],
                "ss_official": ss_official,
                "ss_corrected": ss_corrected,
            })

        if query_number % 5 == 0 or query_number == len(groups):
            logging.info(
                "Evaluated %d/%d queries.",
                query_number,
                len(groups),
            )

    query_df = pd.DataFrame(query_rows)

    for k in CUTOFFS:

        subset = query_df[query_df["k"] == k]

        count = len(subset)

        metric_rows.append({
            "k": k,
            "query_count": count,
            "perfect_prediction_percentage": (
                subset["pp"].mean() * 100
            ),
            "bleu_official": subset[
                "bleu_official"
            ].mean(),
            "bleu_word_tokenized": subset[
                "bleu_word_tokenized"
            ].mean(),
            "ss_official": subset["ss_official"].mean(),
            "ss_corrected": subset["ss_corrected"].mean(),
        })

    return metric_rows, query_rows


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate RevCom retrieval predictions."
    )

    parser.add_argument(
        "--split",
        choices=["primary", "secondary"],
        required=True,
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the saved prediction CSV.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    output_dir = OUTPUT_ROOT / args.split

    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = (
        ROOT
        / "experiments"
        / "logs"
        / f"evaluation_{args.split}_{timestamp}.log"
    )

    configure_logging(log_path)

    started = time.perf_counter()

    input_path = Path(args.input)

    if not input_path.is_absolute():
        input_path = ROOT / input_path

    logging.info("=" * 60)
    logging.info("REVCOM EVALUATION")
    logging.info("=" * 60)

    logging.info("Split: %s", args.split)
    logging.info("Input: %s", input_path)

    # 1. Load predictions

    groups = load_predictions(input_path)

    logging.info("Queries loaded: %d", len(groups))

    # 2. Automatically select the evaluation device

    device = "cuda" if torch.cuda.is_available() else "cpu"

    logging.info("Selected evaluation device: %s", device)

    if device == "cuda":
        logging.info(
            "GPU: %s",
            torch.cuda.get_device_name(0),
        )

    # 3. Initialize the exact paper model

    embedding_manager = EmbeddingManager(
        model_name="stsb-roberta-large",
        device=device,
        batch_size=args.batch_size,
    )

    # 4. Precompute embeddings

    embedding_stats = preload_embeddings(
        groups,
        embedding_manager,
    )

    # 5. Evaluate all metrics

    metric_rows, query_rows = evaluate_groups(
        groups,
        embedding_manager,
    )

    # 6. Save results

    summary_df = pd.DataFrame(metric_rows)
    query_df = pd.DataFrame(query_rows)

    summary_path = (
        output_dir
        / f"evaluation_summary_{timestamp}.csv"
    )

    query_path = (
        output_dir
        / f"evaluation_per_query_{timestamp}.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    query_df.to_csv(
        query_path,
        index=False,
        encoding="utf-8-sig",
    )

    # 7. Save JSON report

    total_seconds = time.perf_counter() - started

    report = {
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "experiment": "revcom_evaluation",

        "split": args.split,

        "input_prediction_file": str(input_path),

        "model": {
            "name": "stsb-roberta-large",
            "device": device,
            "batch_size": args.batch_size,
        },

        "evaluation": {
            "cutoffs": CUTOFFS,
            "query_count": len(groups),
            "metrics": metric_rows,
        },

        "embedding_statistics": embedding_stats,

        "embedding_cache": embedding_manager.cache_info(),

        "timing_seconds": {
            "total": round(total_seconds, 3),
        },

        "output_files": {
            "summary": str(summary_path),
            "per_query": str(query_path),
            "log": str(log_path),
        },

        "notes": [
            "BLEU official preserves the raw-string NLTK behavior.",
            "Word-tokenized BLEU is diagnostic only.",
            "Official SS preserves the exact-match early-break behavior.",
            "Corrected SS includes exact-match candidates.",
            "Results from this sampled validation are not comparable "
            "to the paper's full-dataset results.",
        ],
    }

    report_path = (
        output_dir
        / f"evaluation_report_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    # 8. Print summary

    logging.info("=" * 60)
    logging.info("EVALUATION RESULTS")
    logging.info("=" * 60)

    for row in metric_rows:

        logging.info(
            "Top-%d | PP: %.2f%% | BLEU: %.4f | "
            "SS official: %.4f | SS corrected: %.4f",
            row["k"],
            row["perfect_prediction_percentage"],
            row["bleu_official"],
            row["ss_official"],
            row["ss_corrected"],
        )

    logging.info("Summary: %s", summary_path)
    logging.info("Per-query results: %s", query_path)
    logging.info("JSON report: %s", report_path)
    logging.info("Evaluation completed in %.2f seconds.", total_seconds)


if __name__ == "__main__":
    main()

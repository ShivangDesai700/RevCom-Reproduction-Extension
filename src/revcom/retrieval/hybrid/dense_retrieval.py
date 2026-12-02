
"""Full-corpus dense retrieval for the RevCom hybrid experiment."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.revcom.retrieval.data_loader import load_data


ROOT = Path(__file__).resolve().parents[4]

EMBEDDING_DIR = ROOT / "results" / "hybrid" / "embeddings"
OUTPUT_DIR = ROOT / "results" / "hybrid" / "dense"

def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def align_embeddings(frame, archive, label):
    """Align stored embeddings with dataframe records using exact IDs."""

    stored_ids = archive["ids"].astype(str).tolist()
    frame_ids = frame["id"].astype(str).tolist()

    if len(stored_ids) != len(set(stored_ids)):
        raise ValueError(f"Duplicate IDs in {label} embeddings.")

    id_to_index = {
        record_id: index
        for index, record_id in enumerate(stored_ids)
    }

    missing = [
        record_id
        for record_id in frame_ids
        if record_id not in id_to_index
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} {label} records have no embeddings."
        )

    indices = [
        id_to_index[record_id]
        for record_id in frame_ids
    ]

    embeddings = archive["embeddings"][indices]

    if not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite {label} embeddings found.")

    return embeddings.astype(np.float32)


def run_dense_retrieval(
    corpus,
    queries,
    corpus_embeddings,
    query_embeddings,
    top_k,
    batch_size,
    device,
):
    """Search the complete corpus using batched cosine similarity."""

    if top_k < 1 or top_k > len(corpus):
        raise ValueError("Invalid top_k value.")

    corpus_ids = corpus["id"].astype(str).to_numpy()
    corpus_projects = corpus["project_name"].astype(str).to_numpy()
    corpus_comments = corpus["msg"].fillna("").astype(str).to_numpy()

    query_ids = queries["id"].astype(str).to_numpy()
    query_projects = queries["project_name"].astype(str).to_numpy()
    query_comments = queries["msg"].fillna("").astype(str).to_numpy()

    corpus_tensor = torch.from_numpy(
        corpus_embeddings
    ).to(device)

    query_tensor = torch.from_numpy(
        query_embeddings
    ).to(device)

    results = []

    logging.info(
        "Dense search: %d queries against %d corpus records.",
        len(queries),
        len(corpus),
    )

    logging.info(
        "Top-k: %d | Query batch size: %d | Device: %s",
        top_k,
        batch_size,
        device,
    )

    for start in range(0, len(queries), batch_size):
        end = min(start + batch_size, len(queries))

        query_batch = query_tensor[start:end]

        # Embeddings are already L2-normalized.
        # Matrix multiplication therefore calculates cosine similarity.
        similarities = torch.matmul(
            query_batch,
            corpus_tensor.T,
        )

        scores, indices = torch.topk(
            similarities,
            k=top_k,
            dim=1,
            largest=True,
            sorted=True,
        )

        scores = scores.cpu().numpy()
        indices = indices.cpu().numpy()

        for local_index in range(end - start):
            query_index = start + local_index

            for rank, (candidate_index, score) in enumerate(
                zip(indices[local_index], scores[local_index]),
                start=1,
            ):
                results.append({
                    "query_id": query_ids[query_index],
                    "query_project": query_projects[query_index],
                    "query_gold_comment": query_comments[query_index],
                    "rank": rank,
                    "candidate_id": corpus_ids[candidate_index],
                    "candidate_project": corpus_projects[candidate_index],
                    "recommended_comment": corpus_comments[candidate_index],
                    "cosine_similarity": float(score),
                })

        if end % (batch_size * 10) == 0 or end == len(queries):
            logging.info(
                "Processed %d / %d queries.",
                end,
                len(queries),
            )

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(
        description="Full-corpus dense retrieval for RevCom."
    )

    parser.add_argument(
        "--split",
        default="secondary",
        choices=["primary", "secondary"],
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="Number of queries for a pilot. Zero means all queries.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

    if args.sample_size < 0:
        parser.error("--sample-size cannot be negative.")

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    configure_logging()

    logging.info("Loading %s split.", args.split)

    corpus, queries = load_data(args.split)

    if args.sample_size:
        queries = queries.sample(
            n=min(args.sample_size, len(queries)),
            random_state=42,
        ).sort_index()

    logging.info(
        "Corpus records: %d | Query records: %d",
        len(corpus),
        len(queries),
    )

    corpus_path = (
        EMBEDDING_DIR
        / f"corpus_embeddings_{args.split}_full.npz"
    )

    query_path = (
        EMBEDDING_DIR
        / f"queries_embeddings_{args.split}_full.npz"
    )

    if not corpus_path.exists() or not query_path.exists():
        raise FileNotFoundError(
            "Full embedding files are missing. "
            "Generate embeddings before dense retrieval."
        )

    logging.info("Loading embedding files.")

    corpus_archive = np.load(corpus_path)
    query_archive = np.load(query_path)

    logging.info("Aligning corpus embeddings.")

    corpus_embeddings = align_embeddings(
        corpus,
        corpus_archive,
        "corpus",
    )

    logging.info("Aligning query embeddings.")

    query_embeddings = align_embeddings(
        queries,
        query_archive,
        "query",
    )

    logging.info(
        "Aligned shapes: corpus=%s, queries=%s",
        corpus_embeddings.shape,
        query_embeddings.shape,
    )

    results = run_dense_retrieval(
        corpus=corpus,
        queries=queries,
        corpus_embeddings=corpus_embeddings,
        query_embeddings=query_embeddings,
        top_k=args.top_k,
        batch_size=args.batch_size,
        device=args.device,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        f"_sample{args.sample_size}"
        if args.sample_size
        else "_full"
    )

    output_path = (
        OUTPUT_DIR
        / f"dense_predictions_{args.split}{suffix}.csv"
    )

    results.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    logging.info("Saved predictions: %s", output_path)
    logging.info("Prediction rows: %d", len(results))
    logging.info("Unique queries: %d", results["query_id"].nunique())

    logging.info("=" * 60)
    logging.info("DENSE RETRIEVAL COMPLETED")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()

"""Chunked MiniLM embedding generation for the RevCom hybrid experiment."""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.revcom.retrieval.data_loader import load_data


ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = ROOT / "results" / "hybrid" / "embeddings"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_TOKENS = 448
DEFAULT_OVERLAP = 64


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def split_into_chunks(text, tokenizer, chunk_tokens, overlap):
    """Split text into overlapping tokenizer-token chunks."""
    token_ids = tokenizer.encode(
        str(text),
        add_special_tokens=False,
        truncation=False,
    )

    if not token_ids:
        return [""]

    step = chunk_tokens - overlap
    chunks = []

    for start in range(0, len(token_ids), step):
        chunk_ids = token_ids[start:start + chunk_tokens]

        if not chunk_ids:
            break

        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        chunks.append(chunk_text)

        if start + chunk_tokens >= len(token_ids):
            break

    return chunks


def generate_embeddings(
    texts,
    model,
    batch_size,
    chunk_tokens,
    overlap,
    label,
):
    """Generate one normalized embedding per original text."""
    tokenizer = model.tokenizer

    all_chunks = []
    chunk_owners = []
    chunk_counts = np.zeros(len(texts), dtype=np.int32)

    for doc_index, text in enumerate(texts):
        chunks = split_into_chunks(
            text,
            tokenizer,
            chunk_tokens,
            overlap,
        )

        chunk_counts[doc_index] = len(chunks)

        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_owners.append(doc_index)

    logging.info(
        "%s: %d documents produced %d chunks.",
        label,
        len(texts),
        len(all_chunks),
    )

    chunk_embeddings = model.encode(
        all_chunks,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    dimension = model.get_embedding_dimension()

    document_embeddings = np.zeros(
        (len(texts), dimension),
        dtype=np.float32,
    )

    owners = np.asarray(chunk_owners, dtype=np.int64)

    np.add.at(
        document_embeddings,
        owners,
        chunk_embeddings.astype(np.float32),
    )

    document_embeddings /= chunk_counts[:, None]

    # Normalize the aggregated document embeddings.
    norms = np.linalg.norm(
        document_embeddings,
        axis=1,
        keepdims=True,
    )

    document_embeddings /= np.maximum(norms, 1e-12)

    return document_embeddings, chunk_counts


def save_embeddings(
    embeddings,
    ids,
    projects,
    chunk_counts,
    output_path,
):
    """Save embeddings and their corresponding record metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        embeddings=embeddings.astype(np.float32),
        ids=np.asarray(ids, dtype=str),
        projects=np.asarray(projects, dtype=str),
        chunk_counts=chunk_counts,
    )

    logging.info("Saved embeddings: %s", output_path)
    logging.info("Embedding shape: %s", embeddings.shape)


def main():
    parser = argparse.ArgumentParser(
        description="Generate chunked MiniLM embeddings for RevCom."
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
        help="Number of records per split for a pilot. Zero means full dataset.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=DEFAULT_CHUNK_TOKENS,
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

    if args.sample_size < 0:
        parser.error("--sample-size cannot be negative.")

    if args.chunk_tokens < 1 or args.chunk_tokens + 2 > 512:
        parser.error("Chunk size must leave room for model special tokens.")

    if args.overlap < 0 or args.overlap >= args.chunk_tokens:
        parser.error("Overlap must be non-negative and smaller than chunk size.")

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    configure_logging()

    logging.info("Loading %s split.", args.split)

    corpus, queries = load_data(args.split)

    if args.sample_size:
        corpus = corpus.sample(
            n=min(args.sample_size, len(corpus)),
            random_state=42,
        ).sort_index()

        queries = queries.sample(
            n=min(args.sample_size, len(queries)),
            random_state=42,
        ).sort_index()

    logging.info(
        "Corpus records: %d | Query records: %d",
        len(corpus),
        len(queries),
    )

    logging.info("Loading model: %s", MODEL_NAME)

    model = SentenceTransformer(
        MODEL_NAME,
        device=args.device,
        local_files_only=True,
    )

    model.max_seq_length = 512

    logging.info("Device: %s", args.device)
    logging.info("Embedding dimension: %d", model.get_embedding_dimension())
    logging.info("Chunk tokens: %d | Overlap: %d", args.chunk_tokens, args.overlap)

    for label, frame in [
        ("corpus", corpus),
        ("queries", queries),
    ]:
        texts = frame["patch"].fillna("").astype(str).tolist()

        embeddings, chunk_counts = generate_embeddings(
            texts=texts,
            model=model,
            batch_size=args.batch_size,
            chunk_tokens=args.chunk_tokens,
            overlap=args.overlap,
            label=label,
        )

        suffix = (
            f"_sample{args.sample_size}"
            if args.sample_size
            else "_full"
        )

        output_path = (
            OUTPUT_DIR
            / f"{label}_embeddings_{args.split}{suffix}.npz"
        )

        save_embeddings(
            embeddings=embeddings,
            ids=frame["id"].astype(str).tolist(),
            projects=frame["project_name"].astype(str).tolist(),
            chunk_counts=chunk_counts,
            output_path=output_path,
        )

        logging.info(
            "%s average chunks per patch: %.2f",
            label,
            float(chunk_counts.mean()),
        )

    logging.info("=" * 60)
    logging.info("EMBEDDING GENERATION COMPLETED")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()

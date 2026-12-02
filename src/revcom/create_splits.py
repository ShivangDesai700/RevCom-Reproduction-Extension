
"""Create reproducible within-project corpus/query splits.

Raw data is read without modification. Records sharing the same exact
patch within a project are assigned to the same split to prevent leakage.
"""

from pathlib import Path
import hashlib
import json
import logging
from datetime import datetime, timezone

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "dataset.csv"
OUTPUT_DIR = ROOT / "data" / "splits"
RESULTS_DIR = ROOT / "results" / "split_audit"
LOG_DIR = ROOT / "experiments" / "logs"

SEED = 8
CORPUS_RATIO = 0.70
REQUIRED_COLUMNS = {"id", "patch", "project_name"}


def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "create_splits.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def patch_hash(value):
    """Create a stable fingerprint of the exact patch text."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def main():
    setup_logging()

    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Read IDs as strings to avoid changing their representation.
    df = pd.read_csv(RAW_FILE, dtype={"id": "string"})

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df["id"].isna().any():
        raise ValueError("Missing record IDs found; stopping.")

    if df["id"].duplicated().any():
        raise ValueError("Duplicate record IDs found; stopping.")

    if df["project_name"].isna().any():
        raise ValueError("Missing project names found; stopping.")

    if df["patch"].isna().any():
        raise ValueError(
            "Missing patch values found. Review them before splitting."
        )

    # Exact patch identity is used here. No text normalization is applied.
    df["_patch_hash"] = df["patch"].map(patch_hash)

    rng = np.random.default_rng(SEED)
    assignments = []
    project_summary = []

    for project, project_df in df.groupby("project_name", sort=True):
        unique_hashes = project_df["_patch_hash"].drop_duplicates().to_numpy()
        shuffled_hashes = rng.permutation(unique_hashes)

        if len(shuffled_hashes) < 2:
            raise ValueError(
                f"Project {project!r} has fewer than 2 unique patches."
            )

        # Assign approximately 70% of patch groups to the corpus.
        n_corpus_groups = int(np.floor(len(shuffled_hashes) * CORPUS_RATIO))
        n_corpus_groups = max(1, min(n_corpus_groups, len(shuffled_hashes) - 1))

        corpus_hashes = set(shuffled_hashes[:n_corpus_groups])
        query_hashes = set(shuffled_hashes[n_corpus_groups:])

        if corpus_hashes & query_hashes:
            raise AssertionError(f"Patch-group overlap in project {project}")

        project_assignments = project_df[["id", "project_name", "_patch_hash"]].copy()
        project_assignments["split"] = project_assignments["_patch_hash"].map(
            lambda value: "corpus" if value in corpus_hashes else "query"
        )
        assignments.append(project_assignments)

        corpus_rows = int((project_assignments["split"] == "corpus").sum())
        query_rows = int((project_assignments["split"] == "query").sum())

        project_summary.append({
            "project_name": project,
            "total_rows": int(len(project_df)),
            "unique_patch_groups": int(len(unique_hashes)),
            "corpus_patch_groups": int(len(corpus_hashes)),
            "query_patch_groups": int(len(query_hashes)),
            "corpus_rows": corpus_rows,
            "query_rows": query_rows,
            "corpus_row_percentage": round(100 * corpus_rows / len(project_df), 2),
            "query_row_percentage": round(100 * query_rows / len(project_df), 2),
        })

    split_df = pd.concat(assignments, ignore_index=True)

    # Leakage check: each project/patch hash must appear in exactly one split.
    overlap = (
        split_df.groupby(["project_name", "_patch_hash"])["split"]
        .nunique()
    )
    if (overlap > 1).any():
        raise AssertionError("Leakage check failed: a patch occurs in both splits.")

    # Every original ID must occur exactly once in the split manifest.
    if len(split_df) != len(df) or split_df["id"].nunique() != len(df):
        raise AssertionError("Split manifest does not preserve all source IDs.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    manifest_path = OUTPUT_DIR / f"within_project_split_{run_id}.csv"
    summary_path = RESULTS_DIR / f"split_summary_{run_id}.csv"
    config_path = RESULTS_DIR / f"split_config_{run_id}.json"
    overlap_path = RESULTS_DIR / f"split_overlap_check_{run_id}.json"

    split_df[["id", "project_name", "split", "_patch_hash"]].to_csv(
        manifest_path, index=False
    )
    pd.DataFrame(project_summary).to_csv(summary_path, index=False)

    config = {
        "run_id": run_id,
        "source_file": str(RAW_FILE),
        "seed": SEED,
        "corpus_ratio_target": CORPUS_RATIO,
        "grouping": "exact patch text, separately within each project",
        "patch_normalization": "none",
        "rows_in_source": int(len(df)),
        "rows_in_manifest": int(len(split_df)),
        "unique_source_ids": int(df["id"].nunique()),
        "leakage_check": "passed",
        "id_preservation_check": "passed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "The target is 70% of patch groups, not necessarily 70% of rows. "
            "This is a reproducible leakage-controlled split design; validate "
            "against the paper's exact split behavior before claiming exact reproduction."
        ),
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    overlap_report = {
        "run_id": run_id,
        "patch_group_overlap_count": 0,
        "source_rows": int(len(df)),
        "manifest_rows": int(len(split_df)),
        "source_ids_preserved": True,
        "status": "PASS",
    }
    overlap_path.write_text(
        json.dumps(overlap_report, indent=2), encoding="utf-8"
    )

    logging.info("Split creation completed.")
    logging.info("Source rows: %s", len(df))
    logging.info("Manifest: %s", manifest_path)
    logging.info("Summary: %s", summary_path)
    logging.info("Configuration: %s", config_path)
    logging.info("Overlap report: %s", overlap_path)
    logging.info("Review the summary before proceeding to retrieval.")


if __name__ == "__main__":
    main()

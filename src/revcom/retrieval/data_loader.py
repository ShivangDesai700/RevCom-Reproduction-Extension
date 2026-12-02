
"""Load and validate both RevCom split protocols."""

from pathlib import Path
import json
import logging
from datetime import datetime, timezone

import pandas as pd


# =========================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

RAW_DATA_PATH = ROOT / "data" / "raw" / "dataset.csv"

SPLIT_MANIFESTS = {
    "primary": (
        ROOT / "data" / "splits"
        / "global_shuffled_split_20261112T044852Z.csv"
    ),
    "secondary": (
        ROOT / "data" / "splits"
        / "within_project_split_20261031T194137Z.csv"
    ),
}

OUTPUT_DIR = ROOT / "results" / "retrieval"
LOG_DIR = ROOT / "experiments" / "logs"

REQUIRED_SOURCE_COLUMNS = {
    "id",
    "msg",
    "patch",
    "oldf",
    "path",
    "import_tokens",
    "project_name",
    "methods",
}

REQUIRED_MANIFEST_COLUMNS = {
    "id",
    "project_name",
    "split",
}


# =========================================================
# 2. LOGGING
# =========================================================

def configure_logging(split_type: str) -> None:
    """Create a separate log file for each loader run."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    log_path = LOG_DIR / (
        f"data_loader_{split_type}_{timestamp}.log"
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


# =========================================================
# 3. LOAD AND VALIDATE DATA
# =========================================================

def load_data(
    split_type: str = "primary",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load source data and return validated corpus/query DataFrames.

    primary:
        Global shuffled 70:30 split.

    secondary:
        Within-project patch-grouped split.
    """

    # -----------------------------------------------------
    # Validate requested split type
    # -----------------------------------------------------

    if split_type not in SPLIT_MANIFESTS:
        raise ValueError(
            f"Unknown split type: {split_type}. "
            f"Choose from {list(SPLIT_MANIFESTS)}."
        )

    manifest_path = SPLIT_MANIFESTS[split_type]

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}"
        )

    logging.info("Loading split type: %s", split_type)
    logging.info("Loading source dataset.")

    # -----------------------------------------------------
    # Read source and manifest
    # -----------------------------------------------------

    source = pd.read_csv(
        RAW_DATA_PATH,
        dtype={"id": "string"},
        low_memory=False,
    )

    manifest = pd.read_csv(
        manifest_path,
        dtype={"id": "string"},
        low_memory=False,
    )

    # -----------------------------------------------------
    # Required column validation
    # -----------------------------------------------------

    missing_source = (
        REQUIRED_SOURCE_COLUMNS - set(source.columns)
    )

    missing_manifest = (
        REQUIRED_MANIFEST_COLUMNS - set(manifest.columns)
    )

    if missing_source:
        raise ValueError(
            "Source dataset is missing columns: "
            f"{sorted(missing_source)}"
        )

    if missing_manifest:
        raise ValueError(
            "Manifest is missing columns: "
            f"{sorted(missing_manifest)}"
        )

    # -----------------------------------------------------
    # Normalize patch hash column
    # -----------------------------------------------------

    if "patch_hash" not in manifest.columns:

        if "_patch_hash" in manifest.columns:
            manifest = manifest.rename(
                columns={
                    "_patch_hash": "patch_hash"
                }
            )

        else:
            raise ValueError(
                "Manifest must contain either "
                "'patch_hash' or '_patch_hash'."
            )

    # -----------------------------------------------------
    # ID validation
    # -----------------------------------------------------

    if source["id"].isna().any():
        raise ValueError(
            "Missing IDs in source dataset."
        )

    if manifest["id"].isna().any():
        raise ValueError(
            "Missing IDs in manifest."
        )

    if source["id"].duplicated().any():
        raise ValueError(
            "Duplicate IDs found in source dataset."
        )

    if manifest["id"].duplicated().any():
        raise ValueError(
            "Duplicate IDs found in split manifest."
        )

    # -----------------------------------------------------
    # Split label validation
    # -----------------------------------------------------

    if manifest["split"].isna().any():
        raise ValueError(
            "Missing split labels found."
        )

    if not manifest["split"].isin(
        ["corpus", "query"]
    ).all():
        raise ValueError(
            "Manifest contains invalid split labels."
        )

    # -----------------------------------------------------
    # Source/manifest ID integrity
    # -----------------------------------------------------

    source_ids = set(source["id"])
    manifest_ids = set(manifest["id"])

    if source_ids != manifest_ids:

        missing_from_manifest = len(
            source_ids - manifest_ids
        )

        missing_from_source = len(
            manifest_ids - source_ids
        )

        raise ValueError(
            "Source/manifest ID mismatch: "
            f"{missing_from_manifest} source IDs missing "
            "from manifest; "
            f"{missing_from_source} manifest IDs missing "
            "from source."
        )

    # -----------------------------------------------------
    # Merge source records with split assignments
    # -----------------------------------------------------

    assignments = manifest[
        [
            "id",
            "project_name",
            "split",
            "patch_hash",
        ]
    ].copy()

    merged = source.merge(
        assignments,
        on="id",
        how="inner",
        suffixes=("_source", "_manifest"),
        validate="one_to_one",
    )

    if len(merged) != len(source):
        raise ValueError(
            "Join changed source row count: "
            f"source={len(source)}, "
            f"joined={len(merged)}"
        )

    # -----------------------------------------------------
    # Project consistency
    # -----------------------------------------------------

    project_match = (
        merged["project_name_source"].astype("string")
        ==
        merged["project_name_manifest"].astype("string")
    )

    if not project_match.all():
        raise ValueError(
            "Project names disagree between "
            "source dataset and manifest."
        )

    merged = merged.rename(
        columns={
            "project_name_source": "project_name"
        }
    )

    merged = merged.drop(
        columns=["project_name_manifest"]
    )

    # -----------------------------------------------------
    # Patch hash consistency
    # -----------------------------------------------------

    import hashlib

    def calculate_patch_hash(value):
        if pd.isna(value):
            value = ""

        return hashlib.sha256(
            str(value).encode("utf-8")
        ).hexdigest()

    expected_hashes = merged["patch"].apply(
        calculate_patch_hash
    )

    if not (
        expected_hashes == merged["patch_hash"]
    ).all():
        raise ValueError(
            "Patch hashes disagree between source "
            "dataset and split manifest."
        )

    # -----------------------------------------------------
    # Extract corpus and query
    # -----------------------------------------------------

    corpus = merged.loc[
        merged["split"] == "corpus"
    ].copy()

    query = merged.loc[
        merged["split"] == "query"
    ].copy()

    if corpus.empty or query.empty:
        raise ValueError(
            "Corpus or query split is empty."
        )

    if len(corpus) + len(query) != len(source):
        raise ValueError(
            "Corpus and query do not account for "
            "all source records."
        )

    # -----------------------------------------------------
    # Patch overlap analysis
    # -----------------------------------------------------

    corpus_groups = set(
        zip(
            corpus["project_name"],
            corpus["patch_hash"],
        )
    )

    query_groups = set(
        zip(
            query["project_name"],
            query["patch_hash"],
        )
    )

    overlap = corpus_groups.intersection(
        query_groups
    )

    # Grouped split must have zero overlap.
    # Shuffled split is allowed to contain overlap.

    if split_type == "secondary" and overlap:
        raise ValueError(
            "Grouped split contains patch leakage: "
            f"{len(overlap)} overlapping groups."
        )

    # -----------------------------------------------------
    # Final logging
    # -----------------------------------------------------

    logging.info(
        "Data validation completed successfully."
    )

    logging.info(
        "Corpus rows: %d",
        len(corpus),
    )

    logging.info(
        "Query rows: %d",
        len(query),
    )

    logging.info(
        "Total rows: %d",
        len(corpus) + len(query),
    )

    logging.info(
        "Project/patch groups crossing boundary: %d",
        len(overlap),
    )

    return corpus, query


# =========================================================
# 4. SAVE VALIDATION REPORT
# =========================================================

def save_report(
    corpus: pd.DataFrame,
    query: pd.DataFrame,
    split_type: str,
) -> Path:
    """Save a split-specific validation report."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    corpus_groups = set(
        zip(
            corpus["project_name"],
            corpus["patch_hash"],
        )
    )

    query_groups = set(
        zip(
            query["project_name"],
            query["patch_hash"],
        )
    )

    overlap = corpus_groups.intersection(
        query_groups
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    manifest_path = SPLIT_MANIFESTS[split_type]

    summary = {
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "split_type": split_type,

        "protocol": (
            "global_shuffled_row_level"
            if split_type == "primary"
            else "within_project_patch_grouped"
        ),

        "source_dataset": str(RAW_DATA_PATH),

        "split_manifest": str(manifest_path),

        "corpus_rows": int(len(corpus)),

        "query_rows": int(len(query)),

        "total_rows": int(
            len(corpus) + len(query)
        ),

        "corpus_projects": sorted(
            corpus["project_name"].unique().tolist()
        ),

        "query_projects": sorted(
            query["project_name"].unique().tolist()
        ),

        "corpus_unique_patch_groups": int(
            corpus[
                ["project_name", "patch_hash"]
            ].drop_duplicates().shape[0]
        ),

        "query_unique_patch_groups": int(
            query[
                ["project_name", "patch_hash"]
            ].drop_duplicates().shape[0]
        ),

        "patch_group_overlap": int(
            len(overlap)
        ),

        "status": "PASS",
    }

    report_path = (
        OUTPUT_DIR
        / f"data_loader_report_{split_type}_{timestamp}.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logging.info(
        "Validation report saved: %s",
        report_path,
    )

    return report_path


# =========================================================
# 5. MAIN
# =========================================================

def main(
    split_type: str = "primary",
) -> None:

    configure_logging(split_type)

    corpus, query = load_data(split_type)

    report_path = save_report(
        corpus,
        query,
        split_type,
    )

    logging.info("=" * 60)
    logging.info("DATA LOADER SUMMARY")
    logging.info("=" * 60)

    logging.info(
        "Split type: %s",
        split_type,
    )

    logging.info(
        "Corpus rows: %d",
        len(corpus),
    )

    logging.info(
        "Query rows: %d",
        len(query),
    )

    logging.info(
        "Total rows: %d",
        len(corpus) + len(query),
    )

    logging.info(
        "Report: %s",
        report_path,
    )

    logging.info("Status: PASS")


if __name__ == "__main__":

    # Primary experiment: official-style shuffled split.
    main(split_type="primary")


"""Create the official-style global shuffled 70:30 RevCom split.

Protocol:
    train_test_split(
        df,
        test_size=0.3,
        shuffle=True,
        random_state=8
    )

The original raw dataset is never modified.
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
SPLIT_OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"

AUDIT_DIR = PROJECT_ROOT / "results" / "split_audit"
LOG_DIR = PROJECT_ROOT / "experiments" / "logs"

TEST_SIZE = 0.30
RANDOM_STATE = 8

REQUIRED_COLUMNS = [
    "id",
    "patch",
    "project_name",
]


# ---------------------------------------------------------
# 2. LOGGING
# ---------------------------------------------------------

def setup_logging(timestamp: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_path = LOG_DIR / f"shuffled_split_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


# ---------------------------------------------------------
# 3. PATCH HASHING
# ---------------------------------------------------------

def calculate_patch_hash(value: object) -> str:
    """Calculate SHA-256 of the exact patch text."""

    if pd.isna(value):
        value = ""

    patch_text = str(value)

    return hashlib.sha256(
        patch_text.encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------
# 4. LOAD AND CHECK SOURCE DATA
# ---------------------------------------------------------

def load_dataset() -> pd.DataFrame:

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    logging.info("Loading original dataset.")

    df = pd.read_csv(
        RAW_DATA_PATH,
        dtype={"id": "string"},
    )

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df["id"].isna().any():
        raise ValueError("Dataset contains missing IDs.")

    if df["id"].duplicated().any():
        raise ValueError("Dataset contains duplicate IDs.")

    if df["project_name"].isna().any():
        raise ValueError("Dataset contains missing project names.")

    logging.info("Dataset rows: %d", len(df))
    logging.info("Unique IDs: %d", df["id"].nunique())
    logging.info(
        "Projects: %s",
        sorted(df["project_name"].astype(str).unique().tolist()),
    )

    return df


# ---------------------------------------------------------
# 5. OFFICIAL-STYLE GLOBAL SHUFFLED SPLIT
# ---------------------------------------------------------

def create_split(df: pd.DataFrame):

    logging.info("Creating global shuffled 70:30 split.")
    logging.info("Random state: %d", RANDOM_STATE)

    # This deliberately follows the official repository's
    # train_test_split procedure.
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_ids = set(train_df["id"].astype(str))
    test_ids = set(test_df["id"].astype(str))

    if train_ids.intersection(test_ids):
        raise ValueError("ID leakage detected between splits.")

    if len(train_ids) + len(test_ids) != len(df):
        raise ValueError("Some source records are missing.")

    logging.info("Corpus/training rows: %d", len(train_df))
    logging.info("Query/testing rows: %d", len(test_df))

    return train_ids, test_ids


# ---------------------------------------------------------
# 6. CREATE MANIFEST
# ---------------------------------------------------------

def create_manifest(
    df: pd.DataFrame,
    train_ids: set,
    test_ids: set,
) -> pd.DataFrame:

    manifest = pd.DataFrame()

    manifest["id"] = df["id"].astype(str)

    manifest["split"] = manifest["id"].map(
        lambda record_id: (
            "corpus" if record_id in train_ids else
            "query" if record_id in test_ids else
            None
        )
    )

    manifest["project_name"] = df["project_name"].astype(str)

    manifest["patch_hash"] = df["patch"].apply(
        calculate_patch_hash
    )

    if manifest["split"].isna().any():
        raise ValueError("Some records have no split assignment.")

    if len(manifest) != len(df):
        raise ValueError("Manifest row count does not match source.")

    return manifest


# ---------------------------------------------------------
# 7. GENERATE PROJECT SUMMARY
# ---------------------------------------------------------

def create_project_summary(
    manifest: pd.DataFrame,
) -> pd.DataFrame:

    summary = (
        manifest.groupby(
            ["project_name", "split"],
            dropna=False,
        )
        .agg(
            rows=("id", "count"),
            unique_patch_groups=("patch_hash", "nunique"),
        )
        .reset_index()
    )

    return summary


# ---------------------------------------------------------
# 8. CHECK PATCH OVERLAP
# ---------------------------------------------------------

def check_patch_overlap(
    manifest: pd.DataFrame,
) -> dict:

    corpus = manifest[manifest["split"] == "corpus"]
    query = manifest[manifest["split"] == "query"]

    corpus_hashes = set(corpus["patch_hash"])
    query_hashes = set(query["patch_hash"])

    global_overlap = corpus_hashes.intersection(query_hashes)

    project_overlaps = {}

    for project in sorted(manifest["project_name"].unique()):

        project_data = manifest[
            manifest["project_name"] == project
        ]

        project_corpus = set(
            project_data.loc[
                project_data["split"] == "corpus",
                "patch_hash",
            ]
        )

        project_query = set(
            project_data.loc[
                project_data["split"] == "query",
                "patch_hash",
            ]
        )

        overlap = project_corpus.intersection(project_query)

        project_overlaps[project] = {
            "overlapping_patch_groups": len(overlap),
        }

    return {
        "protocol": "global_shuffled_row_level",
        "global_overlapping_patch_groups": len(global_overlap),
        "global_patch_overlap_expected": True,
        "project_wise_overlap": project_overlaps,
        "note": (
            "Patch overlap is measured and reported, not treated "
            "as a failure. This is a row-level shuffled split."
        ),
    }


# ---------------------------------------------------------
# 9. SAVE RESULTS
# ---------------------------------------------------------

def save_outputs(
    manifest: pd.DataFrame,
    summary: pd.DataFrame,
    overlap_report: dict,
    timestamp: str,
) -> None:

    SPLIT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = (
        SPLIT_OUTPUT_DIR
        / f"global_shuffled_split_{timestamp}.csv"
    )

    summary_path = (
        AUDIT_DIR
        / f"global_shuffled_summary_{timestamp}.csv"
    )

    overlap_path = (
        AUDIT_DIR
        / f"global_shuffled_overlap_{timestamp}.json"
    )

    config_path = (
        AUDIT_DIR
        / f"global_shuffled_config_{timestamp}.json"
    )

    manifest.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8",
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8",
    )

    with open(overlap_path, "w", encoding="utf-8") as file:
        json.dump(
            overlap_report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    config = {
        "protocol": "official_style_global_shuffled_split",
        "source_dataset": str(RAW_DATA_PATH),
        "test_size": TEST_SIZE,
        "train_size": 1.0 - TEST_SIZE,
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "split_scope": "all_projects_combined",
        "stratify": None,
        "grouping": None,
        "timestamp_utc": timestamp,
        "manifest": str(manifest_path),
        "project_summary": str(summary_path),
        "patch_overlap_report": str(overlap_path),
    }

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logging.info("Manifest saved: %s", manifest_path)
    logging.info("Summary saved: %s", summary_path)
    logging.info("Overlap report saved: %s", overlap_path)
    logging.info("Configuration saved: %s", config_path)


# ---------------------------------------------------------
# 10. MAIN
# ---------------------------------------------------------

def main():

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    setup_logging(timestamp)

    logging.info("=" * 60)
    logging.info("REVCOM GLOBAL SHUFFLED SPLIT")
    logging.info("=" * 60)

    df = load_dataset()

    train_ids, test_ids = create_split(df)

    manifest = create_manifest(
        df,
        train_ids,
        test_ids,
    )

    summary = create_project_summary(manifest)

    overlap_report = check_patch_overlap(manifest)

    save_outputs(
        manifest,
        summary,
        overlap_report,
        timestamp,
    )

    logging.info("-" * 60)
    logging.info("FINAL SPLIT SUMMARY")
    logging.info("-" * 60)

    logging.info("Total rows: %d", len(manifest))
    logging.info(
        "Corpus rows: %d",
        (manifest["split"] == "corpus").sum(),
    )
    logging.info(
        "Query rows: %d",
        (manifest["split"] == "query").sum(),
    )
    logging.info(
        "Overlapping patch groups: %d",
        overlap_report["global_overlapping_patch_groups"],
    )

    logging.info("Split creation completed successfully.")


if __name__ == "__main__":
    main()

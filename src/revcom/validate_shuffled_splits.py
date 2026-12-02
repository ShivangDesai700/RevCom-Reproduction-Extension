
"""Validate the global shuffled RevCom split against the source dataset."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = ROOT / "data" / "raw" / "dataset.csv"

MANIFEST_PATH = (
    ROOT / "data" / "splits"
    / "global_shuffled_split_20261112T044852Z.csv"
)

OUTPUT_DIR = ROOT / "results" / "split_audit"

TEST_SIZE = 0.30
RANDOM_STATE = 8


def patch_hash(value):
    if pd.isna(value):
        value = ""
    return hashlib.sha256(
        str(value).encode("utf-8")
    ).hexdigest()


def main():

    print("=" * 60)
    print("REVCOM SHUFFLED SPLIT VALIDATION")
    print("=" * 60)

    source = pd.read_csv(
        RAW_PATH,
        dtype={"id": "string"},
    )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"id": "string"},
    )

    checks = {}

    # 1. Row and ID integrity
    checks["source_rows"] = len(source)
    checks["manifest_rows"] = len(manifest)

    checks["row_count_matches"] = (
        len(source) == len(manifest)
    )

    checks["source_ids_unique"] = (
        source["id"].is_unique
    )

    checks["manifest_ids_unique"] = (
        manifest["id"].is_unique
    )

    source_ids = set(source["id"])
    manifest_ids = set(manifest["id"])

    checks["all_source_ids_preserved"] = (
        source_ids == manifest_ids
    )

    # 2. Split labels
    valid_labels = {"corpus", "query"}

    checks["valid_split_labels"] = (
        set(manifest["split"].dropna()) == valid_labels
    )

    checks["no_missing_split_labels"] = (
        manifest["split"].notna().all()
    )

    corpus_ids = set(
        manifest.loc[
            manifest["split"] == "corpus", "id"
        ]
    )

    query_ids = set(
        manifest.loc[
            manifest["split"] == "query", "id"
        ]
    )

    checks["no_id_overlap"] = (
        len(corpus_ids.intersection(query_ids)) == 0
    )

    checks["all_ids_assigned"] = (
        len(corpus_ids) + len(query_ids) == len(source)
    )

    # 3. Reproduce official split and compare exact IDs
    expected_train, expected_test = train_test_split(
        source,
        test_size=TEST_SIZE,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    expected_train_ids = set(expected_train["id"])
    expected_test_ids = set(expected_test["id"])

    checks["exact_official_corpus_assignment"] = (
        corpus_ids == expected_train_ids
    )

    checks["exact_official_query_assignment"] = (
        query_ids == expected_test_ids
    )

    # 4. Verify project names and patch hashes
    source_check = source[
        ["id", "project_name", "patch"]
    ].copy()

    source_check["id"] = source_check["id"].astype(str)
    source_check["project_name"] = (
        source_check["project_name"].astype(str)
    )

    source_check["expected_patch_hash"] = (
        source_check["patch"].apply(patch_hash)
    )

    merged = manifest.merge(
        source_check[
            ["id", "project_name", "expected_patch_hash"]
        ],
        on="id",
        how="left",
        validate="one_to_one",
        suffixes=("_manifest", "_source"),
    )

    checks["all_manifest_projects_match"] = (
        merged["project_name_manifest"].astype(str)
        == merged["project_name_source"].astype(str)
    ).all()

    checks["all_patch_hashes_match"] = (
        merged["patch_hash"]
        == merged["expected_patch_hash"]
    ).all()

    # 5. Report patch overlap (informational)
    corpus = manifest[manifest["split"] == "corpus"]
    query = manifest[manifest["split"] == "query"]

    corpus_hashes = set(corpus["patch_hash"])
    query_hashes = set(query["patch_hash"])

    overlap = corpus_hashes.intersection(query_hashes)

    checks["overlapping_patch_groups"] = len(overlap)
    checks["patch_overlap_is_informational"] = True

    # 6. Final status
    boolean_checks = [
        value
        for key, value in checks.items()
        if isinstance(value, bool)
    ]

    passed = all(boolean_checks)

    checks["status"] = "PASS" if passed else "FAIL"

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = (
        OUTPUT_DIR
        / f"global_shuffled_validation_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            checks,
            file,
            indent=4,
            default=lambda obj: (
                obj.item() if hasattr(obj, "item") else str(obj)
            ),
        )

    print("\nVALIDATION RESULTS")

    for key, value in checks.items():
        print(f"{key}: {value}")

    print(f"\nReport saved: {report_path}")

    if not passed:
        raise RuntimeError(
            "Shuffled split validation FAILED. "
            "Do not use this split for retrieval yet."
        )

    print("\nALL VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

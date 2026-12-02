
"""Validate the saved within-project corpus/query split."""

from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "dataset.csv"
MANIFEST = (
    ROOT / "data" / "splits" /
    "within_project_split_20261031T194137Z.csv"
)
OUTPUT_DIR = ROOT / "results" / "split_audit"

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_FILE, dtype={"id": "string"})
    split = pd.read_csv(MANIFEST, dtype={"id": "string"})

    checks = {}

    # 1. Every source ID should appear exactly once in the manifest.
    checks["source_rows"] = len(raw)
    checks["manifest_rows"] = len(split)
    checks["source_unique_ids"] = int(raw["id"].nunique())
    checks["manifest_unique_ids"] = int(split["id"].nunique())
    checks["all_source_ids_preserved"] = (
        set(raw["id"]) == set(split["id"])
        and len(split) == len(raw)
        and not split["id"].duplicated().any()
    )

    # 2. Each record should have a valid split assignment.
    checks["valid_split_labels"] = sorted(split["split"].dropna().unique())
    checks["no_missing_split_labels"] = split["split"].notna().all()
    checks["only_corpus_or_query"] = set(split["split"].unique()) == {
        "corpus", "query"
    }

    # 3. No exact patch group may cross the boundary within a project.
    group_counts = (
        split.groupby(["project_name", "_patch_hash"])["split"].nunique()
    )
    checks["patch_groups_crossing_boundary"] = int((group_counts > 1).sum())
    checks["no_patch_group_leakage"] = checks[
        "patch_groups_crossing_boundary"
    ] == 0

    # 4. Per-project row ratios and group ratios.
    summary = []
    for project, part in split.groupby("project_name", sort=True):
        corpus = part[part["split"] == "corpus"]
        query = part[part["split"] == "query"]

        summary.append({
            "project_name": project,
            "total_rows": len(part),
            "corpus_rows": len(corpus),
            "query_rows": len(query),
            "corpus_row_pct": round(100 * len(corpus) / len(part), 2),
            "query_row_pct": round(100 * len(query) / len(part), 2),
            "corpus_unique_patch_groups": corpus["_patch_hash"].nunique(),
            "query_unique_patch_groups": query["_patch_hash"].nunique(),
        })

    summary_df = pd.DataFrame(summary)
    summary_path = OUTPUT_DIR / "validated_project_split_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # 5. Verify patch hashes against the original patch text.
    raw_patch_hashes = raw[["id", "project_name", "patch"]].copy()
    raw_patch_hashes["_patch_hash_check"] = raw_patch_hashes["patch"].map(
        lambda value: __import__("hashlib").sha256(
            str(value).encode("utf-8")
        ).hexdigest()
    )

    merged = split.merge(
        raw_patch_hashes[["id", "project_name", "_patch_hash_check"]],
        on=["id", "project_name"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    checks["all_manifest_rows_match_source"] = (
        merged["_merge"].eq("both").all()
    )
    checks["patch_hashes_match_source"] = (
        merged["_patch_hash"] == merged["_patch_hash_check"]
    ).all()

    checks["status"] = (
        "PASS"
        if all([
            checks["all_source_ids_preserved"],
            checks["no_missing_split_labels"],
            checks["only_corpus_or_query"],
            checks["no_patch_group_leakage"],
            checks["all_manifest_rows_match_source"],
            checks["patch_hashes_match_source"],
        ])
        else "FAIL"
    )

    report_path = OUTPUT_DIR / "validation_report.json"
    report_path.write_text(
        json.dumps(checks, indent=2, default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj)),
        encoding="utf-8"
)
    print("\n=== SPLIT VALIDATION ===")
    for key, value in checks.items():
        print(f"{key}: {value}")

    print(f"\nProject summary: {summary_path}")
    print(f"Validation report: {report_path}")

    if checks["status"] != "PASS":
        raise SystemExit("Validation failed. Do not proceed to retrieval.")

if __name__ == "__main__":
    main()


from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "results" / "dataset_audit"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if len(csv_files) != 1:
        raise RuntimeError(
            f"Expected exactly one CSV in {RAW_DIR}; found {len(csv_files)}"
        )

    csv_path = csv_files[0]
    df = pd.read_csv(csv_path, low_memory=False)

    required_columns = [
        "id", "msg", "patch", "oldf", "path",
        "import_tokens", "project_name", "methods"
    ]
    missing_columns = sorted(set(required_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # 1. Missing values and empty strings
    text_columns = [
        "msg", "patch", "oldf", "path", "import_tokens", "methods"
    ]
    missing_rows = []

    for col in text_columns:
        empty_count = int(
            df[col].map(
                lambda value: isinstance(value, str) and not value.strip()
            ).sum()
        )
        missing_rows.append({
            "column": col,
            "missing_values": int(df[col].isna().sum()),
            "empty_or_whitespace": empty_count,
            "missing_percent": round(
                100 * df[col].isna().mean(), 4
            ),
        })

    missing_df = pd.DataFrame(missing_rows)
    missing_df.to_csv(OUTPUT_DIR / "missing_values.csv", index=False)

    # 2. Project distribution
    project_counts = (
        df["project_name"]
        .value_counts(dropna=False)
        .rename_axis("project_name")
        .reset_index(name="record_count")
    )
    project_counts["percentage"] = (
        100 * project_counts["record_count"] / len(df)
    ).round(4)
    project_counts.to_csv(
        OUTPUT_DIR / "project_counts.csv", index=False
    )

    # 3. Patch associations
    patch_groups = df.groupby("patch", dropna=False, sort=False)
    rows_per_patch = patch_groups.size()
    comments_per_patch = patch_groups["msg"].nunique(dropna=False)
    projects_per_patch = patch_groups["project_name"].nunique()
    paths_per_patch = patch_groups["path"].nunique(dropna=False)

    repeated_patch_summary = pd.DataFrame({
        "record_count": rows_per_patch,
        "distinct_comment_count": comments_per_patch,
        "distinct_project_count": projects_per_patch,
        "distinct_path_count": paths_per_patch,
    })
    repeated_patch_summary.index.name = "patch"
    repeated_patch_summary = repeated_patch_summary.reset_index()

    repeated_patch_summary[
        repeated_patch_summary["record_count"] > 1
    ].sort_values(
        ["record_count", "distinct_comment_count"],
        ascending=False
    ).head(100).to_csv(
        OUTPUT_DIR / "top_repeated_patches.csv", index=False
    )

    # Save every patch with multiple distinct comments.
    multi_comment_keys = comments_per_patch[
        comments_per_patch > 1
    ].index
    multi_comment_rows = df[df["patch"].isin(multi_comment_keys)]
    multi_comment_rows[
        ["id", "project_name", "path", "patch", "msg"]
    ].to_csv(
        OUTPUT_DIR / "multi_comment_patches.csv", index=False
    )

    # 4. Overall statistics
    comment_lengths = df["msg"].astype(str).str.len()
    summary = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(csv_path.relative_to(PROJECT_ROOT)),
        "raw_data_modified": False,
        "record_count": int(len(df)),
        "column_names": list(df.columns),
        "unique_ids": int(df["id"].nunique()),
        "duplicate_id_rows": int(df["id"].duplicated().sum()),
        "unique_patches": int(df["patch"].nunique(dropna=False)),
        "patches_repeated": int((rows_per_patch > 1).sum()),
        "patches_with_multiple_distinct_comments": int(
            (comments_per_patch > 1).sum()
        ),
        "patches_across_multiple_projects": int(
            (projects_per_patch > 1).sum()
        ),
        "patches_across_multiple_paths": int(
            (paths_per_patch > 1).sum()
        ),
        "missing_values": {
            row["column"]: row["missing_values"]
            for row in missing_rows
        },
        "comment_length_characters": {
            str(key): float(value)
            for key, value in comment_lengths.describe(
                percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]
            ).items()
        },
        "project_counts": {
            str(row["project_name"]): int(row["record_count"])
            for _, row in project_counts.iterrows()
        },
    }

    with open(
        OUTPUT_DIR / "audit_summary.json", "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 5. Human-readable report
    report = [
        "# RevCom Dataset Audit",
        "",
        f"- Audit timestamp (UTC): {summary['audit_timestamp_utc']}",
        f"- Input file: `{summary['input_file']}`",
        "- Original dataset modified: No",
        "",
        "## Dataset overview",
        f"- Records: {summary['record_count']:,}",
        f"- Unique IDs: {summary['unique_ids']:,}",
        f"- Duplicate ID rows: {summary['duplicate_id_rows']:,}",
        f"- Unique patches: {summary['unique_patches']:,}",
        "",
        "## Patch associations",
        f"- Repeated patches: {summary['patches_repeated']:,}",
        f"- Patches with multiple distinct comments: "
        f"{summary['patches_with_multiple_distinct_comments']:,}",
        f"- Patches across multiple projects: "
        f"{summary['patches_across_multiple_projects']:,}",
        f"- Patches across multiple file paths: "
        f"{summary['patches_across_multiple_paths']:,}",
        "",
        "## Missing values",
        "| Column | Missing | Empty/whitespace | Missing % |",
        "|---|---:|---:|---:|",
    ]

    for row in missing_rows:
        report.append(
            f"| {row['column']} | {row['missing_values']:,} | "
            f"{row['empty_or_whitespace']:,} | "
            f"{row['missing_percent']:.4f}% |"
        )

    report += [
        "",
        "## Project distribution",
        "| Project | Records | Percentage |",
        "|---|---:|---:|",
    ]
    for _, row in project_counts.iterrows():
        report.append(
            f"| {row['project_name']} | {row['record_count']:,} | "
            f"{row['percentage']:.4f}% |"
        )

    report += [
        "",
        "## Comment length (characters)",
        "```text",
        comment_lengths.describe(
            percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]
        ).to_string(),
        "```",
        "",
        "## Interpretation notes",
        "- Repeated patches with multiple comments must be examined "
        "before defining retrieval targets.",
        "- Missing values have been measured, not imputed.",
        "- No rows were deduplicated and no train/test split was created.",
        "- These results describe the supplied CSV; they do not by "
        "themselves establish the paper's split methodology.",
        "",
    ]

    (OUTPUT_DIR / "audit_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("Dataset audit completed.")
    print(f"Input: {csv_path}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("\nFiles created:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {path.name}")


if __name__ == "__main__":
    main()

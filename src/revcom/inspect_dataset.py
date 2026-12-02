
from pathlib import Path
import pandas as pd

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_COLUMNS = [
    "id",
    "msg",
    "patch",
    "oldf",
    "path",
    "import_tokens",
    "project_name",
    "methods",
]


def main():
    csv_files = sorted(RAW_DIR.rglob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in: {RAW_DIR}")
        print("Extract the dataset and place its CSV file in data/raw/.")
        return

    print("CSV files found:")
    for i, file in enumerate(csv_files, start=1):
        print(f"{i}. {file.relative_to(PROJECT_ROOT)}")

    if len(csv_files) > 1:
        print(
            "\nMultiple CSV files found. Inspect the list above and "
            "select the main dataset CSV before continuing."
        )
        return

    csv_path = csv_files[0]
    print(f"\nLoading: {csv_path.name}")

    # Load without modifying the original file.
    df = pd.read_csv(csv_path, low_memory=False)

    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nDataFrame information:")
    df.info()

    print("\nMissing values:")
    print(df.isna().sum())

    missing_percent = (df.isna().mean() * 100).round(2)
    print("\nMissing-value percentage:")
    print(missing_percent)

    if "project_name" in df.columns:
        print("\nRecords per project:")
        print(df["project_name"].value_counts(dropna=False))

    if "id" in df.columns:
        print("\nUnique IDs:", df["id"].nunique(dropna=True))
        print("Duplicate ID rows:", df["id"].duplicated().sum())

    if "patch" in df.columns:
        print("\nUnique patch values:", df["patch"].nunique(dropna=True))
        print("Duplicate patch rows:", df["patch"].duplicated().sum())

    if {"patch", "msg"}.issubset(df.columns):
        comments_per_patch = (
            df.dropna(subset=["patch"])
            .groupby("patch")["msg"]
            .nunique()
        )
        print(
            "Distinct patches associated with multiple comments:",
            int((comments_per_patch > 1).sum()),
        )

    missing_columns = [
        col for col in EXPECTED_COLUMNS if col not in df.columns
    ]
    extra_columns = [
        col for col in df.columns if col not in EXPECTED_COLUMNS
    ]

    print("\nExpected-schema check:")
    print("Missing expected columns:", missing_columns or "None")
    print("Additional columns:", extra_columns or "None")

    print("\nFirst 3 rows (text truncated):")
    preview = df.head(3).copy()
    for col in preview.select_dtypes(include="object").columns:
        preview[col] = preview[col].astype(str).str.slice(0, 120)
    print(preview.to_string(index=False))

    print("\nInspection complete. The source CSV has not been modified.")


if __name__ == "__main__":
    main()

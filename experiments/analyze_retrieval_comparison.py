import pandas as pd
from pathlib import Path
from src.revcom.retrieval.data_loader import load_data

FILES = {
    "BM25": "results/evaluation/secondary/evaluation_per_query_20261126T071130Z.csv",
    "Dense": "results/evaluation/secondary/evaluation_per_query_20261126T080440Z.csv",
    "Hybrid": "results/evaluation/secondary/evaluation_per_query_20261128T062858Z.csv",
}

METRICS = [
    "pp",
    "bleu_official",
    "bleu_word_tokenized",
    "ss_official",
    "ss_corrected",
]

OUT = Path("results/hybrid/comparison")
OUT.mkdir(parents=True, exist_ok=True)

# Recover the original repository for every query.
_, queries = load_data("secondary")
query_map = queries[["id", "project_name"]].copy()
query_map["id"] = query_map["id"].astype(str)

if query_map["id"].duplicated().any():
    raise ValueError("Duplicate query IDs in original dataset.")

frames = []
expected_ids = set(query_map["id"])

for system, path in FILES.items():
    df = pd.read_csv(path, dtype={"query_id": str})

    required = {"query_id", "k", *METRICS}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"{system}: missing columns {missing_columns}")

    if df.duplicated(["query_id", "k"]).any():
        raise ValueError(f"{system}: duplicate query/k rows.")

    actual_ids = set(df["query_id"])
    if actual_ids != expected_ids:
        raise ValueError(
            f"{system}: query ID mismatch. "
            f"Missing={len(expected_ids-actual_ids)}, "
            f"Extra={len(actual_ids-expected_ids)}"
        )

    if len(df) != len(expected_ids) * 4:
        raise ValueError(f"{system}: unexpected number of evaluation rows.")

    df = df.merge(
        query_map,
        left_on="query_id",
        right_on="id",
        how="left",
        validate="many_to_one",
    )

    if df["project_name"].isna().any():
        raise ValueError(f"{system}: some queries have no project mapping.")

    df["system"] = system
    frames.append(df)

all_results = pd.concat(frames, ignore_index=True)

# Micro-average: all queries receive equal weight.
micro = (
    all_results.groupby(["system", "k"])[METRICS]
    .mean()
    .reset_index()
)
micro.insert(0, "average_type", "Micro")

# Per-project averages.
per_project = (
    all_results.groupby(["system", "project_name", "k"])[METRICS]
    .mean()
    .reset_index()
)

# Macro-average: each of the eight repositories receives equal weight.
macro = (
    per_project.groupby(["system", "k"])[METRICS]
    .mean()
    .reset_index()
)
macro.insert(0, "average_type", "8-project macro")

comparison = pd.concat([micro, macro], ignore_index=True)

comparison.to_csv(OUT / "three_system_comparison.csv", index=False)
per_project.to_csv(OUT / "three_system_per_project.csv", index=False)

print("\nVALIDATION")
print("Systems:", all_results["system"].nunique())
print("Queries per system:", all_results.groupby("system")["query_id"].nunique().to_dict())
print("Projects:", sorted(all_results["project_name"].unique()))
print("Project count:", all_results["project_name"].nunique())
print("Rows per system:", all_results.groupby("system").size().to_dict())

print("\nTHREE-SYSTEM COMPARISON")
for average_type in ["Micro", "8-project macro"]:
    print(f"\n{average_type.upper()}")
    view = comparison[comparison["average_type"] == average_type].copy()
    view[METRICS] = view[METRICS] * 100
    print(view.to_string(index=False, formatters={
        metric: "{:.3f}%".format for metric in METRICS
    }))

print("\nPER-PROJECT RESULTS")
view = per_project.copy()
view[METRICS] = view[METRICS] * 100
print(view.to_string(index=False, formatters={
    metric: "{:.3f}%".format for metric in METRICS
}))

print("\nSaved:")
print(OUT / "three_system_comparison.csv")
print(OUT / "three_system_per_project.csv")
print("\nSTATUS: PASS")

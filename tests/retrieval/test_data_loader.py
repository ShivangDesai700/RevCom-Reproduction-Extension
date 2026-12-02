
import hashlib

import pandas as pd
import pytest

from src.revcom.retrieval import data_loader


def create_source_dataset():
    return pd.DataFrame({
        "id": ["1", "2", "3", "4"],
        "msg": ["comment one", "comment two", "comment three", "comment four"],
        "patch": ["patch A", "patch B", "patch C", "patch D"],
        "oldf": ["old A", "old B", "old C", "old D"],
        "path": ["a.py", "b.py", "c.py", "d.py"],
        "import_tokens": ["import a", "import b", "import c", "import d"],
        "project_name": ["django", "django", "kafka", "kafka"],
        "methods": ["method_a", "method_b", "method_c", "method_d"],
    })


def create_manifest(source, split_labels=None):
    if split_labels is None:
        split_labels = ["corpus", "corpus", "query", "query"]

    return pd.DataFrame({
        "id": source["id"],
        "project_name": source["project_name"],
        "split": split_labels,
        "patch_hash": source["patch"].apply(
            lambda value: hashlib.sha256(
                value.encode("utf-8")
            ).hexdigest()
        ),
    })


def setup_loader_files(tmp_path, monkeypatch, split_type="primary"):
    source = create_source_dataset()
    manifest = create_manifest(source)

    source_path = tmp_path / "dataset.csv"
    manifest_path = tmp_path / "manifest.csv"

    source.to_csv(source_path, index=False)
    manifest.to_csv(manifest_path, index=False)

    monkeypatch.setattr(
        data_loader,
        "RAW_DATA_PATH",
        source_path,
    )

    monkeypatch.setattr(
        data_loader,
        "SPLIT_MANIFESTS",
        {
            "primary": manifest_path,
            "secondary": manifest_path,
        },
    )

    return source, manifest


def test_load_primary_split(tmp_path, monkeypatch):
    source, _ = setup_loader_files(tmp_path, monkeypatch)

    corpus, query = data_loader.load_data("primary")

    assert len(corpus) == 2
    assert len(query) == 2
    assert len(corpus) + len(query) == len(source)
    assert set(corpus["split"]) == {"corpus"}
    assert set(query["split"]) == {"query"}


def test_load_secondary_split_without_patch_leakage(
    tmp_path, monkeypatch
):
    setup_loader_files(tmp_path, monkeypatch)

    corpus, query = data_loader.load_data("secondary")

    corpus_groups = set(
        zip(corpus["project_name"], corpus["patch_hash"])
    )
    query_groups = set(
        zip(query["project_name"], query["patch_hash"])
    )

    assert not corpus_groups.intersection(query_groups)


def test_invalid_split_type():
    with pytest.raises(ValueError, match="Unknown split type"):
        data_loader.load_data("invalid")


def test_patch_hash_mismatch_raises_error(tmp_path, monkeypatch):
    source, manifest = setup_loader_files(tmp_path, monkeypatch)

    manifest.loc[0, "patch_hash"] = "incorrect_hash"

    manifest.to_csv(
        data_loader.SPLIT_MANIFESTS["primary"],
        index=False,
    )

    with pytest.raises(ValueError, match="Patch hashes disagree"):
        data_loader.load_data("primary")


def test_missing_manifest_id_raises_error(tmp_path, monkeypatch):
    source, manifest = setup_loader_files(tmp_path, monkeypatch)

    manifest = manifest.iloc[:-1].copy()

    manifest.to_csv(
        data_loader.SPLIT_MANIFESTS["primary"],
        index=False,
    )

    with pytest.raises(ValueError, match="Source/manifest ID mismatch"):
        data_loader.load_data("primary")

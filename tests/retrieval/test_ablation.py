
import numpy as np
import pytest

from src.revcom.retrieval.run_ablation import (
    EXPERIMENTS,
    combine_for_experiment,
    minmax_normalize,
)


def test_minmax_normalization_range():
    scores = np.array([10.0, 20.0, 30.0])

    normalized = minmax_normalize(scores)

    assert np.allclose(normalized, [0.0, 0.5, 1.0])
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0


def test_minmax_constant_scores():
    scores = np.array([5.0, 5.0, 5.0])

    normalized = minmax_normalize(scores)

    assert np.allclose(normalized, [0.0, 0.0, 0.0])


def test_minmax_rejects_non_finite_values():
    scores = np.array([1.0, np.nan, 3.0])

    with pytest.raises(ValueError, match="non-finite"):
        minmax_normalize(scores)


def test_minmax_rejects_wrong_dimensions():
    scores = np.array([[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="one-dimensional"):
        minmax_normalize(scores)


def test_all_five_experiments_are_registered():
    assert len(EXPERIMENTS) == 5

    assert set(EXPERIMENTS) == {
        "baseline_structured",
        "patch_only",
        "path_only",
        "imports_only",
        "normalized_structured",
    }


def test_baseline_combination_uses_original_weights():
    fields = {
        "patch": np.array([100.0, 200.0]),
        "path": np.array([10.0, 20.0]),
        "imports": np.array([5.0, 15.0]),
    }

    result = combine_for_experiment(
        fields,
        "baseline_structured",
    )

    expected = (
        0.5 * fields["patch"]
        + 0.3 * fields["path"]
        + 0.2 * fields["imports"]
    )

    assert np.allclose(result, expected)


def test_single_field_experiments():
    fields = {
        "patch": np.array([10.0, 20.0]),
        "path": np.array([3.0, 4.0]),
        "imports": np.array([5.0, 6.0]),
    }

    assert np.array_equal(
        combine_for_experiment(fields, "patch_only"),
        fields["patch"],
    )

    assert np.array_equal(
        combine_for_experiment(fields, "path_only"),
        fields["path"],
    )

    assert np.array_equal(
        combine_for_experiment(fields, "imports_only"),
        fields["imports"],
    )


def test_normalized_combination_is_finite():
    fields = {
        "patch": np.array([10.0, 20.0, 30.0]),
        "path": np.array([1.0, 2.0, 3.0]),
        "imports": np.array([4.0, 5.0, 6.0]),
    }

    result = combine_for_experiment(
        fields,
        "normalized_structured",
    )

    assert np.isfinite(result).all()
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_unknown_experiment_raises_error():
    fields = {
        "patch": np.array([1.0, 2.0]),
        "path": np.array([1.0, 2.0]),
        "imports": np.array([1.0, 2.0]),
    }

    with pytest.raises(ValueError, match="Unknown experiment"):
        combine_for_experiment(fields, "unknown")

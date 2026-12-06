"""Authored contract checks; scientific execution belongs to the native host."""
import numpy as np
import pytest

from speech_negotiation_kv.ab_mean_stability import (
    _centered_grams, _metrics_from_grams, balanced_style_partitions, mean_stability,
)
from speech_negotiation_kv.ab_protocol import REFERENCE


NAMES = ["Emotion::happy emotion", "Emotion::sad emotion", "Emotion::angry emotion",
         "Emotion::fearful emotion", "Pace::fast pace", "Pace::slow pace",
         "Pitch::high pitch", "Pitch::low pitch", "Volume::loudly volume",
         "Volume::quietly volume", "Timbre::hoarse timbre", "Timbre::bright timbre", REFERENCE]


def additive_cells(n=12, d=16):
    rng = np.random.default_rng(2718)
    content = rng.normal(size=(n, d))
    styles = rng.normal(size=(len(NAMES), d))
    return content[:, None, :] + styles[None, :, :], [f"content_{i}" for i in range(n)]


def evaluate(x, ids, **kwargs):
    settings = {"bootstrap_repeats": 0, "permutation_repeats": 0, "angle_rank": 2}
    settings.update(kwargs)
    return mean_stability(x, NAMES, ids, **settings)


def test_exactly_48_disjoint_family_balanced_partitions_without_reference():
    partitions = balanced_style_partitions(NAMES)
    assert len(partitions) == 48
    assert len({tuple(p["left_attributes"]) for p in partitions}) == 48
    for p in partitions:
        left, right = set(p["left_attributes"]), set(p["right_attributes"])
        assert len(left) == len(right) == 6
        assert not left & right
        assert left | right == set(NAMES) - {REFERENCE}
        for half in (left, right):
            assert sum(x.startswith("Emotion::") for x in half) == 2
            for family in ("Pace", "Pitch", "Volume", "Timbre"):
                assert sum(x.startswith(family + "::") for x in half) == 1


def test_additive_content_plus_style_has_zero_disagreement_and_residual():
    x, ids = additive_cells()
    result = evaluate(x, ids)
    assert result["status"] == "evaluated"
    assert result["median_coordinate_disagreement"] == pytest.approx(0, abs=1e-12)
    assert result["max_coordinate_disagreement"] == pytest.approx(0, abs=1e-12)
    assert result["non_additive_residual_fraction"]["fraction"] == pytest.approx(0, abs=1e-12)
    assert result["ordinary_reference_sensitivity"]["coordinate_disagreement"] == pytest.approx(0, abs=1e-12)


def test_content_by_style_interaction_is_not_removed_by_global_centering():
    x, ids = additive_cells()
    modulation = np.arange(len(ids), dtype=float) - (len(ids) - 1) / 2
    x[:, NAMES.index("Pace::fast pace"), 0] += 5 * modulation
    x[:, NAMES.index("Pace::slow pace"), 0] -= 5 * modulation
    result = evaluate(x, ids)
    assert result["median_coordinate_disagreement"] > 0.01
    assert result["non_additive_residual_fraction"]["fraction"] > 0.01


def test_any_shared_style_offset_cancels_after_global_recentering():
    x, ids = additive_cells()
    rng = np.random.default_rng(42)
    x += 20 * rng.normal(size=(1, len(NAMES), x.shape[2]))
    result = evaluate(x, ids)
    assert result["max_coordinate_disagreement"] == pytest.approx(0, abs=1e-11)


def test_sign_flip_passes_cka_and_distances_but_fails_coordinate_stability():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(12, 16))
    m = _metrics_from_grams(*_centered_grams(x, -x), angle_rank=2)
    assert m["biased_linear_cka"] == pytest.approx(1)
    assert m["distance_correlation"] == pytest.approx(1)
    assert m["coordinate_disagreement"] == pytest.approx(2)
    assert m["signed_frobenius_cosine"] == pytest.approx(-1)


def test_missing_reference_does_not_exclude_complete_target_panel():
    x, ids = additive_cells()
    x[0, NAMES.index(REFERENCE)] = np.nan
    result = evaluate(x, ids)
    assert result["coverage"]["complete_target12_contents"] == len(ids)
    assert result["coverage"]["missing_reference_content_ids"] == [ids[0]]
    assert result["ordinary_reference_sensitivity"]["complete13_contents"] == len(ids) - 1


def test_missing_target_excludes_whole_content_from_every_partition_and_is_retained():
    x, ids = additive_cells()
    x[0, NAMES.index("Pace::fast pace")] = np.nan
    result = evaluate(x, ids)
    assert result["coverage"]["complete_target12_contents"] == len(ids) - 1
    assert result["coverage"]["missing_target_attributes"] == {ids[0]: ["Pace::fast pace"]}
    assert ids[0] not in result["coverage"]["complete_content_ids"]
    assert len(result["partitions"]) == 48


def test_insufficient_complete_panel_is_not_imputed_or_reported_as_success():
    x, ids = additive_cells()
    x[1:, NAMES.index("Pace::fast pace")] = np.nan
    result = evaluate(x, ids)
    assert result["status"] == "insufficient_complete_panel"
    assert result["median_coordinate_disagreement"] is None
    assert result["bootstrap"] is None


def test_shuffle_keeps_48_partitions_dependent_and_records_the_null():
    x, ids = additive_cells()
    result = evaluate(x, ids, permutation_repeats=32)
    null = result["permutation"]
    assert null["same_content_permutation_used_for_all_partitions"] is True
    assert len(null["null_median_disagreement"]) == 32
    assert np.mean(null["null_median_disagreement"]) > result["median_coordinate_disagreement"]
    assert 0 < null["p_lower_disagreement"] <= 1


def test_feature_subspaces_do_not_confuse_identical_sample_grams_with_same_space():
    # Orthogonal feature supports have identical sample Grams and CKA=1.
    x = np.concatenate([np.eye(4), np.zeros((4, 4))], axis=1)
    y = np.concatenate([np.zeros((4, 4)), np.eye(4)], axis=1)
    m = _metrics_from_grams(*_centered_grams(x, y), angle_rank=2)
    assert m["biased_linear_cka"] == pytest.approx(1)
    assert m["subspace"]["angles_degrees"] == pytest.approx([90, 90])
    assert m["subspace"]["projector_operator_distance"] == pytest.approx(1)


def test_fixed_subspace_rank_is_not_silently_reduced():
    x, ids = additive_cells(n=6)
    result = evaluate(x, ids, angle_rank=8)
    assert all(p["subspace"]["status"] == "undefined_fixed_rank" for p in result["partitions"])
    assert all(p["subspace"]["angles_degrees"] is None for p in result["partitions"])


def test_content_cluster_bootstrap_recenters_and_reports_all_attempted_draws():
    x, ids = additive_cells(n=12)
    result = evaluate(x, ids, bootstrap_repeats=32)
    boot = result["bootstrap"]
    assert boot["unit"] == "source content ID"
    assert boot["recenter_each_resample"] is True
    assert boot["all_partitions_share_each_content_resample"] is True
    assert boot["median_coordinate_disagreement"]["requested_resamples"] == 32
    assert boot["median_coordinate_disagreement"]["defined_resamples"] == 32


def test_duplicate_content_ids_are_rejected():
    x, ids = additive_cells()
    ids[1] = ids[0]
    with pytest.raises(ValueError, match="unique"):
        evaluate(x, ids)

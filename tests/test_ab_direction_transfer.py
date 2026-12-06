"""Authored software contracts; not executed during Web source delivery."""
from __future__ import annotations

import json

import numpy as np
import pytest

from speech_negotiation_kv.ab_direction_transfer import (
    direction_transfer_records,
    evaluate_direction_transfer,
    fit_train_templates,
    summarize_direction_transfer,
)


NAMES = ["Pace::fast", "Pace::slow", "Pitch::high", "Pitch::low"]
FAMILIES = ["Pace", "Pace", "Pitch", "Pitch"]


def fixture_contrasts(n=4):
    # Algebraic fixtures exercise invariants; they are not scientific examples.
    targets = np.asarray([[1., 0, 0], [-1., 0, 0], [0, 1., 0], [0, -1., 0]])
    return np.repeat(targets[None], n, axis=0)


def fixture_bases():
    basis = np.eye(3)[:, :2]
    return {"full": None, "pca_r16": basis.copy(), "parageo_r16": basis.copy(),
            "random_r16": np.eye(3)[:, 1:]}


def test_signed_transfer_and_identical_method_difference():
    train = fixture_contrasts()
    bases = fixture_bases()
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    result = evaluate_direction_transfer(train.copy(), fitted, bases)
    values = result["methods"]["parageo_r16"]
    assert np.allclose(values["cosine_projected"], 1)
    assert np.allclose(values["within_family_margin"], 2)
    flipped = evaluate_direction_transfer(-train, fitted, bases)
    assert np.allclose(flipped["methods"]["parageo_r16"]["cosine_projected"], -1)
    summary = summarize_direction_transfer(result, repeats=100, seed=4)
    primary = summary["parageo_minus_comparator"]["pca_r16"]["common_complete_contents"]
    assert primary["paired_macro_delta"] == 0
    assert primary["bootstrap"]["ci95"] == [0., 0.]
    json.dumps(summary, allow_nan=False)


def test_shared_nonordinary_direction_does_not_create_specificity():
    collapsed = np.ones((4, 4, 3))
    bases = {"full": None}
    fitted = fit_train_templates(collapsed, bases, NAMES, FAMILIES)
    result = evaluate_direction_transfer(collapsed, fitted, bases)
    assert np.allclose(result["methods"]["full"]["cosine_projected"], 1)
    assert np.allclose(result["methods"]["full"]["within_family_margin"], 0)


def test_projected_angle_inflation_is_visible_in_ambient_anchor():
    train = fixture_contrasts()
    test = train.copy()
    test[:, :, 2] = 100
    bases = {"parageo_r16": np.eye(3)[:, :2]}
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    values = evaluate_direction_transfer(test, fitted, bases)["methods"]["parageo_r16"]
    assert np.allclose(values["cosine_projected"], 1)
    assert np.all(values["cosine_ambient"] < .011)
    assert np.allclose(values["cosine_ambient"],
                       values["cosine_projected"] * np.sqrt(values["energy_retention"]))
    assert np.allclose(values["ambient_margin"],
                       values["within_family_margin"] * np.sqrt(values["energy_retention"]))


def test_null_projection_is_undefined_angle_but_zero_energy():
    train = fixture_contrasts()
    test = train.copy()
    test[0, 0] = [0, 0, 1]
    bases = {"parageo_r16": np.eye(3)[:, :2]}
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    result = evaluate_direction_transfer(test, fitted, bases)
    values = result["methods"]["parageo_r16"]
    assert np.isnan(values["cosine_projected"][0, 0])
    assert np.isnan(values["within_family_margin"][0, 0])
    assert values["cosine_ambient"][0, 0] == 0
    assert values["energy_retention"][0, 0] == 0
    records = direction_transfer_records(result, ["a", "b", "c", "d"])
    assert records[0]["cosine_projected"] is None
    assert records[0]["reason_projected"] == "zero_or_nonfinite_projected_norm"
    json.dumps(records, allow_nan=False)


def test_missing_training_peer_blocks_margin_without_dropping_competitor():
    train = fixture_contrasts()
    train[:, 1] = np.nan
    bases = {"full": None}
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    values = evaluate_direction_transfer(fixture_contrasts(), fitted, bases)["methods"]["full"]
    assert np.allclose(values["cosine_projected"][:, 0], 1)
    assert np.isnan(values["within_family_margin"][:, :2]).all()
    assert np.all(values["reason_projected"][:, 0] == "undefined_same_family_template")
    assert fitted["methods"]["full"]["counts"][1] == 0


def test_zero_training_mean_is_not_replaced_by_random_or_svd():
    train = fixture_contrasts(2)
    train[1, 0] *= -1
    fitted = fit_train_templates(train, {"full": None}, NAMES, FAMILIES)
    assert not fitted["methods"]["full"]["valid"][0]
    assert fitted["methods"]["full"]["status"][0] == "zero_or_nearzero_training_mean"
    assert np.isnan(fitted["methods"]["full"]["unit_templates_native"][0]).all()


def test_primary_common_complete_cohort_and_partial_secondary_are_explicit():
    train = fixture_contrasts()
    test = fixture_contrasts()
    test[0, 0] = np.nan
    bases = fixture_bases()
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    result = evaluate_direction_transfer(test, fitted, bases)
    summary = summarize_direction_transfer(result, content_ids=["s0", "s1", "s2", "s3"], repeats=100)
    comparison = summary["parageo_minus_comparator"]["pca_r16"]
    assert comparison["common_complete_contents"]["count"] == 3
    assert comparison["common_complete_contents"]["defined_cells"] == 12
    assert comparison["common_complete_contents"]["excluded_content_ids"] == ["s0"]
    assert comparison["common_cells_secondary"]["defined_cells"] == 15


def test_fixed_attribute_macro_is_not_success_only_average():
    train = fixture_contrasts()
    test = fixture_contrasts()
    test[:, 0] = np.nan
    bases = fixture_bases()
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    result = evaluate_direction_transfer(test, fitted, bases)
    summary = summarize_direction_transfer(result, repeats=100)
    metric = summary["methods"]["parageo_r16"]["metrics"]["cosine_projected"]
    assert metric["fixed_attribute_macro"] is None
    assert metric["supported_attributes"] == 3
    secondary = summary["parageo_minus_comparator"]["pca_r16"]["common_cells_secondary"]
    assert secondary["paired_macro_delta"] is None
    assert secondary["bootstrap"]["ci95"] is None


def test_basis_validation_and_exact_frozen_identity():
    train = fixture_contrasts()
    invalid = np.asarray([[1., 1.], [0, 0], [0, 0]])
    with pytest.raises(ValueError, match="orthonormal"):
        fit_train_templates(train, {"pca_r16": invalid}, NAMES, FAMILIES)
    original = {"pca_r16": np.eye(3)[:, :2]}
    fitted = fit_train_templates(train, original, NAMES, FAMILIES)
    changed = {"pca_r16": np.eye(3)[:, 1:]}
    with pytest.raises(ValueError, match="identity"):
        evaluate_direction_transfer(train, fitted, changed)


def test_valid_template_requires_frozen_minimum_training_support():
    train = fixture_contrasts()
    bases = {"full": None}
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    fitted["methods"]["full"]["counts"][0] = 1
    with pytest.raises(ValueError, match="required training pairs"):
        evaluate_direction_transfer(train, fitted, bases)


def test_nonfinite_test_rows_are_preserved_as_missing():
    train = fixture_contrasts()
    test = train.copy()
    test[0, 0, 0] = np.inf
    bases = {"full": None}
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    result = evaluate_direction_transfer(test, fitted, bases)
    values = result["methods"]["full"]
    assert values["reason_projected"][0, 0] == "missing_or_nonfinite_test_contrast"
    assert np.isnan(values["cosine_ambient"][0, 0])
    assert np.isnan(values["energy_retention"][0, 0])


def test_single_content_has_no_bootstrap_interval():
    train = fixture_contrasts()
    bases = fixture_bases()
    fitted = fit_train_templates(train, bases, NAMES, FAMILIES)
    result = evaluate_direction_transfer(fixture_contrasts(1), fitted, bases)
    summary = summarize_direction_transfer(result, repeats=100)
    bootstrap = summary["parageo_minus_comparator"]["pca_r16"]["common_complete_contents"]["bootstrap"]
    assert bootstrap["ci95"] is None
    assert bootstrap["status"] == "insufficient_source_contents"

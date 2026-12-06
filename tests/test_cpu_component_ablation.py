"""Native-only contracts for C1; synthetic arrays are not scientific evidence.

These tests are authored in the cloud but must be executed on the authorized host.
"""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "cpu_component_ablation", PROJECT / "scripts/analyze_cpu_component_ablation.py")
C1 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = C1
SPEC.loader.exec_module(C1)
from speech_negotiation_kv.rebuttal_geometry import FeatureBank, ProbeSpec, fit_geometry


NAMES = [C1.REFERENCE, "Pitch::high pitch", "Pitch::low pitch"]


def bank(prefix, count=4, seed=11):
    rng = np.random.default_rng(seed)
    style = rng.normal(size=32)
    rows, vectors = [], []
    for i in range(count):
        content = rng.normal(size=32)
        for j, name in enumerate(NAMES):
            rows.append({"branch_id": f"{prefix}_{i}_{j}", "content_id": f"{prefix}_{i}",
                         "attribute": name, "target_text": f"{prefix} content {i}",
                         "matched_semantics": True, "audio_token_ids": [i + 1, j + 1]})
            strength = (0., 1., -1.)[j]
            vectors.append(content + strength * style + .02 * rng.normal(size=32))
    return FeatureBank(np.asarray(vectors), rows, [dict(r) for r in rows],
                       (16, 20), (2, 2, 8))


def panel(test):
    contents, indices, ledger = C1.complete_panel(test, NAMES)
    return contents, indices, ledger


def test_no_test_refit_and_no_template_fit_during_evaluation(monkeypatch):
    train, test = bank("train"), bank("test", seed=12)
    fits = C1.fit_methods(train, rank=2)
    prepared = C1.prepare_templates(train, NAMES, fits)
    snapshots = {name: (fit.mu_train.copy(), fit.basis.copy()) for name, fit in fits.items()}
    _, indices, _ = panel(test)

    def forbidden(*args, **kwargs):
        raise AssertionError("Evaluation attempted to fit from held-out data")

    monkeypatch.setattr(C1, "fit_geometry", forbidden)
    monkeypatch.setattr(C1, "fit_train_templates", forbidden)
    C1.evaluate_methods(train, test, indices, NAMES, fits, prepared)
    for name, fit in fits.items():
        assert np.array_equal(fit.mu_train, snapshots[name][0])
        assert np.array_equal(fit.basis, snapshots[name][1])
        # A single audio is always transformed with the training affine map.
        expected = (test.features[0, fit.feature_indices] - fit.mu_train) @ fit.basis
        assert np.allclose(fit.transform(test.features[:1])[0], expected)


def test_k_retention_uses_full_k_not_joint_full():
    train, test = bank("train"), bank("test", seed=14)
    fit = fit_geometry(train, ProbeSpec(component="k", rank=2))
    fits = {"pg_within_k": fit}
    prepared = C1.prepare_templates(train, NAMES, fits)
    _, indices, _ = panel(test)
    first, _, full_first = C1.evaluate_methods(train, test, indices, NAMES, fits, prepared)
    changed = test.features.copy()
    changed[:, test.component_indices("v")] *= 100
    other = FeatureBank(changed, test.rows, test.requests, test.layers, test.feature_shape)
    second, _, full_second = C1.evaluate_methods(train, other, indices, NAMES, fits, prepared)
    assert full_second["kv"]["reading"] > full_first["kv"]["reading"]
    for component in ("sentence", "reading", "residual", "total"):
        assert np.isclose(
            first["pg_within_k"]["retention_relative_to_corresponding_full"][component],
            second["pg_within_k"]["retention_relative_to_corresponding_full"][component])
    assert first["pg_within_k"]["energy_reference"] == "Full-K"


def test_zero_effective_rank_is_reported_without_padding():
    train, test = bank("train"), bank("test", seed=13)
    fitted = fit_geometry(train, ProbeSpec(rank=2))
    zero = replace(fitted, basis=np.empty((32, 0)))
    fits = {"pg_within_kv": zero}
    prepared = C1.prepare_templates(train, NAMES, fits)
    _, indices, _ = panel(test)
    result, endpoints, _ = C1.evaluate_methods(train, test, indices, NAMES, fits, prepared)
    item = result["pg_within_kv"]
    assert item["actual_rank"] == 0
    assert item["complete_margin_sentences"] == 0
    assert item["mean_margin"] is None
    assert np.isnan(endpoints["pg_within_kv"]["margin"]).all()
    assert item["retention_relative_to_corresponding_full"]["reading"] == 0


def test_paired_resampling_keeps_constant_method_difference():
    second = np.array([-4., -1., 2., 7.])
    first = second + .25
    draws = np.array([[0, 0, 1, 3], [3, 2, 1, 0], [2, 2, 2, 2], [1, 1, 0, 3]])
    summary = C1.paired_interval(first, second, draws)
    assert summary["difference"] == pytest.approx(.25)
    assert summary["ci95"] == pytest.approx([.25, .25])
    assert summary["ci_bonferroni"] == pytest.approx([.25, .25])
    assert summary["paired_defined_sentences"] == 4


def test_missing_sentence_withholds_ci_even_if_draw_omits_it():
    a = np.array([1., 2., np.nan])
    b = np.zeros(3)
    # Every supplied draw accidentally omits the undefined third sentence.
    draws = np.array([[0, 1, 1], [1, 0, 0]])
    summary = C1.paired_interval(a, b, draws)
    assert summary["planned_panel_sentences"] == 3
    assert summary["paired_defined_sentences"] == 2
    assert summary["difference"] == pytest.approx(1.5)
    assert summary["ci95"] is None
    assert summary["ci_bonferroni"] is None
    assert summary["point_scope"] == "defined_pairs_descriptive_only"


def test_sentence_endpoint_requires_all_fixed_targets():
    values = C1.sentence_endpoint([[.2, .4], [.5, np.nan]])
    assert values[0] == pytest.approx(.3)
    assert np.isnan(values[1])


def test_incomplete_reference_excludes_whole_panel_and_preserves_ledger():
    original = bank("test", count=3)
    missing = original.rows[0]
    retained = list(range(1, len(original.rows)))
    partial = FeatureBank(original.features[retained], [original.rows[i] for i in retained],
                          original.requests, original.layers, original.feature_shape,
                          exclusions=[{"branch_id": missing["branch_id"],
                                       "content_id": missing["content_id"],
                                       "attribute": missing["attribute"], "reason": "feature_missing"}])
    contents, _, ledger = panel(partial)
    assert len(contents) == 2
    assert len(ledger) == 9
    assert all(not row["in_common_panel"] for row in ledger if row["content_id"] == missing["content_id"])
    assert sum(row["eligible_feature"] for row in ledger) == 8


def test_inherited_reserve_is_deducted_exactly_once():
    raw = C1.inherited_deadline({"absolute_deadline": 100000})
    inherited = C1.inherited_deadline({"absolute_deadline": 78400,
                                       "reserve_seconds_already_deducted": 21600})
    effective = C1.inherited_deadline({"effective_deadline": 78400})
    assert raw["deadline_epoch"] == inherited["deadline_epoch"] == effective["deadline_epoch"] == 78400
    assert raw["reserve_deducted_now_seconds"] == 21600
    assert inherited["reserve_deducted_now_seconds"] == effective["reserve_deducted_now_seconds"] == 0
    with pytest.raises(ValueError):
        C1.inherited_deadline({"absolute_deadline": 100000, "reserve_seconds_already_deducted": 7})


def test_effective_deadline_epoch_alias_preserves_original_budget():
    alias = C1.inherited_deadline({"effective_deadline_epoch": 78400})
    both = C1.inherited_deadline({"effective_deadline": 78400,
                                  "effective_deadline_epoch": 78400})
    assert alias["deadline_epoch"] == both["deadline_epoch"] == 78400
    assert alias["reserve_deducted_now_seconds"] == both["reserve_deducted_now_seconds"] == 0
    assert alias["source_key"] == "effective_deadline_epoch"
    assert both["source_key"] == "effective_deadline+effective_deadline_epoch"
    assert both["effective_alias_policy"] == "require_identical_when_both_present"


@pytest.mark.parametrize("other", [78399, 78401, float("nan"), float("inf")])
def test_effective_deadline_alias_conflict_or_nonfinite_is_rejected(other):
    with pytest.raises(ValueError):
        C1.inherited_deadline({"effective_deadline": 78400, "effective_deadline_epoch": other})


@pytest.mark.parametrize("soft_gib,hard_gib,expected_gib", [
    (-1, -1, 12), (8, -1, 8), (20, 24, 12), (8, 10, 8), (-1, 10, 10),
])
def test_memory_cap_never_raises_inherited_soft_or_hard(soft_gib, hard_gib, expected_gib):
    soft = -1 if soft_gib == -1 else soft_gib * 1024 ** 3
    hard = -1 if hard_gib == -1 else hard_gib * 1024 ** 3
    calls = []
    fake_resource = SimpleNamespace(
        RLIMIT_AS=9, RLIM_INFINITY=-1,
        getrlimit=lambda resource_id: (soft, hard),
        setrlimit=lambda resource_id, limits: calls.append((resource_id, limits)),
    )
    C1.cap_address_space(fake_resource)
    assert calls == [(9, (expected_gib * 1024 ** 3, hard))]


def test_requested_inventory_rejects_missing_or_duplicate_cells():
    names = [C1.REFERENCE] + [f"Family{i}::{label}" for i in range(6) for label in ("a", "b")]
    records = [{"branch_id": f"s{i}_{j}", "content_id": f"s{i}", "attribute": name}
               for i in range(2) for j, name in enumerate(names)]
    contents, seen = C1.inventory(records, 2)
    assert len(contents) == 2 and len(seen) == 13
    with pytest.raises(ValueError, match="incomplete"):
        C1.inventory(records[:-1], 2)
    with pytest.raises(ValueError, match="Duplicate"):
        C1.inventory(records + [records[0]], 2)

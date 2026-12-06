"""CPU-only regression tests: centering/K/V and lambda=0/.5/1 A sensitivity."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.rebuttal_geometry import (
    FeatureBank, ProbeSpec, fit_geometry, partial_content_residual_basis,
)
spec = importlib.util.spec_from_file_location("cpu_components_lambda", PROJECT / "scripts/analyze_cpu_component_ablation.py")
C1 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = C1
spec.loader.exec_module(C1)
NAMES = [C1.REFERENCE, "Pace::fast pace", "Pace::slow pace"]

def fixture(prefix, seed=1):
    rng = np.random.default_rng(seed)
    rows, feats = [], []
    style = rng.normal(size=32)
    for i in range(4):
        content = rng.normal(size=32) * 0.5
        for j, name in enumerate(NAMES):
            shift = [0, 1, -1][j]
            rows.append({"branch_id": f"{prefix}:{i}:{j}", "content_id": f"{prefix}:{i}",
                         "attribute": name, "target_text": f"{prefix} text {i}",
                         "matched_semantics": True, "audio_token_ids": [i+1,j+1]})
            feats.append(content + shift * style + .05 * rng.normal(size=32))
    return FeatureBank(np.asarray(feats), rows, [dict(r) for r in rows],
                       (16, 20), (2, 2, 8))

def projector(fit):
    return fit.basis @ fit.basis.T

def test_lambda_zero_exactly_recovers_content_centered_pca():
    train = fixture("train")
    pca = fit_geometry(train, ProbeSpec(method="pca", rank=2))
    zero = fit_geometry(train, ProbeSpec(method="parageo", rank=2, content_orth_lambda=0.0))
    assert np.array_equal(zero.basis, pca.basis)
    assert np.allclose(projector(zero), projector(pca))
    assert "lambda0" in zero.spec.name

def test_lambda_one_is_original_full_parageo():
    train = fixture("train")
    standard = fit_geometry(train, ProbeSpec(method="parageo", rank=2))
    explicit = fit_geometry(train, ProbeSpec(method="parageo", rank=2, content_orth_lambda=1.0))
    assert np.array_equal(standard.basis, explicit.basis)
    assert np.array_equal(projector(standard), projector(explicit))

def test_half_is_orthonormal_and_is_not_energy_interpolation():
    train = fixture("train", seed=7)
    pca = fit_geometry(train, ProbeSpec(method="pca", rank=2))
    half = fit_geometry(train, ProbeSpec(method="parageo", rank=2, content_orth_lambda=0.5))
    pg = fit_geometry(train, ProbeSpec(method="parageo", rank=2))
    assert half.basis.shape == (32, 2)
    assert np.allclose(half.basis.T @ half.basis, np.eye(2), atol=1e-10)
    assert not np.allclose(projector(half), projector(pca))
    assert not np.allclose(projector(half), projector(pg))
    assert not np.allclose(projector(half), (projector(pca) + projector(pg)) / 2)

@pytest.mark.parametrize("lam", [-.1, 1.1, np.nan, np.inf])
def test_invalid_lambda_rejected(lam):
    with pytest.raises(ValueError):
        fit_geometry(fixture("train"), ProbeSpec(content_orth_lambda=lam, rank=2))
def test_non_pg_cannot_request_lambda():
    with pytest.raises(ValueError):
        fit_geometry(fixture("train"), ProbeSpec(method="pca", content_orth_lambda=.5, rank=2))

def test_c1_keeps_six_reviewer_components_and_adds_half_lambda():
    train = fixture("train")
    fits = C1.fit_methods(train, rank=2)
    assert len(fits) == 7 and len(C1.CONTRASTS) == 8
    assert {"pg_within_k", "pg_within_v", "pg_global_kv", "pca_global_kv",
            "pg_lambda05_within_kv"}.issubset(fits)
    assert fits["pg_lambda05_within_kv"].spec.content_orth_lambda == .5
    assert fits["pg_within_kv"].spec.content_orth_lambda == 1
    assert fits["pca_within_kv"].spec.method == "pca"

def test_original_a_lambda_table_is_distinct_from_train_template_margin():
    train, test = fixture("train"), fixture("test", seed=8)
    fits = C1.fit_methods(train, rank=2)
    outcome = C1.evaluate_original_a_lambda(test, NAMES, fits, repeats=64)
    assert len(outcome["methods"]) == 3 and len(outcome["comparisons"]) == 3
    assert [outcome["methods"][k]["lambda"] for k in
            ("pca_within_kv", "pg_lambda05_within_kv", "pg_within_kv")] == [0., .5, 1.]
    assert outcome["metric"] == "original_test_to_test_within_family_margin"
    assert all(x["planned_contrasts"] == 8 for x in outcome["methods"].values())
    assert all(x["bootstrap"]["requested_replicates"] == 64 for x in outcome["comparisons"].values())

def test_half_lambda_does_not_change_legacy_c1_pairing_contract():
    train, test = fixture("train"), fixture("test", seed=9)
    fits = C1.fit_methods(train, rank=2)
    prepared = C1.prepare_templates(train, NAMES, fits)
    _, indices, _ = C1.complete_panel(test, NAMES)
    methods, endpoints, _ = C1.evaluate_methods(train, test, indices, NAMES, fits, prepared)
    assert "pg_lambda05_within_kv" in endpoints
    assert methods["pg_lambda05_within_kv"]["content_orth_lambda"] == 0.5
    assert methods["pg_within_kv"]["content_orth_lambda"] == 1.0
    assert methods["pca_within_kv"]["content_orth_lambda"] == 0.0
    draws = np.random.default_rng(10).integers(0, 4, size=(128, 4))
    result = C1.paired_interval(endpoints["pg_lambda05_within_kv"]["margin"],
                                endpoints["pca_within_kv"]["margin"], draws,
                                family_size=len(C1.CONTRASTS))
    assert result["bonferroni_family_size"] == 8

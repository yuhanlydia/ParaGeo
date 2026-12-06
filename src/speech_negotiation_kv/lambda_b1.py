"""Train-only lambda pitch directions and fixed-trajectory B1 probability summaries.

New exploratory study. Never rewrite the already completed 2026-12-04 B1 score.
No speech model or GPU is imported by this module.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Mapping
import numpy as np

from .ab_b2 import block_match_to_parageo
from .rebuttal_geometry import ProbeSpec, fit_geometry, partial_content_residual_basis

LAMBDA_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
LAMBDA_KEYS = ("L000", "L025", "L050", "L075", "L100")
RANDOM_KEYS = ("R1", "R2", "R3")
PAIRED_NAMES = (
    ("L025_minus_PCA", "L025", "L000"),
    ("L050_minus_PCA", "L050", "L000"),
    ("L075_minus_PCA", "L075", "L000"),
    ("L100_minus_PCA", "L100", "L000"),
    ("L050_minus_L025", "L050", "L025"),
    ("L075_minus_L050", "L075", "L050"),
    ("L100_minus_L075", "L100", "L075"),
    ("L100_minus_L050", "L100", "L050"),
)
CONDITIONS = ("zero",) + tuple(
    f"{method}_{sign}" for method in (*LAMBDA_KEYS, *RANDOM_KEYS)
    for sign in ("plus", "minus")
)


def _projection(raw: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (raw @ basis) @ basis.T


def _is_same_subspace(a: np.ndarray, b: np.ndarray, *, tol=2e-7) -> bool:
    return (a.shape == b.shape and
            np.allclose(a @ a.T, b @ b.T, atol=tol, rtol=0))


def recover_raw_means(train_bank, frozen_contrasts):
    """Recover missing raw means from native training pairs, never invert a projection.

    The immutable legacy projected means and counts must agree first. The
    caller still runs construct_axes to verify historical PG and both bases.
    """
    from .ab_protocol import matched_differences
    if "raw_mean" in frozen_contrasts:
        raise ValueError("Recovery is only for a legacy artifact missing raw_mean")
    names = list(map(str, frozen_contrasts["names"]))
    differences, ids = matched_differences(train_bank, names)
    if sorted(ids) != sorted(map(str, frozen_contrasts["training_content_ids"])):
        raise ValueError("Recovery training IDs disagree")
    counts = np.isfinite(differences).all(axis=2).sum(axis=0)
    if (counts < 2).any() or not np.array_equal(counts, frozen_contrasts["counts"]):
        raise ValueError("Recovery training pair counts disagree")
    raw = np.stack([x[np.isfinite(x).all(axis=1)].mean(axis=0)
                    for x in differences.transpose(1, 0, 2)])
    basis = np.asarray(frozen_contrasts["parageo_r16"], dtype=float)
    if not np.allclose((raw @ basis) @ basis.T, frozen_contrasts["mean"],
                       atol=2e-6, rtol=3e-5):
        raise ValueError("Recovered raw means disagree with historical projected means")
    return {**frozen_contrasts, "raw_mean": raw}


def construct_axes(train_bank, frozen_contrasts: Mapping, legacy_axes: Mapping):
    """Fit five lambda projections to the identical TRAIN bank and pitch mean.

    The λ=1 axis MUST exactly reproduce the historical B1 PG direction
    (before any per-K/V norm matching). This prevents a new training bank,
    projected rather than raw pitch mean, or different layer layout from
    masquerading as a lambda-only intervention.
    """
    needed = {"names", "feature_shape", "layers", "training_content_ids",
              "raw_mean", "pca_r16", "parageo_r16"}
    missing = needed - set(frozen_contrasts)
    if missing:
        raise ValueError(f"Missing frozen train-only raw pitch evidence: {sorted(missing)}")
    if set(legacy_axes) != {"PG", "R1", "R2", "R3"}:
        raise ValueError("Expected original B1 PG and three frozen random axes")
    shape = tuple(int(v) for v in np.asarray(frozen_contrasts["feature_shape"]).tolist())
    if shape != tuple(train_bank.feature_shape) or len(shape) != 3 or shape[1] != 2:
        raise ValueError("Train/frozen B1 K/V layout mismatch")
    if tuple(int(v) for v in np.asarray(frozen_contrasts["layers"]).tolist()) != tuple(train_bank.layers):
        raise ValueError("Train/frozen layer selection mismatch")
    names = [str(v) for v in np.asarray(frozen_contrasts["names"]).tolist()]
    train_ids = sorted(set(str(v) for v in train_bank.contents.tolist()))
    frozen_ids = [str(v) for v in np.asarray(frozen_contrasts["training_content_ids"]).tolist()]
    if train_ids != sorted(frozen_ids) or len(train_ids) != 60:
        raise ValueError("Original A 60-sentence fit identity mismatch")
    high, low = "Pitch::high pitch", "Pitch::low pitch"
    if high not in names or low not in names:
        raise ValueError("Pitch high/low training contrasts unavailable")
    raw_means = np.asarray(frozen_contrasts["raw_mean"], dtype=np.float64)
    if raw_means.shape != (len(names), int(np.prod(shape))) or not np.isfinite(raw_means).all():
        raise ValueError("Raw training means are invalid; never recover from projected means")
    raw = (raw_means[names.index(high)] - raw_means[names.index(low)]) / 2.0
    if not np.isfinite(raw).all() or np.linalg.norm(raw) <= 1e-8:
        raise ValueError("Degenerate train-only signed pitch direction")
    # One SVD of the original training bank, then five projections on the same
    # frozen raw/style/content bases; no redundant refit or test exposure.
    fit = fit_geometry(train_bank, ProbeSpec(method="parageo", rank=16, component="kv"))
    bases = {
        key: partial_content_residual_basis(fit.raw_basis, fit.content_basis, lam)
        for key, lam in zip(LAMBDA_KEYS, LAMBDA_VALUES)
    }
    for key, basis in bases.items():
        if basis.shape != (len(raw), 16):
            raise ValueError(f"Actual rank differs from 16 at {key}")
        if not np.allclose(basis.T @ basis, np.eye(16), atol=1e-7, rtol=0):
            raise ValueError("Nonorthonormal fitted lambda basis")
    for key, historical in (("L000", "pca_r16"), ("L100", "parageo_r16")):
        b = np.asarray(frozen_contrasts[historical], dtype=np.float64)
        if not _is_same_subspace(bases[key], b):
            raise ValueError(f"{key} basis differs from frozen historical {historical}")
    target = np.asarray(legacy_axes["PG"], dtype=np.float64).reshape(-1)
    if target.shape != raw.shape or not np.isfinite(target).all():
        raise ValueError("Historical PG axis is invalid")
    reconstructed = _projection(raw, bases["L100"])
    if not np.allclose(reconstructed, target, rtol=3e-5, atol=2e-6):
        raise ValueError("Historical B1 PG cannot be reconstructed from the specified A train bank")
    axes = {"L100": target.copy()}
    match_metadata = {}
    for key, lam in zip(LAMBDA_KEYS, LAMBDA_VALUES):
        if key == "L100":
            continue
        candidate = _projection(raw, bases[key])
        axes[key], match_metadata[key] = block_match_to_parageo(candidate, target, shape)
    for key in RANDOM_KEYS:
        axes[key] = np.asarray(legacy_axes[key], dtype=np.float64).reshape(-1).copy()
    reference_norms = np.linalg.norm(target.reshape(shape), axis=-1)
    if (reference_norms <= 1e-8).any():
        raise ValueError("Cannot compare axes with zero original B1 K/V block norm")
    for key, value in axes.items():
        if value.shape != raw.shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid lambda or control axis: {key}")
        actual = np.linalg.norm(value.reshape(shape), axis=-1)
        if not np.allclose(actual, reference_norms, atol=1e-8, rtol=1e-6):
            raise ValueError(f"Unmatched per-layer K/V magnitudes: {key}")
    ordered = {key: axes[key] for key in (*LAMBDA_KEYS, *RANDOM_KEYS)}
    meta = {"lambda_values": dict(zip(LAMBDA_KEYS, LAMBDA_VALUES)),
            "shape": list(shape), "layers": list(train_bank.layers),
            "rank": 16, "raw_mean_source": "train_only_half_high_minus_low",
            "reference": "frozen_original_B1_PG", "reference_reconstruction_max_abs":
                float(np.max(np.abs(reconstructed-target))),
            "norm_reference": "original B1 PG block norms, no alpha changes",
            "block_reference_norms": reference_norms.tolist(),
            "per_lambda_matching": match_metadata,
            "original_random_vectors_reused": True,
            "exploratory": True}
    return ordered, meta


def bootstrap(values, draws, family_size=1):
    data = np.asarray(values, dtype=np.float64)
    draws = np.asarray(draws, dtype=int)
    if data.ndim != 1 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("Need finite paired source-sentence values")
    if draws.ndim != 2 or draws.shape[1] != len(data):
        raise ValueError("Bootstrap indexes must be sentence-cluster draws")
    samples = data[draws].mean(axis=1)
    tail = 0.05 / (2*family_size)
    return {"point": float(data.mean()),
            "ci95": np.quantile(samples, [.025,.975]).tolist(),
            "ci_bonferroni": np.quantile(samples, [tail,1-tail]).tolist(),
            "bonferroni_family_size": family_size,
            "sentence_count": len(data), "resamples": len(draws)}


def summarize_fixed_probabilities(items, rows, *, draws=10000, seed=20261207):
    """Summarize all 680 fixed-trajectory scores; equal weight per source sentence."""
    ids = [str(x["content_id"]) for x in items]
    if len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError("Must preserve the original 20 eligible source pairs")
    expected = {(cid, arm, cond) for cid in ids
                for arm in ("high", "low") for cond in CONDITIONS}
    table = {}
    for row in rows:
        key = (row["content_id"],row["source_arm"],row["condition"])
        if key in table or key not in expected:
            raise ValueError("Duplicate or unplanned fixed-trajectory score")
        if not math.isfinite(float(row["audio_mean"])) or int(row["audio_count"]) < 1:
            raise ValueError("Nonfinite or empty audio score")
        table[key] = row
    if len(table) != len(expected) or set(table) != expected:
        raise ValueError(f"Incomplete grid: observed {len(table)} of {len(expected)} scores")
    per_sentence = []
    for cid in ids:
        record = {"content_id": cid, "methods": {}}
        for method in (*LAMBDA_KEYS,*RANDOM_KEYS):
            delta = {}
            for sign in ("plus","minus"):
                delta[sign] = (
                    table[cid,"high",f"{method}_{sign}"]["audio_mean"] -
                    table[cid,"high","zero"]["audio_mean"] -
                    table[cid,"low",f"{method}_{sign}"]["audio_mean"] +
                    table[cid,"low","zero"]["audio_mean"])
            record["methods"][method] = {
                "plus": delta["plus"], "minus": delta["minus"],
                "odd": (delta["plus"]-delta["minus"])/2,
                "even": (delta["plus"]+delta["minus"])/2,
                "both_signs_correct": bool(delta["plus"]>0 and delta["minus"]<0)}
        per_sentence.append(record)
    draw_idx=np.random.default_rng(seed).integers(0,len(ids),size=(draws,len(ids)))
    methods = {}
    for m in (*LAMBDA_KEYS,*RANDOM_KEYS):
        values = np.asarray([x["methods"][m]["odd"] for x in per_sentence])
        methods[m] = {"lambda": dict(zip(LAMBDA_KEYS,LAMBDA_VALUES)).get(m),
                      "both_signs_correct": int(sum(x["methods"][m]["both_signs_correct"] for x in per_sentence)),
                      "both_signs_pct": 100*sum(x["methods"][m]["both_signs_correct"] for x in per_sentence)/len(ids),
                      "positive_odd": int((values > 0).sum()),
                      "odd": bootstrap(values,draw_idx),
                      "even_mean": float(np.mean([x["methods"][m]["even"] for x in per_sentence]))}
    contrasts = {}
    for label, first, second in PAIRED_NAMES:
        dif = [x["methods"][first]["odd"]-x["methods"][second]["odd"] for x in per_sentence]
        contrasts[label] = {"first":first,"second":second,
                            **bootstrap(dif,draw_idx,family_size=len(PAIRED_NAMES))}
    for key in LAMBDA_KEYS:
        dif = [x["methods"][key]["odd"] -
               np.mean([x["methods"][c]["odd"] for c in RANDOM_KEYS])
               for x in per_sentence]
        contrasts[key+"_minus_mean_random"] = {
            "first":key,"second":"mean_random",
            **bootstrap(dif,draw_idx,family_size=len(LAMBDA_KEYS))}
    return {"schema":"parageo_b1_lambda_grid_summary_v1",
            "status":"exploratory_conditions_on_original_20_eligible_sentences",
            "scope":"fixed teacher-forced continuation likelihood; not free waveform generation",
            "source_sentence_count":len(ids),"planned_source_candidates":48,
            "score_conditions":list(CONDITIONS),
            "planned_scores":len(expected),"observed_scores":len(rows),
            "alpha":0.5,"methods":methods,"contrasts":contrasts,
            "paired_source_sentence_bootstrap":{"unit":"source sentence",
                "seed":seed,"draws":draws,"lambda_pair_family":len(PAIRED_NAMES)},
            "per_sentence":per_sentence}

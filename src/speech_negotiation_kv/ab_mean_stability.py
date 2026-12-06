"""Read-only, content-clustered sensitivity analysis of sentence means.

This module does not fit a classifier, alter a saved ParaGeo basis, or identify
pure semantics. Its primary complete panel contains the twelve *target* styles.
The ordinary reference is excluded from both disjoint halves; an additional
overlapping full-thirteen versus target-twelve comparison is explicitly labelled.
All 48 family-balanced complementary partitions are fixed by the catalog alone.
"""
from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np

from .ab_protocol import REFERENCE


FAMILY_SIZES = {"Emotion": 4, "Pace": 2, "Pitch": 2, "Timbre": 2, "Volume": 2}
EPS = 1e-12


def balanced_style_partitions(attribute_names: Sequence[str]) -> list[dict]:
    """Enumerate all 48 unordered 6/6 partitions, without inspecting features."""
    names = [str(x) for x in attribute_names if str(x) != REFERENCE]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate target attributes")
    groups = {family: sorted(x for x in names if x.split("::")[0] == family)
              for family in FAMILY_SIZES}
    if (len(names) != 12 or
            any(len(groups[family]) != size for family, size in FAMILY_SIZES.items())):
        raise ValueError("Expected Emotion=4 and Pace/Pitch/Timbre/Volume=2 target attributes")
    anchor = "Emotion::happy emotion"
    if anchor not in groups["Emotion"]:
        raise ValueError("The frozen catalog must contain Emotion::happy emotion")
    result = []
    for partner in (x for x in groups["Emotion"] if x != anchor):
        for choices in product(*(groups[family] for family in ("Pace", "Pitch", "Timbre", "Volume"))):
            left = sorted([anchor, partner, *choices])
            right = sorted(set(names) - set(left))
            result.append({"partition_id": f"balanced_{len(result):02d}",
                           "left_attributes": left, "right_attributes": right})
    return result


def _ratio(numerator: float, denominator: float, upper: float) -> float | None:
    if not np.isfinite(numerator + denominator) or denominator <= EPS:
        return None
    value = numerator / denominator
    if value < -1e-8 or value > upper + 1e-8:
        return None
    return float(np.clip(value, 0.0, upper))


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    nx, ny = np.linalg.norm(xc), np.linalg.norm(yc)
    if nx <= EPS * max(1.0, np.linalg.norm(x)) or ny <= EPS * max(1.0, np.linalg.norm(y)):
        return None
    return float(np.clip(xc @ yc / (nx * ny), -1.0, 1.0))


def _feature_subspace_angles(gl: np.ndarray, gr: np.ndarray,
                            cross: np.ndarray, rank: int | None) -> dict:
    """Angles between right/feature singular spaces, using only n-by-n Grams.

    A sample-space projector with rank n-1 would be nearly tautological after
    centering. These are feature-space angles at one fixed requested rank.
    """
    if rank is None:
        return {"status": "disabled", "requested_rank": None}
    vl, ul = np.linalg.eigh(gl)
    vr, ur = np.linalg.eigh(gr)
    il, ir = np.argsort(vl)[::-1], np.argsort(vr)[::-1]
    vl, ul, vr, ur = vl[il], ul[:, il], vr[ir], ur[:, ir]
    tol_l = max(float(vl[0]), EPS) * 1e-10
    tol_r = max(float(vr[0]), EPS) * 1e-10
    nl, nr = int((vl > tol_l).sum()), int((vr > tol_r).sum())
    report = {"requested_rank": rank, "left_numerical_rank": nl,
              "right_numerical_rank": nr, "relative_eigenvalue_tolerance": 1e-10,
              "space": "feature space; right singular vectors"}
    if min(nl, nr) < rank:
        return {**report, "status": "undefined_fixed_rank", "angles_degrees": None}
    # A tied cutoff does not identify a unique rank-r principal space. Keep this
    # visible even when numerical rank is sufficient; angles are descriptive.
    gap_l = float((vl[rank - 1] - vl[rank]) / vl[rank - 1]) if rank < len(vl) else None
    gap_r = float((vr[rank - 1] - vr[rank]) / vr[rank - 1]) if rank < len(vr) else None
    report.update({"left_relative_eigengap_at_cutoff": gap_l,
                   "right_relative_eigengap_at_cutoff": gap_r,
                   "cutoff_warning": "small eigengaps make rank-specific principal directions unstable"})
    overlap = ul[:, :rank].T @ cross @ ur[:, :rank]
    overlap /= np.sqrt(vl[:rank, None] * vr[None, :rank])
    cosines = np.linalg.svd(overlap, compute_uv=False)
    if not np.isfinite(cosines).all() or np.max(cosines) > 1 + 1e-6:
        return {**report, "status": "numerically_undefined", "angles_degrees": None}
    cosines = np.clip(cosines, 0.0, 1.0)
    return {**report, "status": "defined",
            "angles_degrees": np.rad2deg(np.arccos(cosines)).tolist(),
            "mean_squared_cosine": float(np.mean(cosines ** 2)),
            "projector_operator_distance": float(np.sqrt(1 - cosines[-1] ** 2))}


def _metrics_from_grams(gl: np.ndarray, gr: np.ndarray, cross: np.ndarray,
                        *, angle_rank: int | None) -> dict:
    sl, sr, sc = float(np.trace(gl)), float(np.trace(gr)), float(np.trace(cross))
    disagreement = _ratio(sl + sr - 2 * sc, sl + sr, 2.0)
    cosine = (float(np.clip(sc / np.sqrt(sl * sr), -1.0, 1.0))
              if sl > EPS and sr > EPS else None)
    denom = float(np.linalg.norm(gl) * np.linalg.norm(gr))
    cka = float(np.clip(np.sum(gl * gr) / denom, 0.0, 1.0)) if denom > EPS else None
    dl = np.sqrt(np.maximum(np.diag(gl)[:, None] + np.diag(gl)[None, :] - 2 * gl, 0))
    dr = np.sqrt(np.maximum(np.diag(gr)[:, None] + np.diag(gr)[None, :] - 2 * gr, 0))
    upper = np.triu_indices(len(gl), k=1)
    return {"coordinate_disagreement": disagreement,
            "signed_frobenius_cosine": cosine,
            "distance_correlation": _pearson(dl[upper], dr[upper]),
            "biased_linear_cka": cka,
            "left_centered_energy": sl, "right_centered_energy": sr,
            "subspace": _feature_subspace_angles(gl, gr, cross, angle_rank)}


def _centered_grams(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, ...]:
    left = left - left.mean(axis=0)
    right = right - right.mean(axis=0)
    return left @ left.T, right @ right.T, left @ right.T


def _interval(values: np.ndarray, requested: int) -> dict:
    finite = values[np.isfinite(values)]
    complete = len(finite) == requested and requested > 0
    # Do not silently drop degenerate resamples and label the result a full CI.
    return {"ci95": np.quantile(finite, [.025, .975]).tolist() if complete else None,
            "defined_resamples": int(len(finite)), "requested_resamples": requested,
            "status": ("defined" if complete else
                       "disabled" if requested == 0 else "undefined_resamples"),
            "method": "paired source-content percentile bootstrap"}


def _weighted_centered_ss(grams: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return [draw, partition] sums of squares after re-centering each draw."""
    trace = weights @ np.diagonal(grams, axis1=1, axis2=2).T
    correction = np.einsum("bi,pij,bj->bp", weights, grams, weights, optimize=True)
    correction /= weights.sum(axis=1)[:, None]
    return trace - correction


def _bootstrap(grams: tuple[np.ndarray, np.ndarray, np.ndarray], within_gram: np.ndarray,
               *, repeats: int, seed: int) -> dict:
    gl, gr, cross = grams
    n = gl.shape[1]
    gd = gl + gr - cross - cross.transpose(0, 2, 1)
    median = np.full(repeats, np.nan)
    maximum = np.full(repeats, np.nan)
    nonadditive = np.full(repeats, np.nan)
    rng = np.random.default_rng(seed)
    for start in range(0, repeats, 128):
        end = min(start + 128, repeats)
        w = rng.multinomial(n, np.full(n, 1 / n), size=end - start).astype(np.float64)
        den = _weighted_centered_ss(gl, w) + _weighted_centered_ss(gr, w)
        num = _weighted_centered_ss(gd, w)
        values = np.divide(num, den, out=np.full_like(num, np.nan), where=den > EPS)
        valid = (np.isfinite(values).all(axis=1) & (values >= -1e-8).all(axis=1)
                 & (values <= 2 + 1e-8).all(axis=1))
        values = np.clip(values, 0.0, 2.0)
        median[start:end][valid] = np.median(values[valid], axis=1)
        maximum[start:end][valid] = np.max(values[valid], axis=1)
        within_ss = w @ np.diag(within_gram)
        residual_ss = _weighted_centered_ss(within_gram[None, :, :], w)[:, 0]
        for local in range(end - start):
            value = _ratio(float(residual_ss[local]), float(within_ss[local]), 1.0)
            if value is not None:
                nonadditive[start + local] = value
    return {"unit": "source content ID", "n_contents": n, "seed": seed,
            "all_partitions_share_each_content_resample": True,
            "recenter_each_resample": True,
            "median_coordinate_disagreement": _interval(median, repeats),
            "max_coordinate_disagreement": _interval(maximum, repeats),
            "non_additive_residual_fraction": _interval(nonadditive, repeats)}


def _permutation(grams: tuple[np.ndarray, np.ndarray, np.ndarray], *, repeats: int,
                 seed: int, observed_disagreement: float | None,
                 observed_cka: float | None) -> dict:
    gl, gr, cross = grams
    n = gl.shape[1]
    den = np.trace(gl, axis1=1, axis2=2) + np.trace(gr, axis1=1, axis2=2)
    cka_den = np.linalg.norm(gl, axis=(1, 2)) * np.linalg.norm(gr, axis=(1, 2))
    rng = np.random.default_rng(seed)
    null_d, null_cka = [], []
    for _ in range(repeats):
        order = rng.permutation(n)
        sc = cross[:, np.arange(n), order].sum(axis=1)
        ratios = np.divide(den - 2 * sc, den, out=np.full(len(den), np.nan), where=den > EPS)
        shuffled_gr = gr[:, order, :][:, :, order]
        ckas = np.divide(np.sum(gl * shuffled_gr, axis=(1, 2)), cka_den,
                         out=np.full(len(den), np.nan), where=cka_den > EPS)
        null_d.append(float(np.median(np.clip(ratios, 0, 2))) if np.isfinite(ratios).all() else None)
        null_cka.append(float(np.median(np.clip(ckas, 0, 1))) if np.isfinite(ckas).all() else None)
    defined_d = [x for x in null_d if x is not None]
    defined_c = [x for x in null_cka if x is not None]
    return {"seed": seed, "requested_permutations": repeats,
            "same_content_permutation_used_for_all_partitions": True,
            "observed_median_disagreement": observed_disagreement,
            "null_median_disagreement": null_d,
            "p_lower_disagreement": ((1 + sum(x <= observed_disagreement for x in defined_d)) /
                                     (repeats + 1)
                                     if observed_disagreement is not None and repeats > 0 and len(defined_d) == repeats else None),
            "observed_median_biased_cka": observed_cka,
            "null_median_biased_cka": null_cka,
            "p_upper_biased_cka": ((1 + sum(x >= observed_cka for x in defined_c)) / (repeats + 1)
                                   if observed_cka is not None and repeats > 0 and len(defined_c) == repeats else None),
            "interpretation": "descriptive correspondence diagnostic, not an equivalence test or evidence of pure semantics"}


def mean_stability(features: np.ndarray, attribute_names: Sequence[str],
                   content_ids: Sequence[str], *, bootstrap_repeats: int = 10000,
                   seed: int = 20261206, angle_rank: int | None = 8,
                   permutation_repeats: int = 1000) -> dict:
    """Analyze fixed balanced style panels; return JSON-safe diagnostics only.

    features has shape [requested contents, catalog attributes, dimensions].
    Missing/invalid cells are represented by nonfinite rows and never imputed.
    The caller binds source hashes, split identity, exposure policy and artifacts.
    No result here automatically supplies a scientific PASS or tuning choice.
    """
    x = np.asarray(features, dtype=np.float64)
    names, ids = list(map(str, attribute_names)), list(map(str, content_ids))
    if x.ndim != 3 or x.shape[:2] != (len(ids), len(names)) or x.shape[2] < 1:
        raise ValueError("Expected features [content_ids, attribute_names, nonempty dimensions]")
    if len(ids) != len(set(ids)) or len(names) != len(set(names)):
        raise ValueError("Content IDs and attribute names must be unique")
    if bootstrap_repeats < 0 or permutation_repeats < 0 or (angle_rank is not None and angle_rank < 1):
        raise ValueError("Nonnegative resampling counts and a positive fixed angle rank are required")
    partitions = balanced_style_partitions(names)
    target_names = sorted(name for name in names if name != REFERENCE)
    indices = [names.index(name) for name in target_names]
    cell_valid = np.isfinite(x).all(axis=2)
    complete = cell_valid[:, indices].all(axis=1)
    selected = np.flatnonzero(complete)
    complete_ids = [ids[i] for i in selected]
    missing = {ids[i]: [name for name, j in zip(target_names, indices) if not cell_valid[i, j]]
               for i in range(len(ids)) if not complete[i]}
    coverage = {"requested_contents": len(ids), "complete_target12_contents": len(selected),
                "requested_target_cells": len(ids) * 12,
                "finite_target_cells": int(cell_valid[:, indices].sum()),
                "complete_content_ids": complete_ids, "missing_target_attributes": missing,
                "missing_reference_content_ids": ([ids[i] for i in range(len(ids)) if not cell_valid[i, names.index(REFERENCE)]]
                                                  if REFERENCE in names else ids.copy())}
    report = {"schema": "ab_mean_stability_v1", "coverage": coverage,
              "panel": "12 target styles; ordinary reference is excluded from disjoint halves",
              "conditional_on": "same complete 12-target panel for every partition; no imputation",
              "primary_aggregate": "median coordinate disagreement across all 48 fixed partitions",
              "partition_policy": "happy emotion anchors left; two emotions and one attribute per other family in each half",
              "coordinate_disagreement_definition": "||center(mean_left)-center(mean_right)||_F^2 / (||center(mean_left)||_F^2 + ||center(mean_right)||_F^2)",
              "coordinate_disagreement_range": [0.0, 2.0],
              "angle_rank": angle_rank,
              "cautions": ["No universal pass threshold is imposed.",
                           "48 partitions are correlated sensitivity conditions, not independent samples or 48 hypothesis tests.",
                           "Means and diagnostics are centered within the supplied split; no test-fit basis is used for generation.",
                           "Biased linear CKA may be near one for unrelated high-dimensional data; inspect its permutation null and coordinate disagreement.",
                           "RDM correlation and CKA are invariant to some coordinate transformations and cannot by themselves validate a content vector.",
                           "Single-generation cells cannot separate content-style interaction from generation noise.",
                           "The main twelve-target analysis does not exactly reproduce the original available-condition thirteen-way sentence mean."]}
    if len(selected) < 2:
        return {**report, "status": "insufficient_complete_panel", "partitions": partitions,
                "median_coordinate_disagreement": None, "max_coordinate_disagreement": None,
                "bootstrap": None, "permutation": None,
                "non_additive_residual_fraction": None,
                "ordinary_reference_sensitivity": {"status": "insufficient_complete_panel"}}
    panel = x[selected[:, None], np.asarray(indices)[None, :], :]
    target_mean = panel.mean(axis=1)
    gleft, gright, gcross, records = [], [], [], []
    for partition in partitions:
        left = np.zeros_like(target_mean)
        for name in partition["left_attributes"]:
            left += panel[:, target_names.index(name), :]
        left /= 6
        right = 2 * target_mean - left
        gl, gr, cross = _centered_grams(left, right)
        gleft.append(gl); gright.append(gr); gcross.append(cross)
        records.append({**partition, **_metrics_from_grams(gl, gr, cross, angle_rank=angle_rank)})
    grams = np.stack(gleft), np.stack(gright), np.stack(gcross)
    discrepancies = [r["coordinate_disagreement"] for r in records]
    ckas = [r["biased_linear_cka"] for r in records]
    median = float(np.median(discrepancies)) if all(v is not None for v in discrepancies) else None
    maximum = float(np.max(discrepancies)) if all(v is not None for v in discrepancies) else None
    median_cka = float(np.median(ckas)) if all(v is not None for v in ckas) else None
    # W_sa = h_sa - sentence_mean_s. Its column mean is the style main effect.
    # Summing n-by-n Grams avoids materializing a D-by-D covariance or residual cube.
    within_gram = np.zeros((len(selected), len(selected)))
    for j in range(12):
        within = panel[:, j, :] - target_mean
        within_gram += within @ within.T
    within_ss = float(np.trace(within_gram))
    residual_ss = float(within_ss - within_gram.sum() / len(selected))
    nonadditive = {"fraction": _ratio(residual_ss, within_ss, 1.0),
                   "within_content_energy": within_ss,
                   "two_way_residual_energy": max(0.0, residual_ss),
                   "definition": "sum||h_sa-mean_a(h_sa)-mean_s(h_sa)+grand_mean||^2 / sum||h_sa-mean_a(h_sa)||^2; mean_a is within sentence",
                   "interpretation": "content-style non-additivity plus generation noise; not separately identified"}
    reference_report = {"status": "reference_missing_from_catalog", "complete13_contents": 0}
    if REFERENCE in names:
        ref_index = names.index(REFERENCE)
        have_ref = cell_valid[selected, ref_index]
        ref_ids = [content for content, valid in zip(complete_ids, have_ref) if valid]
        reference_report = {"status": "insufficient_complete13_panel", "complete13_contents": len(ref_ids),
                            "content_ids": ref_ids,
                            "caution": "full13 and target12 means share twelve rows; this is sensitivity, not independent replication"}
        if len(ref_ids) >= 2:
            m12 = target_mean[have_ref]
            m13 = (12 * m12 + x[selected[have_ref], ref_index]) / 13
            reference_report = {**reference_report, "status": "defined",
                                **_metrics_from_grams(*_centered_grams(m12, m13), angle_rank=angle_rank)}
    return {**report, "status": "evaluated" if median is not None else "undefined_coordinate_aggregate",
            "partitions": records, "median_coordinate_disagreement": median,
            "max_coordinate_disagreement": maximum, "median_biased_linear_cka": median_cka,
            "bootstrap": _bootstrap(grams, within_gram, repeats=bootstrap_repeats, seed=seed),
            "permutation": _permutation(grams, repeats=permutation_repeats, seed=seed + 1,
                                         observed_disagreement=median, observed_cka=median_cka),
            "non_additive_residual_fraction": nonadditive,
            "ordinary_reference_sensitivity": reference_report}

"""Frozen training directions tested against held-out paired audio contrasts.

This supplementary analysis trains no classifier. A direction is the mean of
training attribute-minus-reference contrasts, in an already frozen basis.
Inference is conditional on that basis, its training data and the retained
generated audio. This module never fits a basis or chooses a rank from test data.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA = "parageo_direction_transfer_v1"
EPS = 1e-8
ORTHONORMAL_ATOL = 1e-6
METRICS = (
    "cosine_projected", "within_family_margin", "cosine_ambient",
    "ambient_margin", "energy_retention",
)


def _names_and_families(names: Sequence[str], families: Sequence[str], n: int):
    names = [str(x) for x in names]
    families = [str(x) for x in families]
    if len(names) != n or len(families) != n or len(set(names)) != n:
        raise ValueError("names/families must identify every attribute exactly once")
    if any(not name for name in names) or any(not family for family in families):
        raise ValueError("empty attribute or family")
    if any(families.count(family) < 2 for family in families):
        raise ValueError("each family needs at least two prespecified attributes")
    return names, families


def _contrasts(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) < 1:
        raise ValueError("contrasts must have shape [contents, attributes, dimensions]")
    return x


def _basis(value, width: int):
    if value is None:
        return None
    basis = np.asarray(value, dtype=np.float64)
    if (basis.ndim != 2 or basis.shape[0] != width or basis.shape[1] < 1
            or basis.shape[1] > width or not np.isfinite(basis).all()):
        raise ValueError("basis has invalid shape, rank or nonfinite values")
    if not np.allclose(basis.T @ basis, np.eye(basis.shape[1]),
                       atol=ORTHONORMAL_ATOL, rtol=0):
        raise ValueError("basis columns are not orthonormal")
    return basis


def _basis_digest(basis, width: int) -> str:
    if basis is None:
        return hashlib.sha256(f"ambient_identity:{width}".encode()).hexdigest()
    # Canonical byte order makes saved identities independent of host byte order.
    canonical = np.ascontiguousarray(basis, dtype="<f8")
    shape = json.dumps(list(canonical.shape), separators=(",", ":")).encode()
    return hashlib.sha256(shape + b"\n" + canonical.tobytes()).hexdigest()


def _units(values, eps: float):
    finite = np.isfinite(values).all(axis=-1)
    clean = np.where(finite[..., None], values, 0.0)
    norms = np.linalg.norm(clean, axis=-1)
    valid = finite & np.isfinite(norms) & (norms > eps)
    units = np.zeros_like(clean)
    np.divide(clean, norms[..., None], out=units, where=valid[..., None])
    return units, valid, norms, finite


def fit_train_templates(
    train_differences,
    bases: Mapping[str, np.ndarray | None],
    names: Sequence[str],
    families: Sequence[str],
    *,
    min_pairs: int = 2,
    eps: float = EPS,
) -> dict[str, Any]:
    """Estimate signed means from TRAIN differences in frozen candidate spaces.

    Counts include finite paired contrasts before direction estimation. A zero
    mean remains undefined; no fallback, absolute cosine or test-driven sign is
    used. The caller freezes this payload before opening held-out features.
    """
    x = _contrasts(train_differences)
    names, families = _names_and_families(names, families, x.shape[1])
    if not bases or min_pairs < 2 or not isinstance(min_pairs, int):
        raise ValueError("nonempty frozen bases and integer min_pairs >= 2 required")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    a, d = x.shape[1:]
    finite = np.isfinite(x).all(axis=-1)
    counts = finite.sum(axis=0).astype(int)
    ambient_means = np.full((a, d), np.nan)
    for j in range(a):
        if counts[j] >= min_pairs:
            ambient_means[j] = x[finite[:, j], j].mean(axis=0)
    methods = {}
    for name, candidate in bases.items():
        basis = _basis(candidate, d)
        r = d if basis is None else basis.shape[1]
        means = ambient_means.copy() if basis is None else ambient_means @ basis
        native, valid, norms, finite_mean = _units(means, eps)
        valid &= counts >= min_pairs
        native[~valid] = np.nan
        ambient = native.copy() if basis is None else native @ basis.T
        status = []
        for j in range(a):
            if counts[j] < min_pairs:
                status.append("insufficient_training_pairs")
            elif not finite_mean[j] or not np.isfinite(norms[j]):
                status.append("nonfinite_training_mean")
            elif not valid[j]:
                status.append("zero_or_nearzero_training_mean")
            else:
                status.append("defined")
        methods[str(name)] = {
            "unit_templates_native": native,
            "unit_templates_ambient": ambient,
            "counts": counts.copy(),
            "valid": valid,
            "status": np.asarray(status, dtype=str),
            "mean_native_norm": norms,
            "basis_dimension": r,
            "basis_digest": _basis_digest(basis, d),
        }
    return {
        "schema": SCHEMA, "names": names, "families": families,
        "ambient_dimension": d, "training_contents": len(x),
        "min_train_pairs": min_pairs, "eps": float(eps), "methods": methods,
        "scope": "training means in frozen bases; no test fit or classifier",
    }


def _checked_templates(payload, basis, method: str, a: int, d: int, min_pairs: int):
    r = d if basis is None else basis.shape[1]
    native = np.asarray(payload["unit_templates_native"], dtype=np.float64)
    ambient = np.asarray(payload["unit_templates_ambient"], dtype=np.float64)
    valid = np.asarray(payload["valid"], dtype=bool)
    counts = np.asarray(payload["counts"], dtype=int)
    status = np.asarray(payload["status"], dtype=str)
    if (native.shape != (a, r) or ambient.shape != (a, d)
            or valid.shape != (a,) or counts.shape != (a,) or status.shape != (a,)):
        raise ValueError(f"{method}: frozen template dimensions changed")
    if int(payload["basis_dimension"]) != r:
        raise ValueError(f"{method}: frozen rank changed")
    if str(payload["basis_digest"]) != _basis_digest(basis, d):
        raise ValueError(f"{method}: frozen basis identity changed")
    if np.any(counts < 0) or np.any(valid & (counts < min_pairs)):
        raise ValueError(f"{method}: valid template lacks required training pairs")
    if valid.any():
        if (not np.isfinite(native[valid]).all()
                or not np.isfinite(ambient[valid]).all()
                or not np.allclose(np.linalg.norm(native[valid], axis=1), 1,
                                   atol=ORTHONORMAL_ATOL, rtol=0)
                or not np.allclose(np.linalg.norm(ambient[valid], axis=1), 1,
                                   atol=ORTHONORMAL_ATOL, rtol=0)):
            raise ValueError(f"{method}: declared valid template is not a unit vector")
        lifted = native[valid] if basis is None else native[valid] @ basis.T
        if not np.allclose(lifted, ambient[valid], atol=ORTHONORMAL_ATOL, rtol=0):
            raise ValueError(f"{method}: ambient templates do not match frozen basis")
    if np.any((status == "defined") != valid):
        raise ValueError(f"{method}: template status disagrees with valid mask")
    return native, ambient, valid, counts, status


def evaluate_direction_transfer(
    test_differences,
    templates: Mapping[str, Any],
    bases: Mapping[str, np.ndarray | None],
) -> dict[str, Any]:
    """Score frozen directions on held-out differences without any fitting.

    The margin compares the correct TRAIN template with all prespecified
    same-family TRAIN distractor templates on the same held-out contrast.
    Ambient cosine/margin retain the full held-out norm, so projected angular
    inflation is visible. A projected null vector can have a defined zero
    ambient score, but never a fabricated projected cosine.
    """
    x = _contrasts(test_differences)
    n, a, d = x.shape
    names, families = _names_and_families(templates["names"], templates["families"], a)
    if templates.get("schema") != SCHEMA or int(templates["ambient_dimension"]) != d:
        raise ValueError("frozen template schema or ambient width differs")
    if set(bases) != set(templates["methods"]):
        raise ValueError("frozen method inventory changed")
    eps = float(templates["eps"])
    min_pairs = int(templates["min_train_pairs"])
    if not np.isfinite(eps) or eps <= 0 or min_pairs < 2:
        raise ValueError("frozen template thresholds are invalid")
    full_units, full_valid, full_norms, input_finite = _units(x, eps)
    methods = {}
    for method, candidate in bases.items():
        basis = _basis(candidate, d)
        payload = templates["methods"][method]
        native, ambient, template_valid, counts, status = _checked_templates(
            payload, basis, method, a, d, min_pairs,
        )
        projected = x if basis is None else x @ basis
        projected_units, projected_valid, projected_norms, projected_finite = _units(projected, eps)
        native_clean = np.where(template_valid[:, None], native, 0.0)
        ambient_clean = np.where(template_valid[:, None], ambient, 0.0)
        projected_scores = np.einsum("nad,bd->nab", projected_units, native_clean)
        ambient_scores = np.einsum("nad,bd->nab", full_units, ambient_clean)
        correct_projected = np.diagonal(projected_scores, axis1=1, axis2=2).copy()
        correct_ambient = np.diagonal(ambient_scores, axis1=1, axis2=2).copy()
        correct_projected[~(projected_valid & template_valid[None, :])] = np.nan
        correct_ambient[~(full_valid & template_valid[None, :])] = np.nan
        margin = np.full((n, a), np.nan)
        ambient_margin = np.full((n, a), np.nan)
        reason_projected = np.full((n, a), "defined", dtype=object)
        reason_ambient = np.full((n, a), "defined", dtype=object)
        for j in range(a):
            peers = [k for k in range(a) if k != j and families[k] == families[j]]
            family_defined = bool(template_valid[j] and template_valid[peers].all())
            if family_defined:
                margin[:, j] = (projected_scores[:, j, j]
                                - projected_scores[:, j, peers].mean(axis=1))
                ambient_margin[:, j] = (ambient_scores[:, j, j]
                                        - ambient_scores[:, j, peers].mean(axis=1))
                margin[~projected_valid[:, j], j] = np.nan
                ambient_margin[~full_valid[:, j], j] = np.nan
            for i in range(n):
                if not input_finite[i, j]:
                    common_reason = "missing_or_nonfinite_test_contrast"
                elif not full_valid[i, j]:
                    common_reason = "zero_or_nonfinite_test_norm"
                elif not template_valid[j]:
                    common_reason = "undefined_target_template:" + str(status[j])
                elif not family_defined:
                    common_reason = "undefined_same_family_template"
                else:
                    common_reason = "defined"
                reason_ambient[i, j] = common_reason
                reason_projected[i, j] = (
                    "zero_or_nonfinite_projected_norm"
                    if common_reason == "defined" and not projected_valid[i, j]
                    else common_reason
                )
        energy = np.full((n, a), np.nan)
        if basis is None:
            energy[full_valid] = 1.0
        else:
            energy_valid = full_valid & projected_finite & np.isfinite(projected_norms)
            # A valid full contrast with zero projection has zero retained energy.
            np.divide(projected_norms ** 2, full_norms ** 2,
                      out=energy, where=energy_valid)
        methods[method] = {
            "cosine_projected": correct_projected,
            "within_family_margin": margin,
            "cosine_ambient": correct_ambient,
            "ambient_margin": ambient_margin,
            "energy_retention": energy,
            "reason_projected": reason_projected.astype(str),
            "reason_ambient": reason_ambient.astype(str),
            "training_counts": counts,
            "template_status": status,
            "basis_dimension": int(payload["basis_dimension"]),
        }
    return {
        "schema": SCHEMA, "names": names, "families": families,
        "n_test": n, "methods": methods,
        "scope": "held-out paired contrasts; fixed training templates and basis",
    }


def _number(value):
    return float(value) if np.isfinite(value) else None


def _fixed_macro(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    valid = np.isfinite(matrix)
    counts = valid.sum(axis=0)
    sums = np.where(valid, matrix, 0).sum(axis=0)
    per_attribute = np.divide(sums, counts, out=np.full(matrix.shape[1], np.nan),
                              where=counts > 0)
    point = float(per_attribute.mean()) if (counts > 0).all() else None
    return point, per_attribute, counts


def _content_bootstrap(matrix, *, repeats: int, seed: int):
    """Resample whole source contents; never drop an unsupported attribute.

    Percentile intervals are withheld if any requested replicate is undefined.
    This prevents silently conditioning the bootstrap on favorable coverage.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    point, _, counts = _fixed_macro(matrix)
    n = len(matrix)
    output = {
        "point": point, "ci95": None,
        "requested_replicates": int(repeats), "defined_replicates": 0,
        "undefined_replicates": int(repeats), "seed": int(seed),
        "resampled_source_contents": n,
        "source_contents_with_any_defined_cell": int(np.isfinite(matrix).any(axis=1).sum()),
        "unit": "source sentence; all attributes and methods retained together",
        "scope": "conditional on fixed training fit, observed audio, and stated cohort",
        "method": "paired content-cluster percentile bootstrap",
        "missing_policy": "all fixed attributes required in every replicate; otherwise CI withheld",
        "multiplicity": "one fixed supplementary comparison; remaining metrics diagnostic; original A endpoint unchanged",
    }
    if n < 2 or output["source_contents_with_any_defined_cell"] < 2:
        output["status"] = "insufficient_source_contents"
        return output
    if point is None or not (counts > 0).all():
        output["status"] = "fixed_attribute_inventory_unsupported"
        return output
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
    valid = np.isfinite(matrix)
    denominators = weights @ valid.astype(float)
    numerators = weights @ np.where(valid, matrix, 0.0)
    per_attribute = np.divide(numerators, denominators,
                              out=np.full_like(numerators, np.nan),
                              where=denominators > 0)
    defined = np.isfinite(per_attribute).all(axis=1)
    values = per_attribute[defined].mean(axis=1)
    output["defined_replicates"] = int(defined.sum())
    output["undefined_replicates"] = int((~defined).sum())
    if not defined.all():
        output["status"] = "undefined_resamples_interval_withheld"
        return output
    output["ci95"] = np.quantile(values, [.025, .975]).tolist()
    output["status"] = "computed_conditional_interval"
    return output


def direction_transfer_records(result, content_ids: Sequence[str]):
    """JSON-safe cell records, including undefined outcomes and their reasons."""
    content_ids = [str(x) for x in content_ids]
    if len(content_ids) != int(result["n_test"]) or len(set(content_ids)) != len(content_ids):
        raise ValueError("unique content IDs must match all planned test contents")
    records = []
    for method, values in result["methods"].items():
        for i, content in enumerate(content_ids):
            for j, name in enumerate(result["names"]):
                records.append({
                    "content_id": content, "attribute": name,
                    "family": result["families"][j], "method": method,
                    **{metric: _number(values[metric][i, j]) for metric in METRICS},
                    "reason_projected": str(values["reason_projected"][i, j]),
                    "reason_ambient": str(values["reason_ambient"][i, j]),
                    "training_pairs": int(values["training_counts"][j]),
                    "template_status": str(values["template_status"][j]),
                })
    return records


def summarize_direction_transfer(
    result,
    *,
    content_ids: Sequence[str] | None = None,
    repeats: int = 10000,
    seed: int = 20261205,
):
    """Summarize the frozen inventory, retaining missing cells and negative values.

    The prespecified supplementary contrast is ParaGeo16 minus centered PCA16
    in projected within-family margin. The primary cohort comprises test
    sentences with all attributes defined in BOTH methods. A common-cell
    secondary view retains partial sentences, but never drops missing labels
    from its macro. Full/random/rank comparisons remain descriptive.
    """
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("positive integer bootstrap repeats required")
    n, names = int(result["n_test"]), list(result["names"])
    content_ids = ([str(i) for i in range(n)] if content_ids is None
                   else [str(x) for x in content_ids])
    if len(content_ids) != n or len(set(content_ids)) != n:
        raise ValueError("unique content IDs must match all planned test contents")
    methods = {}
    for method, values in result["methods"].items():
        metric_summaries = {}
        per_attribute = {name: {
            "training_pairs": int(values["training_counts"][j]),
            "template_status": str(values["template_status"][j]),
        } for j, name in enumerate(names)}
        for metric in METRICS:
            point, means, counts = _fixed_macro(values[metric])
            metric_summaries[metric] = {
                "fixed_attribute_macro": point,
                "defined_cells": int(counts.sum()),
                "supported_attributes": int((counts > 0).sum()),
                "required_attributes": len(names),
                "planned_cells": n * len(names),
            }
            for j, name in enumerate(names):
                per_attribute[name][metric] = {
                    "mean": _number(means[j]), "defined_contents": int(counts[j]),
                }
        methods[method] = {
            "basis_dimension": int(values["basis_dimension"]),
            "metrics": metric_summaries, "per_attribute": per_attribute,
            "reason_counts_projected": dict(Counter(values["reason_projected"].reshape(-1).tolist())),
            "reason_counts_ambient": dict(Counter(values["reason_ambient"].reshape(-1).tolist())),
        }
    comparisons = {}
    target = "parageo_r16"
    if target in result["methods"]:
        for comparator in result["methods"]:
            if comparator == target:
                continue
            left = result["methods"][target]["within_family_margin"]
            right = result["methods"][comparator]["within_family_margin"]
            common = np.isfinite(left) & np.isfinite(right)
            delta = np.where(common, left - right, np.nan)
            complete = common.all(axis=1)
            complete_point, _, _ = _fixed_macro(delta[complete])
            cell_point, per_attribute, counts = _fixed_macro(delta)
            pair = {
                "direction": f"{target} minus {comparator}",
                "metric": "within_family_margin",
                "primary_supplementary_comparison": comparator == "pca_r16",
                "planned_source_contents": n,
                "planned_attributes": names,
                "common_complete_contents": {
                    "count": int(complete.sum()),
                    "content_ids": [c for c, keep in zip(content_ids, complete) if keep],
                    "excluded_content_ids": [c for c, keep in zip(content_ids, complete) if not keep],
                    "paired_macro_delta": complete_point,
                    "defined_cells": int(complete.sum()) * len(names),
                    "scope": "conditional on all fixed attributes defined in both methods",
                },
                "common_cells_secondary": {
                    "paired_macro_delta": cell_point,
                    "defined_cells": int(common.sum()),
                    "per_attribute": {name: {
                        "delta": _number(per_attribute[j]),
                        "defined_contents": int(counts[j]),
                    } for j, name in enumerate(names)},
                    "scope": "common method-defined cells; partial sentences retained; no label dropping",
                },
            }
            # Only the prespecified ParaGeo/PCA comparison receives intervals.
            if comparator == "pca_r16":
                pair["common_complete_contents"]["bootstrap"] = _content_bootstrap(
                    delta[complete], repeats=repeats, seed=seed,
                )
                pair["common_cells_secondary"]["bootstrap"] = _content_bootstrap(
                    delta, repeats=repeats, seed=seed,
                )
            comparisons[comparator] = pair
    return {
        "schema": SCHEMA,
        "names": names, "families": list(result["families"]),
        "planned_source_contents": n, "methods": methods,
        "parageo_minus_comparator": comparisons,
        "supplementary_endpoint": "ParaGeo16 minus centered PCA16 train-to-test within-family margin on common complete contents",
        "rank_policy": "rank 16 fixed; all other dimensions descriptive without test selection",
        "uncertainty_scope": "conditional on frozen training directions/bases and observed generated audio",
        "claim_limit": "cross-content association, not semantic purity, causal controllability, or independent classifier accuracy",
        "exposure_eligibility": "must be bound by the caller's pre-evaluation exposure record",
    }

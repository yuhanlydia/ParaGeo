"""C1: finite CPU-only component ablations on the existing, exposed A bank.

Native use: ``freeze --parent RUN --output NEW_CHILD``, then ``run --output NEW_CHILD``.
The cloud delivery is source only. No model, classifier, generation or GPU is used.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Set before NumPy/BLAS import; threadpoolctl below also caps already loaded pools.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import numpy as np
from speech_negotiation_kv.rebuttal_geometry import (
    ProbeSpec, assert_external_disjoint, fit_geometry, load_feature_bank,
)
from speech_negotiation_kv.ab_direction_transfer import (
    evaluate_direction_transfer, fit_train_templates,
)
from speech_negotiation_kv.representation_metrics import COMPONENTS, energy_components, ratio
from speech_negotiation_kv.ab_protocol import matched_differences, unit_differences, pair_statistics, weighted_macro, cluster_bootstrap

SCHEMA = "parageo_cpu_components_v2_lambda05"
REFERENCE = "Reference::ordinary natural reading"
RANK = 16
METHODS = {
    "pca_within_kv": ("pca", "within_content", "kv"),
    "pg_within_kv": ("parageo", "within_content", "kv"),
    "pg_lambda05_within_kv": ("parageo", "within_content", "kv"),
    "pca_global_kv": ("pca", "global", "kv"),
    "pg_global_kv": ("parageo", "global", "kv"),
    "pg_within_k": ("parageo", "within_content", "k"),
    "pg_within_v": ("parageo", "within_content", "v"),
}
# Six fixed primary contrasts, all on train-template-to-test within-family margin.
CONTRASTS = (
    ("centering_without_projection", "pca_within_kv", "pca_global_kv"),
    ("centering_with_projection", "pg_within_kv", "pg_global_kv"),
    ("projection_after_within_centering", "pg_within_kv", "pca_within_kv"),
    ("projection_after_global_centering", "pg_global_kv", "pca_global_kv"),
    ("joint_vs_key", "pg_within_kv", "pg_within_k"),
    ("joint_vs_value", "pg_within_kv", "pg_within_v"),
    ("lambda_half_vs_pca", "pg_lambda05_within_kv", "pca_within_kv"),
    ("lambda_full_vs_half", "pg_within_kv", "pg_lambda05_within_kv"),
)
BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 2026120501


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def inherited_deadline(f0):
    """Use an explicit effective deadline, or deduct the original reserve once."""
    aliases = {key: float(f0[key]) for key in ("effective_deadline", "effective_deadline_epoch")
               if key in f0}
    if aliases:
        if any(not np.isfinite(value) or value <= 0 for value in aliases.values()):
            raise ValueError("Invalid inherited effective deadline")
        if len(set(aliases.values())) != 1:
            raise ValueError("Conflicting effective deadline aliases; reconcile the original budget")
        deadline, key, deduction = next(iter(aliases.values())), "+".join(aliases), 0
    elif "absolute_deadline" in f0:
        prior = f0.get("reserve_seconds_already_deducted", 0)
        if prior not in (0, 21600):
            raise ValueError("Unknown pre-deducted reserve; reconcile the original budget")
        deduction = 0 if prior == 21600 else 21600
        deadline, key = float(f0["absolute_deadline"]) - deduction, "absolute_deadline"
    elif "deadline" in f0 and f0.get("reserve_seconds_already_deducted") == 21600:
        deadline, key, deduction = f0["deadline"], "deadline", 0
    else:
        raise ValueError("F0 has no interpretable inherited execution deadline")
    deadline = float(deadline)
    if not np.isfinite(deadline) or deadline <= 0:
        raise ValueError("Invalid inherited deadline")
    return {"deadline_epoch": deadline, "source_key": key,
            "effective_alias_policy": "require_identical_when_both_present",
            "reserve_deducted_now_seconds": deduction,
            "reserve_seconds_already_deducted": 21600}


def cap_address_space(resource):
    """Apply the 12 GiB ceiling without raising either inherited resource limit."""
    cap = 12 * 1024 ** 3
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    for inherited_limit in (soft, hard):
        if inherited_limit != resource.RLIM_INFINITY:
            cap = min(cap, inherited_limit)
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))


def check_deadline(protocol):
    if time.time() >= float(protocol["budget"]["deadline_epoch"]):
        raise RuntimeError("Original cumulative deadline reached; no new time allocation")


def inventory(records, expected_sentences, expected_names=None):
    cells, ids = set(), set()
    for row in records:
        if not all(isinstance(row.get(k), str) and row[k]
                   for k in ("branch_id", "content_id", "attribute")):
            raise ValueError("Every requested cell needs exact branch/content/attribute identities")
        key = row["content_id"], row["attribute"]
        if key in cells or row["branch_id"] in ids:
            raise ValueError("Duplicate requested cell or branch identity")
        cells.add(key); ids.add(row["branch_id"])
    contents = sorted({row["content_id"] for row in records})
    names = sorted({row["attribute"] for row in records})
    if len(contents) != expected_sentences or len(names) != 13 or REFERENCE not in names:
        raise ValueError("Expected 60/20 contents and exactly 12 targets plus ordinary reference")
    if expected_names is not None and names != list(expected_names):
        raise ValueError("Train and test requested reading inventories differ")
    if cells != {(c, n) for c in contents for n in names}:
        raise ValueError("Requested ledger is incomplete; do not replace missing requests")
    if any(sum(n.split("::", 1)[0] == f for n in names if n != REFERENCE) < 2
           for f in {n.split("::", 1)[0] for n in names if n != REFERENCE}):
        raise ValueError("Every target family needs its prespecified distractor attributes")
    return contents, names


def source_paths():
    return [Path(__file__), PROJECT / "src/speech_negotiation_kv/rebuttal_geometry.py",
            PROJECT / "src/speech_negotiation_kv/ab_protocol.py",
            PROJECT / "src/speech_negotiation_kv/ab_direction_transfer.py",
            PROJECT / "src/speech_negotiation_kv/representation_metrics.py"]


def environment():
    import threadpoolctl
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "threadpoolctl": threadpoolctl.__version__}


def freeze(args):
    parent, output = args.parent.resolve(), args.output.resolve()
    fresh_hours = getattr(args, "fresh_cpu_hours", None)
    if fresh_hours is not None and (not np.isfinite(fresh_hours) or not 0 < fresh_hours <= 24):
        raise ValueError("Follow-up CPU window must be between 0 and 24 hours")
    if output.exists():
        raise FileExistsError("Use a fresh child directory; never overwrite a prior attempt")
    if parent == output or parent in output.parents:
        raise ValueError("Child output must be outside the immutable parent run")
    inputs = [parent / split / name for split in ("train", "test")
              for name in ("records.jsonl", "memory.npz")] + [parent / "F0.json"]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    train_ids, names = inventory(read_rows(parent / "train/records.jsonl"), 60)
    test_ids, _ = inventory(read_rows(parent / "test/records.jsonl"), 20, names)
    if set(train_ids) & set(test_ids):
        raise ValueError("Requested train and test content identities overlap")
    protocol = {
        "schema": SCHEMA, "status": "frozen_exploratory_not_run", "parent": str(parent),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {str(p): digest(p) for p in inputs},
        "sources": {str(p): digest(p) for p in source_paths()}, "environment": environment(),
        "train_sentence_ids": train_ids, "test_sentence_ids": test_ids, "reading_names": names,
        "methods": {k: list(v) for k, v in METHODS.items()},
        "contrasts": [list(v) for v in CONTRASTS], "rank": RANK,
        "primary_endpoint": "train_template_to_test_within_family_margin",
        "bootstrap_repeats": BOOTSTRAP_REPEATS, "bootstrap_seed": BOOTSTRAP_SEED,
        "budget": ({"deadline_epoch": time.time() + 3600 * args.fresh_cpu_hours,
                    "source_key": "user_authorized_20261206_cpu_followup",
                    "fresh_cpu_hours": args.fresh_cpu_hours, "reserve_deducted_now_seconds": 0,
                    "reserve_seconds_already_deducted": 0}
                   if getattr(args, "fresh_cpu_hours", None) is not None
                   else inherited_deadline(json.loads((parent / "F0.json").read_text()))),
        "resources": {"gpus": 0, "blas_threads": 4, "max_memory_gib": 12},
        "exposure": "Previously inspected A data; supplementary exploratory analysis",
        "selection": "All requested cells retained in ledgers; common complete 13-condition test panel; no ASR quality selection",
        "test_features_read_during_freeze": False,
        "inference_scope": "Conditional on fixed training fit and observed retained recordings; not fresh confirmation",
        "missing_policy": "A sentence endpoint requires all 12 targets; a contrast CI is withheld if any common-panel sentence lacks either endpoint",
    }
    check_deadline(protocol)
    write_json(output / "PROTOCOL.json", protocol)
    print(json.dumps({"status": "frozen_not_run", "output": str(output), "gpus": 0}))


def complete_panel(test, names):
    index = {(r["content_id"], r["attribute"]): i for i, r in enumerate(test.rows)}
    if len(index) != len(test.rows):
        raise ValueError("Duplicate eligible test cell")
    planned = sorted({r["content_id"] for r in test.requests})
    contents = [c for c in planned if all((c, n) in index for n in names)]
    if len(contents) < 2:
        raise ValueError("Fewer than two complete test sentence panels; cannot infer")
    indices = np.asarray([[index[c, n] for n in names] for c in contents], dtype=int)
    eligible = set(test.ids)
    excluded = {r["branch_id"]: r["reason"] for r in test.exclusions}
    ledger = [{"branch_id": r["branch_id"], "content_id": r["content_id"],
               "attribute": r["attribute"], "eligible_feature": r["branch_id"] in eligible,
               "feature_exclusion": excluded.get(r["branch_id"]),
               "in_common_panel": r["content_id"] in contents}
              for r in test.requests]
    return contents, indices, ledger


def training_differences(train, targets):
    contents = sorted(set(train.contents.tolist()))
    index = {(r["content_id"], r["attribute"]): x for r, x in zip(train.rows, train.features)}
    if len(index) != len(train.rows):
        raise ValueError("Duplicate eligible training cell")
    result = np.full((len(contents), len(targets), train.features.shape[1]), np.nan)
    for i, content in enumerate(contents):
        if (content, REFERENCE) not in index:
            continue
        for j, name in enumerate(targets):
            if (content, name) in index:
                result[i, j] = index[content, name] - index[content, REFERENCE]
    return result


def fit_methods(train, rank=RANK, deadline_check=None):
    fits = {}
    for center in ("within_content", "global"):
        if deadline_check is not None:
            deadline_check()
        pg = fit_geometry(train, ProbeSpec(method="parageo", rank=rank,
                                           basis_centering=center, component="kv"))
        label = "within" if center == "within_content" else "global"
        fits[f"pg_{label}_kv"] = pg
        fits[f"pca_{label}_kv"] = replace(
            pg, spec=replace(pg.spec, method="pca"), basis=pg.raw_basis)
    for component in ("k", "v"):
        if deadline_check is not None:
            deadline_check()
        fits[f"pg_within_{component}"] = fit_geometry(
            train, ProbeSpec(method="parageo", rank=rank, component=component))
    if deadline_check is not None:
        deadline_check()
    fits["pg_lambda05_within_kv"] = fit_geometry(train, ProbeSpec(method="parageo", rank=rank,
        basis_centering="within_content", component="kv", content_orth_lambda=0.5))
    return {name: fits[name] for name in METHODS}


def prepare_templates(train, names, fits):
    """Complete every training estimate before the held-out feature file is read."""
    targets = [name for name in names if name != REFERENCE]
    families = [name.split("::", 1)[0] for name in targets]
    differences = training_differences(train, targets)
    counts = np.isfinite(differences).all(axis=-1).sum(axis=0)
    prepared = {}
    for method, fit in fits.items():
        prepared[method] = {
            "targets": targets, "families": families, "pair_counts": counts.copy(),
            "templates": None if fit.basis.shape[1] == 0 else fit_train_templates(
                differences[:, :, fit.feature_indices], {method: fit.basis}, targets, families),
        }
    return prepared


def preserve_training_fit(output, fits, prepared, train):
    private = output / "training_fit_private"
    private.mkdir()
    artifacts = {}
    for method, fit in fits.items():
        info = prepared[method]
        payload = None if info["templates"] is None else info["templates"]["methods"][method]
        path = private / f"{method}.npz"
        with path.open("xb") as handle:
            np.savez_compressed(handle, mu_train=fit.mu_train, basis=fit.basis,
                raw_basis=fit.raw_basis, content_basis=fit.content_basis,
                feature_indices=fit.feature_indices, targets=np.asarray(info["targets"], dtype=str),
                families=np.asarray(info["families"], dtype=str), training_pair_counts=info["pair_counts"],
                template_status=np.asarray(["zero_effective_rank"] * len(info["targets"]), dtype=str)
                    if payload is None else payload["status"],
                unit_templates_native=np.empty((len(info["targets"]), 0))
                    if payload is None else payload["unit_templates_native"],
                unit_templates_ambient=np.full((len(info["targets"]), len(fit.feature_indices)), np.nan)
                    if payload is None else payload["unit_templates_ambient"])
        artifacts[str(path.relative_to(output))] = digest(path)
    write_json(output / "TRAIN_FIT_RECEIPT.private.json", {
        "created_before_test_feature_read": True, "training_source_hashes": train.source_hashes,
        "training_content_ids": sorted(set(train.contents.tolist())),
        "fit_artifacts": artifacts, "template_fit_inputs": "training target-minus-ordinary pairs only"})


def sentence_endpoint(cells):
    cells = np.asarray(cells, dtype=np.float64)
    if cells.ndim != 2 or cells.shape[1] < 1:
        raise ValueError("Need a sentence-by-fixed-target matrix")
    complete = np.isfinite(cells).all(axis=1)
    values = np.full(cells.shape[0], np.nan)
    values[complete] = cells[complete].mean(axis=1)
    return values


def paired_interval(first, second, draws, family_size=6):
    """Same sentence draw for both methods; do not silently drop bad replicates."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    draws = np.asarray(draws, dtype=int)
    if a.ndim != 1 or a.shape != b.shape or draws.ndim != 2 or draws.shape[1] != len(a):
        raise ValueError("Paired endpoints and sentence draws must align")
    if len(a) < 2 or len(draws) < 1 or (draws < 0).any() or (draws >= len(a)).any() or family_size < 1:
        raise ValueError("Invalid source-sentence bootstrap inventory")
    difference = a - b
    valid = np.isfinite(difference)
    point = float(difference[valid].mean()) if valid.any() else None
    picked = difference[draws]
    # An incomplete original panel cannot obtain a CI merely because a draw
    # happened to omit the undefined sentence. Do not renormalize finite cells.
    means = picked.mean(axis=1)
    all_defined = bool(valid.all() and np.isfinite(means).all())
    tail = .05 / (2 * family_size)
    return {"difference": point, "planned_panel_sentences": len(a),
            "paired_defined_sentences": int(valid.sum()), "requested_resamples": len(draws),
            "defined_resamples": int(np.isfinite(means).sum()),
            "ci95": np.quantile(means, [.025, .975]).tolist() if all_defined else None,
            "ci_bonferroni": np.quantile(means, [tail, 1 - tail]).tolist() if all_defined else None,
            "bonferroni_family_size": family_size,
            "bonferroni_marginal_coverage": 1 - .05 / family_size,
            "point_scope": "all_common_panel_sentences" if valid.all() else "defined_pairs_descriptive_only",
            "status": "exploratory_conditional_interval" if all_defined else "interval_withheld_insufficient_coverage"}


def evaluate_methods(train, test, panel_indices, names, fits, prepared):
    targets = [name for name in names if name != REFERENCE]
    ref = names.index(REFERENCE)
    target_indices = [names.index(name) for name in targets]
    raw_panel = test.features[panel_indices]
    full_energy, output, endpoints = {}, {}, {}
    for component in ("kv", "k", "v"):
        indices = train.component_indices(component)
        full_energy[component] = energy_components(raw_panel[:, :, indices])
    for method, fit in fits.items():
        # Only the train-fitted affine mapping is applied to each test audio.
        panel = fit.transform(raw_panel.reshape(-1, raw_panel.shape[-1]))
        actual_rank = panel.shape[-1]
        panel = panel.reshape(len(panel_indices), len(names), actual_rank)
        energy = energy_components(panel)
        component = fit.spec.component
        frozen = prepared[method]
        if frozen["targets"] != targets:
            raise ValueError("Frozen training target inventory changed")
        if actual_rank == 0:
            cos = margin = np.full((len(panel_indices), len(targets)), np.nan)
            counts = frozen["pair_counts"]
            template_status = ["zero_effective_rank"] * len(targets)
            reasons = np.full(cos.shape, "zero_effective_rank", dtype=str)
        else:
            bases = {method: fit.basis}
            templates = frozen["templates"]
            test_diff = raw_panel[:, target_indices] - raw_panel[:, ref:ref + 1]
            scored = evaluate_direction_transfer(test_diff[:, :, fit.feature_indices], templates, bases)
            cells = scored["methods"][method]
            cos, margin = cells["cosine_projected"], cells["within_family_margin"]
            counts, template_status = cells["training_counts"], cells["template_status"]
            reasons = cells["reason_projected"]
        by_sentence = {"cosine": sentence_endpoint(cos), "margin": sentence_endpoint(margin)}
        endpoints[method] = by_sentence
        output[method] = {
            "component": component, "basis_centering": fit.spec.basis_centering,
            "content_orthogonalization": fit.spec.method == "parageo",
            "content_orth_lambda": (fit.spec.content_orth_lambda if fit.spec.method == "parageo" else 0.0),
            "requested_rank": fit.spec.rank, "actual_rank": actual_rank,
            "rank16_satisfied": actual_rank == 16, "content_rank": fit.content_basis.shape[1],
            "content_tolerance": fit.content_tolerance, "full_component_dimension": len(fit.feature_indices),
            "energy": energy, "energy_reference": f"Full-{component.upper()}",
            "retention_relative_to_corresponding_full": {
                name: ratio(energy[name], full_energy[component][name]) for name in COMPONENTS},
            "mean_cosine": float(np.nanmean(by_sentence["cosine"]))
                if np.isfinite(by_sentence["cosine"]).any() else None,
            "mean_margin": float(np.nanmean(by_sentence["margin"]))
                if np.isfinite(by_sentence["margin"]).any() else None,
            "defined_cosine_cells": int(np.isfinite(cos).sum()),
            "defined_margin_cells": int(np.isfinite(margin).sum()),
            "complete_cosine_sentences": int(np.isfinite(by_sentence["cosine"]).sum()),
            "complete_margin_sentences": int(np.isfinite(by_sentence["margin"]).sum()),
            "training_pairs": dict(zip(targets, counts.tolist())),
            "template_status": dict(zip(targets, list(template_status))),
            "undefined_projected_reasons": {str(reason): int(np.sum(reasons == reason))
                                             for reason in np.unique(reasons) if reason != "defined"},
        }
    return output, endpoints, full_energy


def evaluate_original_a_lambda(test, names, fits, *, repeats=10000, seed=2026120601):
    """Test-to-test original A cosine/margin on all held-out source contents."""
    target_names = [name for name in names if name != REFERENCE]
    families = [name.split("::", 1)[0] for name in target_names]
    contrasts, contents = matched_differences(test, target_names)
    methods, matrices = {}, {}
    for name in ("pca_within_kv", "pg_lambda05_within_kv", "pg_within_kv"):
        fit = fits[name]
        if fit.spec.component != "kv" or fit.basis.shape[1] == 0:
            raise ValueError("Lambda A comparison needs nonzero joint-KV rank")
        unit, valid = unit_differences(contrasts @ fit.basis)
        same, gap = pair_statistics(unit, valid, families)
        matrices[name] = gap
        methods[name] = {
            "lambda": 0.0 if name == "pca_within_kv" else fit.spec.content_orth_lambda,
            "same_attribute_cosine": weighted_macro(same)[0],
            "within_family_gap": weighted_macro(gap)[0],
            "valid_contrasts": int(valid.sum()),
            "planned_contrasts": int(valid.size),
            "actual_rank": int(fit.basis.shape[1]),
        }
    comparisons = {}
    for label, a, b in (
        ("half_minus_pca", "pg_lambda05_within_kv", "pca_within_kv"),
        ("full_minus_half", "pg_within_kv", "pg_lambda05_within_kv"),
        ("full_minus_pca", "pg_within_kv", "pca_within_kv"),
    ):
        diff = matrices[a] - matrices[b]
        comparisons[label] = {"first": a, "second": b,
            "margin_difference": weighted_macro(diff)[0],
            "bootstrap": cluster_bootstrap(diff, repeats=repeats, seed=seed)}
    return {"methods": methods, "comparisons": comparisons, "content_ids": contents,
            "metric": "original_test_to_test_within_family_margin",
            "bootstrap_seed": seed, "bootstrap_repeats": repeats,
            "status": "supplementary_exploratory_previously_inspected_test_data"}


def write_csv(path, records):
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def fmt(value):
    return "undefined" if value is None else f"{value:.6f}"


def interval_text(value):
    return "withheld" if value is None else f"[{value[0]:+.6f}, {value[1]:+.6f}]"


def report(result):
    lines = ["# C1 component ablation: native CPU result", "",
             "Status: native computation completed; supplementary exploratory evidence on previously inspected data.", "",
             f"Training: {result['training_sentences']} contents. Test: {result['planned_test_sentences']} planned contents / "
             f"{result['planned_test_requests']} requests; common complete panel: {result['complete_panel_sentences']} × 13 readings.", "",
             "All bases and target-minus-ordinary templates use training data only. No supervised classifier or GPU inference.", "",
             "## Method table", "",
             "| Method | Actual rank | Cosine | Same-family margin | Sentence / own Full | Reading / own Full | Residual / own Full | Complete margin sentences |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, item in result["methods"].items():
        e = item["retention_relative_to_corresponding_full"]
        lines.append(f"| {name} | {item['actual_rank']} | {fmt(item['mean_cosine'])} | {fmt(item['mean_margin'])} | "
                     f"{fmt(e['sentence'])} | {fmt(e['reading'])} | {fmt(e['residual'])} | {item['complete_margin_sentences']} |")
    lines += ["", "Energy entries are fractions, with each K/V component normalized by its own Full baseline. "
              "They are descriptive ANOVA decompositions, not proof of pure semantic/style separation. "
              "No CI is asserted for energy retention in this child analysis.", "",
              "## Eight fixed paired margin contrasts", "",
              "| Contrast (first − second) | Difference | 95% pointwise interval | Bonferroni interval (8 contrasts) | Defined sentences |",
              "|---|---:|---|---|---:|"]
    for name, item in result["contrasts"].items():
        lines.append(f"| {name}: {item['first']} − {item['second']} | {fmt(item['difference'])} | "
                     f"{interval_text(item['ci95'])} | {interval_text(item['ci_bonferroni'])} | {item['paired_defined_sentences']} |")
    if "original_a_lambda" in result:
        a = result["original_a_lambda"]
        lines += ["", "## Original A held-out contrast sensitivity, lambda 0 / 0.5 / 1", "",
                  "| Lambda | Test-to-test cosine | Test-to-test family margin | Defined contrasts |",
                  "|---:|---:|---:|---:|"]
        for key, item in a["methods"].items():
            lines.append(f"| {item['lambda']:g} | {fmt(item['same_attribute_cosine'])} | "
                         f"{fmt(item['within_family_gap'])} | {item['valid_contrasts']}/{item['planned_contrasts']} |")
        for key, item in a["comparisons"].items():
            lines.append(f"- {key}: {fmt(item['margin_difference'])}, 95% CI {interval_text(item['bootstrap']['ci95'])}")
        lines.append("These original A test-to-test scores differ from C1 train-template margin scores.")
    lines += ["", "## Interpretation and audit", "",
              "- Bootstrap uses one shared sentence draw for all methods; 10,000 repeats. Conditional on the fixed fits and observed panel.",
              "- Bonferroni endpoints use marginal coverage 1−0.05/8. Percentile intervals remain approximate and exploratory, not a guarantee of simultaneous coverage in this finite sample.",
              "- Each sentence endpoint requires every one of the 12 targets. A contrast CI is withheld if any common-panel sentence lacks either endpoint. A point based on fewer defined pairs is descriptive only; all planned counts remain visible.",
              "- Rank loss is retained and disclosed, with no arbitrary columns added. A different actual rank qualifies interpretation of a nominal rank-16 contrast.",
              "- K-only/V-only comparisons assess representation components; no matched K-only/V-only PCA superiority claim follows.",
              "- This train-template margin is a supplementary endpoint, not the original test-to-test A primary metric.",
              "- Source/input hashes and the full requested-cell ledger remain in PROTOCOL.json, PANEL.json and RECEIPT.json.",
              "- Keep private sentence IDs, input paths and per-sentence endpoint records local; publish sanitized aggregate tables only.", ""]
    return "\n".join(lines)


def run(args):
    output = args.output.resolve()
    protocol_path = output / "PROTOCOL.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("schema") != SCHEMA or protocol.get("methods") != {k: list(v) for k, v in METHODS.items()}:
        raise ValueError("Protocol schema or fixed method inventory changed")
    if protocol.get("contrasts") != [list(v) for v in CONTRASTS] or protocol.get("rank") != RANK:
        raise ValueError("Frozen contrasts/rank changed")
    if protocol.get("bootstrap_repeats") != BOOTSTRAP_REPEATS or protocol.get("bootstrap_seed") != BOOTSTRAP_SEED:
        raise ValueError("Frozen bootstrap specification changed")
    if sorted(p.name for p in output.iterdir()) != ["PROTOCOL.json"]:
        raise FileExistsError("An attempt already exists; preserve it and reconcile, never overwrite")
    for section in ("sources", "inputs"):
        for path, expected in protocol[section].items():
            if digest(path) != expected:
                raise ValueError(f"Frozen {section} identity changed: {path}")
    if protocol["environment"] != environment():
        raise ValueError("Frozen numerical environment changed")
    check_deadline(protocol)
    write_json(output / "ATTEMPT.json", {"status": "started", "pid": os.getpid(),
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "protocol_sha256": digest(protocol_path)})
    if sys.platform.startswith("linux"):
        import resource
        cap_address_space(resource)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        parent = Path(protocol["parent"])
        train = load_feature_bank(parent / "train/records.jsonl", parent / "train/memory.npz")
        train_ids, names = inventory(train.requests, 60, protocol["reading_names"])
        if train_ids != protocol["train_sentence_ids"] or sorted(set(train.contents.tolist())) != train_ids:
            raise ValueError("Training content identity/coverage changed")
        check_deadline(protocol)
        # All fits are complete before held-out feature values are opened.
        fits = fit_methods(train, deadline_check=lambda: check_deadline(protocol))
        prepared = prepare_templates(train, names, fits)
        preserve_training_fit(output, fits, prepared, train)
        check_deadline(protocol)
        test = load_feature_bank(parent / "test/records.jsonl", parent / "test/memory.npz")
        test_ids, _ = inventory(test.requests, 20, names)
        if test_ids != protocol["test_sentence_ids"]:
            raise ValueError("Test content identity changed")
        assert_external_disjoint(train, test)
        contents, indices, ledger = complete_panel(test, names)
        write_json(output / "PANEL.json", {
            "planned_requests": len(test.requests), "planned_contents": test_ids,
            "eligible_feature_rows": len(test.rows), "complete_contents": contents,
            "reading_names": names, "test_ledger": ledger,
            "training_requested_rows": len(train.requests), "training_eligible_rows": len(train.rows),
            "training_exclusions": train.exclusions})
        methods, endpoints, full = evaluate_methods(train, test, indices, names, fits, prepared)
        check_deadline(protocol)
        a_lambda = evaluate_original_a_lambda(test, names, fits)
        check_deadline(protocol)
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, len(contents), size=(BOOTSTRAP_REPEATS, len(contents)))
        contrasts = {}
        for name, first, second in CONTRASTS:
            check_deadline(protocol)
            contrasts[name] = {"first": first, "second": second,
                               **paired_interval(endpoints[first]["margin"], endpoints[second]["margin"], draws, family_size=len(CONTRASTS))}
        result = json_safe({"schema": SCHEMA, "status": "native_computation_complete_exploratory",
            "protocol_sha256": digest(protocol_path), "training_sentences": len(train_ids),
            "training_rows": len(train.rows), "planned_test_sentences": len(test_ids),
            "planned_test_requests": len(test.requests), "complete_panel_sentences": len(contents),
            "methods": methods, "contrasts": contrasts, "full_component_energy": full,
            "original_a_lambda": {k: v for k, v in a_lambda.items() if k != "content_ids"},
            "bootstrap": {"unit": "source sentence", "repeats": BOOTSTRAP_REPEATS,
                          "seed": BOOTSTRAP_SEED, "primary_family_size": len(CONTRASTS)},
            "scope": protocol["inference_scope"]})
        # The immutable parent may be on shared storage: recheck its identities
        # before publishing a computed table or completion receipt.
        for section in ("sources", "inputs"):
            for path, expected in protocol[section].items():
                if digest(path) != expected:
                    raise ValueError(f"Frozen {section} changed during computation: {path}")
        write_json(output / "RESULTS.json", result)
        write_json(output / "SENTENCE_ENDPOINTS.private.json", json_safe({
            "content_ids": contents, "methods": endpoints}))
        method_rows = [{"method": name, "component": item["component"],
                        "centering": item["basis_centering"],
                        "lambda": item["content_orth_lambda"], "actual_rank": item["actual_rank"],
                        "cosine": item["mean_cosine"], "margin": item["mean_margin"],
                        **{f"{k}_retention": v for k, v in item["retention_relative_to_corresponding_full"].items()},
                        "complete_margin_sentences": item["complete_margin_sentences"]}
                       for name, item in result["methods"].items()]
        contrast_rows = [{"contrast": name, "first": item["first"], "second": item["second"],
                          "difference": item["difference"], "ci95": json.dumps(item["ci95"]),
                          "ci_bonferroni": json.dumps(item["ci_bonferroni"]),
                          "paired_defined_sentences": item["paired_defined_sentences"]}
                         for name, item in result["contrasts"].items()]
        write_csv(output / "METHODS.csv", method_rows)
        write_csv(output / "A_LAMBDA.csv", [{"method": k, **v} for k, v in a_lambda["methods"].items()])
        write_csv(output / "CONTRASTS.csv", contrast_rows)
        with (output / "REPORT.md").open("x", encoding="utf-8") as handle:
            handle.write(report(result))
        check_deadline(protocol)
        artifacts = {str(p.relative_to(output)): digest(p) for p in output.rglob("*") if p.is_file()}
        write_json(output / "RECEIPT.json", {"status": "native_computation_complete_exploratory",
                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "protocol_sha256": digest(protocol_path), "artifacts": artifacts,
                   "environment": environment(), "gpu_used": False,
                   "note": "Execution completion is not evidence that every component improves the endpoint"})
    print(json.dumps({"status": "native_computation_complete_exploratory", "output": str(output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("freeze")
    prepare.add_argument("--parent", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--fresh-cpu-hours", type=float, default=None,
        help="Prospective CPU-only follow-up budget; leaves historical F0 unchanged")
    execute = sub.add_parser("run")
    execute.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args) if args.command == "freeze" else run(args)

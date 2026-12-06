#!/usr/bin/env python
"""Additive, CPU-only evidence analysis for the frozen 100-sentence A/B study.

freeze reads training features only. evaluate reads the completed test bank after
checking the frozen template, protocol, source and parent-input identities.
Neither stage writes into the parent run or changes its scientific endpoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from speech_negotiation_kv.ab_protocol import REFERENCE, matched_differences
from speech_negotiation_kv.ab_direction_transfer import (
    fit_train_templates, evaluate_direction_transfer,
    summarize_direction_transfer, direction_transfer_records,
)
from speech_negotiation_kv.ab_mean_stability import mean_stability
from speech_negotiation_kv.rebuttal_geometry import load_feature_bank, normalized_text
from speech_negotiation_kv.rebuttal_identity import output_lock

PROTOCOL = "rounds/20261203_ab_evidence/PROTOCOL.json"
SOURCE_FILES = [
    "scripts/analyze_ab_evidence.py",
    "src/speech_negotiation_kv/ab_direction_transfer.py",
    "src/speech_negotiation_kv/ab_mean_stability.py",
    "src/speech_negotiation_kv/ab_protocol.py",
    "src/speech_negotiation_kv/rebuttal_geometry.py",
    "src/speech_negotiation_kv/rebuttal_identity.py",
    PROTOCOL,
]
METHODS = ["full", "pca_r16", "parageo_r16", "random_r16",
           "parageo_r4", "parageo_r8", "parageo_r32"]
SCHEMA = "parageo_ab_evidence_freeze_v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_child(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes declared root: {name}")
    return path


def verify_hashes(root, mapping):
    for name, expected in mapping.items():
        path = safe_child(root, name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed pinned file: {name}")


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    temporary.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True,
                                indent=2, allow_nan=False) + "\n")


def atomic_npz(path, arrays):
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError("Object-containing arrays cannot enter a frozen artifact")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".tmp", delete=False) as stream:
        np.savez_compressed(stream, **arrays)
        temporary = Path(stream.name)
    temporary.replace(path)


def pack_arrays(value, arrays, trail="templates"):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("Object arrays cannot enter a frozen artifact")
        arrays[trail] = value
        return {"array_key": trail}
    if isinstance(value, dict):
        return {k: pack_arrays(v, arrays, trail + "__" + k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack_arrays(v, arrays, trail + "__" + str(i)) for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        return value.item()
    return value


def unpack_arrays(value, arrays):
    if isinstance(value, dict) and set(value) == {"array_key"}:
        return arrays[value["array_key"]]
    if isinstance(value, dict):
        return {k: unpack_arrays(v, arrays) for k, v in value.items()}
    if isinstance(value, list):
        return [unpack_arrays(v, arrays) for v in value]
    return value


def check_f0(f0):
    if f0.get("schema") != "parageo_ab_contrast_v1":
        raise ValueError("This extension requires the 100-sentence A/B parent protocol")
    if {k: len(v) for k, v in f0["splits"].items()} != {"train": 60, "dev": 20, "test": 20}:
        raise ValueError("Expected unchanged 60/20/20 split")
    normalized = [normalized_text(s) for values in f0["splits"].values() for s in values]
    if len(set(normalized)) != 100 or any(not s for s in normalized):
        raise ValueError("Sentence splits overlap after text normalization")
    if len(f0["catalog"]) != 13 or REFERENCE not in f0["catalog"]:
        raise ValueError("Expected 12 target attributes and ordinary-reading reference")
    if f0.get("reference") != REFERENCE or f0.get("rank_primary") != 16:
        raise ValueError("Reference or primary rank changed")


def check_completed_bank_receipt(parent, split):
    relative = f"receipts/{split}.json"
    receipt = read_json(parent / relative)
    required = {f"{split}/records.jsonl", f"{split}/memory.npz"}
    if set(receipt.get("files", {})) != required:
        raise ValueError(f"{split} completion receipt must bind exactly its records and KV")
    verify_hashes(parent, receipt["files"])
    return relative


def check_bank(bank, split, f0):
    expected_texts = set(f0["splits"][split])
    expected_attributes = set(f0["catalog"])
    expected_cells = {(text, attribute) for text in expected_texts for attribute in expected_attributes}
    actual_cells = []
    content_texts = {}
    for row in bank.requests:
        text = row.get("target_text", row.get("exact_text"))
        actual_cells.append((text, row["attribute"]))
        content = str(row["content_id"])
        if content in content_texts and content_texts[content] != text:
            raise ValueError("One content ID points to multiple sentences")
        content_texts[content] = text
        if row.get("status") not in {"complete", "generation_failed"}:
            raise ValueError(f"Unresolved request in {split}: {row['branch_id']}")
    if (len(actual_cells) != len(expected_cells) or len(set(actual_cells)) != len(actual_cells)
            or set(actual_cells) != expected_cells):
        raise ValueError(f"{split} has incomplete, duplicate or foreign planned cells")
    if len(content_texts) != len(expected_texts) or set(content_texts.values()) != expected_texts:
        raise ValueError(f"{split} content-to-text mapping is not one to one")
    return {
        "content_ids": sorted(content_texts),
        "content_texts": content_texts,
        "normalized_texts": sorted(normalized_text(t) for t in expected_texts),
        "branch_ids": sorted(str(r["branch_id"]) for r in bank.requests),
        "layers": list(bank.layers), "feature_shape": list(bank.feature_shape),
        "requested_cells": len(bank.requests), "valid_features": len(bank.rows),
        "exclusions": bank.exclusions,
    }


def load_bases(parent, names):
    with np.load(parent / "frozen/ab_contrasts.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if arrays["names"].tolist() != names:
        raise ValueError("Parent attribute inventory/order changed")
    bases = {name: None if name == "full" else arrays[name] for name in METHODS}
    for name in ("pca_r16", "parageo_r16", "random_r16"):
        if bases[name].shape[1] != 16:
            raise ValueError(f"{name} did not attain the frozen rank 16")
    return arrays, bases


def source_hashes():
    return {name: digest(PROJECT / name) for name in SOURCE_FILES}


def disjoint_output(parent, output):
    if output == parent or output.is_relative_to(parent) or parent.is_relative_to(output):
        raise ValueError("Child output must be separate from the parent run, not its ancestor/descendant")


def check_budget(f0, protocol):
    deadline = f0.get("absolute_deadline")
    reserve = protocol["resources"]["reserve_seconds"]
    if deadline is None or not np.isfinite(deadline):
        raise ValueError("Actual inherited cumulative deadline is required")
    if time.time() >= float(deadline) - reserve:
        raise RuntimeError("Inherited deadline/reserve exhausted; retain outputs and resolve budget before new work")


def freeze(parent, output, exposure_status, exposure_note):
    disjoint_output(parent, output)
    f0 = read_json(parent / "F0.json")
    check_f0(f0)
    protocol = read_json(PROJECT / PROTOCOL)
    verify_hashes(PROJECT, f0["source_hashes"])
    receipt_name = check_completed_bank_receipt(parent, "train")
    fit = read_json(parent / "frozen/ab_contrasts.json")
    if set(fit["inputs"]) != {"F0.json", "train/records.jsonl", "train/memory.npz"}:
        raise ValueError("Parent fit must bind exactly F0 and training inputs")
    verify_hashes(parent, fit["inputs"])
    verify_hashes(PROJECT, fit["sources"])
    if digest(parent / "frozen/ab_contrasts.npz") != fit["artifact_sha256"]:
        raise ValueError("Parent frozen geometry changed")
    inputs = {name: digest(parent / name) for name in [
        "F0.json", "train/records.jsonl", "train/memory.npz", receipt_name,
        "frozen/ab_contrasts.json", "frozen/ab_contrasts.npz",
    ]}
    sources = source_hashes()
    if exposure_status == "unseen" and not exposure_note.strip():
        raise ValueError("Unseen status requires an actual Local chronology note; timestamp alone is insufficient")
    identity = {"parent_run": str(parent), "inputs": inputs, "sources": sources,
                "exposure_status": exposure_status, "exposure_note": exposure_note}
    frozen_path = output / "FREEZE.json"
    if frozen_path.exists():
        old = read_json(frozen_path)
        if old.get("schema") != SCHEMA or any(old.get(k) != v for k, v in identity.items()):
            raise ValueError("Frozen child identity differs; retain it and create a reviewed child revision")
        verify_hashes(output, old["artifacts"])
        print(json.dumps({"stage": "freeze", "status": "existing_identity_verified", "output": str(output)}))
        return
    if output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty uncommitted child directory; preserve it for reconciliation")
    check_budget(f0, protocol)
    train = load_feature_bank(parent / "train/records.jsonl", parent / "train/memory.npz")
    inventory = check_bank(train, "train", f0)
    names = sorted(set(f0["catalog"]) - {REFERENCE})
    families = [name.split("::", 1)[0] for name in names]
    arrays, bases = load_bases(parent, names)
    differences, contents = matched_differences(train, names)
    if contents != inventory["content_ids"] or arrays["training_content_ids"].tolist() != contents:
        raise ValueError("Parent fitted content IDs do not match the complete training inventory")
    if tuple(arrays["feature_shape"]) != train.feature_shape or tuple(arrays["layers"]) != train.layers:
        raise ValueError("Parent feature layout changed")
    templates = fit_train_templates(differences, bases, names, families, min_pairs=2)
    parent_mean = arrays["mean"]
    parent_norm = np.linalg.norm(parent_mean, axis=1)
    if np.any(parent_norm <= 1e-8) or not np.isfinite(parent_mean).all():
        raise ValueError("Parent intervention mean is undefined")
    pg = templates["methods"]["parageo_r16"]
    if (not np.array_equal(pg["counts"], arrays["counts"])
            or not np.allclose(pg["unit_templates_ambient"], parent_mean / parent_norm[:, None],
                               rtol=1e-5, atol=1e-6)):
        raise ValueError("Child training templates do not reproduce the parent intervention directions")
    verify_hashes(parent, inputs)
    verify_hashes(PROJECT, sources)
    check_budget(f0, protocol)
    packed = {}
    metadata = pack_arrays(templates, packed)
    output.mkdir(parents=True, exist_ok=True)
    atomic_npz(output / "training_templates.npz", packed)
    atomic_json(output / "training_templates.json", metadata)
    atomic_json(output / "PROTOCOL.json", protocol)
    atomic_json(frozen_path, {
        "schema": SCHEMA, **identity, "created_utc": utc_now(),
        "training_inventory": inventory,
        "names": names, "families": families,
        "artifacts": {name: digest(output / name) for name in [
            "training_templates.npz", "training_templates.json", "PROTOCOL.json"]},
        "parent_absolute_deadline": f0.get("absolute_deadline"),
        "test_feature_values_read_by_freeze": False,
        "chronology_note": "User/Local declaration retained; no automatic verification that outputs were previously unseen",
        "inferential_status": ("supplementary_protocol_with_declared_unseen_test"
                               if exposure_status == "unseen" else "supplementary_exposure_not_confirmed"),
        "scope": "Source authoring and execution identity do not establish scientific benefit",
    })
    print(json.dumps({"stage": "freeze", "status": "training_templates_frozen",
                      "output": str(output), "test_values_read": False}))


def feature_panel(bank, names, contents):
    panel = np.full((len(contents), len(names), bank.features.shape[1]), np.nan)
    ci, ai = {c: i for i, c in enumerate(contents)}, {a: i for i, a in enumerate(names)}
    seen = set()
    for feature, row in zip(bank.features, bank.rows):
        key = (str(row["content_id"]), str(row["attribute"]))
        if key in seen:
            raise ValueError("Duplicate eligible feature cell")
        seen.add(key)
        if key[0] not in ci or key[1] not in ai:
            raise ValueError("Unexpected feature outside frozen panel")
        panel[ci[key[0]], ai[key[1]]] = feature
    return panel


def evaluate(output):
    frozen = read_json(output / "FREEZE.json")
    if frozen.get("schema") != SCHEMA:
        raise ValueError("Unknown frozen child schema")
    parent = Path(frozen["parent_run"]).resolve()
    disjoint_output(parent, output)
    verify_hashes(PROJECT, frozen["sources"])
    verify_hashes(parent, frozen["inputs"])
    verify_hashes(output, frozen["artifacts"])
    protocol = read_json(output / "PROTOCOL.json")
    f0 = read_json(parent / "F0.json")
    check_f0(f0)
    test_receipt = check_completed_bank_receipt(parent, "test")
    evaluation_inputs = {name: digest(parent / name) for name in [
        "test/records.jsonl", "test/memory.npz", test_receipt]}
    results_dir = output / "evaluation"
    receipt_path = results_dir / "RESULTS.json"
    if receipt_path.exists():
        prior = read_json(receipt_path)
        if (prior["test_inputs"] != evaluation_inputs
                or prior["freeze_sha256"] != digest(output / "FREEZE.json")):
            raise ValueError("Completed child analysis identity changed")
        verify_hashes(results_dir, prior["outputs"])
        print(json.dumps({"stage": "evaluate", "status": "existing_outputs_verified", "output": str(results_dir)}))
        return
    if results_dir.exists() and any(results_dir.iterdir()):
        raise ValueError("Partial analysis output retained; reconcile or create a new child, never overwrite it")
    check_budget(f0, protocol)
    test = load_feature_bank(parent / "test/records.jsonl", parent / "test/memory.npz")
    inventory = check_bank(test, "test", f0)
    training = frozen["training_inventory"]
    for key in ["content_ids", "branch_ids", "normalized_texts"]:
        if set(training[key]) & set(inventory[key]):
            raise ValueError(f"Training/test overlap in {key}")
    if training["layers"] != inventory["layers"] or training["feature_shape"] != inventory["feature_shape"]:
        raise ValueError("Training/test feature layout mismatch")
    with np.load(output / "training_templates.npz", allow_pickle=False) as archive:
        templates = unpack_arrays(read_json(output / "training_templates.json"),
                                  {key: archive[key] for key in archive.files})
    _, bases = load_bases(parent, frozen["names"])
    differences, contents = matched_differences(test, frozen["names"])
    if contents != inventory["content_ids"]:
        raise ValueError("Test difference contents disagree with complete request inventory")
    result = evaluate_direction_transfer(differences, templates, bases)
    alignment = summarize_direction_transfer(
        result, content_ids=contents,
        repeats=protocol["statistics"]["bootstrap_repeats"],
        seed=protocol["statistics"]["alignment_seed"],
    )
    cells = direction_transfer_records(result, contents)
    panel_names = frozen["names"] + [REFERENCE]
    panel = feature_panel(test, panel_names, contents)
    stability = mean_stability(
        panel, panel_names, contents,
        bootstrap_repeats=protocol["statistics"]["bootstrap_repeats"],
        seed=protocol["statistics"]["mean_stability_seed"],
        angle_rank=protocol["mean_stability"]["descriptive_angle_rank"],
        permutation_repeats=protocol["statistics"]["permutation_repeats"],
    )
    # Check for changed source/input files before committing a result receipt.
    verify_hashes(PROJECT, frozen["sources"])
    verify_hashes(parent, frozen["inputs"])
    verify_hashes(parent, evaluation_inputs)
    verify_hashes(output, frozen["artifacts"])
    results_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(results_dir / "alignment_summary.json", alignment)
    atomic_text(results_dir / "alignment_cells.jsonl", "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in cells))
    atomic_json(results_dir / "mean_stability.json", stability)
    atomic_json(results_dir / "coverage.json", {
        "train": training, "test": inventory,
        "all_planned_requests_retained": True,
        "feature_eligibility": "inherited model-emitted text match, audio tokens and finite replay KV",
        "actual_wav_content_correctness": "not established by feature eligibility; report parent waveform ASR separately",
        "independent_unit": "test source sentence, not attribute cells, pairs, partitions or judge orderings",
    })
    atomic_json(receipt_path, {
        "schema": "parageo_ab_evidence_results_v1", "finished_utc": utc_now(),
        "freeze_sha256": digest(output / "FREEZE.json"), "test_inputs": evaluation_inputs,
        "outputs": {name: digest(results_dir / name) for name in [
            "alignment_summary.json", "alignment_cells.jsonl", "mean_stability.json", "coverage.json"]},
        "exposure_status": frozen["exposure_status"],
        "scientific_conclusion": "requires separate complete metric and assumption review",
        "generalization_scope": "unseen content under the parent's single synthetic speech generator",
        "parent_results_modified": False,
    })
    print(json.dumps({"stage": "evaluate", "status": "analysis_outputs_written",
                      "output": str(results_dir), "scientific_verdict": "pending_review"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    create = commands.add_parser("freeze")
    create.add_argument("--parent-run", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--exposure-status", choices=["unknown", "unseen", "seen"], default="unknown")
    create.add_argument("--exposure-note", default="")
    analyze = commands.add_parser("evaluate")
    analyze.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    # Sibling lock avoids introducing a file into a not-yet-frozen output directory.
    with output_lock(str(output) + ".lock"):
        if args.stage == "freeze":
            freeze(args.parent_run.resolve(), output, args.exposure_status, args.exposure_note)
        else:
            evaluate(output)


if __name__ == "__main__":
    main()

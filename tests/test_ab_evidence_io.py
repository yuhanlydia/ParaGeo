"""Authored I/O contracts for the supplementary analysis; Web did not run them.

The tiny deterministic arrays below are software fixtures, not speech data,
scientific pilots, benchmark substitutes or evidence of method effectiveness.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def adapter():
    path = Path(__file__).resolve().parents[1] / "scripts/analyze_ab_evidence.py"
    spec = importlib.util.spec_from_file_location("ab_evidence_io_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def software_f0(reference):
    return {
        "schema": "parageo_ab_contrast_v1",
        "splits": {
            "train": [f"Training content number {i}." for i in range(60)],
            "dev": [f"Development content number {i}." for i in range(20)],
            "test": [f"Testing content number {i}." for i in range(20)],
        },
        "catalog": {**{f"FixtureFamily::{i}": {} for i in range(12)}, reference: {}},
        "reference": reference, "rank_primary": 16,
        "source_hashes": {}, "absolute_deadline": 1000,
    }


def write_bank(module, parent, f0, split, *, shape=(1, 2, 8), content_prefix=None):
    rows, memory = [], []
    prefix = split if content_prefix is None else content_prefix
    for i, text in enumerate(f0["splits"][split]):
        for j, attribute in enumerate(sorted(f0["catalog"])):
            rows.append({
                "branch_id": f"{split}-request-{i:03d}-{j:02d}",
                "content_id": f"{prefix}-content-{i:03d}",
                "target_text": text, "attribute": attribute,
                "status": "complete", "matched_semantics": True,
                "audio_token_ids": [1],
            })
            vector = np.zeros(shape)
            if attribute != module.REFERENCE:
                vector.reshape(-1)[0] = 1
            memory.append(vector)
    folder = parent / split
    module.atomic_text(folder / "records.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    module.atomic_npz(folder / "memory.npz", {
        "memory": np.stack(memory),
        "branch_ids": np.asarray([row["branch_id"] for row in rows]),
        "layers": np.asarray([0]),
    })
    module.atomic_json(parent / f"receipts/{split}.json", {
        "files": {name: module.digest(parent / name) for name in
                  [f"{split}/records.jsonl", f"{split}/memory.npz"]},
    })
    return rows


def prepare_software_parent(module, tmp_path, monkeypatch):
    parent, output = tmp_path / "parent", tmp_path / "supplement"
    source = tmp_path / "fixture_sources"
    monkeypatch.setattr(module, "PROJECT", source)
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: 100))
    protocol = {
        "resources": {"reserve_seconds": 20},
        "statistics": {"bootstrap_repeats": 20, "alignment_seed": 20261205,
                       "mean_stability_seed": 20261206, "permutation_repeats": 20},
        "mean_stability": {"descriptive_angle_rank": 2},
    }
    module.atomic_json(source / module.PROTOCOL, protocol)
    monkeypatch.setattr(module, "source_hashes", lambda: {
        module.PROTOCOL: module.digest(source / module.PROTOCOL),
    })
    f0 = software_f0(module.REFERENCE)
    module.atomic_json(parent / "F0.json", f0)
    rows = write_bank(module, parent, f0, "train")
    names = sorted(set(f0["catalog"]) - {module.REFERENCE})
    basis = np.eye(16)
    means = np.zeros((12, 16))
    means[:, 0] = 1
    # Frozen numerical fixtures exercise I/O and identity checks only.
    module.atomic_npz(parent / "frozen/ab_contrasts.npz", {
        "names": np.asarray(names), "layers": np.asarray([0]),
        "feature_shape": np.asarray([1, 2, 8]),
        "training_content_ids": np.asarray(sorted({r["content_id"] for r in rows})),
        "counts": np.full(12, 60), "mean": means,
        "pca_r16": basis, "parageo_r16": basis, "random_r16": basis,
        "parageo_r4": basis[:, :4], "parageo_r8": basis[:, :8], "parageo_r32": basis,
    })
    module.atomic_json(parent / "frozen/ab_contrasts.json", {
        "schema": "ab_train_only_contrasts_v1",
        "inputs": {name: module.digest(parent / name) for name in
                   ["F0.json", "train/records.jsonl", "train/memory.npz"]},
        "sources": {},
        "artifact_sha256": module.digest(parent / "frozen/ab_contrasts.npz"),
    })
    return parent, output, f0


def freeze_fixture(module, parent, output):
    module.freeze(parent, output, "unknown", "Software fixture; no scientific exposure assertion.")


def test_freeze_never_opens_heldout_features(adapter, tmp_path, monkeypatch):
    parent, output, _ = prepare_software_parent(adapter, tmp_path, monkeypatch)
    real_digest, real_loader = adapter.digest, adapter.load_feature_bank
    loaded = []

    def guarded_digest(path):
        path = Path(path).resolve()
        if path.is_relative_to(parent / "test"):
            raise AssertionError("freeze opened a test artifact")
        return real_digest(path)

    def guarded_loader(records, memory):
        assert Path(records) == parent / "train/records.jsonl"
        assert Path(memory) == parent / "train/memory.npz"
        loaded.append(str(memory))
        return real_loader(records, memory)

    monkeypatch.setattr(adapter, "digest", guarded_digest)
    monkeypatch.setattr(adapter, "load_feature_bank", guarded_loader)
    freeze_fixture(adapter, parent, output)
    receipt = adapter.read_json(output / "FREEZE.json")
    assert receipt["test_feature_values_read_by_freeze"] is False
    assert len(loaded) == 1
    assert not (parent / "test").exists()
    assert all(not key.startswith("test/") for key in receipt["inputs"])


@pytest.mark.parametrize("manifest", ["receipt", "fit"])
def test_freeze_rejects_manifest_that_would_read_test_kv(adapter, tmp_path, monkeypatch, manifest):
    parent, output, _ = prepare_software_parent(adapter, tmp_path, monkeypatch)
    test_file = parent / "test/memory.npz"
    test_file.parent.mkdir()
    test_file.write_bytes(b"heldout-byte-fixture-must-not-be-read-by-freeze")
    if manifest == "receipt":
        path, key = parent / "receipts/train.json", "files"
    else:
        path, key = parent / "frozen/ab_contrasts.json", "inputs"
    value = adapter.read_json(path)
    value[key]["test/memory.npz"] = adapter.digest(test_file)
    adapter.atomic_json(path, value)
    real_digest = adapter.digest

    def guarded_digest(path):
        if Path(path).resolve() == test_file:
            raise AssertionError("unexpected test KV was read before manifest rejection")
        return real_digest(path)

    monkeypatch.setattr(adapter, "digest", guarded_digest)
    with pytest.raises(ValueError):
        freeze_fixture(adapter, parent, output)
    assert not (output / "FREEZE.json").exists()


def test_changed_frozen_training_input_rejected_before_test_access(adapter, tmp_path, monkeypatch):
    parent, output, _ = prepare_software_parent(adapter, tmp_path, monkeypatch)
    freeze_fixture(adapter, parent, output)
    with (parent / "train/records.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="changed pinned file"):
        adapter.evaluate(output)
    assert not (output / "evaluation").exists()


@pytest.mark.parametrize("fault", ["feature_layout", "content_overlap"])
def test_evaluation_rejects_layout_or_training_overlap(adapter, tmp_path, monkeypatch, fault):
    parent, output, f0 = prepare_software_parent(adapter, tmp_path, monkeypatch)
    freeze_fixture(adapter, parent, output)
    options = ({"shape": (1, 2, 4)} if fault == "feature_layout"
               else {"content_prefix": "train"})
    write_bank(adapter, parent, f0, "test", **options)
    expected = "feature layout mismatch" if fault == "feature_layout" else "overlap in content_ids"
    with pytest.raises(ValueError, match=expected):
        adapter.evaluate(output)
    assert not (output / "evaluation").exists()


def test_primitive_array_roundtrip_needs_no_pickle(adapter, tmp_path):
    payload = {"vectors": np.eye(3), "labels": np.asarray(["fast", "slow"]),
               "valid": np.asarray([True, False]), "count": np.int64(2)}
    packed = {}
    metadata = adapter.pack_arrays(payload, packed)
    adapter.atomic_json(tmp_path / "metadata.json", metadata)
    adapter.atomic_npz(tmp_path / "arrays.npz", packed)
    with np.load(tmp_path / "arrays.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    assert all(not value.dtype.hasobject for value in arrays.values())
    restored = adapter.unpack_arrays(adapter.read_json(tmp_path / "metadata.json"), arrays)
    assert np.array_equal(restored["vectors"], payload["vectors"])
    assert np.array_equal(restored["labels"], payload["labels"])
    assert np.array_equal(restored["valid"], payload["valid"])
    assert restored["count"] == 2


@pytest.mark.parametrize("nested", [False, True])
def test_object_containing_dtypes_are_rejected(adapter, tmp_path, nested):
    array = (np.empty(1, dtype=[("object_field", object)]) if nested
             else np.asarray([{"not": "primitive"}], dtype=object))
    with pytest.raises(ValueError, match="Object"):
        adapter.pack_arrays({"values": array}, {})
    with pytest.raises(ValueError, match="Object"):
        adapter.atomic_npz(tmp_path / "forbidden.npz", {"values": array})
    assert not (tmp_path / "forbidden.npz").exists()


def test_normalized_sentence_overlap_is_rejected(adapter):
    f0 = software_f0(adapter.REFERENCE)
    f0["splits"]["test"][0] = f0["splits"]["train"][0].upper() + "!!!"
    with pytest.raises(ValueError, match="overlap"):
        adapter.check_f0(f0)


@pytest.mark.parametrize("status", [None, "unknown", "complet"])
def test_unresolved_or_unknown_request_status_is_not_terminal(adapter, tmp_path, monkeypatch, status):
    parent, _, f0 = prepare_software_parent(adapter, tmp_path, monkeypatch)
    bank = adapter.load_feature_bank(parent / "train/records.jsonl", parent / "train/memory.npz")
    bank.requests[0]["status"] = status
    with pytest.raises(ValueError, match="request"):
        adapter.check_bank(bank, "train", f0)


def test_hash_paths_cannot_escape_parent(adapter, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("software fixture", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        adapter.verify_hashes(root, {"../outside.txt": adapter.digest(outside)})


def test_child_output_cannot_overwrite_parent_or_its_ancestor(adapter, tmp_path):
    parent = tmp_path / "parent"
    for output in (parent, parent / "nested", tmp_path):
        with pytest.raises(ValueError, match="separate"):
            adapter.disjoint_output(parent, output)

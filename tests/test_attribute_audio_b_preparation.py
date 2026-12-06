"""Native-only contracts for frozen A directions and source-audio B identities."""
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "src")]
import attribute_audio_b_runtime as runtime
import prepare_attribute_audio_b as prepare
from speech_negotiation_kv.rebuttal_identity import canonical_hash, file_sha256


def source_bank():
    names = list(runtime.ATTRIBUTES.values()) + ["fixture::" + str(i) for i in range(8)]
    return {"names": np.asarray(names), "mean": np.random.default_rng(7).normal(size=(12, 3072)),
            "layers": np.asarray(runtime.LAYERS), "feature_shape": np.asarray(runtime.FEATURE_SHAPE),
            "training_content_ids": np.asarray(["train-only-1", "train-only-2"])}


def source_rows():
    return [dict(content_id=f"fixture:{i:02d}", target_text=f"Intended acquisition reference number {i}",
                 reference_text=f"The actual spoken source words at location number {i}",
                 audio_token_ids=[i, 51, 98], source_wav_path=f"/source/{i}.wav",
                 source_audio_sha256=f"wav-{i}", source_item_id=f"acquire:{i}",
                 source_record_hash=f"generation-{i}", source_asr_record_path=f"/source/asr-{i}.json",
                 source_asr_record_sha256=f"asr-{i}") for i in range(20)]


def tokenizer(prompts, return_tensors=None):
    assert return_tensors is None and len(prompts) == 1
    codes = [int(value) for value in re.findall(r"<\|audio_(\d+)\|>", prompts[0])]
    return {"input_ids": [[1, *[152353 + value for value in codes], 2]]}


def preparation():
    return dict(schema=runtime.PREPARATION_SCHEMA, phase=runtime.PHASE, template="repeat_v1",
                intervention_scope=runtime.SCOPE, source_count=20, repeats=2, planned_outputs=360,
                alpha=0.5, attributes=deepcopy(runtime.ATTRIBUTES), metrics=deepcopy(runtime.METRICS),
                config={"model": {"temperature": 0.2, "top_p": 0.8, "max_new_tokens": 768, "quantization": "int4"}},
                axes_metadata={"layers": runtime.LAYERS, "feature_shape": runtime.FEATURE_SHAPE},
                items=prepare.build_items(source_rows(), tokenizer))


def test_reuses_each_independent_A_mean_without_raw_mean_or_refit():
    source = source_bank()
    assert "raw_mean" not in source
    directions, metadata = prepare.build_directions(source)
    assert len(directions) == 8
    for index, slug in enumerate(runtime.ATTRIBUTES):
        assert np.array_equal(directions["PG__" + slug], source["mean"][index])
    assert not np.array_equal(directions["PG__slow_pace"], -directions["PG__fast_pace"])
    assert metadata["source_mean_key"] == "mean"


def test_fixed_random_is_reusable_and_per_layer_KV_norm_matched():
    source = source_bank()
    first, metadata = prepare.build_directions(source)
    second, _ = prepare.build_directions(source)
    for slug in runtime.ATTRIBUTES:
        assert np.array_equal(first["Random__" + slug], second["Random__" + slug])
        pg = first["PG__" + slug].reshape(6, 2, 256)
        random = first["Random__" + slug].reshape(6, 2, 256)
        assert np.allclose(np.linalg.norm(pg, axis=-1), np.linalg.norm(random, axis=-1))
        assert not np.array_equal(pg, random)
    changed = deepcopy(first)
    changed["Random__sad"] *= -1
    with pytest.raises(ValueError, match="frozen per-attribute"):
        runtime.validate_direction_bank(changed, source, metadata)


def test_direction_projection_or_synthetic_opposite_is_rejected():
    source = source_bank()
    directions, metadata = prepare.build_directions(source)
    directions["PG__fast_pace"] = -directions["PG__slow_pace"]
    with pytest.raises(ValueError, match="changed, refit, or replaced"):
        runtime.validate_direction_bank(directions, source, metadata)


def test_360_outputs_share_waveform_prompt_and_seeds_within_pairs():
    prep = preparation()
    runtime.validate_panel(prep, {"arithmetic": "int4_weights_fp32_reference"})
    assert len(prep["items"]) == 360
    assert len({r["content_id"] for r in prep["items"]}) == 20
    assert len({r["pair_id"] for r in prep["items"]}) == 40
    for row in prep["items"]:
        assert row["target_text"] not in row["prompt"]
        assert row["intended_source_text"] not in row["prompt"]
        assert row["target_text"].startswith("The actual spoken")
        assert row["source_reference_origin"] == "frozen_source_waveform_asr"
        assert row["intervention_scale"] == (0.0 if row["arm"] == "N" else 0.5)


@pytest.mark.parametrize("change", ("negative", "seed", "duplicate", "prompt", "metrics"))
def test_panel_cannot_drift_to_axis_signs_unpaired_seeds_or_text_input(change):
    prep = preparation()
    row = next(r for r in prep["items"] if r["arm"] != "N")
    if change == "negative":
        row["intervention_scale"] = -0.5
    elif change == "seed":
        row["seed"] += 1
    elif change == "duplicate":
        prep["items"][-1] = deepcopy(prep["items"][0])
    elif change == "prompt":
        row["prompt"] += row["target_text"]
    else:
        prep["metrics"]["content_wer_max"] = 0.20
    with pytest.raises(ValueError):
        runtime.validate_panel(prep, {"arithmetic": "int4_weights_fp32_reference"})


def test_history_audit_detects_overlap_without_score_selection(tmp_path):
    (tmp_path / "old.json").write_text(json.dumps({"target_text": "A fixed historic sentence has appeared in the bank.",
                                                 "wer": 3.9}), encoding="utf-8")
    candidate = [{"content_id": "new", "target_text": "A fixed historic sentence has appeared in the bank!"}]
    with pytest.raises(ValueError) as caught:
        prepare.history_audit([tmp_path], candidate)
    assert caught.value.audit["overlaps"][0]["content_id"] == "new"


def test_history_audit_v2_retains_and_discloses_actual_overlap(tmp_path):
    rows = source_rows()
    (tmp_path / "old.json").write_text(json.dumps({"reference_text": rows[0]["reference_text"]}))
    candidates = [{"content_id": row["content_id"], "target_text": row["reference_text"]} for row in rows]
    audit = prepare.history_audit([tmp_path], candidates, allow_overlaps=True)
    assert audit["allow_overlaps"] is True
    assert audit["overlap_policy"] == "retain_and_disclose"
    assert [row["content_id"] for row in audit["overlaps"]] == [rows[0]["content_id"]]
    novelty = runtime.source_novelty_metadata(rows, audit)
    assert novelty["source_count"] == 20
    assert novelty["history_overlap_count"] == 1
    assert novelty["history_nonoverlap_count"] == 19
    assert novelty["all_actual_contents_unseen_within_audited_history"] is False
    assert len(novelty["sources"]) == 20
    assert novelty["sources"][0]["history_overlap"] is True
    assert novelty["sources"][0]["actual_reference_sha256"] == canonical_hash(rows[0]["reference_text"])


def test_history_audit_excludes_current_checkout_and_output_roots(tmp_path, monkeypatch):
    checkout, output, acquisition = (tmp_path / name for name in ("checkout", "output", "sources"))
    text = "The actual new source belongs to this current run."
    for root in (checkout, output, acquisition):
        root.mkdir()
        (root / "current.json").write_text(json.dumps({"reference_text": text}))
    (tmp_path / "historical.json").write_text(json.dumps({"target_text": "Some genuinely historical content."}))
    monkeypatch.setattr(prepare, "PROJECT", checkout)
    exclusions = (checkout, output, acquisition)
    audit = prepare.history_audit([tmp_path], [{"content_id": "new", "target_text": text}],
                                  exclude_roots=exclusions)
    assert audit["overlaps"] == []
    assert audit["excluded_roots"] == sorted(str(path.resolve()) for path in exclusions)
    assert audit["excluded_manifest_count"] == 3
    assert set(audit["files_sha256"]) == {str((tmp_path / "historical.json").resolve())}


def test_history_exclusions_use_canonical_string_order_for_prefixed_siblings(tmp_path):
    parent = tmp_path / "future-attribute-audio-b-20261205-v2"
    sibling = tmp_path / "future-attribute-audio-b-20261205"
    (parent / "projects").mkdir(parents=True)
    (sibling / "runs").mkdir(parents=True)
    (tmp_path / "historic.json").write_text(json.dumps({"text": "An old reference sentence."}),
                                              encoding="utf-8")
    exclusions = [parent / "projects", sibling / "runs"]
    audit = prepare.history_audit([tmp_path], [], allow_overlaps=False, exclude_roots=exclusions)
    assert audit["excluded_roots"] == sorted(str(path.resolve()) for path in exclusions)


def test_disclosed_overlap_policy_does_not_ignore_parse_errors(tmp_path):
    (tmp_path / "broken.json").write_text("not json")
    with pytest.raises(ValueError) as caught:
        prepare.history_audit([tmp_path], [{"content_id": "new", "target_text": "new text"}],
                              allow_overlaps=True)
    assert caught.value.audit["parse_errors"]


@pytest.mark.parametrize("allowed", ("yes", 1, None))
def test_overlap_policy_cannot_be_an_implicit_truthy_value(tmp_path, allowed):
    with pytest.raises(ValueError, match="explicit boolean"):
        prepare.history_audit([tmp_path], [], allow_overlaps=allowed)


def v2_history_fixture(tmp_path):
    rows = source_rows()
    (tmp_path / "old.json").write_text(json.dumps({"target_text": rows[0]["reference_text"]}))
    planned = prepare.history_audit([tmp_path], rows)
    actual = prepare.history_audit([tmp_path], [
        {"content_id": row["content_id"], "target_text": row["reference_text"]} for row in rows],
        allow_overlaps=True)
    prep = preparation()
    prep.update(protocol_revision=runtime.SOURCE_PROTOCOL_REVISION_V2,
                source_policy=deepcopy(runtime.SOURCE_POLICY_V2),
                source_novelty=runtime.source_novelty_metadata(rows, actual))
    return prep, rows, planned, actual


def test_v2_runtime_keeps_all_twenty_inputs_and_v1_remains_strict(tmp_path):
    prep, rows, planned, actual = v2_history_fixture(tmp_path)
    runtime.validate_source_history(prep, rows, planned, actual, exclude_roots=())
    runtime.validate_panel(prep, {"arithmetic": "int4_weights_fp32_reference"})
    assert len(prep["items"]) == 360
    assert prep["metrics"]["independent_sources"] == 20
    assert prep["source_novelty"]["history_overlap_content_ids"] == [rows[0]["content_id"]]
    with pytest.raises(ValueError, match="Legacy V1"):
        runtime.validate_source_history(preparation(), rows, planned, actual)


@pytest.mark.parametrize("change", ("quality_filter", "missing_revision", "claim_all_fresh", "drop_overlap", "audit_policy", "exclusions"))
def test_v2_runtime_rejects_invalid_policy_or_false_novelty_claim(tmp_path, change):
    prep, rows, planned, actual = v2_history_fixture(tmp_path)
    if change == "quality_filter":
        prep["source_policy"]["source_quality_filter"] = {"wer_max": .1}
    elif change == "missing_revision":
        prep.pop("protocol_revision")
    elif change == "claim_all_fresh":
        prep["source_novelty"]["all_actual_contents_unseen_within_audited_history"] = True
    elif change == "drop_overlap":
        prep["source_novelty"]["sources"][0]["history_overlap"] = False
    elif change == "audit_policy":
        actual["overlap_policy"] = "ignore"
    else:
        actual["excluded_roots"] = [str(tmp_path)]
    with pytest.raises(ValueError):
        runtime.validate_source_history(prep, rows, planned, actual, exclude_roots=())


def test_v2_still_rejects_planned_text_overlap(tmp_path):
    prep, rows, planned, actual = v2_history_fixture(tmp_path)
    planned["overlaps"] = [{"content_id": rows[0]["content_id"]}]
    with pytest.raises(ValueError, match="Planned source texts"):
        runtime.validate_source_history(prep, rows, planned, actual)


def test_v2_novelty_requires_matching_source_and_historical_evidence(tmp_path):
    _, rows, _, actual = v2_history_fixture(tmp_path)
    actual["overlaps"][0]["historical_sources"] = ["/unknown/history.json"]
    with pytest.raises(ValueError, match="overlap evidence"):
        runtime.source_novelty_metadata(rows, actual)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def source_manifest(tmp_path):
    sources, panel = [], []
    acquisition = tmp_path / "runtime_lock.json"
    write_json(acquisition, {"deadline": 9999999999})
    for i in range(20):
        cid = f"new:{i}"
        intended = f"The plain sentence contains a small number such as {i}"
        reference = f"The plain sentence contains a small number {i}"
        wav = tmp_path / f"{i}.wav"
        wav.write_bytes(bytes([i, 1, 2]))  # Only identity is tested; never decoded.
        asr_path = tmp_path / f"{i}.json"
        asr = {"item_id": cid + "::N", "record_hash": f"record-{i}", "status": "complete",
               "measurement_stage": "asr", "audio_sha256": file_sha256(wav),
               "asr": {"transcript_raw": reference}}
        write_json(asr_path, asr)
        sources.append({"content_id": cid, "target_text": intended, "reference_text": reference,
                        "reference_source": "frozen_source_waveform_asr", "source_wav_path": str(wav),
                        "source_audio_sha256": file_sha256(wav), "audio_token_ids": [i, 9],
                        "source_item_id": cid + "::N", "source_record_hash": f"record-{i}",
                        "source_asr_record_path": str(asr_path), "source_asr_record_sha256": file_sha256(asr_path)})
        panel.append({"content_id": cid, "target_text": intended})
    receipt_path = tmp_path / "tokenization.json"
    receipt = {"schema": "attribute_audio_source_tokenization_v1",
               "encoding": "official_speech_tokenizer_of_source_wav", "acquisition_runtime_path": str(acquisition),
               "acquisition_runtime_sha256": file_sha256(acquisition),
               "sources": [{"content_id": r["content_id"], "source_audio_sha256": r["source_audio_sha256"],
                            "audio_token_ids_sha256": canonical_hash(r["audio_token_ids"])} for r in sources]}
    write_json(receipt_path, receipt)
    manifest = {"schema": "attribute_audio_b_sources_v1", "encoding": receipt["encoding"],
                "acquisition_runtime_path": str(acquisition), "acquisition_runtime_sha256": file_sha256(acquisition),
                "tokenization_receipt_path": str(receipt_path), "tokenization_receipt_sha256": file_sha256(receipt_path),
                "sources": sources}
    path = tmp_path / "sources.json"
    write_json(path, manifest)
    return path, panel, manifest


def test_actual_WAV_and_source_ASR_are_bound_independently_of_intended_TTS_words(tmp_path):
    path, panel, _ = source_manifest(tmp_path)
    rows, _ = prepare.validate_sources(path, panel)
    assert len(rows) == 20
    assert rows[0]["reference_text"] != rows[0]["target_text"]


@pytest.mark.parametrize("change", ("raw_tokens", "reference", "missing_source", "wav"))
def test_source_manifest_cannot_substitute_generation_tokens_or_unspoken_reference(tmp_path, change):
    path, panel, manifest = source_manifest(tmp_path)
    if change == "raw_tokens":
        manifest["sources"][0]["audio_token_ids"] = [7, 8]
    elif change == "reference":
        manifest["sources"][0]["reference_text"] = manifest["sources"][0]["target_text"]
    elif change == "missing_source":
        manifest["sources"].pop()
    else:
        Path(manifest["sources"][0]["source_wav_path"]).write_bytes(b"changed")
    write_json(path, manifest)
    with pytest.raises(ValueError):
        prepare.validate_sources(path, panel)

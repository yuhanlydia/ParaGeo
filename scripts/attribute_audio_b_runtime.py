"""Frozen contract for the four-attribute, source-audio-only B experiment.

Native execution only. The four directions were selected from exposed A
alignment results; the generation panel is new and cannot choose directions.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.audio_conditioned_b import audio_repeat_prompt, assert_audio_input
from speech_negotiation_kv.rebuttal_identity import canonical_hash, file_sha256, stable_seed
from source_audio_b_runtime import (
    bind_assets, bind_file, historical_development, read_json, validate_environment,
)

SCHEMA = "attribute_audio_b_runtime_v1"
PREPARATION_SCHEMA = "attribute_audio_b_preparation_v1"
PHASE = "attribute_audio_generation_confirmation"
SCOPE = "source_audio_prefill_only_pre_rope"
LAYERS = [16, 20, 24, 28, 32, 36]
FEATURE_SHAPE = [6, 2, 256]
SOURCE_PANEL = PROJECT / "rounds/20261205_attribute_audio_b/SOURCE_SENTENCES.json"
SOURCE_PROTOCOL_REVISION_V2 = "attribute_audio_b_v2_source_recovery"
SOURCE_POLICY_V2 = {
    "version": 2,
    "planned_text_history": "reject_overlap",
    "actual_reference_history": "retain_and_disclose",
    "source_quality_filter": None,
    "b_outcome_source_selection": False,
    "primary_scope": "fixed_20_audio_inputs_not_all_unseen_contents",
}
ATTRIBUTES = {
    "slow_pace": "Pace::slow pace",
    "fearful": "Emotion::fearful emotion",
    "sad": "Emotion::sad emotion",
    "fast_pace": "Pace::fast pace",
}
ALIGNMENT_COSINES = {
    "slow_pace": 0.7755696710584903,
    "fearful": 0.6112546542292923,
    "sad": 0.5893309004853035,
    "fast_pace": 0.5203254097455441,
}
ARMS = ("N",) + tuple(arm for slug in ATTRIBUTES for arm in ("PG__" + slug, "Random__" + slug))
METRICS = {
    "content_wer_max": 0.10,
    "slow_duration_ratio_min": 1.10,
    "fast_duration_ratio_max": 1.0 / 1.10,
    "duration_measure": "actual_wav_energy_trimmed_speech_span_seconds",
    "pace_frame_seconds": 0.020,
    "pace_relative_rms_db": -35.0,
    "pace_absolute_rms_floor": 1e-5,
    "pace_span_rule": "first_active_frame_to_last_active_frame_end_keep_internal_pauses",
    "emotion_judge_protocol": "attribute_audio_b_trait_yesno_v1",
    "emotion_judge_role": "asr",
    "emotion_judge_tasks": 240,
    "emotion_judge_interpretation": "local_audio_model_assessment_not_human_ground_truth",
    "emotion_target_success": "paired_N_detected_NO_and_candidate_detected_YES",
    "emotion_baseline_already_target": "retain_pair_in_denominator_with_zero_new_target_success",
    "joint_success_requires_paired_N_content_valid": True,
    "token_limit_hit_is_joint_failure": True,
    "scientific_failure_joint_success": 0,
    "technical_missing_policy": "retain_denominator_and_report_incomplete_not_observed_zero",
    "primary_comparison": "per_attribute_PG_minus_matched_Random_joint_success",
    "statistical_unit": "source_sentence",
    "independent_sources": 20,
    "paired_repeats": 2,
    "bootstrap_replicates": 20000,
    "bootstrap_seed": 20261205,
    "confidence_level": 0.95,
    "hypothesis_test": "one_sided_paired_sentence_sign_flip_exact",
    "multiplicity": "Holm_four_attributes",
}


def direction_spec(arm):
    if arm == "N":
        return None, None, 0.0
    if arm not in ARMS:
        raise ValueError("Unknown attribute arm: " + str(arm))
    return arm.split("__", 1)[1], arm, 0.5


def paired_seeds(content_id, repeat):
    return (stable_seed(PHASE, "generation", content_id, repeat),
            stable_seed(PHASE, "decoder", content_id, repeat))


def source_novelty_metadata(sources, actual_audit):
    """Disclose actual-reference overlap without removing any frozen source."""
    by_id = {row["content_id"]: row for row in sources}
    if len(sources) != 20 or len(by_id) != 20:
        raise ValueError("Novelty disclosure requires the same twenty source inputs")
    overlaps = {}
    for row in actual_audit.get("overlaps", []):
        cid = row.get("content_id")
        paths = row.get("historical_sources")
        if (cid not in by_id or cid in overlaps
                or row.get("target_text") != by_id[cid]["reference_text"]
                or not isinstance(paths, list) or not paths
                or any(path not in actual_audit.get("files_sha256", {}) for path in paths)):
            raise ValueError("Actual-reference overlap evidence does not match the source panel")
        overlaps[cid] = sorted(set(paths))
    overlap_ids = sorted(overlaps)
    nonoverlap_ids = sorted(set(by_id) - set(overlaps))
    return {
        "source_count": 20,
        "history_overlap_count": len(overlap_ids),
        "history_overlap_content_ids": overlap_ids,
        "history_nonoverlap_count": len(nonoverlap_ids),
        "history_nonoverlap_content_ids": nonoverlap_ids,
        "all_actual_contents_unseen_within_audited_history": not overlap_ids,
        "scope": SOURCE_POLICY_V2["primary_scope"],
        "sources": [
            {"content_id": cid,
             "actual_reference_sha256": canonical_hash(by_id[cid]["reference_text"]),
             "history_overlap": cid in overlaps,
             "historical_sources": overlaps.get(cid, [])}
            for cid in sorted(by_id)
        ],
    }


def validate_source_history(prep, sources, planned_audit, actual_audit, *, exclude_roots=None):
    """V1 remains strict; only explicit V2 retains disclosed actual-text overlap."""
    for audit in (planned_audit, actual_audit):
        if audit.get("parse_errors") or not audit.get("documents") or not audit.get("unique_texts"):
            raise ValueError("Freshness evidence is incomplete; reconcile the historical scan")
    if planned_audit.get("overlaps"):
        raise ValueError("Planned source texts overlap historical contents")
    version_keys = ("protocol_revision", "source_policy", "source_novelty")
    if not any(key in prep for key in version_keys):
        if actual_audit.get("overlaps"):
            raise ValueError("Legacy V1 actual source contents overlap history")
        return
    if (prep.get("protocol_revision") != SOURCE_PROTOCOL_REVISION_V2
            or prep.get("source_policy") != SOURCE_POLICY_V2):
        raise ValueError("Unknown or changed source admission policy")
    for audit, allowed, policy in ((planned_audit, False, "reject_overlap"),
                                    (actual_audit, True, "retain_and_disclose")):
        if audit.get("allow_overlaps") is not allowed or audit.get("overlap_policy") != policy:
            raise ValueError("Historical audit policy does not match the explicit V2 contract")
        if exclude_roots is not None:
            expected = sorted({str(Path(path).resolve()) for path in exclude_roots})
            if audit.get("excluded_roots") != expected:
                raise ValueError("Historical audit exclusions changed")
    if prep.get("source_novelty") != source_novelty_metadata(sources, actual_audit):
        raise ValueError("Frozen source novelty disclosure differs from the actual audit")


def validate_panel(prep, lock):
    if (prep.get("schema") != PREPARATION_SCHEMA or prep.get("phase") != PHASE
            or prep.get("template") != "repeat_v1" or prep.get("intervention_scope") != SCOPE):
        raise ValueError("Unexpected attribute B preparation contract")
    if (prep.get("source_count") != 20 or prep.get("repeats") != 2
            or prep.get("planned_outputs") != 360 or prep.get("alpha") != 0.5):
        raise ValueError("The finite 20 x 2 x 9 panel or strength changed")
    if prep.get("attributes") != ATTRIBUTES or prep.get("metrics") != METRICS:
        raise ValueError("Frozen attributes or metric definitions changed")
    if lock.get("arithmetic") != "int4_weights_fp32_reference":
        raise ValueError("Reuse the qualified FP32-reference arithmetic")
    model = prep["config"]["model"]
    if (model.get("temperature") != 0.2 or model.get("top_p") != 0.8
            or model.get("max_new_tokens") != 768 or model.get("quantization") != "int4"):
        raise ValueError("Frozen model/sampling settings changed")
    if prep["axes_metadata"]["layers"] != LAYERS or prep["axes_metadata"]["feature_shape"] != FEATURE_SHAPE:
        raise ValueError("Native A direction coordinate layout changed")
    rows = prep["items"]
    if len(rows) != 360 or len({r["item_id"] for r in rows}) != 360:
        raise ValueError("Incomplete or duplicated planned panel")
    groups = {}
    for row in rows:
        slug, key, scale = direction_spec(row["arm"])
        if (row.get("attribute_slug") != slug or row.get("direction_key") != key
                or row.get("attribute") != (None if slug is None else ATTRIBUTES[slug])
                or row.get("intervention_scale") != scale):
            raise ValueError("Attribute identity or independent positive direction changed")
        if row["repeat"] not in (1, 2) or (row["seed"], row["decode_seed"]) != paired_seeds(row["content_id"], row["repeat"]):
            raise ValueError("Fixed paired seed changed")
        expected_pair = f"attribute-b:{row['content_id']}::r{row['repeat']}"
        if row["pair_id"] != expected_pair or row["item_id"] != expected_pair + "::" + row["arm"]:
            raise ValueError("Planned item or pair identity changed")
        if row["prompt"] != audio_repeat_prompt(row["input_audio_token_ids"]):
            raise ValueError("Input must be source audio and the uniform repetition instruction")
        assert_audio_input(row["prompt"], row["prompt_token_ids"], row["input_audio_token_ids"])
        groups.setdefault(row["pair_id"], []).append(row)
    paired = ("content_id", "repeat", "seed", "decode_seed", "prompt", "prompt_token_ids",
              "input_audio_token_ids", "source_wav_path", "source_audio_sha256", "target_text",
              "source_item_id", "source_record_hash", "intended_source_text",
              "source_reference_origin", "source_asr_record_path", "source_asr_record_sha256")
    for group in groups.values():
        if len(group) != 9 or {r["arm"] for r in group} != set(ARMS):
            raise ValueError("Each source/seed must have all nine matched arms")
        if any(any(row[k] != group[0][k] for k in paired) for row in group):
            raise ValueError("Paired arms changed source, prompt, reference, or seed")
    contents = {r["content_id"] for r in rows}
    if len(contents) != 20 or len(groups) != 40:
        raise ValueError("Expected twenty independent contents and two paired repeats")
    if {(g[0]["content_id"], g[0]["repeat"]) for g in groups.values()} != {(c, r) for c in contents for r in (1, 2)}:
        raise ValueError("The source/repeat grid is incomplete")


def validate_direction_bank(arrays, source, metadata):
    """PG rows are exact A means; random rows are fixed, block-norm matched."""
    import numpy as np
    from speech_negotiation_kv.ab_protocol import matched_random
    names = [str(name) for name in source["names"]]
    if len(names) != 12 or len(set(names)) != 12 or source["mean"].shape != (12, 3072):
        raise ValueError("Expected the original twelve native A means")
    if list(map(int, source["layers"])) != LAYERS or list(map(int, source["feature_shape"])) != FEATURE_SHAPE:
        raise ValueError("A artifact layer/feature layout differs")
    if set(arrays) != set(ARMS) - {"N"}:
        raise ValueError("Expected exactly four PG and four fixed Random directions")
    for slug, label in ATTRIBUTES.items():
        expected = np.asarray(source["mean"][names.index(label)])
        pg, random = np.asarray(arrays["PG__" + slug]), np.asarray(arrays["Random__" + slug])
        if (pg.shape != (3072,) or random.shape != (3072,) or not np.isfinite(pg).all()
                or not np.isfinite(random).all() or not np.any(pg) or not np.array_equal(pg, expected)):
            raise ValueError("Frozen A mean was changed, refit, or replaced")
        seed = stable_seed(PHASE, "fixed_random", slug)
        if metadata["random_seeds"].get(slug) != seed:
            raise ValueError("Random direction seed changed")
        expected_random = matched_random(expected, FEATURE_SHAPE, seed)
        if not np.array_equal(random, expected_random):
            raise ValueError("Random direction is not the frozen per-attribute control")
        if not np.allclose(np.linalg.norm(pg.reshape(FEATURE_SHAPE), axis=-1),
                           np.linalg.norm(random.reshape(FEATURE_SHAPE), axis=-1), rtol=1e-6, atol=1e-8):
            raise ValueError("Random per-layer K/V norms do not match PG")


def bind_review_assets(evaluation, historical, files):
    """Bind existing local audio judge weights; never acquire a different model."""
    root = Path(evaluation["local_review_model_path"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("The existing local audio judge directory is unavailable")
    newly_bound, count = [], 0
    for path in sorted(root.rglob("*")):
        if (not path.is_file() or any(p in (".git", "__pycache__") for p in path.parts)
                or path.suffix in (".pyc", ".lock", ".incomplete")):
            continue
        name = str(path.resolve())
        bind_file(files, path, historical.get(name))
        if name not in historical:
            newly_bound.append(name)
        count += 1
    if not count:
        raise ValueError("The local audio judge directory is empty")
    return newly_bound


def validate_runtime(root):
    root = Path(root).resolve()
    lock_path, prep_path = root / "runtime_lock.json", root / "preparation.json"
    lock, prep = read_json(lock_path), read_json(prep_path)
    if lock.get("schema") != SCHEMA or lock.get("intervention_scope") != SCOPE:
        raise ValueError("Not the four-attribute generation runtime")
    required = [prep_path, root / "directions.npz", root / "history_audit.json", root / "source_reference_history_audit.json",
                Path(__file__).resolve(), SOURCE_PANEL.resolve(), Path(prep["source_manifest_path"]),
                Path(prep["a_artifact_path"]), Path(prep["a_metadata_path"])]
    if any(str(path) not in lock["files"] for path in required):
        raise ValueError("A required child input/source is not frozen")
    for name, expected in lock["files"].items():
        if file_sha256(name) != expected:
            raise ValueError("Frozen child source/input/asset changed: " + name)
    validate_panel(prep, lock)
    parent = Path(lock["development_root"])
    if file_sha256(parent / "runtime_lock.json") != lock["development_runtime_sha256"]:
        raise ValueError("Historical development runtime changed")
    prior = read_json(parent / "preparation.json")
    expected_config = copy.deepcopy(prior["config"])
    expected_config["model"].update(temperature=0.2, top_p=0.8, max_new_tokens=768)
    if (prep["deadline"] != lock["deadline"] or prior["deadline"] != prep["deadline"]
            or prep["config"] != expected_config or prep.get("reserve_seconds_already_deducted") != 21600):
        raise ValueError("Inherited config/deadline changed or reserve was deducted again")
    if file_sha256(prep["a_artifact_path"]) != read_json(prep["a_metadata_path"])["artifact_sha256"]:
        raise ValueError("Original A fit receipt does not bind this artifact")
    import numpy as np
    with np.load(root / "directions.npz", allow_pickle=False) as bank, np.load(prep["a_artifact_path"], allow_pickle=False) as source:
        validate_direction_bank(bank, source, prep["axes_metadata"])
    from prepare_attribute_audio_b import (
        load_panel, normalized_text, source_history_exclusions, validate_sources,
    )
    panel = load_panel(SOURCE_PANEL)
    sources, manifest = validate_sources(prep["source_manifest_path"], panel)
    if len({normalized_text(row["reference_text"]) for row in sources}) != 20:
        raise ValueError("Actual source references must remain twenty distinct contents")
    if read_json(manifest["acquisition_runtime_path"])["deadline"] != prep["deadline"]:
        raise ValueError("Source acquisition effective deadline differs")
    if (Path(read_json(manifest["tokenization_receipt_path"])["speech_tokenizer_path"]).resolve()
            != Path(prep["config"]["official_glm"]["speech_tokenizer_path"]).resolve()):
        raise ValueError("Source WAV encoder differs from the frozen official tokenizer")
    by_id = {s["content_id"]: s for s in sources}
    for row in prep["items"]:
        source = by_id[row["content_id"]]
        for key in ("source_wav_path", "source_audio_sha256", "source_item_id", "source_record_hash",
                    "source_asr_record_path", "source_asr_record_sha256"):
            if row[key] != source[key]:
                raise ValueError("Frozen source identity/reference drift")
        if (row["target_text"] != source["reference_text"] or row["intended_source_text"] != source["target_text"]
                or row["source_reference_origin"] != "frozen_source_waveform_asr"):
            raise ValueError("Actual source reference or intended acquisition text changed")
        if row["input_audio_token_ids"] != source["audio_token_ids"]:
            raise ValueError("Source WAV tokenization drift")
    if prep.get("source_manifest_sha256") != file_sha256(prep["source_manifest_path"]):
        raise ValueError("Source manifest changed")
    validate_source_history(prep, sources, read_json(root / "history_audit.json"),
        read_json(root / "source_reference_history_audit.json"),
        exclude_roots=source_history_exclusions(manifest, root))
    return prep, lock, file_sha256(lock_path)

"""Actual-WAV, sentence-paired analysis for the single four-attribute B panel.

Cloud delivery is authored/unexecuted. Twenty independent source sentences,
not 360 outputs or 240 judge queries, define the sampling unit. Every planned
output remains in the joint-success denominator. Missing infrastructure is
reported as incomplete, never promoted to a completed negative experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.rebuttal_identity import (
    canonical_hash, file_sha256, output_lock, read_jsonl, verify_record,
)
from analyze_source_audio_b import (
    STAGES, STAGE_NAMES, check_stage_row, descriptive, join_items as join_stage_items,
    keyed, numeric, stage_key,
)
from run_attribute_audio_b_judge import (
    PROTOCOL as JUDGE_PROTOCOL, PROMPTS, JUDGE_TERMINAL, checked_result,
    expected_request, load_results, planned_tasks,
)

SCOPE = "source_audio_prefill_only_pre_rope"
ATTRIBUTES = ("slow_pace", "fearful", "sad", "fast_pace")
ARMS = ("N",) + tuple(arm for slug in ATTRIBUTES for arm in ("PG__" + slug, "Random__" + slug))
SCIENTIFIC_TERMINAL = {"complete", "generation_failed"}
BOOTSTRAP_ITERATIONS = 20000
BOOTSTRAP_SEED = 20261205
WER_MAX = 0.10
LOG_RATIO_THRESHOLD = math.log(1.10)
ENERGY_FRAME_SECONDS = 0.020
ENERGY_FLOOR = 1e-5
ENERGY_RELATIVE_DB = -35.0


def load_stages(root, prep, runtime_hash):
    """Inspect immutable commits, including inherited StageStore identities."""
    root = Path(root)
    expected = keyed(prep["items"], "preparation")
    stages, hashes, metadata = {}, {}, {}
    for stage in STAGES:
        directory, manifest = root / stage, root / stage / "records.jsonl"
        exported = read_jsonl(manifest)
        if manifest.exists():
            hashes[str(manifest)] = file_sha256(manifest)
        exported_table = keyed(exported, str(manifest))
        if stage == "generation":
            commits = [directory / canonical_hash(item_id) / "record.json" for item_id in expected]
            commits = [path for path in commits if path.exists()]
            authoritative = bool(commits)
        else:
            authoritative = (directory / "items").is_dir()
            commits = sorted((directory / "items").glob("*.json")) if authoritative else []
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in commits] if authoritative else exported
        hashes.update({str(path): file_sha256(path) for path in commits})
        table = keyed(rows, stage)
        if set(table) - set(expected) or set(exported_table) - set(expected):
            raise ValueError("Foreign planned identity in " + stage)
        if any(item_id not in table or table[item_id] != row for item_id, row in exported_table.items()):
            raise ValueError("Committed stage/export disagreement: " + stage)
        metadata[stage] = {"authoritative_source": "per_item_commits" if authoritative else "jsonl_export",
                           "export_current": exported_table == table, "records": len(table)}
        protocol_hash = None
        run_path = directory / "run.json"
        if run_path.exists() and stage != "generation":
            run = json.loads(run_path.read_text(encoding="utf-8"))
            hashes[str(run_path)] = file_sha256(run_path)
            protocol = run.get("protocol")
            if not isinstance(protocol, dict) or run.get("protocol_hash") != canonical_hash(protocol):
                raise ValueError("Invalid StageStore run protocol seal: " + stage)
            if protocol.get("stage") != STAGE_NAMES[stage] or protocol.get("runtime_lock_sha256") != runtime_hash:
                raise ValueError("StageStore metadata belongs to another runtime/stage")
            protocol_hash = run["protocol_hash"]
            metadata[stage]["protocol_sha256"] = protocol_hash
        for item_id, row in table.items():
            planned = expected[item_id]
            if stage == "generation":
                from run_attribute_audio_b_generation import checked_existing, checked_intervention_audit
                checked_existing(row, planned, runtime_hash)
                if row.get("status") == "complete":
                    checked_intervention_audit(row.get("source_audio_intervention", {}), planned)
            else:
                check_stage_row(row, planned, stages["generation"].get(item_id), runtime_hash, stage, protocol_hash)
                request_path = directory / "requests" / (stage_key(row) + ".json")
                if request_path.exists():
                    request = json.loads(request_path.read_text(encoding="utf-8"))
                    hashes[str(request_path)] = file_sha256(request_path)
                    payload = request.get("request")
                    if (not isinstance(payload, dict) or request.get("request_hash") != canonical_hash(payload)
                            or row.get("request_hash") != request["request_hash"]
                            or payload.get("stage") != STAGE_NAMES[stage]):
                        raise ValueError("StageStore request identity changed")
                    upstream = payload.get("record", {})
                    if any(upstream.get(key) != value for key, value in planned.items()):
                        raise ValueError("StageStore request belongs to another planned input")
                    if upstream.get("audio_token_ids") != row.get("audio_token_ids"):
                        raise ValueError("StageStore request uses different audio tokens")
        stages[stage] = table
    return stages, hashes, metadata


def energy_span(samples, sample_rate):
    """Frozen energy trim only at the edges; internal speech pauses are retained."""
    import numpy as np
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or type(sample_rate) not in (int, float) or sample_rate <= 0:
        return {"valid": False, "reason": "invalid_waveform_samples"}
    width = max(1, int(round(ENERGY_FRAME_SECONDS * sample_rate)))
    starts = np.arange(0, len(x), width)
    lengths = np.minimum(width, len(x) - starts)
    rms = np.sqrt(np.asarray([np.mean(x[start:start + width] ** 2) for start in starts]))
    threshold = max(ENERGY_FLOOR, float(rms.max()) * 10 ** (ENERGY_RELATIVE_DB / 20))
    active = rms > threshold
    if not np.any(active):
        return {"valid": False, "reason": "no_energy_above_frozen_threshold", "threshold_rms": threshold,
                "total_duration_s": len(x) / sample_rate, "silence_fraction": 1.0}
    indices = np.flatnonzero(active)
    first, last = int(indices[0]), int(indices[-1])
    end = int(starts[last] + lengths[last])
    start = int(starts[first])
    active_samples = int(lengths[active].sum())
    return {"valid": True, "active_span_s": (end - start) / sample_rate,
            "span_start_s": start / sample_rate, "span_end_s": end / sample_rate,
            "total_duration_s": len(x) / sample_rate, "silence_fraction": 1 - active_samples / len(x),
            "threshold_rms": threshold, "frame_seconds": ENERGY_FRAME_SECONDS,
            "relative_threshold_db": ENERGY_RELATIVE_DB, "absolute_threshold_rms": ENERGY_FLOOR,
            "internal_pauses_retained": True}


def add_waveform_spans(items):
    import soundfile as sf
    cache = {}
    for item in items:
        if not item.get("waveform_verified"):
            item["speech_span"] = {"valid": False, "reason": "unverified_or_missing_waveform"}
            continue
        identity = (item["wav_path"], item["audio_sha256"])
        if identity not in cache:
            try:
                samples, rate = sf.read(identity[0], dtype="float64", always_2d=True)
                if file_sha256(identity[0]) != identity[1]:
                    raise ValueError("Waveform changed during span measurement")
                cache[identity] = energy_span(samples, rate)
            except (OSError, RuntimeError) as error:
                cache[identity] = {"valid": False, "reason": "waveform_measurement_failed", "error_type": type(error).__name__}
        item["speech_span"] = cache[identity]
    return items


def attach_judge(root, prep, stages, items, runtime_hash):
    tasks = planned_tasks(prep)
    table, hashes = load_results(root, tasks)
    path = Path(root) / "judge/protocol.json"
    protocol_hash = None
    if path.exists():
        document = json.loads(path.read_text(encoding="utf-8"))
        protocol = document.get("protocol")
        if (not isinstance(protocol, dict) or document.get("fingerprint") != canonical_hash(protocol)
                or protocol.get("protocol") != JUDGE_PROTOCOL or protocol.get("prompts") != PROMPTS
                or protocol.get("runtime_lock_sha256") != runtime_hash or protocol.get("planned_tasks") != tasks):
            raise ValueError("Judge protocol differs from the frozen actual-audio questions")
        protocol_hash = document["fingerprint"]
        hashes[str(path)] = file_sha256(path)
    if table and protocol_hash is None:
        raise ValueError("Judge observations have no frozen protocol")
    joined = keyed(items, "analysis items")
    for item in items:
        item["judge"] = {}
    for task in tasks:
        result = table.get(task["task_id"])
        if result is None:
            joined[task["item_id"]]["judge"][task["attribute_slug"]] = {"status": "missing", "detected": None}
            continue
        request = expected_request(task, stages["decoded"].get(task["item_id"], {}),
                                   stages["generation"].get(task["item_id"], {}), runtime_hash, protocol_hash)
        checked_result(result, request)
        joined[task["item_id"]]["judge"][task["attribute_slug"]] = result
    return tasks, table, hashes


def content_ok(row):
    return (row.get("asr_complete") is True and numeric(row.get("wer")) and 0 <= row["wer"] <= WER_MAX
            and all(row["stage_status"].get(stage) == "complete" for stage in ("generation", "decoded", "asr"))
            and not (row.get("stop_trace") or {}).get("hit_token_limit", False))


def valid_span(row):
    span = row.get("speech_span") or {}
    value = span.get("active_span_s")
    return value if span.get("valid") is True and numeric(value) and value > 0 else None


def tokens_identical(first, second):
    fields = ("output_audio_token_count", "output_audio_token_ids_sha256")
    if any(first.get(field) is None or second.get(field) is None for field in fields):
        return None
    if first["output_audio_token_count"] <= 0 or second["output_audio_token_count"] <= 0:
        return None
    return all(first[field] == second[field] for field in fields)


def target_measurement(row, baseline, slug):
    if slug in ("slow_pace", "fast_pace"):
        duration, reference = valid_span(row), valid_span(baseline)
        if duration is None or reference is None:
            return {"available": False, "success": False, "signed_log_duration_change": None}
        value = math.log(duration / reference) * (1 if slug == "slow_pace" else -1)
        return {"available": True, "success": value >= LOG_RATIO_THRESHOLD,
                "signed_log_duration_change": value, "duration_ratio": duration / reference}
    judgement = row.get("judge", {}).get(slug, {})
    reference = baseline.get("judge", {}).get(slug, {})
    candidate_available = judgement.get("status") == "complete" and type(judgement.get("detected")) is bool
    baseline_available = reference.get("status") == "complete" and type(reference.get("detected")) is bool
    available = candidate_available and baseline_available
    return {"available": available,
            "success": available and not reference["detected"] and judgement["detected"],
            "candidate_available": candidate_available, "baseline_available": baseline_available,
            "judge_status": judgement.get("status", "missing"),
            "baseline_judge_status": reference.get("status", "missing"),
            "detected": judgement.get("detected") if candidate_available else None,
            "baseline_detected": reference.get("detected") if baseline_available else None}


def exact_sign_flip(values):
    """Exact paired sentence test for two-seed averages in half-unit steps.

    This tests a symmetric/exchangeable paired null, not randomized assignment
    of sentences to algorithms. The observed PG-minus-Random mean is one-sided.
    """
    if len(values) != 20:
        raise ValueError("The primary inference needs all twenty independent sentences")
    scaled = [int(round(2 * value)) for value in values]
    if any(abs(2 * value - number) > 1e-12 for value, number in zip(values, scaled)):
        raise ValueError("Expected two-repeat binary success differences")
    distribution = {0: 1}
    for value in scaled:
        updated = {}
        for total, count in distribution.items():
            for signed in (value, -value):
                updated[total + signed] = updated.get(total + signed, 0) + count
        distribution = updated
    observed = sum(scaled)
    return sum(count for total, count in distribution.items() if total >= observed) / (2 ** len(values))


def bootstrap_interval(values, seed):
    import numpy as np
    if len(values) != 20:
        raise ValueError("Bootstrap units must be the twenty source means")
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = array[rng.integers(0, len(array), size=(BOOTSTRAP_ITERATIONS, len(array)))].mean(axis=1)
    return [float(value) for value in np.quantile(sampled, [0.025, 0.975])]


def holm_adjust(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(ordered):
        running = max(running, (len(ordered) - rank) * pvalues[name])
        adjusted[name] = min(1.0, running)
    return adjusted


def paired_outcomes(items):
    if len(items) != 360 or len(keyed(items, "joined observations")) != 360:
        raise ValueError("Retain the entire 360-output grid, including missing observations")
    groups = {}
    for row in items:
        if row["arm"] not in ARMS:
            raise ValueError("Unknown B arm")
        group = groups.setdefault(row["pair_id"], {})
        if row["arm"] in group:
            raise ValueError("Duplicate arm within a source/seed cell")
        group[row["arm"]] = row
    contents = {row["content_id"] for row in items}
    if len(contents) != 20 or len(groups) != 40:
        raise ValueError("Expected twenty sources, each with two paired repeats")
    cells = []
    identities = set()
    for pair_id, group in groups.items():
        if set(group) != set(ARMS):
            raise ValueError("Missing planned arm; retain a missing-observation row")
        baseline = group["N"]
        identity = (baseline["content_id"], baseline["repeat"])
        if identity in identities or baseline["repeat"] not in (1, 2):
            raise ValueError("Duplicated or unknown source repeat")
        identities.add(identity)
        for field in ("content_id", "repeat", "seed", "decode_seed", "source_audio_sha256", "input_audio_token_ids_sha256"):
            if any(row.get(field) != baseline.get(field) for row in group.values()):
                raise ValueError("Unpaired source or seed identity: " + field)
        for slug in ATTRIBUTES:
            cell = {"pair_id": pair_id, "content_id": baseline["content_id"], "repeat": baseline["repeat"],
                    "attribute_slug": slug, "N_content_ok": content_ok(baseline),
                    "N_target": target_measurement(baseline, baseline, slug), "methods": {}}
            for method in ("PG", "Random"):
                row = group[method + "__" + slug]
                target = target_measurement(row, baseline, slug)
                joint = content_ok(baseline) and content_ok(row) and target["success"]
                cell["methods"][method] = {"item_id": row["item_id"], "content_ok": content_ok(row),
                                            "target": target, "joint_success": bool(joint),
                                            "audio_tokens_identical_to_N": tokens_identical(row, baseline)}
            cell["PG_minus_Random_joint"] = int(cell["methods"]["PG"]["joint_success"]) - int(cell["methods"]["Random"]["joint_success"])
            cells.append(cell)
    if identities != {(source, repeat) for source in contents for repeat in (1, 2)}:
        raise ValueError("Unbalanced source repeat grid")
    return cells


def summarize(items, tasks, judge_results):
    cells = paired_outcomes(items)
    counts = {stage: Counter(row["stage_status"][stage] for row in items) for stage in STAGES}
    scientific_terminal = {stage: sum(counts[stage][status] for status in SCIENTIFIC_TERMINAL) for stage in STAGES}
    judge_terminal = sum(row.get("status") in JUDGE_TERMINAL for row in judge_results.values())
    artifact_issues = sum(bool(row.get("artifact_issues")) for row in items)
    span_infrastructure_failures = sum((row.get("speech_span") or {}).get("reason") == "waveform_measurement_failed" for row in items)
    complete = (all(value == 360 for value in scientific_terminal.values()) and len(tasks) == judge_terminal == 240
                and not artifact_issues and not span_infrastructure_failures)
    coverage = {"planned_outputs": 360, "generation_terminal": scientific_terminal["generation"],
                "decode_terminal": scientific_terminal["decoded"], "asr_terminal": scientific_terminal["asr"],
                "acoustics_terminal": scientific_terminal["acoustics"], "judge_planned": 240,
                "judge_terminal": judge_terminal, "complete": complete,
                "stage_status_counts": {name: dict(value) for name, value in counts.items()},
                "judge_status_counts": dict(Counter(row.get("status", "missing") for row in judge_results.values())),
                "artifact_issue_outputs": artifact_issues,
                "span_infrastructure_failures": span_infrastructure_failures}
    arms = {}
    for arm in ARMS:
        rows = [row for row in items if row["arm"] == arm]
        arms[arm] = {"planned": 40, "content_ok": sum(content_ok(row) for row in rows),
                     "wer": descriptive([row.get("wer") for row in rows], 40),
                     "speech_span_s": descriptive([valid_span(row) for row in rows], 40),
                     "total_duration_s": descriptive([row.get("duration_s") for row in rows], 40),
                     "silence_fraction": descriptive([(row.get("speech_span") or {}).get("silence_fraction") for row in rows], 40),
                     "token_limit_hits": sum(bool((row.get("stop_trace") or {}).get("hit_token_limit")) for row in rows)}
    attributes, pvalues = {}, {}
    sources = sorted({row["content_id"] for row in items})
    for index, slug in enumerate(ATTRIBUTES):
        subset = [cell for cell in cells if cell["attribute_slug"] == slug]
        source_rows = []
        for source in sources:
            repeated = [row for row in subset if row["content_id"] == source]
            source_rows.append({"content_id": source, "paired_repeats": 2,
                                "PG_joint_mean": statistics.mean(int(row["methods"]["PG"]["joint_success"]) for row in repeated),
                                "Random_joint_mean": statistics.mean(int(row["methods"]["Random"]["joint_success"]) for row in repeated),
                                "PG_minus_Random": statistics.mean(row["PG_minus_Random_joint"] for row in repeated)})
        differences = [row["PG_minus_Random"] for row in source_rows]
        result = {"planned_pairs": 40, "independent_sources": 20, "source_results": source_rows,
                  "joint_difference": statistics.mean(differences),
                  "N_content_ok": sum(row["N_content_ok"] for row in subset),
                  "N_target_measured": sum(row["N_target"]["available"] for row in subset),
                  "N_target_detected": sum(row["N_target"].get("detected") is True for row in subset),
                  "source_difference_signs": {"positive": sum(value > 0 for value in differences),
                                               "zero": sum(value == 0 for value in differences),
                                               "negative": sum(value < 0 for value in differences)},
                  "methods": {}}
        for method in ("PG", "Random"):
            values = [row["methods"][method] for row in subset]
            result["methods"][method] = {"joint_successes": sum(row["joint_success"] for row in values),
                                          "joint_rate": sum(row["joint_success"] for row in values) / 40,
                                          "content_ok": sum(row["content_ok"] for row in values),
                                          "target_measured": sum(row["target"]["available"] for row in values),
                                          "target_successes": sum(row["target"]["success"] for row in values),
                                          "emotion_detection": ({
                                              "candidate_measured": sum(row["target"]["candidate_available"] for row in values),
                                              "candidate_YES": sum(row["target"]["detected"] is True for row in values),
                                              "candidate_YES_rate_measured_only": (
                                                  sum(row["target"]["detected"] is True for row in values)
                                                  / sum(row["target"]["candidate_available"] for row in values)
                                                  if any(row["target"]["candidate_available"] for row in values) else None),
                                              "baseline_measured": sum(row["target"]["baseline_available"] for row in values),
                                              "baseline_YES": sum(row["target"]["baseline_detected"] is True for row in values),
                                              "baseline_YES_rate_measured_only": (
                                                  sum(row["target"]["baseline_detected"] is True for row in values)
                                                  / sum(row["target"]["baseline_available"] for row in values)
                                                  if any(row["target"]["baseline_available"] for row in values) else None),
                                              "NO_to_YES": sum(row["target"]["success"] for row in values),
                                              "YES_to_NO": sum(row["target"]["available"] and row["target"]["baseline_detected"] is True
                                                               and row["target"]["detected"] is False for row in values),
                                              "planned_pairs": 40,
                                          } if slug in ("fearful", "sad") else None),
                                          "audio_tokens_vs_N": {
                                              "measured": sum(row["audio_tokens_identical_to_N"] is not None for row in values),
                                              "identical": sum(row["audio_tokens_identical_to_N"] is True for row in values),
                                              "planned_pairs": 40},
                                          "signed_log_duration_change": descriptive([row["target"].get("signed_log_duration_change") for row in values], 40)}
        if complete:
            result["sentence_bootstrap_95_ci"] = bootstrap_interval(differences, BOOTSTRAP_SEED + index)
            pvalues[slug] = exact_sign_flip(differences)
            result["one_sided_sign_flip_p"] = pvalues[slug]
        else:
            result.update(sentence_bootstrap_95_ci=None, one_sided_sign_flip_p=None,
                          inference_status="withheld_until_full_terminal_coverage")
        attributes[slug] = result
    adjusted = holm_adjust(pvalues) if complete else {}
    for slug, result in attributes.items():
        result["holm_adjusted_p"] = adjusted.get(slug)
        result["evidence_of_advantage"] = bool(
            complete and result["joint_difference"] > 0
            and result["sentence_bootstrap_95_ci"][0] > 0 and adjusted[slug] < .05)
    return {"schema": "attribute_audio_b_analysis_v1", "status": "complete" if complete else "incomplete",
            "scope": SCOPE, "planned_outputs": 360, "independent_sources": 20,
            "paired_repeats": 2, "planned_pairs": 40, "coverage": coverage,
            "arms": arms, "attributes": attributes, "paired_outcomes": cells,
            "statistics": {"unit": "source_sentence", "bootstrap_replicates": BOOTSTRAP_ITERATIONS,
                           "bootstrap_seed": BOOTSTRAP_SEED, "confidence_level": .95,
                           "primary_test": "exact_one_sided_paired_sentence_sign_flip",
                           "multiplicity": "Holm across all four fixed attributes",
                           "evidence_flag_requires": "positive difference, bootstrap lower endpoint >0, and Holm p<0.05",
                           "null_assumption": "sentence-level paired differences are sign-exchangeable under the null",
                           "incomplete_policy": "descriptive all-planned joint counts only; inferential statistics withheld"},
            "rules": {"maximum_wer": WER_MAX, "token_limit_hit_joint_failure": True,
                      "paired_N_must_preserve_content": True,
                      "pace": "energy-trimmed span ratio >=1.10 for slow, <=1/1.10 for fast; retain internal pauses",
                      "energy_span": {"frame_seconds": ENERGY_FRAME_SECONDS, "absolute_rms_floor": ENERGY_FLOOR,
                                      "relative_db_to_peak_frame_rms": ENERGY_RELATIVE_DB},
                      "emotion": JUDGE_PROTOCOL,
                      "emotion_success": "paired N judged NO and candidate judged YES; both judgments valid; N-already-YES pairs remain in denominator as zero success",
                      "all_planned_denominator": True},
            "limitations": [
                "Four attributes were selected from already exposed A alignment results; this new B panel tests only those frozen attributes.",
                "Fearful/sad outcomes are local audio-model judgments, not human validation or emotion ground truth.",
                "Content preservation uses a frozen automated transcript of the actual source WAV, with ASR measurement error.",
                "Energy-trimmed duration includes internal pauses; it is a content-guarded pace proxy, not phonetic alignment.",
                "There is one fixed matched random direction per attribute; superiority is relative to those four frozen controls.",
                "Two seed repeats are averaged within each of twenty source sentences; neither output count nor judge queries add independent subjects.",
                "A successful local trait score does not establish other untested paralinguistic attributes or arbitrary source voices.",
            ]}


def attach_source_scope(summary, prep):
    """Disclose retained history overlaps without selecting the tested outputs."""
    novelty = prep.get("source_novelty")
    if novelty is None:
        return
    # Runtime validation verifies this disclosure against the frozen audit.
    # Publish aggregate/slot identities, never native history paths/transcripts.
    keys = ("source_count", "history_overlap_count", "history_overlap_content_ids",
            "history_nonoverlap_count", "history_nonoverlap_content_ids",
            "all_actual_contents_unseen_within_audited_history", "scope")
    summary["protocol_revision"] = prep["protocol_revision"]
    summary["source_policy"] = dict(prep["source_policy"])
    summary["source_novelty"] = {key: novelty[key] for key in keys}
    summary["limitations"].append(
        f"Source history audit found {novelty['history_overlap_count']} of "
        f"{novelty['source_count']} actual source transcripts in the supplied historical "
        "records. All fixed sources remain in the primary analysis; inference is "
        "conditional on these audio inputs, not a claim that all contents are unseen. "
        "Non-overlap means no exact normalized match in the audited records only."
    )


def report_markdown(summary):
    def number(value):
        return f"{value:.4f}" if numeric(value) else "pending"
    lines = ["# Four-attribute B: free generation from ordinary source audio", "",
             f"Status: **{summary['status']}**. Fixed panel: **20 source recordings × 2 seeds × 9 arms = 360 outputs**.", "",
             "The model receives the source audio and one uniform repetition instruction. Each PG arm adds its own A-derived mean direction at positive alpha 0.5, once at source-audio prefill positions. Reference text is evaluation metadata only.", "",
             "## Content and target delivery", "",
             "Joint success requires actual-WAV WER ≤0.10 for both N and the candidate, no token-limit hit, and the fixed target criterion. Failed or unavailable outputs remain in the 40-pair denominator per attribute. Infrastructure gaps make this report incomplete.", "",
             "Pace uses the interval from the first to last energy-active 20 ms frame; the RMS threshold is max(1e-5, peak-frame RMS × 10^(-35/20)). Internal pauses remain. Slow requires ≥10% longer; fast requires a ratio ≤1/1.10. Fearful/sad use frozen, method-blinded actual-WAV YES/NO questions to the local Qwen2-Audio judge. Emotion success requires a valid NO for paired N and a valid YES for the candidate. An already-YES baseline stays in the full 40-pair denominator and contributes zero new-emotion success for both methods.", "",
             "| Attribute | PG joint /40 | Random joint /40 | Difference | Sentence bootstrap 95% CI | Holm p |",
             "|---|---:|---:|---:|---|---:|"]
    for slug in ATTRIBUTES:
        row = summary["attributes"][slug]
        interval = row["sentence_bootstrap_95_ci"]
        ci = f"[{number(interval[0])}, {number(interval[1])}]" if interval is not None else "pending complete coverage"
        lines.append(f"| {slug} | {row['methods']['PG']['joint_successes']} | {row['methods']['Random']['joint_successes']} | {number(row['joint_difference'])} | {ci} | {number(row['holm_adjusted_p'])} |")
    if "source_novelty" in summary:
        novelty = summary["source_novelty"]
        lines += ["", "## Source acquisition and history", "",
                  "Actual-source history overlap is disclosed and does not remove a source or trigger a favorable replacement. Intended-text WER is not a source admission criterion. All 20 frozen inputs remain in the primary denominator.", "",
                  "| Source audit | Count |", "|---|---:|",
                  f"| Fixed source recordings | {novelty['source_count']} |",
                  f"| Actual transcripts matching audited history | {novelty['history_overlap_count']} |",
                  f"| No exact normalized match found in audited history | {novelty['history_nonoverlap_count']} |", "",
                  "This evaluates control on fixed audio inputs. It must not be described as an all-unseen-content test when historical overlap is present. The history scan is not a semantic novelty guarantee."]
    lines += ["", "## Raw emotion judgments and changes", "",
              "These counts describe the local audio model. NO→YES/YES→NO require valid judgments for both clips; they precede the content guard used for joint success.", "",
              "| Attribute | Method | N YES | Candidate YES | Candidate measured | NO→YES | YES→NO | Planned pairs |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for slug in ("fearful", "sad"):
        for method in ("PG", "Random"):
            row = summary["attributes"][slug]["methods"][method]["emotion_detection"]
            lines.append(f"| {slug} | {method} | {row['baseline_YES']} | {row['candidate_YES']} | {row['candidate_measured']} | {row['NO_to_YES']} | {row['YES_to_NO']} | 40 |")
    lines += ["", "## Inference and scope", "",
              "The analysis averages the two repeats within each source and resamples the 20 source means. The one-sided exact sign-flip test assumes sign exchangeability under the paired null; Holm adjustment covers all four attributes. The evidence flag additionally requires a positive difference and a bootstrap lower endpoint above zero. Incomplete data, including an unparseable judge response, withhold intervals and p-values. A significant emotion endpoint supports the specified audio-model judgment, and requires independent listener evidence for a human-perceived emotion claim.", "",
              "## Measurement coverage", "", "```json", json.dumps(summary["coverage"], sort_keys=True, indent=2), "```", "",
              "## Limitations", ""]
    lines += ["- " + value for value in summary["limitations"]]
    lines += ["", "Full per-item observations, errors, token/WAV hashes and paired effects are retained in ITEMS.json and SUMMARY.json. Private paths, raw transcripts and waveform artifacts are not automatically published.", ""]
    return "\n".join(lines)


def write_analysis(directory, items, summary):
    directory = Path(directory)
    payloads = {"ITEMS.json": items, "SUMMARY.json": summary, "REPORT.md": report_markdown(summary)}
    if directory.exists() and (not directory.is_dir() or any(path.name not in payloads or path.is_symlink() for path in directory.iterdir())):
        raise ValueError("Analysis output contains unrelated files or links")
    for name, expected in payloads.items():
        path = directory / name
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            equal = canonical_hash(json.loads(existing)) == canonical_hash(expected) if name.endswith(".json") else existing == expected
            if not equal:
                raise ValueError("Analysis snapshot changed; use a fresh --output child instead of overwriting")
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        path = directory / name
        if not path.exists():
            text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n" if name.endswith(".json") else payload
            with path.open("x", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    directory = (args.output if args.output is not None else root / "analysis").resolve()
    if directory.parent != root or directory.name in set(STAGES) | {"judge", "logs", "inputs", "frozen", "assets"}:
        raise ValueError("Analysis output must be a separate direct child of the run root")
    from attribute_audio_b_runtime import validate_runtime
    prep, _lock, runtime_hash = validate_runtime(root)
    with output_lock(root / "analysis.owner.lock"):
        stages, hashes, metadata = load_stages(root, prep, runtime_hash)
        items = add_waveform_spans(join_stage_items(prep, stages))
        tasks, judge_results, judge_hashes = attach_judge(root, prep, stages, items, runtime_hash)
        hashes.update(judge_hashes)
        summary = summarize(items, tasks, judge_results)
        attach_source_scope(summary, prep)
        summary.update(runtime_lock_sha256=runtime_hash, runner_sha256=file_sha256(__file__),
                       preparation_sha256=file_sha256(root / "preparation.json"), source_hashes=hashes,
                       stage_metadata=metadata, analysis_execution="computed_from_native_artifacts",
                       cloud_source_delivery="generated_unexecuted")
        if args.output is None and summary["status"] != "complete":
            directory = root / ("analysis_incomplete_" + canonical_hash(summary)[:12])
        write_analysis(directory, items, summary)
        print(json.dumps({key: summary[key] for key in ("status", "planned_outputs", "independent_sources", "coverage")}, sort_keys=True))
    return 0 if summary["status"] == "complete" else 75


if __name__ == "__main__":
    raise SystemExit(main())

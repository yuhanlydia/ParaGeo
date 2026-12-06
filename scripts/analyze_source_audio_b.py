"""Descriptive actual-WAV analysis of the frozen three-arm source-audio B panel.

Source delivery: generated_unexecuted. Local execution only. Missing and failed
planned outputs remain in every joint-success denominator. No bootstrap, p-value,
test-set selection or random-control superiority claim is made by this analysis.
StageStore rows inherit the original generation record_hash; that inherited hash
is never incorrectly treated as a seal over the enlarged evaluation-stage row.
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
from speech_negotiation_kv.b_confirmation import joint, semitones, valid_f0

ARMS = ("N", "PG_plus", "PG_minus")
STAGES = ("generation", "decoded", "asr", "acoustics")
STAGE_NAMES = {"decoded": "decode", "asr": "asr", "acoustics": "acoustics"}
TERMINAL = {"complete", "generation_failed", "technical_failed"}
SCOPE = "source_audio_prefill_only_pre_rope"


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def keyed(rows, label):
    table = {}
    for row in rows:
        item_id = row.get("item_id")
        if not isinstance(item_id, str) or item_id in table:
            raise ValueError("Missing/duplicate item identity in " + label)
        table[item_id] = row
    return table


def stage_key(row):
    return canonical_hash({"item_id": str(row["item_id"]),
                           "variant": row.get("variant", row.get("arm")),
                           "bank_id": row.get("bank_id"), "branch_id": row.get("branch_id")})


def check_stage_row(row, planned, generation, runtime_hash, stage, protocol_hash=None):
    """Validate identities and StageStore fields, never verify_record(stage_row)."""
    if row.get("runtime_lock_sha256") != runtime_hash:
        raise ValueError("Foreign evaluation runtime: " + stage)
    if any(row.get(key) != value for key, value in planned.items()):
        raise ValueError("Changed frozen evaluation identity: " + stage)
    if row.get("measurement_stage") != STAGE_NAMES[stage] or row.get("audio_id") != stage_key(row):
        raise ValueError("Incorrect StageStore stage/item binding")
    if protocol_hash is not None and row.get("protocol_hash") != protocol_hash:
        raise ValueError("StageStore protocol identity differs from run metadata")
    if generation is None:
        raise ValueError("Evaluation output has no matching generation record")
    if row.get("record_hash") != generation.get("record_hash"):
        raise ValueError("StageStore row did not retain the matching generation identity")
    for field in ("audio_token_ids", "raw_token_ids"):
        if row.get(field) != generation.get(field):
            raise ValueError("Cross-stage token identity changed: " + field)


def load_stages(root, prep, runtime_hash):
    """Prefer immutable per-item commits over an export that may lag a crash."""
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
        for path in commits:
            hashes[str(path)] = file_sha256(path)
        table = keyed(rows, stage)
        if set(table) - set(expected) or set(exported_table) - set(expected):
            raise ValueError("Foreign planned identity in " + stage)
        if any(item_id in table and table[item_id] != row for item_id, row in exported_table.items()):
            raise ValueError("A committed stage row disagrees with its JSONL export: " + stage)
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
                verify_record(row)
                if row.get("runtime_lock_sha256") != runtime_hash or any(row.get(k) != v for k, v in planned.items()):
                    raise ValueError("Generation does not match the frozen source-audio panel")
                if row.get("intervention_scope") != SCOPE:
                    raise ValueError("Generation used a different injection scope")
                if row.get("intervention_scale") != {"N": 0., "PG_plus": .5, "PG_minus": -.5}[planned["arm"]]:
                    raise ValueError("Generation used a different signed strength")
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
                    if any(upstream.get(k) != v for k, v in planned.items()):
                        raise ValueError("StageStore request belongs to another planned input")
                    if upstream.get("audio_token_ids") != row.get("audio_token_ids"):
                        raise ValueError("StageStore request uses different audio tokens")
        stages[stage] = table
    return stages, hashes, metadata


def join_items(prep, stages):
    """Produce one row per planned output; invalid/missing observations stay null."""
    items = []
    checked_wavs = {}
    for planned in prep["items"]:
        item_id = planned["item_id"]
        records = {name: stages.get(name, {}).get(item_id, {}) for name in STAGES}
        statuses = {name: row.get("status", "missing") for name, row in records.items()}
        generation, decoded, asr, acoustics = (records[name] for name in STAGES)
        issues = []
        waveform_verified = False
        if statuses["decoded"] == "complete":
            path, expected_hash = decoded.get("wav_path"), decoded.get("audio_sha256")
            if not path or not expected_hash:
                issues.append("decoded_wav_identity_missing")
            else:
                try:
                    if path not in checked_wavs:
                        checked_wavs[path] = file_sha256(path)
                    actual = checked_wavs[path]
                    waveform_verified = actual == expected_hash
                    if not waveform_verified:
                        issues.append("decoded_wav_hash_mismatch")
                except OSError as exc:
                    issues.append("decoded_wav_unavailable:" + type(exc).__name__)
        for name in ("asr", "acoustics"):
            row = records[name]
            if statuses[name] == "complete" and (
                    row.get("audio_sha256") != decoded.get("audio_sha256") or
                    row.get("wav_path") != decoded.get("wav_path")):
                issues.append(name + "_wav_identity_mismatch")
        measurement = asr.get("asr") or {}
        counts = measurement.get("normalized_wer") or {}
        transcript = measurement.get("transcript_raw")
        wer = counts.get("wer")
        counts_valid = (numeric(wer) and wer >= 0 and type(counts.get("errors")) is int and counts["errors"] >= 0
                        and type(counts.get("reference_words")) is int and counts["reference_words"] > 0
                        and abs(wer - counts["errors"] / counts["reference_words"]) < 1e-10)
        asr_valid = statuses["asr"] == "complete" and isinstance(transcript, str) and counts_valid
        if statuses["asr"] == "complete" and not asr_valid:
            issues.append("asr_transcript_or_word_counts_invalid")
        pitch = acoustics.get("praat_hz") if statuses["acoustics"] == "complete" else None
        if not valid_f0(pitch):
            pitch = None
        duration = decoded.get("duration_s")
        if not numeric(duration) or duration <= 0:
            duration = None
        all_stages = all(status == "complete" for status in statuses.values())
        trustworthy = waveform_verified and not issues
        output_ids = generation.get("audio_token_ids")
        raw_ids = generation.get("raw_token_ids")
        item = {key: planned.get(key) for key in ("item_id", "pair_id", "content_id", "repeat", "arm",
                                                "seed", "decode_seed", "source_wav_path", "source_audio_sha256", "target_text")}
        item.update(stage_status=statuses,
                    failure_reasons={name: row.get("reason", row.get("failure_reason")) for name, row in records.items()
                                     if row.get("status") != "complete"},
                    artifact_issues=issues, waveform_verified=waveform_verified,
                    wav_path=decoded.get("wav_path"), audio_sha256=decoded.get("audio_sha256"),
                    stages_complete=all_stages and trustworthy,
                    asr_complete=asr_valid and trustworthy, actual_wav_transcript=transcript if statuses["asr"] == "complete" else None,
                    wer=wer if asr_valid and trustworthy else None, wer_counts=counts if asr_valid and trustworthy else {},
                    praat_hz=pitch, acoustic_valid=bool(acoustics.get("acoustic_valid")) and pitch is not None and trustworthy,
                    tracker_resolved=bool(acoustics.get("tracker_resolved")), quality_flags=acoustics.get("quality_flags", []),
                    praat_pyin_semitone_difference=acoustics.get("praat_pyin_semitone_difference"),
                    duration_s=duration, stop_trace=generation.get("stop_trace"),
                    input_audio_token_ids_sha256=canonical_hash(planned["input_audio_token_ids"]),
                    output_audio_token_ids_sha256=canonical_hash(output_ids) if isinstance(output_ids, list) else None,
                    output_audio_token_count=len(output_ids) if isinstance(output_ids, list) else None,
                    raw_output_token_ids_sha256=canonical_hash(raw_ids) if isinstance(raw_ids, list) else None,
                    generation_record_hash=generation.get("record_hash"), intervention_scope=generation.get("intervention_scope"))
        items.append(item)
    return items


def valid_shift(first, second):
    value = semitones(first.get("praat_hz"), second.get("praat_hz"))
    if value is None or not all(row.get("acoustic_valid") and all(row["stage_status"][name] == "complete"
                        for name in ("generation", "decoded", "acoustics")) for row in (first, second)):
        return None
    if abs(value) >= 10 and not (first.get("tracker_resolved") and second.get("tracker_resolved")):
        return None
    return value


def content_ok(row):
    return (row.get("asr_complete") is True and numeric(row.get("wer")) and 0 <= row["wer"] <= .2
            and all(row["stage_status"][name] == "complete" for name in ("generation", "decoded", "asr")))


def descriptive(values, planned):
    measured = [value for value in values if numeric(value)]
    return {"measured": len(measured), "planned": planned,
            "mean": statistics.mean(measured) if measured else None,
            "median": statistics.median(measured) if measured else None,
            "minimum": min(measured) if measured else None, "maximum": max(measured) if measured else None}


def identical_nonempty_tokens(first, second):
    return (numeric(first.get("output_audio_token_count")) and first["output_audio_token_count"] > 0
            and first.get("output_audio_token_count") == second.get("output_audio_token_count")
            and first.get("output_audio_token_ids_sha256") is not None
            and first["output_audio_token_ids_sha256"] == second.get("output_audio_token_ids_sha256"))


def summarize(items):
    if len(items) not in (3, 9, 12, 36) or len(keyed(items, "joined analysis")) != len(items):
        raise ValueError("Expected the full frozen 1/4-source, 1/3-repeat three-arm panel")
    groups = {}
    for row in items:
        if row["arm"] not in ARMS:
            raise ValueError("Only the three frozen arms may be analyzed")
        group = groups.setdefault(row["pair_id"], {})
        if row["arm"] in group:
            raise ValueError("Duplicate arm in one paired source/repeat")
        group[row["arm"]] = row
    pairs = []
    for pair_id, group in groups.items():
        if set(group) != set(ARMS):
            raise ValueError("Missing planned arm; insert a missing-observation row, never drop an arm")
        baseline, plus, minus = (group[arm] for arm in ARMS)
        for field in ("content_id", "repeat", "seed", "decode_seed", "source_audio_sha256", "input_audio_token_ids_sha256"):
            if any(row.get(field) != baseline.get(field) for row in group.values()):
                raise ValueError("Unpaired source/seed identity in analysis: " + field)
        up, down, gap = valid_shift(plus, baseline), valid_shift(minus, baseline), valid_shift(plus, minus)
        both_signs = up is not None and down is not None and up > 0 and down < 0
        legacy = joint(plus, minus)
        pair = {"pair_id": pair_id, "content_id": baseline["content_id"], "repeat": baseline["repeat"],
                "plus_vs_N_semitones": up, "minus_vs_N_semitones": down, "gap_semitones": gap,
                "bidirectional_sign_correct": both_signs,
                "pitch_gap_at_least_0_5": gap is not None and gap >= .5,
                "legacy_pair_joint_success": legacy,
                "content_and_bidirectional_joint_success": legacy and content_ok(baseline) and both_signs,
                "all_three_content_ok": all(content_ok(row) for row in group.values()),
                "plus_minus_tokens_identical": identical_nonempty_tokens(plus, minus),
                "plus_tokens_identical_to_N": identical_nonempty_tokens(plus, baseline),
                "minus_tokens_identical_to_N": identical_nonempty_tokens(minus, baseline),
                "plus_wer_minus_N": plus["wer"] - baseline["wer"] if numeric(plus.get("wer")) and numeric(baseline.get("wer")) else None,
                "minus_wer_minus_N": minus["wer"] - baseline["wer"] if numeric(minus.get("wer")) and numeric(baseline.get("wer")) else None}
        pairs.append(pair)
    sources = sorted({row["content_id"] for row in items})
    repeats = sorted({row["repeat"] for row in items})
    if len(sources) not in (1, 4) or repeats not in ([1], [1, 2, 3]) or len(groups) != len(sources) * len(repeats):
        raise ValueError("Incomplete frozen source/repeat grid")
    if len({(row["content_id"], row["repeat"]) for row in pairs}) != len(pairs):
        raise ValueError("Duplicate paired source/repeat under a second pair_id")
    coverage = {stage: dict(Counter(row["stage_status"][stage] for row in items)) for stage in STAGES}
    arms = {}
    for arm in ARMS:
        rows = [row for row in items if row["arm"] == arm]
        counts = [row["wer_counts"] for row in rows if numeric(row.get("wer")) and row.get("wer_counts")]
        words = sum(value["reference_words"] for value in counts)
        arms[arm] = {"planned_outputs": len(rows), "content_ok": sum(content_ok(row) for row in rows),
                     "exact_wer_zero": sum(row.get("asr_complete") and row.get("wer") == 0 for row in rows),
                     "wer": descriptive([row.get("wer") for row in rows], len(rows)),
                     "corpus_wer_measured_only": sum(value["errors"] for value in counts) / words if words else None,
                     "corpus_wer_measured_outputs": len(counts),
                     "valid_f0_hz": descriptive([row.get("praat_hz") if row.get("acoustic_valid") else None for row in rows], len(rows)),
                     "duration_s": descriptive([row.get("duration_s") for row in rows], len(rows))}
    names = ("bidirectional_sign_correct", "pitch_gap_at_least_0_5", "legacy_pair_joint_success",
             "content_and_bidirectional_joint_success", "all_three_content_ok")
    return {"schema": "source_audio_b_descriptive_v1", "exploratory": True,
            "scope": SCOPE, "planned_outputs": len(items), "planned_pairs": len(pairs),
            "source_count": len(sources), "repeat_ids": repeats,
            "evaluation_complete": all(row["stages_complete"] for row in items),
            "all_stage_records_terminal": all(status in TERMINAL for row in items for status in row["stage_status"].values()),
            "artifact_issue_outputs": sum(bool(row.get("artifact_issues")) for row in items),
            "coverage": coverage, "arms": arms, "pairs": pairs,
            "counts": {name: {"successes": sum(bool(row[name]) for row in pairs), "planned_pairs": len(pairs)} for name in names},
            "continuous": {name: descriptive([row[name] for row in pairs], len(pairs))
                           for name in ("plus_vs_N_semitones", "minus_vs_N_semitones", "gap_semitones",
                                        "plus_wer_minus_N", "minus_wer_minus_N")},
            "sources": [{"content_id": source, "planned_pairs": sum(row["content_id"] == source for row in pairs),
                         **{name: sum(row["content_id"] == source and bool(row[name]) for row in pairs) for name in names}}
                        for source in sources],
            "rules": {"pitch_gap_semitones": .5, "maximum_output_wer": .2,
                      "legacy_pair_joint": "Frozen earlier B rule: PG+/- content and valid F0, gap >=0.5; N not required.",
                      "content_and_bidirectional_joint": "Legacy pair rule plus reliable N content/F0 and PG+ above N, PG- below N.",
                      "continuous_missing": "Null; no numerical zero imputation. Measured/planned denominators are explicit."},
            "limitations": ["Exploratory development; no p-values or confirmatory significance.",
                            "Three arms contain no Random control; they cannot establish superiority over random directions.",
                            "All planned missing/failed cases count as failed joint outcomes; raw failure identities remain available.",
                            "Stage record coverage is not a claim that an external pipeline owner completed successfully."]}


def report_markdown(summary, items):
    def number(value, digits=3):
        return f"{value:.{digits}f}" if numeric(value) else "missing"
    def cell(value):
        return str(value if value is not None else "missing").replace("|", "\\|").replace("\n", " ")
    lines = ["# Source-audio-prefill B: exploratory actual-WAV diagnostic", "",
             f"Planned outputs: **{summary['planned_outputs']}**; paired source/seed cells: **{summary['planned_pairs']}**.", "",
             f"All measurements complete and waveform identities verified: **{summary['evaluation_complete']}**. "
             f"All stage records terminal: **{summary['all_stage_records_terminal']}**.", "",
             "Only source-audio positions receive a direct K/V delta during prefill. Later generated token states may change through normal attention. "
             "This report uses actual WAV ASR and acoustics; emitted model text is not a substitute for spoken content.", "",
             "## Arm summaries", "", "| Arm | Planned | ASR measured | Mean WER | Content OK | F0 measured | Mean valid F0 (Hz) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        row = summary["arms"][arm]
        lines.append(f"| {arm} | {row['planned_outputs']} | {row['wer']['measured']} | {number(row['wer']['mean'])} | "
                     f"{row['content_ok']} | {row['valid_f0_hz']['measured']} | {number(row['valid_f0_hz']['mean'])} |")
    lines += ["", "## Paired pitch response", "", "| Source | Repeat | PG+ vs N (st) | PG- vs N (st) | PG+ minus PG- (st) | Both signs | Legacy joint | Content + both signs |",
              "|---|---:|---:|---:|---:|---|---|---|"]
    for row in summary["pairs"]:
        lines.append(f"| {cell(row['content_id'])} | {row['repeat']} | {number(row['plus_vs_N_semitones'])} | "
                     f"{number(row['minus_vs_N_semitones'])} | {number(row['gap_semitones'])} | {row['bidirectional_sign_correct']} | "
                     f"{row['legacy_pair_joint_success']} | {row['content_and_bidirectional_joint_success']} |")
    lines += ["", "The legacy joint rule keeps the previous **0.5-semitone / WER <=0.20** thresholds. "
              "The baseline-relative diagnostic additionally requires reliable N and both expected signs. "
              "Every planned cell stays in the denominator, including failures.", "", "## Per-output observations", "",
              "| Item | Stage status | Actual WAV ASR | WER | Praat F0 (Hz) | F0 valid | Duration (s) |",
              "|---|---|---|---:|---:|---|---:|"]
    for row in items:
        status = "; ".join(f"{name}:{row['stage_status'][name]}" for name in STAGES)
        if row["artifact_issues"]:
            status += "; " + "; ".join(row["artifact_issues"])
        lines.append(f"| {cell(row['item_id'])} | {cell(status)} | {cell(row['actual_wav_transcript'])} | "
                     f"{number(row['wer'])} | {number(row['praat_hz'])} | {row['acoustic_valid']} | {number(row['duration_s'])} |")
    lines += ["", "## Interpretation boundaries", ""]
    lines += ["- " + value for value in summary["limitations"]]
    lines += ["", "Per-output token/WAV identities, exact failures, stage metadata and source hashes are retained in `items.json` and `summary.json`. "
              "These private outputs include transcripts and local paths and must not be committed automatically.", ""]
    return "\n".join(lines)


def analysis_directory(root, requested=None):
    root = Path(root).resolve()
    output = (Path(requested) if requested is not None else root / "analysis").resolve()
    if output.parent != root or output.name in set(STAGES) | {"logs", "inputs", "frozen", "assets"}:
        raise ValueError("Analysis output must be an independent direct child directory of the run root")
    return output


def write_analysis(directory, items, summary):
    """Reuse an identical snapshot or complete it; never overwrite prior bytes."""
    directory = Path(directory)
    payloads = {"items.json": items, "summary.json": summary,
                "REPORT.md": report_markdown(summary, items)}
    if directory.exists():
        if not directory.is_dir() or any(path.name not in payloads or path.is_symlink() for path in directory.iterdir()):
            raise ValueError("Analysis snapshot directory contains unrelated files or symbolic links")
    # Check every existing file before creating any missing part of a snapshot.
    for name, expected in payloads.items():
        path = directory / name
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8")
            identical = (canonical_hash(json.loads(text)) == canonical_hash(expected)
                         if name.endswith(".json") else text == expected)
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError("Existing analysis snapshot requires reconciliation: " + str(path)) from exc
        if not identical:
            raise ValueError("Analysis snapshot differs; use --output ROOT/analysis_new instead of overwriting: " + str(path))
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        path = directory / name
        if path.exists():
            continue
        text = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
                if name.endswith(".json") else payload)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Independent direct child of ROOT; defaults to ROOT/analysis")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    directory = analysis_directory(root, args.output)
    from source_audio_b_runtime import validate_runtime
    prep, _lock, runtime_hash = validate_runtime(root)
    if prep.get("phase") != "source_audio_prefill_exploratory":
        raise ValueError("This analyzer is only for the new source-audio-prefill diagnostic")
    with output_lock(root / "analysis.owner.lock"):
        stages, hashes, metadata = load_stages(root, prep, runtime_hash)
        items = join_items(prep, stages)
        summary = summarize(items)
        summary.update(runtime_lock_sha256=runtime_hash, runner_sha256=file_sha256(__file__),
                       preparation_sha256=file_sha256(root / "preparation.json"), source_hashes=hashes,
                       stage_metadata=metadata)
        write_analysis(directory, items, summary)
        print(json.dumps({key: summary[key] for key in ("exploratory", "planned_outputs", "planned_pairs",
                                                        "evaluation_complete", "all_stage_records_terminal", "counts")}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

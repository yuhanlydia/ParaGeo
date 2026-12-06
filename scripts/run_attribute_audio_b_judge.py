"""Frozen actual-WAV emotion detection for the four-attribute B panel.

Authored but not executed by the cloud. The local Qwen2-Audio score is a
model-based measurement, not a human listener result. Reference text, source
instructions and generation-method names are never included in the question.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.rebuttal_identity import (
    atomic_write_json, atomic_write_jsonl, canonical_hash, file_sha256,
    output_lock, read_jsonl, seal_record, verify_protocol, verify_record,
)

PROTOCOL = "attribute_audio_b_trait_yesno_v1"
TRAITS = {
    "fearful": "fearful or frightened delivery, conveyed by audible voice and prosody",
    "sad": "sad or sorrowful delivery, conveyed by audible voice and prosody",
}
PROMPTS = {slug: (
    "Listen to the supplied speech audio. Judge the audible voice and prosody, "
    "not the meaning of the words. Is the delivery clearly characterized by "
    + definition + "? Answer YES only for clear audible evidence; otherwise "
    "answer NO. Reply with exactly one token: YES or NO."
) for slug, definition in TRAITS.items()}
# A parse failure is an unavailable measurement, not an observed negative.
# Keep its raw response, finish other planned questions, and withhold inference.
JUDGE_TERMINAL = {"complete", "not_evaluable"}


def parse_detection(text):
    if not isinstance(text, str):
        return None
    answer = text.strip().upper().strip(" .!\n\t")
    return True if answer == "YES" else False if answer == "NO" else None


def planned_tasks(prep):
    """N gets both emotion questions; each emotion intervention gets its own."""
    tasks = []
    for item in prep["items"]:
        arm = item["arm"]
        slugs = tuple(TRAITS) if arm == "N" else (arm.split("__", 1)[1],)
        for slug in slugs:
            if slug not in TRAITS:
                continue
            task_id = item["item_id"] + "::judge::" + slug
            tasks.append({"task_id": task_id, "item_id": item["item_id"],
                          "content_id": item["content_id"], "pair_id": item["pair_id"],
                          "repeat": item["repeat"], "attribute_slug": slug,
                          "prompt_sha256": canonical_hash(PROMPTS[slug])})
    if len(tasks) != 240 or len({task["task_id"] for task in tasks}) != 240:
        raise ValueError("Expected exactly 240 distinct fixed emotion questions")
    return tasks


def expected_request(task, decoded, generation, runtime_hash, protocol_hash):
    return {**task, "runtime_lock_sha256": runtime_hash, "protocol_sha256": protocol_hash,
            "generation_record_hash": generation.get("record_hash"),
            "wav_path": decoded.get("wav_path"), "audio_sha256": decoded.get("audio_sha256"),
            "decoded_status": decoded.get("status", "missing"),
            "model_input": "one actual waveform plus frozen trait question; no transcript"}


def checked_result(result, request):
    verify_record(result)
    if result.get("request_sha256") != canonical_hash(request):
        raise ValueError("Judge resume request changed")
    if any(result.get(key) != value for key, value in request.items()):
        raise ValueError("Judge result belongs to another planned waveform/question")
    status = result.get("status")
    if status == "complete" and type(result.get("detected")) is not bool:
        raise ValueError("Completed judge result lacks a strict YES/NO answer")
    if status == "complete" and parse_detection(result.get("raw_response")) is not result.get("detected"):
        raise ValueError("Parsed judge answer disagrees with its raw response")
    if status == "parse_failed" and parse_detection(result.get("raw_response")) is not None:
        raise ValueError("A valid YES/NO response was incorrectly marked unparsed")
    if status != "complete" and result.get("detected") is not None:
        raise ValueError("Failed judge result must retain a null detection")


def load_results(root, tasks):
    directory = Path(root) / "judge"
    manifest = directory / "records.jsonl"
    exported = read_jsonl(manifest)
    expected = {task["task_id"] for task in tasks}
    committed = sorted((directory / "items").glob("*/result.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in committed] if committed else exported
    table = {}
    for row in rows:
        key = row.get("task_id")
        if key not in expected or key in table:
            raise ValueError("Foreign or duplicate judge task")
        table[key] = row
    seen = set()
    for row in exported:
        key = row.get("task_id")
        if key in seen or key not in expected or key not in table or table[key] != row:
            raise ValueError("Judge export disagrees with committed task records")
        seen.add(key)
    hashes = {str(path): file_sha256(path) for path in committed}
    if manifest.exists():
        hashes[str(manifest)] = file_sha256(manifest)
    return table, hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    from attribute_audio_b_runtime import validate_runtime, validate_environment
    from analyze_attribute_audio_b import load_stages
    root = args.root.resolve()
    prep, lock, runtime_hash = validate_runtime(root)
    validate_environment(lock, "asr")
    tasks = planned_tasks(prep)
    stages, _hashes, _metadata = load_stages(root, prep, runtime_hash)
    output = root / "judge"
    contract = {"protocol": PROTOCOL, "runtime_lock_sha256": runtime_hash,
                "planned_tasks": tasks, "prompts": PROMPTS,
                "model_dir": lock["evaluation"]["local_review_model_path"],
                "runner_sha256": file_sha256(__file__),
                "model_api_source_sha256": file_sha256(PROJECT / "scripts/run_local_qwen_audio_judge.py"),
                "model_sampling": "greedy; inherited local Judge.ask implementation",
                "measurement_scope": "model-based actual-WAV emotion detection, not human ratings"}
    with output_lock(output / "owner.lock"):
        protocol_hash = verify_protocol(output / "protocol.json", contract,
                                        prior_output=(output / "records.jsonl").exists())
        table, _ = load_results(root, tasks)
        judge = None
        infrastructure_failed = False
        for task in tasks:
            item_id = task["item_id"]
            generation = stages["generation"].get(item_id, {})
            decoded = stages["decoded"].get(item_id, {})
            request = expected_request(task, decoded, generation, runtime_hash, protocol_hash)
            existing = table.get(task["task_id"])
            if existing is not None:
                checked_result(existing, request)
                infrastructure_failed |= existing.get("status") not in JUDGE_TERMINAL
                continue
            if time.time() >= prep["deadline"]:
                break
            if generation.get("status") not in {"complete", "generation_failed"} or decoded.get("status") not in {"complete", "generation_failed"}:
                # An infrastructure gap is not a negative rating. Leave it pending.
                infrastructure_failed = True
                continue
            folder = output / "items" / canonical_hash(task["task_id"])
            result_path, attempt_path = folder / "result.json", folder / "attempt.json"
            if attempt_path.exists():
                raise RuntimeError("Unknown judge attempt requires native reconciliation: " + task["task_id"])
            if generation.get("status") == "generation_failed" or decoded.get("status") == "generation_failed":
                payload = {"status": "not_evaluable", "detected": None, "raw_response": None,
                           "reason": "upstream_scientific_generation_failure"}
            else:
                wav = Path(decoded["wav_path"])
                if file_sha256(wav) != decoded["audio_sha256"]:
                    raise ValueError("Judge waveform changed")
                atomic_write_json(attempt_path, {"request": request, "request_sha256": canonical_hash(request),
                                                 "started_epoch": time.time()})
                try:
                    if judge is None:
                        from run_local_qwen_audio_judge import Judge
                        judge = Judge(Path(contract["model_dir"]))
                    raw = judge.ask(PROMPTS[task["attribute_slug"]], [wav])
                    detected = parse_detection(raw)
                    payload = {"status": "complete" if detected is not None else "parse_failed",
                               "detected": detected, "raw_response": raw}
                except Exception as error:
                    payload = {"status": "infrastructure_failed", "detected": None, "raw_response": None,
                               "error_type": type(error).__name__, "reason": str(error)}
                    infrastructure_failed = True
            result = seal_record({**request, **payload, "request_sha256": canonical_hash(request),
                                  "completed_epoch": time.time()})
            atomic_write_json(result_path, result)
            table[task["task_id"]] = result
            atomic_write_jsonl(output / "records.jsonl", [table[t["task_id"]] for t in tasks if t["task_id"] in table])
            print(task["task_id"], payload["status"], flush=True)
            if payload["status"] == "infrastructure_failed":
                break
        records = [table[task["task_id"]] for task in tasks if task["task_id"] in table]
        atomic_write_jsonl(output / "records.jsonl", records)
        terminal = sum(row.get("status") in JUDGE_TERMINAL for row in records)
        receipt = {"protocol": PROTOCOL, "runtime_lock_sha256": runtime_hash,
                   "planned": len(tasks), "terminal": terminal,
                   "complete_answers": sum(row.get("status") == "complete" for row in records),
                   "parse_failed": sum(row.get("status") == "parse_failed" for row in records),
                   "not_evaluable": sum(row.get("status") == "not_evaluable" for row in records),
                   "infrastructure_failed": infrastructure_failed,
                   "records_sha256": file_sha256(output / "records.jsonl")}
        atomic_write_json(output / "receipt.json", receipt)
        print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if terminal == len(tasks) and not infrastructure_failed else 75


if __name__ == "__main__":
    raise SystemExit(main())

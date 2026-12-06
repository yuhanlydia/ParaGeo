#!/usr/bin/env python
"""Finite, resumable inner queue for one locally authorized GPU allocation.

The user's existing execution harness owns the host/allocation. This process
only schedules this project's native commands within that allocation. It does
not launch an SSH session, acquire a GPU, download models or create a service.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from speech_negotiation_kv.rebuttal_pipeline import (
    atomic_json, atomic_jsonl, digest, export_audio_manifest, file_hash,
    make_pairs, prepare, read_jsonl, resolve_path,
)

VERIFIED_RECEIPTS = {}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_jsonl(path: Path, rows: list[dict]) -> None:
    if path.exists():
        if read_jsonl(path) != rows:
            raise ValueError(f"immutable manifest changed: {path}")
    else:
        atomic_jsonl(path, rows)


def marker(run: Path, name: str) -> Path:
    return run / "receipts" / f"{name}.json"


def marker_valid(run: Path, name: str) -> bool:
    path = marker(run, name)
    if not path.exists():
        return False
    value = read(path)
    if value.get("status") != "complete":
        return False
    entries = list(value.get("artifacts", [])) + [
        {"path": str(run / relative), "sha256": expected}
        for relative, expected in value.get("files", {}).items()]
    signature = (path.stat().st_mtime_ns, tuple(
        (item["path"], Path(item["path"]).stat().st_size, Path(item["path"]).stat().st_mtime_ns)
        for item in entries))
    if VERIFIED_RECEIPTS.get(str(path)) != signature:
        for item in entries:
            if file_hash(item["path"]) != item["sha256"]:
                raise ValueError(f"completed artifact changed: {item['path']}")
        VERIFIED_RECEIPTS[str(path)] = signature
    # These are software-stage receipts, not scientific approval records.
    return True


def python_command(script: str, *args, interpreter: str | None = None) -> list[str]:
    return [interpreter or sys.executable, str(PROJECT / "scripts" / script), *map(str, args)]


@dataclass
class Job:
    key: str
    resource: str
    command: list[str]
    dependencies: tuple[str, ...] = ()
    report: Path | None = None
    api_limit: int = 0


def refresh(run: Path, state: dict) -> None:
    if all(marker_valid(run, name) for name in ("pilot_decode", "pilot_native")) and not (run / "inputs/audio_pilot.jsonl").exists():
        rows = export_audio_manifest(run, run / "telemetry/audio_pilot_export.jsonl")
        frozen_jsonl(run / "inputs/audio_pilot.jsonl", rows)
    if all(marker_valid(run, name) for name in ("fit80", "fit65")) and not (run / "F1.json").exists():
        atomic_json(run / "F1.json", {
            "status": "software_stage_complete_scientific_review_pending",
            "protocol_hash": read(run / "F0.json")["protocol_hash"],
            "training_bank": "calibration80", "rank": 16,
            "files": {f"frozen/basis{n}.npz": file_hash(run / f"frozen/basis{n}.npz") for n in (80, 65)},
            "fit_receipts": [str(marker(run, f"fit{n}")) for n in (80, 65)],
        })
    for scope in ("static48", "static_extension"):
        make_pairs(run, scope)
    decoded = run / "decoded/calibration80/records.jsonl"
    if decoded.exists():
        by_id = {row["branch_id"]: row for row in read_jsonl(decoded)}
        planned = [row for row in read_jsonl(run / "inputs/calibration80_requests.jsonl")
                   if row["dimension"] in {"Attitude", "Cognitive State"}]
        # Shard membership is fixed by planned IDs, never by completion order.
        # Include terminal failed clips so coverage cannot disappear.
        for offset in range(0, len(planned), 8):
            group = planned[offset:offset + 8]
            if all(row["branch_id"] in by_id for row in group):
                frozen_jsonl(run / "blind" / f"shard-{offset // 8:04d}.jsonl",
                             [by_id[row["branch_id"]] for row in group])
    core_ready = all(marker_valid(run, name) for name in (
        "decode_calibration80", "decode_heldout65", "development", "static48"))
    if core_ready and not (run / "inputs/audio_core.jsonl").exists():
        temporary = run / "telemetry/audio_export.jsonl"
        rows = export_audio_manifest(run, temporary)
        frozen_jsonl(run / "inputs/audio_core.jsonl", [row for row in rows if not row["item_id"].startswith("static_extension:")])
    if marker_valid(run, "static_extension") and not (run / "inputs/audio_extension.jsonl").exists():
        rows = export_audio_manifest(run, run / "telemetry/audio_export.jsonl")
        frozen_jsonl(run / "inputs/audio_extension.jsonl", [row for row in rows if row["item_id"].startswith("static_extension:")])


def jobs(run: Path, config: dict, deadline: float) -> list[Job]:
    result = [Job("pilot_calibration", "gpu", python_command("run_rebuttal_gpu.py", "pilot", "--run", run,
                                                              "--deadline-epoch", deadline)),
              Job("pilot_decode", "gpu", python_command(
                  "run_rebuttal_audio.py", "decode", "--records", run / "calibration80/records.jsonl",
                  "--output-dir", run / "decoded/calibration80", "--glm-repo", config["paths"]["glm_repo"],
                  "--decoder", config["paths"]["decoder"], "--device", config["model"]["device"],
                  "--deadline-epoch", deadline), ("pilot_calibration",), run / "decoded/calibration80/summary.json"),
              Job("pilot_native", "gpu", python_command("run_rebuttal_gpu.py", "pilot_native", "--run", run,
                                                         "--deadline-epoch", deadline), ("pilot_decode",)),
              Job("banks", "gpu", python_command("run_rebuttal_gpu.py", "banks", "--run", run,
                                                  "--deadline-epoch", deadline), ("asr_pilot",))]
    if (run / "inputs/audio_pilot.jsonl").exists():
        result.append(Job("asr_pilot", "gpu", python_command(
            "run_rebuttal_audio.py", "asr", "--records", run / "inputs/audio_pilot.jsonl",
            "--output-dir", run / "asr/pilot", "--model-path", config["paths"]["asr_model"],
            "--device", config["model"]["device"], "--deadline-epoch", deadline,
            interpreter=config["execution"].get("asr_python")), (), run / "asr/pilot/summary.json"))
    for labels in (80, 65):
        result.append(Job(f"fit{labels}", "cpu_heavy", python_command(
            "run_rebuttal_geometry.py", "fit", "--records", run / "calibration80/records.jsonl",
            "--kv", run / "calibration80/memory.npz", "--catalog", run / "inputs/catalog80.json",
            "--label-set", labels, "--rank", 16, "--output", run / f"frozen/basis{labels}.npz",
            "--model-identity", run / "inputs/model_identity.json", "--receipt", marker(run, f"fit{labels}")),
            ("calibration80",)))
    result.append(Job("geometry", "cpu_heavy", python_command(
        "run_rebuttal_geometry.py", "evaluate", "--records", run / "calibration80/records.jsonl",
        "--kv", run / "calibration80/memory.npz", "--catalog", run / "inputs/catalog80.json",
        "--external-records", run / "heldout65/records.jsonl", "--external-kv", run / "heldout65/memory.npz",
        "--frozen-65", run / "frozen/basis65.npz", "--expected-test-contents", config["experiment"]["new_content_count"],
        "--output-dir", run / "geometry", "--permutations", config["experiment"]["geometry_permutations"],
        "--bootstrap", config["experiment"]["bootstrap_repeats"], "--receipt", marker(run, "geometry"),
        *(["--include-legacy"] if config["experiment"]["include_legacy"] else [])),
        ("calibration80", "heldout65", "fit80", "fit65")))
    for labels in (80, 65):
        result.append(Job(f"direction_audit{labels}", "cpu_heavy", python_command(
            "run_rebuttal_geometry.py", "direction-audit", "--records", run / "calibration80/records.jsonl",
            "--kv", run / "calibration80/memory.npz", "--catalog", run / "inputs/catalog80.json",
            "--label-set", labels, "--frozen", run / f"frozen/basis{labels}.npz",
            "--output-dir", run / f"geometry/direction_audit{labels}", "--disjoint-halves",
            "--receipt", marker(run, f"direction_audit{labels}")), ("calibration80", f"fit{labels}")))
    # Generation gets priority when its basis is ready; decode fills other GPU slots.
    result.append(Job("development", "gpu", python_command(
        "run_rebuttal_gpu.py", "development", "--run", run, "--deadline-epoch", deadline), ("fit80", "banks")))
    result.append(Job("static48", "gpu", python_command(
        "run_rebuttal_gpu.py", "static48", "--run", run, "--deadline-epoch", deadline), ("development",)))
    for bank in ("calibration80", "heldout65"):
        result.append(Job(f"decode_{bank}", "gpu", python_command(
            "run_rebuttal_audio.py", "decode", "--records", run / bank / "records.jsonl",
            "--output-dir", run / "decoded" / bank, "--glm-repo", config["paths"]["glm_repo"],
            "--decoder", config["paths"]["decoder"], "--device", config["model"]["device"],
            "--deadline-epoch", deadline), (bank, "banks"), run / "decoded" / bank / "summary.json"))
    for scope in ("core", "extension"):
        manifest = run / "inputs" / f"audio_{scope}.jsonl"
        if not manifest.exists():
            continue
        result.append(Job(f"asr_{scope}", "gpu", python_command(
            "run_rebuttal_audio.py", "asr", "--records", manifest, "--output-dir", run / "asr" / scope,
            "--model-path", config["paths"]["asr_model"], "--device", config["model"]["device"],
            "--deadline-epoch", deadline, interpreter=config["execution"].get("asr_python")),
            (), run / "asr" / scope / "summary.json"))
        result.append(Job(f"acoustics_{scope}", "cpu_light", python_command(
            "run_rebuttal_audio.py", "acoustics", "--records", run / "asr" / scope / "records.jsonl",
            "--output-dir", run / "acoustics" / scope, "--deadline-epoch", deadline),
            (f"asr_{scope}",), run / "acoustics" / scope / "summary.json"))
    admission = run / "extension_admission.json"
    if admission.exists() and read(admission).get("admitted"):
        result.append(Job("static_extension", "gpu", python_command(
            "run_rebuttal_gpu.py", "static_extension", "--run", run, "--deadline-epoch", deadline), ("static48",)))
    judge = config["judge"]
    if judge["enabled"]:
        for path in sorted((run / "pairs").glob("*/*/shard-*.jsonl")) + sorted((run / "blind").glob("shard-*.jsonl")):
            blind = path.parent.name == "blind"
            relative = path.relative_to(run).with_suffix("")
            key = "judge_" + "_".join(relative.parts)
            output = run / "judges" / relative
            # Both orders are separate logical requests, not independent samples.
            limit = len(read_jsonl(path)) * (1 if blind else 2) * int(judge["max_attempts"])
            command = python_command(
                "run_rebuttal_judge.py", "blind" if blind else "pairs", "--manifest", path,
                "--output-dir", output, "--model-env", judge["model_env"],
                "--api-key-env", judge["api_key_env"], "--max-api-calls", limit,
                "--max-attempts", judge["max_attempts"], "--concurrency", judge["concurrency"],
                "--requests-per-minute", judge["requests_per_minute"],
                "--timeout-seconds", judge["timeout_seconds"], "--deadline-epoch", deadline)
            command += (["--attributes", str(run / "inputs/blind_attributes.json")] if blind else
                        ["--benchmark-root", config["paths"]["benchmark_root"]])
            if judge.get("base_url_env"):
                command += ["--base-url-env", judge["base_url_env"]]
            result.append(Job(key, "api", command, (), output / "run_status.json", limit))
        for scope, path, required_stage in (("static48", run / "judges/pairs/static48", "static48"),
                                            ("static_extension", run / "judges/pairs/static_extension", "static_extension"),
                                            ("blind", run / "judges/blind", "decode_calibration80")):
            prefix = "judge_blind_" if scope == "blind" else f"judge_pairs_{scope}_"
            dependencies = tuple(job.key for job in result if job.key.startswith(prefix))
            if dependencies and marker_valid(run, required_stage):
                result.append(Job(f"aggregate_{scope}", "cpu_light", python_command(
                    "run_rebuttal_judge.py", "aggregate", "--input-dir", path,
                    "--bootstrap-repeats", config["experiment"]["bootstrap_repeats"]),
                    dependencies, path / "summary.json"))
    return result


def p90(values: list[float]) -> float | None:
    values = [float(v) for v in values if v is not None and math.isfinite(float(v)) and float(v) > 0][-32:]
    if not values:
        return None
    return max(values) if len(values) < 32 else sorted(values)[math.ceil(0.9 * len(values)) - 1]


def api_attempts(run: Path) -> int:
    return sum(1 for _ in (run / "judges").rglob("*.start.json"))


def latest_api_dispatch(run: Path) -> float:
    paths = list((run / "judges").rglob("*.start.json"))
    if not paths:
        return 0.0
    # Across immutable shards, retain the minimum configured dispatch spacing.
    return max(datetime.fromisoformat(read(path)["started_at"]).timestamp() for path in paths)


def verify_prepared_assets(run: Path) -> None:
    """Bind the actual local bytes to F0 before a local cycle, without downloads."""
    f0 = read(run / "F0.json")
    receipt = read(run / "inputs/assets.json")
    if digest(receipt) != f0.get("asset_inventory_hash"):
        raise ValueError("asset inventory changed after F0")
    import importlib.metadata
    if importlib.metadata.version("transformers") != receipt["environments"]["glm_transformers"]:
        raise ValueError("the GLM environment changed after qualification")
    asr = receipt["environments"]["asr"]
    actual_asr = json.loads(subprocess.check_output([
        asr["python"], "-c", "import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.executable,'transformers':m.version('transformers'),'torch':m.version('torch')}))"
    ], text=True))
    if actual_asr != asr:
        raise ValueError("the ASR environment changed after qualification")
    for name, entry in receipt["assets"].items():
        if "commit" in entry:
            root = entry["path"]
            actual = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
            dirty = subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"], text=True)
            if actual != entry["commit"] or dirty:
                raise ValueError(f"external pinned checkout changed: {name}")
        else:
            root = Path(entry["local_path"])
            for relative, expected in entry["files"].items():
                if file_hash(root / relative) != expected:
                    raise ValueError(f"external pinned asset changed: {name}/{relative}")
    for manifest in ("dev.jsonl", "static_extended.jsonl"):
        for row in read_jsonl(run / "inputs" / manifest):
            if file_hash(row["audio_path"]) != row["source_audio_sha256"]:
                raise ValueError(f"frozen input WAV changed: {row['item_id']}")


def maybe_admit_extension(run: Path, config: dict, state: dict) -> None:
    output = run / "extension_admission.json"
    if output.exists():
        return
    remaining = len(read_jsonl(run / "inputs/static_extension.jsonl"))
    if not config["execution"]["extension_enabled"] or not remaining:
        atomic_json(output, {"admitted": False, "reason": "disabled_or_no_additional_native_items"})
        return
    # This implementation deliberately waits for measurable core costs. No
    # success rate, geometry metric, judge verdict or significance is consulted.
    if not all(marker_valid(run, stage) for stage in ("static48", "geometry", "direction_audit80", "direction_audit65", "asr_core", "acoustics_core")):
        return
    generation_items = [item for path in (run / "telemetry").glob("static48-*.json")
                        for item in read(path).get("result", {}).get("item_timings", [])]
    generation = [item.get("elapsed_s") for item in sorted(generation_items,
                  key=lambda row: row.get("completed_epoch") or row.get("attempt_started_epoch") or 0)]
    # Item files are immutable; publication times recover actual completion order.
    def item_times(folder):
        return [read(path).get("elapsed_s") for path in sorted((folder / "items").glob("*.json"),
                                                              key=lambda p: p.stat().st_mtime_ns)]
    asr = item_times(run / "asr/core")
    acoustic = item_times(run / "acoustics/core")
    gp, ap, cp = p90(generation), p90(asr), p90(acoustic)
    if any(value is None for value in (gp, ap, cp)):
        return
    judge = config["judge"]
    finish_files = sorted((run / "judges").rglob("*.finish.json"), key=lambda p: p.stat().st_mtime_ns)
    jp = p90([read(path).get("elapsed_s") for path in finish_files]) if judge["enabled"] else 0.0
    if judge["enabled"] and (jp is None or not os.environ.get(judge["api_key_env"]) or not os.environ.get(judge["model_env"])):
        return
    core_items = int(read(run / "F0.json")["static_core_items"])
    blind_jobs = sum(len(read_jsonl(path)) for path in (run / "blind").glob("shard-*.jsonl"))
    logical_core = core_items * 8 + blind_jobs
    committed_core = sum(1 for path in (run / "judges").rglob("items/*.json") if "static_extension" not in path.parts)
    pending_core = max(0, logical_core - committed_core)
    attempts = (remaining * 8 + pending_core) * int(judge["max_attempts"]) if judge["enabled"] else 0
    factor = float(config["execution"]["extension_safety_factor"])
    switch = float(config["execution"]["model_switch_reserve_seconds"])
    gpu_seconds = factor * remaining * 5 * (gp + ap) + 2 * switch
    cpu_seconds = factor * remaining * 5 * cp
    api_seconds = factor * max(attempts * jp / int(judge["concurrency"]),
                               attempts * 60 / float(judge["requests_per_minute"]))
    # A conservative serial sum includes dependency lag; concurrent completion
    # will usually be faster. Reserve the final six hours for evidence review.
    required = gpu_seconds + cpu_seconds + api_seconds
    available = state["absolute_deadline"] - time.time() - float(config["execution"]["reserve_hours"]) * 3600
    cap_ok = api_attempts(run) + attempts <= int(judge["max_api_calls"])
    admitted = required <= available and cap_ok
    atomic_json(output, {"admitted": admitted, "reason": "measured_cost_only",
                         "native_items": remaining, "p90_s": {"generation": gp, "asr": ap, "acoustics": cp, "api": jp},
                         "estimated_seconds": {"gpu": gpu_seconds, "cpu": cpu_seconds, "api": api_seconds},
                         "conservative_required_s": required, "available_s": available,
                         "api_attempt_budget_ok": cap_ok, "uses_outcome_scores": False})


def summarize(run: Path, state: dict) -> dict:
    return {"status": state.get("status"), "run": str(run), "started_epoch": state.get("started_epoch"),
            "absolute_deadline": state.get("absolute_deadline"), "api_dispatch_attempts": api_attempts(run),
            "jobs": {key: {k: value[k] for k in ("status", "resource", "reason", "log") if k in value}
                     for key, value in state.get("jobs", {}).items()},
            "extension": read(run / "extension_admission.json") if (run / "extension_admission.json").exists() else
                         {"admitted": None, "reason": "awaiting_measured_core_costs"},
            "scientific_verdict": "pending_evidence_review"}


def run_queue(run: Path, cycle_hours: float | None) -> int:
    config = read(run / "configs/run.json")
    execution = config["execution"]
    if int(execution["gpu_count"]) != 1 or config["model"]["device"] != "cuda:0":
        raise ValueError("this queue is explicitly scoped to one visible CUDA GPU")
    cycle_hours = float(cycle_hours or execution["cycle_hours"])
    if not 0 < cycle_hours <= 24:
        raise ValueError("one local cycle must be positive and at most 24 elapsed hours")
    control = run / "queue"
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "writer.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = control / "state.json"
    now = time.time()
    if state_path.exists():
        state = read(state_path)
        if state["host"] != socket.gethostname():
            raise ValueError("resume on the recorded host; cross-host migration requires explicit reconciliation")
        if state["protocol_hash"] != read(run / "F0.json")["protocol_hash"]:
            raise ValueError("queue protocol identity changed")
        for value in state["jobs"].values():
            if value.get("status") == "running":
                value.update(status="unknown", reason="previous_process_has_no_exit_receipt; reconcile PID and artifacts before retry")
        # Unknown work continues to occupy its resource. Independent resources
        # may proceed; the same work is never automatically relaunched.
    else:
        deadline = now + float(execution["total_hours"]) * 3600
        if execution.get("deadline_utc"):
            supplied = datetime.fromisoformat(execution["deadline_utc"])
            if supplied.tzinfo is None:
                raise ValueError("deadline_utc requires an explicit UTC offset")
            deadline = min(deadline, supplied.timestamp())
        state = {"protocol_hash": read(run / "F0.json")["protocol_hash"], "started_epoch": now,
                 "absolute_deadline": deadline, "host": socket.gethostname(), "jobs": {}}
    deadline = min(now + cycle_hours * 3600, state["absolute_deadline"])
    capacities = {"gpu": 1, "cpu_heavy": int(execution["cpu_heavy_workers"]),
                  "cpu_light": int(execution["cpu_light_workers"]), "api": 1}
    if capacities["cpu_heavy"] != 1 or capacities["cpu_light"] != 1:
        raise ValueError("freeze the bounded one-heavy/one-light CPU queue for this delivery")
    threads = int(execution["cpu_threads"]) or max(1, min(4, (os.cpu_count() or 2) // 2))
    env = os.environ.copy()
    env.update(PYTHONPATH=str(PROJECT / "src") + os.pathsep + env.get("PYTHONPATH", ""),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    active = {}
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    state["status"] = "running"
    try:
        while True:
            for key, (job, process, handle, started) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                handle.close()
                value = state["jobs"][key]
                value.update(exit_code=code, elapsed_s=time.time() - started, finished_epoch=time.time())
                if code == 75:
                    report = read(job.report) if job.report and job.report.exists() else {}
                    value.update(status="pending", reason="cooperative_yield_or_bounded_retry_delay",
                                 not_before=report.get("resume_not_before_unix") or 0)
                elif code != 0:
                    value.update(status="blocked", reason="native_nonzero_exit; inspect exact log and item receipts")
                else:
                    report = read(job.report) if job.report and job.report.exists() else {}
                    pending = report.get("pending_in_this_manifest", report.get("pending_logical_jobs", 0))
                    bad = sum(report.get("status_counts", {}).get(name, 0) for name in ("unknown", "blocked", "artifact_blocked"))
                    missing = sum(report.get("status_counts", {}).get(name, 0) for name in (
                        "technical_failed", "api_failed", "unscored_budget_exhausted"))
                    if pending or bad:
                        value.update(status="blocked", reason="unfinished_or_blocked_item_receipts", report=report)
                    elif job.key in {"pilot_decode", "asr_pilot"} and not report.get("status_counts", {}).get("complete", 0):
                        value.update(status="blocked", reason="pilot_has_no_successful_real_audio_measurement", report=report)
                    else:
                        value["status"] = "complete"
                        value["measurement_coverage"] = "completed_with_missing" if missing else "all_terminal_records_accounted_for"
                        if not marker(run, key).exists():
                            atomic_json(marker(run, key), {"status": "complete", "stage": key,
                                        "exit_code": 0, "elapsed_s": value["elapsed_s"], "report": report,
                                        "measurement_coverage": value["measurement_coverage"],
                                        "protocol_hash": state["protocol_hash"]})
                del active[key]
            refresh(run, state)
            maybe_admit_extension(run, config, state)
            available_jobs = jobs(run, config, deadline)
            occupied = {resource: sum(job.resource == resource for job, *_ in active.values()) +
                        sum(value.get("status") == "unknown" and value.get("resource") == resource
                            for value in state["jobs"].values()) for resource in capacities}
            launched = False
            if not stopping and time.time() < deadline:
                for job in available_jobs:
                    value = state["jobs"].setdefault(job.key, {"status": "pending", "resource": job.resource})
                    if value["status"] in {"complete", "running", "blocked", "unknown"}:
                        continue
                    if marker_valid(run, job.key):
                        value.update(status="complete", reason="verified_committed_stage_receipt")
                        continue
                    if time.time() < float(value.get("not_before", 0)):
                        continue
                    if occupied[job.resource] >= capacities[job.resource] or not all(marker_valid(run, dep) for dep in job.dependencies):
                        continue
                    if job.resource == "api":
                        judge = config["judge"]
                        required_env = [judge["api_key_env"], judge["model_env"]] + ([judge["base_url_env"]] if judge.get("base_url_env") else [])
                        if not all(os.environ.get(name) for name in required_env):
                            value.update(status="waiting_credentials", reason="local judge model/key/endpoint not configured")
                            continue
                        next_dispatch = latest_api_dispatch(run) + 60.0 / float(judge["requests_per_minute"])
                        if time.time() < next_dispatch:
                            value.update(status="pending", not_before=next_dispatch,
                                         reason="retain_API_dispatch_spacing_across_shards")
                            continue
                        spent_here = sum(1 for _ in job.report.parent.rglob("*.start.json"))
                        if api_attempts(run) + max(0, job.api_limit - spent_here) > int(judge["max_api_calls"]):
                            value.update(status="blocked", reason="whole_run_API_attempt_budget")
                            continue
                    attempt = int(value.get("launches", 0)) + 1
                    log = control / "logs" / f"{job.key}.{attempt:02d}.log"
                    log.parent.mkdir(parents=True, exist_ok=True)
                    handle = log.open("ab")
                    process = subprocess.Popen(job.command, cwd=PROJECT, env=env, stdout=handle,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    value.update(status="running", pid=process.pid, host=socket.gethostname(),
                                 launches=attempt, log=str(log), command=job.command, started_epoch=time.time())
                    active[job.key] = (job, process, handle, time.time())
                    occupied[job.resource] += 1
                    launched = True
                    atomic_json(state_path, state)
            atomic_json(state_path, state)
            atomic_json(control / "status.json", summarize(run, state))
            if (stopping or time.time() >= deadline) and not active:
                state["status"] = "cycle_yielded" if time.time() < state["absolute_deadline"] else "budget_elapsed"
                break
            if not active and not launched:
                timed_retry = any(value.get("status") == "pending" and
                                  time.time() < float(value.get("not_before", 0)) < deadline
                                  for value in state["jobs"].values())
                if timed_retry and not stopping:
                    time.sleep(min(5.0, max(0.1, float(execution["poll_seconds"])) ))
                    continue
                incomplete = [v for v in state["jobs"].values() if v["status"] != "complete"]
                state["status"] = "blocked_or_waiting" if incomplete else "available_work_complete"
                break
            if stopping or time.time() >= deadline + 60:
                for key, (_, process, handle, _) in active.items():
                    os.killpg(process.pid, signal.SIGTERM)
                    state["jobs"][key].update(status="unknown", reason="terminated_cycle; reconcile per-item attempts before resuming")
                # Do not leave GPU/API descendants running after returning control.
                for _, process, handle, _ in active.values():
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    handle.close()
                active.clear()
                state["status"] = "reconciliation_required"
                break
            time.sleep(min(5.0, max(0.1, float(execution["poll_seconds"]))))
    finally:
        # On an unexpected controller exception, cancel and retain unknown status.
        for key, (_, process, handle, _) in active.items():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            state["jobs"][key].update(status="unknown", reason="controller_exit_without_stage_settlement")
            handle.close()
        atomic_json(state_path, state)
        atomic_json(control / "status.json", summarize(run, state))
        lock.close()
    print(json.dumps(summarize(run, state), indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if state["status"] == "available_work_complete" else 75 if state["status"] == "cycle_yielded" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--config", default="configs/rebuttal_local.yaml")
    prep.add_argument("--asset-receipt", required=True)
    for name in ("run", "status"):
        part = sub.add_parser(name)
        part.add_argument("--run", required=True)
        if name == "run":
            part.add_argument("--cycle-hours", type=float)
    args = parser.parse_args()
    if args.command == "prepare":
        config_path = resolve_path(PROJECT, args.config)
        assets = read(resolve_path(PROJECT, args.asset_receipt))
        if assets.get("config_sha256") != file_hash(config_path) or assets.get("status") != "local_asset_integrity_verified_not_scientific_acceptance":
            raise ValueError("asset receipt must match this exact configuration")
        run = prepare(PROJECT, config_path, assets=assets)
        path = run / "asset_receipt.json"
        if path.exists() and read(path) != assets:
            raise ValueError("asset receipt changed after preparation")
        atomic_json(path, assets)
        print(json.dumps({"run": str(run), "F0": str(run / "F0.json")}, indent=2))
        return 0
    run = Path(args.run).resolve()
    if args.command == "status":
        path = run / "queue/state.json"
        print(json.dumps(summarize(run, read(path)) if path.exists() else {"status": "not_started", "run": str(run)}, indent=2))
        return 0
    # Verify source/config and frozen manifests before each resumed local cycle.
    current = read(run / "F0.json")
    from speech_negotiation_kv.rebuttal_pipeline import source_identity
    if source_identity(PROJECT) != current["source_sha256"]:
        raise ValueError("source changed after F0: preserve this run and create a child protocol")
    for relative, expected in current["files"].items():
        if file_hash(run / relative) != expected:
            raise ValueError(f"frozen input changed: {relative}")
    verify_prepared_assets(run)
    return run_queue(run, args.cycle_hours)


if __name__ == "__main__":
    raise SystemExit(main())

"""One finite native owner: three-arm generation, actual WAV evaluation, report.

Submit through the existing one-3090 host harness. There is no automatic panel
expansion, refitting, scientific resampling, or paid evaluator.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from source_audio_b_runtime import validate_runtime
from speech_negotiation_kv.rebuttal_identity import atomic_write_json, file_sha256, output_lock


def completion_status(summary, planned, runtime_hash):
    if (summary.get("runtime_lock_sha256") != runtime_hash or summary.get("planned_outputs") != planned
            or summary.get("scope") != "source_audio_prefill_only_pre_rope"):
        raise ValueError("Analysis receipt does not match the frozen run")
    coverage = summary["coverage"]
    if set(coverage) != {"generation", "decoded", "asr", "acoustics"}:
        raise ValueError("Analysis must cover every planned stage")
    if any(sum(counts.values()) != planned for counts in coverage.values()):
        raise ValueError("Stage coverage lost planned failures")
    if summary["evaluation_complete"]:
        if any(counts != {"complete": planned} for counts in coverage.values()) or summary["artifact_issue_outputs"]:
            raise ValueError("Analysis completion disagrees with its coverage")
        return "evaluation_complete_read_report"
    if (summary["all_stage_records_terminal"] and not summary["artifact_issue_outputs"]
            and all(set(counts) <= {"complete", "generation_failed"} for counts in coverage.values())):
        return "execution_complete_with_scientific_failures"
    return "needs_debug"


def commands(root, lock):
    glm, asr = (lock["environments"][role]["executable"] for role in ("glm", "asr"))
    scripts = PROJECT / "scripts"
    yield "generation", [glm, str(scripts / "run_source_audio_b_generation.py"), "--root", str(root)], 20000
    for stage, source, output, python in (("decode", "generation", "decoded", glm),
            ("asr", "decoded", "asr", asr), ("acoustics", "asr", "acoustics", asr)):
        yield stage, [python, str(scripts / "run_source_audio_b_audio.py"), "--root", str(root),
            "--stage", stage, "--records", str(root / source / "records.jsonl"),
            "--output", str(root / output)], 0 if stage == "acoustics" else 12000
    yield "analysis", [asr, str(scripts / "analyze_source_audio_b.py"), "--root", str(root)], 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args(argv).root.resolve()
    with output_lock(root / "pipeline.owner.lock"):
        prep, lock, digest = validate_runtime(root)
        receipts = root / "pipeline_attempts"
        receipts.mkdir(exist_ok=True)
        existing = sorted(receipts.glob("*/receipt.json"))
        if existing:
            previous = json.loads(existing[-1].read_text())
            if previous["status"] in ("evaluation_complete_read_report", "execution_complete_with_scientific_failures"):
                if previous["runtime_sha256"] != digest or not previous.get("analysis_files"):
                    raise ValueError("Completed owner identity is not bound to this run")
                for path, expected in previous["analysis_files"].items():
                    if file_sha256(path) != expected:
                        raise ValueError("Completed analysis snapshot changed")
                print("Already complete; see", root / "analysis/REPORT.md", flush=True)
                return
            raise RuntimeError("Preserve the previous owner receipt; reconcile before any manual stage resume")
        directory = receipts / "0001"
        directory.mkdir(exist_ok=False)
        receipt = {"runtime_sha256": digest, "runner_sha256": file_sha256(__file__),
                   "planned_outputs": prep["planned_outputs"], "status": "running",
                   "started_epoch": time.time(), "steps": []}
        save = lambda: atomic_write_json(directory / "receipt.json", receipt)
        save()
        try:
            for name, command, guard in commands(root, lock):
                # Historical preparation already deducted the six-hour reserve.
                remaining = prep["deadline"] - time.time()
                if remaining <= 0:
                    raise RuntimeError("Inherited effective deadline reached")
                free = None
                if guard:
                    free = int(subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits"], text=True).strip())
                    if free < guard:
                        raise RuntimeError("Insufficient measured free VRAM for " + name)
                step = {"name": name, "started_epoch": time.time(), "free_mib": free}
                receipt["steps"].append(step)
                save()
                with (directory / (name + ".log")).open("x") as log:
                    process = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, env=dict(os.environ, OMP_NUM_THREADS="4",
                            MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4"))
                    step["pid"] = process.pid
                    save()
                    try:
                        code = process.wait(timeout=min(3600, remaining))
                    except BaseException:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                        raise
                step.update(returncode=code, completed_epoch=time.time())
                save()
                if code:
                    raise RuntimeError(name + " stopped; inspect its retained failure/attempt records")
            summary = json.loads((root / "analysis/summary.json").read_text())
            status = completion_status(summary, prep["planned_outputs"], digest)
            receipt.update(status=status, completed_epoch=time.time(), analysis_files={
                str(root / "analysis" / name): file_sha256(root / "analysis" / name)
                for name in ("summary.json", "items.json", "REPORT.md")})
            save()
            if status == "needs_debug":
                raise RuntimeError("Evaluation has missing/blocked/technical-failure artifacts; retained report needs review")
        except BaseException as exc:
            receipt.update(status="needs_debug", error=repr(exc), completed_epoch=time.time())
            save()
            raise
        save()
        print("Execution complete; inspect all planned outcomes in", root / "analysis/REPORT.md", flush=True)


if __name__ == "__main__":
    main()

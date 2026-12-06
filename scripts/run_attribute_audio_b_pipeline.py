"""One finite owner: generate 360 outputs, then evaluate each stage sequentially.

Submit through the existing single-3090 host harness. One model process at a
time runs generation, decode, ASR, acoustics, local actual-audio judging, then
analysis. Models load once per stage; no extra GPU scheduler or overlapping
model residency is introduced. No outcome-selected expansion or resampling.
An audited --resume continues the same immutable runtime through idempotent
stages; previous owner receipts and scientific outputs are never removed.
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
from attribute_audio_b_runtime import validate_runtime
from speech_negotiation_kv.rebuttal_identity import atomic_write_json, file_sha256, output_lock


SCOPE = "source_audio_prefill_only_pre_rope"


def process_identity(pid):
    """Capture Linux PID start time for diagnosis without inspecting arguments."""
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
        fields = stat[stat.rfind(")") + 2:].split()
        return {"pid": pid, "start_ticks": int(fields[19]),
                "process_group": int(fields[2]), "session": int(fields[3])}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, IndexError):
        return {"pid": pid, "identity_unavailable": True}


def process_exists(pid, *, group=False):
    """Permission failures are unknown/live, never evidence that a job exited."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("Invalid recorded process identity; reconcile the old receipt")
    try:
        (os.killpg if group else os.kill)(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError as exc:
        raise RuntimeError("Cannot establish that a prior process exited; reconcile locally") from exc
    return True


def assert_previous_processes_exited(previous):
    """Do not start another owner while a detached stage may still be running."""
    for step in previous.get("steps", []):
        pid = step.get("pid")
        if pid is None:
            # A crash between Popen and receipt persistence leaves an ambiguous
            # dispatch. The local agent must reconcile it, not blindly retry.
            if "returncode" not in step:
                raise RuntimeError("Prior stage has unknown dispatch identity; reconcile locally before resume")
            continue
        group = step.get("process_group", pid)  # Every stage uses start_new_session.
        if process_exists(pid):
            recorded = step.get("process_identity") or {}
            current = process_identity(pid) or {}
            identity_known = (recorded.get("pid") == pid == current.get("pid")
                              and type(recorded.get("start_ticks")) is int
                              and type(current.get("start_ticks")) is int)
            # PID reuse is not proof that the original child survived. Only
            # exact start-time evidence permits ignoring an unrelated live PID.
            if not identity_known or recorded["start_ticks"] == current["start_ticks"]:
                raise RuntimeError("Prior stage PID is still live or its identity is unknown; do not start a second GPU owner")
        # The leader can exit while descendants retain its process group.
        # Even after proven PID reuse, a live/unknown old group must be reconciled.
        if process_exists(group, group=True):
            raise RuntimeError("Prior stage PID/process group is still live; do not start a second GPU owner")


def owner_history(receipts, runtime_hash, planned, *, resume=False, recovery_note=None):
    """Validate append-only owner history and return the next attempt number.

    Completion returns None. This never changes item-level generation/evaluation
    artifacts; an incomplete scientific outcome is not a retry criterion.
    """
    directories = sorted(path for path in receipts.iterdir() if path.is_dir())
    expected = [f"{number:04d}" for number in range(1, len(directories) + 1)]
    if [path.name for path in directories] != expected:
        raise RuntimeError("Owner attempt sequence is incomplete; preserve and reconcile existing directories")
    previous = None
    preceding_sha = None
    for number, directory in enumerate(directories, 1):
        path = directory / "receipt.json"
        if not path.is_file():
            raise RuntimeError("Owner attempt lacks a receipt; preserve and reconcile it locally")
        previous = json.loads(path.read_text())
        if number > 1 and previous.get("previous_receipt_sha256") != preceding_sha:
            raise ValueError("Owner receipt hash chain changed or is missing; preserve and reconcile history")
        if number == 1 and previous.get("previous_receipt_sha256") is not None:
            raise ValueError("First owner receipt cannot name an earlier receipt")
        preceding_sha = file_sha256(path)
        if (previous.get("runtime_sha256") != runtime_hash
                or previous.get("planned_outputs") != planned):
            raise ValueError("Previous owner receipt belongs to a different frozen runtime/panel")
        if previous.get("status") not in ("running", "needs_debug", "execution_complete_read_report"):
            raise ValueError("Unknown prior owner status; reconcile the retained receipt")
        if previous["status"] == "execution_complete_read_report":
            if directory != directories[-1] or not previous.get("analysis_files"):
                raise ValueError("Completed owner history or analysis identity is inconsistent")
            for name, expected_sha in previous["analysis_files"].items():
                if file_sha256(name) != expected_sha:
                    raise ValueError("Completed analysis snapshot changed")
            return None, previous
    if directories:
        if not resume or not (isinstance(recovery_note, str) and recovery_note.strip()):
            raise RuntimeError("Use --resume --recovery-note after local diagnosis; prior attempts remain intact")
        # Check every prior stage, not only the latest receipt: a detached
        # process may outlive its crashed owner.
        for directory in directories:
            assert_previous_processes_exited(json.loads((directory / "receipt.json").read_text()))
    elif resume:
        raise RuntimeError("No previous owner attempt exists; start without --resume")
    return len(directories) + 1, previous


def completion_status(summary, planned, runtime_hash):
    if (summary.get("runtime_lock_sha256") != runtime_hash
            or summary.get("scope") != SCOPE or summary.get("planned_outputs") != planned):
        raise ValueError("Analysis receipt does not match the frozen run")
    coverage = summary["coverage"]
    if coverage.get("planned_outputs") != planned or coverage.get("judge_planned") != 240:
        raise ValueError("Analysis changed the planned denominator")
    terminal = all(coverage.get(key) == planned for key in (
        "generation_terminal", "decode_terminal", "asr_terminal", "acoustics_terminal"))
    complete = terminal and coverage.get("judge_terminal") == 240 and coverage.get("complete") is True
    if summary.get("status") == "complete":
        if not complete:
            raise ValueError("Analysis completion disagrees with coverage")
        return "execution_complete_read_report"
    return "needs_debug"


def commands(root, lock):
    glm, asr = (lock["environments"][role]["executable"] for role in ("glm", "asr"))
    policy, scripts = lock["owner"], PROJECT / "scripts"
    yield "generation", [glm, str(scripts / "run_attribute_audio_b_generation.py"), "--root", str(root)], policy["generation_launch_min_free_mib"]
    for stage, source, output, python in (("decode", "generation", "decoded", glm),
            ("asr", "decoded", "asr", asr), ("acoustics", "asr", "acoustics", asr)):
        yield stage, [python, str(scripts / "run_attribute_audio_b_audio.py"), "--root", str(root),
            "--stage", stage, "--records", str(root / source / "records.jsonl"),
            "--output", str(root / output)], 0 if stage == "acoustics" else policy["evaluation_launch_min_free_mib"]
    yield "judge", [asr, str(scripts / "run_attribute_audio_b_judge.py"), "--root", str(root)], policy["review_launch_min_free_mib"]
    yield "analysis", [asr, str(scripts / "analyze_attribute_audio_b.py"), "--root", str(root)], 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Resume the same runtime after local technical diagnosis; no outcome resampling")
    parser.add_argument("--recovery-note", help="Short diagnosis and action taken; retained in the new owner receipt")
    args = parser.parse_args(argv)
    if args.recovery_note is not None and not args.resume:
        parser.error("--recovery-note requires --resume")
    if args.resume and not (args.recovery_note and args.recovery_note.strip()):
        parser.error("--resume requires a nonempty --recovery-note")
    root = args.root.resolve()
    with output_lock(root / "pipeline.owner.lock"):
        prep, lock, digest = validate_runtime(root)
        if file_sha256(__file__) != lock["files"].get(str(Path(__file__).resolve())):
            raise ValueError("Owner source is not frozen")
        receipts = root / "pipeline_attempts"
        receipts.mkdir(exist_ok=True)
        number, previous = owner_history(receipts, digest, prep["planned_outputs"],
                                         resume=args.resume, recovery_note=args.recovery_note)
        if number is None:
            print("Already complete; see", root / "analysis/REPORT.md", flush=True)
            return
        directory = receipts / f"{number:04d}"
        directory.mkdir(exist_ok=False)
        receipt = {"runtime_sha256": digest, "runner_sha256": file_sha256(__file__),
                   "planned_outputs": prep["planned_outputs"], "status": "running",
                   "attempt_number": number, "stage_passes_this_invocation": 1,
                   "owner_pid": os.getpid(), "owner_identity": process_identity(os.getpid()),
                   "resume": args.resume, "recovery_note": args.recovery_note,
                   "recovery_policy": "same_runtime_same_inputs_same_seeds_idempotent_stages",
                   "previous_receipt_sha256": None if number == 1 else file_sha256(receipts / f"{number - 1:04d}" / "receipt.json"),
                   "deadline": prep["deadline"], "reserve_seconds_already_deducted": prep["reserve_seconds_already_deducted"],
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
                    step["process_group"] = process.pid
                    step["process_identity"] = process_identity(process.pid)
                    save()
                    try:
                        code = process.wait(timeout=remaining)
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
            summary = json.loads((root / "analysis/SUMMARY.json").read_text())
            status = completion_status(summary, prep["planned_outputs"], digest)
            receipt.update(status=status, completed_epoch=time.time(), analysis_files={
                str(path): file_sha256(path)
                for path in sorted((root / "analysis").iterdir()) if path.is_file()})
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

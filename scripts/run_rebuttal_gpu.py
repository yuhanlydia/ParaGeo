#!/usr/bin/env python
"""Persistent single-GPU workers, launched by the local execution queue only.

This file is source delivery, not a record that any model has run.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from speech_negotiation_kv.rebuttal_pipeline import (
    atomic_json, atomic_jsonl, file_hash, make_pairs, read_jsonl, select_development_alpha,
)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def boundary(deadline: float | None) -> None:
    if deadline is not None and time.time() >= deadline:
        raise SystemExit(75)


def make_backend(cfg: dict, *, waveform: bool = False):
    from speech_negotiation_kv.glm_voice import GLMVoiceBackend
    model = cfg["model"]
    kwargs = {"model_name": model["name"], "quantization": model.get("quantization", "int4"),
              "device": model.get("device", "cuda:0"),
              "max_new_tokens": model.get("max_new_tokens", 768),
              "temperature": model.get("temperature", 0.8), "top_p": model.get("top_p", 0.8),
              "audio_vocab_size": model.get("audio_vocab_size", 16384)}
    if not waveform:
        return GLMVoiceBackend(**kwargs)
    from speech_negotiation_kv.glm_official_waveform import GLMOfficialWaveformBackend, OfficialVoiceAssets
    return GLMOfficialWaveformBackend(assets=OfficialVoiceAssets(**cfg["official_glm"]), **kwargs)


def profile(run: Path, stage: str, started: float, result: dict) -> None:
    path = run / "telemetry" / f"{stage}-{time.time_ns()}.json"
    info = {"stage": stage, "wall_seconds": time.monotonic() - started,
            "recorded_at_epoch": time.time(), "result": result}
    try:
        import torch
        if torch.cuda.is_available():
            info["max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
            info["max_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
            info["device_name"] = torch.cuda.get_device_name()
    except ImportError:
        pass
    atomic_json(path, info)


def receipt(run: Path, name: str, files: list[Path], **extra) -> None:
    payload = {"status": "complete", "stage": name, "recorded_at_epoch": time.time(),
               "protocol_hash": load_json(run / "F0.json")["protocol_hash"],
               "files": {str(path.relative_to(run)): file_hash(path) for path in files}, **extra}
    path = run / "receipts" / f"{name}.json"
    if path.exists():
        prior = load_json(path)
        if prior["files"] != payload["files"] or prior["protocol_hash"] != payload["protocol_hash"]:
            raise ValueError(f"completed stage changed: {name}")
        return
    atomic_json(path, payload)


def decode_batch(run: Path, bank: str, cfg: dict, decoder, deadline: float | None,
                 *, limit: int = 64) -> dict:
    audio = load_script("run_rebuttal_audio")
    argv = ["decode", "--records", str(run / bank / "records.jsonl"),
            "--output-dir", str(run / "decoded" / bank), "--glm-repo", cfg["official_glm"]["repo_root"],
            "--decoder", cfg["official_glm"]["decoder_path"], "--device", cfg["model"]["device"],
            "--limit", str(limit)]
    if deadline is not None:
        argv += ["--deadline-epoch", str(deadline)]
    started = time.monotonic()
    summary = audio.main(argv, decoder=decoder)
    profile(run, f"{bank}-decode", started, summary)
    if any(summary["status_counts"].get(name, 0) for name in ("blocked", "unknown")):
        raise RuntimeError("co-resident decode blocked; inspect the saved item/VRAM receipts before continuing")
    return summary


def make_decoder(cfg: dict):
    from speech_negotiation_kv.rebuttal_audio import OfficialTokenDecoder
    return OfficialTokenDecoder(glm_repo=cfg["official_glm"]["repo_root"],
                                decoder_path=cfg["official_glm"]["decoder_path"],
                                device=cfg["model"]["device"])


def run_banks(run: Path, deadline: float | None) -> None:
    collect = load_script("collect_parageo_calibration")
    replay = load_script("extract_parageo_kv")
    cfg = load_json(run / "configs/calibration80.json")
    settings = load_json(run / "configs/run.json")
    protocol = load_json(run / "F0.json")["protocol_hash"]
    backend = make_backend(cfg)
    decoder = make_decoder(cfg)
    last_decode = time.monotonic()
    chunk = int(settings["execution"]["calibration_chunk"])
    for bank, labels in (("calibration80", 80), ("heldout65", 65)):
        cfg = load_json(run / "configs" / f"{bank}.json")
        catalog = load_json(run / "inputs" / f"catalog{labels}.json")
        folder = run / bank
        records, memory = folder / "records.jsonl", folder / "memory.npz"
        if (run / "receipts" / f"{bank}.json").exists():
            marker = load_json(run / "receipts" / f"{bank}.json")
            for relative, expected in marker["files"].items():
                if file_hash(run / relative) != expected:
                    raise ValueError(f"completed bank mutated: {relative}")
            if not (run / "receipts" / f"decode_{bank}.json").exists():
                while True:
                    boundary(deadline)
                    summary = decode_batch(run, bank, cfg, decoder, deadline)
                    if not summary["pending_in_this_manifest"]:
                        receipt(run, f"decode_{bank}", [run / "decoded" / bank / "records.jsonl"],
                                summary=summary, execution="resumed_committed_bank_decode")
                        break
            continue
        while True:
            boundary(deadline)
            started = time.monotonic()
            # A first, frozen 16-request segment provides timing/VRAM evidence.
            size = 16 if not records.exists() else chunk
            result = collect.collect_calibration(
                cfg, catalog, records, protocol_mode="rebuttal", bank_id=bank,
                protocol_hash=protocol, backend=backend, max_items=size)
            profile(run, f"{bank}-collect", started, result)
            boundary(deadline)
            started = time.monotonic()
            extracted = replay.extract_calibration(
                cfg, records, memory, shard_dir=folder / "kv_shards", shard_size=chunk,
                protocol_mode="rebuttal", protocol_hash=protocol, backend=backend,
                max_items=chunk)
            profile(run, f"{bank}-replay", started, extracted)
            decoded_path = run / "decoded" / bank / "records.jsonl"
            pending_audio = len(read_jsonl(records)) - len(read_jsonl(decoded_path, missing_ok=True))
            if pending_audio >= 64 or time.monotonic() - last_decode >= 7200 or result["complete"]:
                boundary(deadline)
                summary = decode_batch(run, bank, cfg, decoder, deadline)
                last_decode = time.monotonic()
            else:
                summary = None
            if result["complete"] and extracted["complete"]:
                if not memory.is_file():
                    raise RuntimeError(f"{bank}: no usable replay features; retain all failure records")
                receipt(run, bank, [records, memory], collection=result, replay=extracted)
                # Drain the final incomplete block without leaving the 9B model
                # reloaded for every shard. Only one GPU operation runs at a time.
                while summary is None or summary["pending_in_this_manifest"]:
                    boundary(deadline)
                    summary = decode_batch(run, bank, cfg, decoder, deadline)
                receipt(run, f"decode_{bank}", [decoded_path], summary=summary,
                        execution="sequential_decode_with_resident_9b")
                break


def run_pilot(run: Path, deadline: float | None) -> None:
    collect = load_script("collect_parageo_calibration")
    replay = load_script("extract_parageo_kv")
    cfg = load_json(run / "configs/calibration80.json")
    catalog = load_json(run / "inputs/catalog80.json")
    protocol = load_json(run / "F0.json")["protocol_hash"]
    backend = make_backend(cfg)
    folder = run / "calibration80"
    records, memory = folder / "records.jsonl", folder / "memory.npz"
    existing = read_jsonl(records, missing_ok=True)
    if len(existing) > 16:
        raise ValueError("pilot must precede the remaining calibration requests")
    boundary(deadline)
    started = time.monotonic()
    if len(existing) < 16:
        result = collect.collect_calibration(cfg, catalog, records, bank_id="calibration80",
                                            protocol_hash=protocol, backend=backend,
                                            max_items=16 - len(existing))
        profile(run, "pilot-collect", started, result)
    boundary(deadline)
    extracted = replay.extract_calibration(cfg, records, memory, shard_dir=folder / "kv_shards",
                                          shard_size=32, protocol_hash=protocol, backend=backend)
    if not extracted["complete"] or not memory.exists():
        raise RuntimeError("pilot has no complete usable replay; inspect retained failure records")
    # This exercises the actual 9B + decoder residency before the remaining bank.
    summary = decode_batch(run, "calibration80", cfg, make_decoder(cfg), deadline, limit=16)
    if not summary["status_counts"].get("complete", 0):
        raise RuntimeError("pilot joint residency produced no valid decoded waveform")
    snapshot = run / "pilot/calibration_records.jsonl"
    atomic_jsonl(snapshot, read_jsonl(records))
    output = run / "pilot/memory.npz"
    temporary = output.with_suffix(".npz.tmp")
    shutil.copyfile(memory, temporary)
    os.replace(temporary, output)
    receipt(run, "pilot_calibration", [snapshot, output], replay=extracted)


def run_native_pilot(run: Path, deadline: float | None) -> None:
    boundary(deadline)
    module = load_script("run_icassp_generation")
    backend = make_backend(load_json(run / "configs/generation.json"), waveform=True)
    current = read_jsonl(run / "development/prompt_only/manifest.jsonl", missing_ok=True)
    remaining = 2 - len(current)
    if remaining > 0:
        generation_batch(module, run, backend, scope="development", arm="prompt_only",
                         variant="prompt_only", alpha=0.0, manifest="dev.jsonl", limit=remaining)
    rows = read_jsonl(run / "development/prompt_only/manifest.jsonl")
    snapshot = run / "pilot/native_records.jsonl"
    atomic_jsonl(snapshot, rows)
    if not any(row.get("status") == "complete" for row in rows):
        raise RuntimeError("native audio-instruction pilot produced no valid audio")
    receipt(run, "pilot_native", [snapshot])


def generation_batch(module, run: Path, backend, *, scope: str, arm: str,
                     variant: str, alpha: float, manifest: str, limit: int) -> dict:
    argv = ["--config", str(run / "configs/generation.json"), "--task", "static",
            "--split", "dev" if scope == "development" else "heldout",
            "--variant", variant, "--alpha", str(alpha),
            "--basis", str(run / "frozen/basis80.npz"),
            "--catalog", str(run / "inputs/catalog80.json"),
            "--dataset-manifest", str(run / "inputs" / manifest),
            "--output-dir", str(run / scope / arm), "--protocol-mode", "rebuttal",
            "--protocol-hash", load_json(run / "F0.json")["protocol_hash"],
            "--random-norm", "chunk", "--max-items", str(limit)]
    started = time.monotonic()
    result = module.run_generation(module.build_parser().parse_args(argv), backend=backend)
    if result.get("new_count", 0):
        profile(run, f"{scope}-{arm}", started, result)
    return result


def run_development(run: Path, deadline: float | None) -> None:
    module = load_script("run_icassp_generation")
    backend = make_backend(load_json(run / "configs/generation.json"), waveform=True)
    for arm, variant, alpha in (("prompt_only", "prompt_only", 0.0), ("mean_0.5", "main", 0.5)):
        while True:
            boundary(deadline)
            result = generation_batch(module, run, backend, scope="development", arm=arm,
                                      variant=variant, alpha=alpha, manifest="dev.jsonl", limit=8)
            if result["complete"]:
                break
    choice = select_development_alpha(run)
    if choice["needs_fallback"]:
        while True:
            boundary(deadline)
            result = generation_batch(module, run, backend, scope="development", arm="mean_0.25",
                                      variant="main", alpha=0.25, manifest="dev.jsonl", limit=8)
            if result["complete"]:
                break
        choice = select_development_alpha(run)
    receipt(run, "development", [run / "F2.json", *generation_artifacts(run / "development")], decision=choice)


def generation_artifacts(folder: Path) -> list[Path]:
    return sorted(path for path in folder.rglob("*") if path.is_file()
                  and path.suffix in {".wav", ".npz", ".json", ".jsonl"})


def run_static(run: Path, scope: str, deadline: float | None) -> None:
    module = load_script("run_icassp_generation")
    alpha = float(load_json(run / "F2.json")["alpha"])
    backend = make_backend(load_json(run / "configs/generation.json"), waveform=True)
    settings = load_json(run / "configs/run.json")
    count = int(settings["execution"]["generation_chunk"])
    arms = [("prompt_only", "prompt_only"), ("mean", "main"),
            ("random", "random"), ("full_space", "full_space"), ("svd", "svd")]
    completed = set()
    while len(completed) != len(arms):
        for arm, variant in arms:
            if arm in completed:
                continue
            boundary(deadline)
            result = generation_batch(module, run, backend, scope=scope, arm=arm,
                                      variant=variant, alpha=0.0 if arm == "prompt_only" else alpha,
                                      manifest=f"{scope}.jsonl", limit=count)
            make_pairs(run, scope, shard_size=8)
            if result["complete"]:
                completed.add(arm)
    receipt(run, scope, generation_artifacts(run / scope))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "pilot_native", "banks", "development", "static48", "static_extension"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    if args.stage == "pilot":
        run_pilot(run, args.deadline_epoch)
    elif args.stage == "pilot_native":
        run_native_pilot(run, args.deadline_epoch)
    elif args.stage == "banks":
        run_banks(run, args.deadline_epoch)
    elif args.stage == "development":
        run_development(run, args.deadline_epoch)
    else:
        run_static(run, args.stage, args.deadline_epoch)


if __name__ == "__main__":
    main()

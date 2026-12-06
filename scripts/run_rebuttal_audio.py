#!/usr/bin/env python
"""Run only the explicitly selected audio stage; never download models."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from speech_negotiation_kv.rebuttal_audio import (
    FixedWhisperASR, OfficialTokenDecoder, StageStore, acoustic_measurements,
    canonical_hash, environment_versions, file_sha256, read_records, record_key,
    run_audio_stage, target_text, transcript_measurements, wave_information,
)


def main(argv=None, *, decoder: OfficialTokenDecoder | None = None) -> dict:
    """Run one selected stage; an owner may retain the real decoder across batches.

    Programmatic callers receive the summary, including deadline/pending fields.
    The standalone entry point below translates a cooperative deadline to exit 75.
    Supplying a decoder does not alter the frozen scientific protocol.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("decode", "asr", "acoustics"):
        p = sub.add_parser(name)
        p.add_argument("--records", required=True)
        p.add_argument("--output-dir", required=True)
        p.add_argument("--wav-root", default=".")
        p.add_argument("--max-attempts", type=int, default=3)
        p.add_argument("--limit", type=int)
        p.add_argument("--deadline-epoch", type=float, help="Cooperative UTC Unix deadline; pending work exits 75")
        if name in ("decode", "asr"):
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--asset-lock", help="JSON {repo_id, revision, files:{path:sha256}} if HF metadata is absent")
        if name == "decode":
            p.add_argument("--glm-repo", required=True)
            p.add_argument("--decoder", required=True)
            p.add_argument("--speech-tokenizer", default="", help="Not loaded in the decoder-only stage")
            p.add_argument("--decode-seed", type=int, default=9242424242)
        if name == "asr":
            p.add_argument("--model-path", required=True)
        if name == "acoustics":
            p.add_argument("--fmin", type=float, default=50.0)
            p.add_argument("--fmax", type=float, default=1000.0)
    args = parser.parse_args(argv)
    if args.deadline_epoch is not None and not math.isfinite(args.deadline_epoch):
        parser.error("--deadline-epoch must be a finite Unix timestamp")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if decoder is not None and args.stage != "decode":
        parser.error("a supplied decoder is only valid for the decode stage")
    records = read_records(args.records)
    config = {"stage": args.stage, "code_sha256": file_sha256(__file__),
              "module_sha256": file_sha256(Path(__file__).resolve().parents[1] /
                                             "src/speech_negotiation_kv/rebuttal_audio.py"),
              "versions": environment_versions(), "max_attempts": args.max_attempts,
              "source_manifest": str(Path(args.records).resolve())}
    if args.stage == "decode":
        if decoder is None:
            decoder = OfficialTokenDecoder(glm_repo=args.glm_repo, decoder_path=args.decoder,
                                           speech_tokenizer_path=args.speech_tokenizer,
                                           device=args.device, asset_lock=args.asset_lock)
        else:
            if not isinstance(decoder, OfficialTokenDecoder):
                raise TypeError("supplied decoder must be the real OfficialTokenDecoder")
            actual = (decoder.root.resolve(), Path(decoder.assets["local_path"]).resolve(), decoder.device)
            expected = (Path(args.glm_repo).expanduser().resolve(),
                        Path(args.decoder).expanduser().resolve(), args.device)
            if actual != expected:
                raise ValueError("supplied decoder differs from --glm-repo/--decoder/--device")
            using_lock = decoder.assets.get("verification") == "asset_lock"
            if bool(args.asset_lock) != using_lock:
                raise ValueError("supplied decoder asset-lock mode must match --asset-lock")
            if args.asset_lock:
                locked = json.loads(Path(args.asset_lock).read_text(encoding="utf-8"))
                expected_hashes = {key: value.get("sha256") if isinstance(value, dict) else value
                                   for key, value in locked.get("files", {}).items()}
                if (locked.get("repo_id") != decoder.assets["repo_id"] or
                        locked.get("revision") != decoder.assets["revision"] or
                        any(expected_hashes.get(key) != value for key, value in decoder.assets["files"].items())):
                    raise ValueError("supplied decoder does not match the declared asset lock")
        config.update(decoder.config)
        config["base_decode_seed"] = args.decode_seed

        def operation(row, unused, attempt):
            tokens = row["audio_token_ids"]
            if not isinstance(tokens, list) or any(type(value) is not int or not 0 <= value < 16384 for value in tokens):
                raise ValueError("audio_token_ids must be integer IDs in [0,16384)")
            seed = int(canonical_hash({"namespace": "waveform-decode", "item": record_key(row),
                                       "base_seed": args.decode_seed})[:16], 16) % (2**31 - 1)
            directory = Path(args.output_dir).resolve() / "wav"
            directory.mkdir(parents=True, exist_ok=True)
            output = directory / f"{record_key(row)}.wav"
            temporary = directory / f".{record_key(row)}.attempt-{attempt}.wav"
            if output.exists():
                raise FileExistsError("uncommitted WAV exists; reconcile its provenance before decoding again")
            decoder.decode(tokens, temporary, seed=seed)
            info = wave_information(temporary)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, output)
            return {**info, "wav_path": str(output), "output_audio": str(output),
                    "decode_seed": seed, "audio_token_count": len(tokens)}
    elif args.stage == "asr":
        recognizer = FixedWhisperASR(args.model_path, device=args.device, asset_lock=args.asset_lock)
        config.update(recognizer.config)

        def operation(row, path, attempt):
            text = recognizer.transcribe(path)
            result = {**wave_information(path), "asr": transcript_measurements(target_text(row), text)}
            if "transcript" in row:
                result["emitted_text_measurement"] = transcript_measurements(target_text(row), str(row["transcript"]))
            return result
    else:
        if not 0 < args.fmin < args.fmax < 8000:
            parser.error("require 0 < fmin < fmax < 8000")
        config.update({"method": "librosa.pyin", "fmin": args.fmin, "fmax": args.fmax,
                       "frame_length": 2048, "hop_length": 160,
                       "amplitude_normalization": False, "pitch_analysis_rate": 16000})

        def operation(row, path, attempt):
            return {**wave_information(path), "acoustics": acoustic_measurements(
                path, reference=target_text(row),
                asr_transcript=row.get("asr", {}).get("transcript_raw"),
                fmin=args.fmin, fmax=args.fmax)}
    with StageStore(args.output_dir, config) as store:
        summary = run_audio_stage(records, stage=args.stage, store=store, operation=operation,
                                  wav_root=args.wav_root, max_attempts=args.max_attempts, limit=args.limit,
                                  deadline_epoch=args.deadline_epoch)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    result = main()
    if result["pending_in_this_manifest"] and result["deadline_reached"]:
        raise SystemExit(75)

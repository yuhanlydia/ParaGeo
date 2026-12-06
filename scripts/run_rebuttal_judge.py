#!/usr/bin/env python
"""Explicit real-audio judging; parsing/aggregation never requires an API key."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from speech_negotiation_kv.rebuttal_audio import StageStore, atomic_json, file_sha256, read_records
from speech_negotiation_kv.rebuttal_judge import (
    BLIND_PROTOCOL, OFFICIAL_BASE_URL, PAIR_PROTOCOL, GeminiRESTTransport,
    NativeStaticScorer, aggregate_store, prepare_blind_jobs, prepare_pair_jobs, run_judge_jobs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pairs", "blind"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--output-dir", required=True)
        p.add_argument("--wav-root", default=".")
        model = p.add_mutually_exclusive_group(required=True)
        model.add_argument("--model-id")
        model.add_argument("--model-env", help="Name of an environment variable containing the actual model ID")
        p.add_argument("--api-key-env", default="GEMINI_API_KEY")
        endpoint = p.add_mutually_exclusive_group()
        endpoint.add_argument("--base-url", default=None)
        endpoint.add_argument("--base-url-env", help="Explicit custom endpoint environment variable")
        p.add_argument("--api-version", default="v1beta")
        p.add_argument("--max-api-calls", type=int, required=True, help="Lifetime total dispatch-attempt cap for this output directory")
        p.add_argument("--max-attempts", type=int, default=3)
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument("--requests-per-minute", type=float, default=30.0)
        p.add_argument("--timeout-seconds", type=float, default=120.0)
        p.add_argument("--max-output-tokens", type=int, default=8192)
        p.add_argument("--max-payload-bytes", type=int, default=18000000)
        p.add_argument("--deadline-epoch", type=float, help="Cooperative UTC Unix deadline; pending work exits 75")
        if name == "pairs":
            p.add_argument("--benchmark-root", required=True)
            p.add_argument("--order-seed", type=int, default=14242424242)
        else:
            p.add_argument("--attributes", required=True, help="Frozen JSON list of {name,definition}, identical for all clips")
    aggregate = sub.add_parser("aggregate")
    aggregate.add_argument("--input-dir", required=True)
    aggregate.add_argument("--bootstrap-repeats", type=int, default=10000)
    aggregate.add_argument("--bootstrap-seed", type=int, default=14242424242)
    args = parser.parse_args()
    if args.command == "aggregate":
        print(json.dumps(aggregate_store(args.input_dir, repeats=args.bootstrap_repeats,
                                        seed=args.bootstrap_seed), indent=2, allow_nan=False))
        return
    if not 1 <= args.max_attempts <= 3:
        parser.error("--max-attempts must be 1..3, including all previous attempts")
    if args.deadline_epoch is not None and not math.isfinite(args.deadline_epoch):
        parser.error("--deadline-epoch must be a finite Unix timestamp")
    model_id = args.model_id or os.environ.get(args.model_env, "")
    api_key = os.environ.get(args.api_key_env, "")
    base_url = (os.environ.get(args.base_url_env, "") if args.base_url_env else args.base_url) or OFFICIAL_BASE_URL
    if args.base_url_env and not os.environ.get(args.base_url_env):
        parser.error("the configured base URL environment variable is empty")
    if not model_id or not api_key:
        parser.error("model ID and API credential must be present; nothing was sent")
    transport = GeminiRESTTransport(api_key=api_key, model_id=model_id, base_url=base_url,
                                   api_version=args.api_version, timeout_s=args.timeout_seconds,
                                   max_output_tokens=args.max_output_tokens, max_payload_bytes=args.max_payload_bytes)
    rows = read_records(args.manifest)
    provenance = {"transport": transport.provenance, "max_attempts": args.max_attempts,
                  "max_api_calls": args.max_api_calls, "requests_per_minute": args.requests_per_minute,
                  "concurrency": args.concurrency, "source_manifest": str(Path(args.manifest).resolve()),
                  "script_sha256": file_sha256(__file__),
                  "module_sha256": file_sha256(Path(__file__).resolve().parents[1] /
                                                "src/speech_negotiation_kv/rebuttal_judge.py")}
    scorer = None
    if args.command == "pairs":
        scorer = NativeStaticScorer(args.benchmark_root)
        provenance.update({"protocol": PAIR_PROTOCOL, "native": scorer.provenance, "order_seed": args.order_seed})
        jobs = prepare_pair_jobs(rows, scorer, seed=args.order_seed, wav_root=args.wav_root)
    else:
        attributes = json.loads(Path(args.attributes).read_text(encoding="utf-8"))
        provenance.update({"protocol": BLIND_PROTOCOL, "attributes_sha256": file_sha256(args.attributes),
                           "attributes": attributes})
        jobs = prepare_blind_jobs(rows, attributes, wav_root=args.wav_root)
    with StageStore(args.output_dir, provenance) as store:
        progress = run_judge_jobs(jobs, store=store, transport=transport,
                                 parse_native=scorer.parse if scorer else None, concurrency=args.concurrency,
                                 max_calls=args.max_api_calls, requests_per_minute=args.requests_per_minute,
                                 max_attempts=args.max_attempts, deadline_epoch=args.deadline_epoch)
        atomic_json(store.root / "run_status.json", progress, replace=True)
        aggregate_store(store.root)
    print(json.dumps(progress, indent=2, allow_nan=False))
    if progress["pending_logical_jobs"]:
        # Includes a long provider Retry-After: resume consults the durable
        # not-before timestamp without sending another request prematurely.
        raise SystemExit(75)


if __name__ == "__main__":
    main()

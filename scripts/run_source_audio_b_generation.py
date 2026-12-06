"""Generate the bounded source-audio-prefill B panel; source delivery, unexecuted.

Only the frozen source-audio positions receive the frozen PG delta before RoPE.
N is an exact zero-strength observation path. Every decode step is a no-op for
new injection. The source transcript is evaluation metadata, never model input.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.audio_conditioned_b import assert_audio_input
from speech_negotiation_kv.rebuttal_identity import (
    atomic_write_json, atomic_write_jsonl, canonical_hash, file_sha256,
    model_failure_reason, output_lock, seal_record, verify_record, verify_backend_configuration,
)

SCALES = {"N": 0.0, "PG_plus": 0.5, "PG_minus": -0.5}
SCOPE = "source_audio_prefill_only_pre_rope"


def validate_panel(prep, lock):
    rows, config = prep["items"], prep["config"]["model"]
    if prep.get("phase") != "source_audio_prefill_exploratory":
        raise ValueError("Only the frozen exploratory source-audio panel is allowed")
    if len(rows) not in (3, 9, 12, 36) or len(rows) != prep["planned_outputs"]:
        raise ValueError("Expected 1 or 4 sources, 1 or 3 repeats, and exactly three arms")
    if len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate planned item identity")
    if prep.get("alpha", 0.5) != 0.5 or lock["arithmetic"] != "int4_weights_fp32_reference":
        raise ValueError("Frozen alpha/arithmetic changed")
    if config.get("temperature") != 0.2 or config.get("top_p") != 0.8 or config.get("quantization") != "int4":
        raise ValueError("Frozen sampling or quantization changed")
    groups = {}
    for row in rows:
        if row["arm"] not in SCALES:
            raise ValueError("Only N, PG_plus and PG_minus are allowed")
        assert_audio_input(row["prompt"], row["prompt_token_ids"], row["input_audio_token_ids"])
        groups.setdefault(row["pair_id"], []).append(row)
    paired = ("seed", "decode_seed", "content_id", "repeat", "prompt", "prompt_token_ids",
              "input_audio_token_ids", "source_wav_path", "source_audio_sha256", "target_text")
    for group in groups.values():
        if len(group) != 3 or {r["arm"] for r in group} != set(SCALES):
            raise ValueError("Incomplete or duplicate three-arm pair")
        if any(any(row[k] != group[0][k] for k in paired) for row in group):
            raise ValueError("Three arms must share source, prompt, reference and paired seeds")
    sources, repeats = {r["content_id"] for r in rows}, {r["repeat"] for r in rows}
    if len({(g[0]["content_id"], g[0]["repeat"]) for g in groups.values()}) != len(groups):
        raise ValueError("Repeated source/seed grid cell under different pair identities")
    if len(sources) not in (1, 4) or repeats not in ({1}, {1, 2, 3}) or len(groups) != len(sources) * len(repeats):
        raise ValueError("The fixed source/repeat grid is incomplete")


def checked_existing(record, row, runtime_hash):
    verify_record(record)
    if record.get("runtime_lock_sha256") != runtime_hash or any(record.get(k) != v for k, v in row.items()):
        raise ValueError("Existing record has a different frozen identity")
    if record.get("status") not in ("complete", "generation_failed"):
        raise ValueError("Nonterminal generation record")
    if record.get("intervention_scope") != SCOPE or record.get("intervention_scale") != SCALES[row["arm"]]:
        raise ValueError("Existing record used a different intervention")


def stop_trace(raw, audio, max_new_tokens, eos, parser_stops):
    eos_ids = eos if isinstance(eos, list) else [] if eos is None else [eos]
    indices = [i for i, token in enumerate(raw) if token in parser_stops]
    return {"raw_length": len(raw), "audio_length": len(audio), "hit_token_limit": len(raw) >= max_new_tokens,
            "native_eos_ids": eos_ids, "last_token_is_native_eos": bool(raw and raw[-1] in eos_ids),
            "first_parser_stop_index": indices[0] if indices else None, "raw_tail": raw[-16:]}


def export_records(root, rows, records, runtime_hash, *, complete=False):
    manifest = root / "generation/records.jsonl"
    atomic_write_jsonl(manifest, [records[r["item_id"]] for r in rows if r["item_id"] in records])
    if complete:
        if set(records) != {r["item_id"] for r in rows}:
            raise ValueError("Cannot complete an incomplete panel")
        atomic_write_json(root / "generation/complete.json", {"count": len(rows),
            "manifest_sha256": file_sha256(manifest), "runtime_lock_sha256": runtime_hash,
            "intervention_scope": SCOPE, "scope": "exploratory development; all failures retained"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args(argv).root.resolve()
    from source_audio_b_runtime import validate_runtime
    with output_lock(root / "generation.owner.lock"):
        prep, lock, runtime_hash = validate_runtime(root)
        validate_panel(prep, lock)
        rows, records = prep["items"], {}
        for row in rows:
            path = root / "generation" / canonical_hash(row["item_id"]) / "record.json"
            if path.exists():
                record = json.loads(path.read_text())
                checked_existing(record, row, runtime_hash)
                records[row["item_id"]] = record
            elif (path.parent / "attempt.json").exists():
                raise RuntimeError("Interrupted attempt requires reconciliation: " + row["item_id"])
        if len(records) == len(rows):
            export_records(root, rows, records, runtime_hash, complete=True)
            return
        if time.time() >= prep["deadline"]:
            raise RuntimeError("Inherited deadline reached before model load")
        from source_audio_b_runtime import validate_environment
        validate_environment(lock, "glm")
        import numpy as np
        import torch
        import run_rebuttal_gpu as gpu
        from run_audio_conditioned_b_generation import configure_arithmetic
        from speech_negotiation_kv.source_audio_kv import SourceAudioPrefillSteerer
        torch.set_num_threads(4)
        backend = gpu.make_backend(prep["config"])
        verify_backend_configuration(backend, prep["config"]["model"])
        backend._ensure_loaded()
        model = backend.model
        configure_arithmetic(model, lock["arithmetic"])
        if model.training:
            raise RuntimeError("Generation model must be in eval mode")
        cfg = model.config
        params = dict(num_attention_heads=cfg.num_attention_heads, kv_channels=cfg.kv_channels,
                      multi_query_group_num=cfg.multi_query_group_num)
        with np.load(root / "directions.npz", allow_pickle=False) as axes:
            direction = axes["PG"].copy()
        for row in rows:
            if row["item_id"] in records:
                continue
            if time.time() >= prep["deadline"]:
                raise RuntimeError("Inherited deadline reached")
            folder = root / "generation" / canonical_hash(row["item_id"])
            if (folder / "attempt.json").exists():
                raise RuntimeError("Interrupted attempt requires reconciliation: " + row["item_id"])
            actual_ids = backend.tokenizer([row["prompt"]], return_tensors=None)["input_ids"][0]
            if actual_ids != row["prompt_token_ids"]:
                raise ValueError("Actual tokenizer differs from the frozen input")
            assert_audio_input(row["prompt"], actual_ids, row["input_audio_token_ids"])
            guard = SourceAudioPrefillSteerer(model, layer_indices=prep["axes_metadata"]["layers"],
                direction=direction, prompt_token_ids=actual_ids, input_audio_token_ids=row["input_audio_token_ids"],
                audio_offset=backend.audio_offset, audio_vocab_size=backend.audio_vocab_size,
                scale=SCALES[row["arm"]], layout="batch_sequence_width", **params)
            atomic_write_json(folder / "attempt.json", {"item_id": row["item_id"], "seed": row["seed"],
                "runtime_lock_sha256": runtime_hash, "started_epoch": time.time(), "intervention_scope": SCOPE})
            payload, reason = dict(transcript=None, raw_token_ids=[], audio_token_ids=[]), None
            try:
                with guard:
                    output = backend.generate(row["prompt"], seed=row["seed"])
                payload = dict(transcript=output.transcript, raw_token_ids=output.raw_token_ids,
                               audio_token_ids=output.audio_token_ids)
                if not output.audio_token_ids:
                    reason = "empty_audio_tokens"
            except Exception as exc:
                reason = model_failure_reason(exc)
                if reason is None:
                    atomic_write_json(folder / "infrastructure_failure.json", {"type": type(exc).__name__,
                        "message": str(exc), "time": time.time(), "audit": guard.audit(require_complete=False)})
                    raise
            audit = guard.audit(require_complete=reason is None)
            record = seal_record({**row, **payload, "runtime_lock_sha256": runtime_hash,
                "status": "generation_failed" if reason else "complete", "failure_reason": reason,
                "intervention_scope": SCOPE, "intervention_scale": SCALES[row["arm"]],
                "source_audio_intervention": audit, "injection_trace": audit["trace"],
                "clean_initial_cache": audit["prefill_forwards"] == 1,
                "generation_forward_calls": audit["forward_calls"], "actual_prompt_token_ids_sha256": canonical_hash(actual_ids),
                "completed_epoch": time.time(), "stop_trace": stop_trace(payload["raw_token_ids"],
                    payload["audio_token_ids"], backend.max_new_tokens, model.generation_config.eos_token_id, backend.stop_token_ids)})
            atomic_write_json(folder / "record.json", record)
            records[row["item_id"]] = record
            export_records(root, rows, records, runtime_hash)
            print(row["item_id"], record["status"], len(payload["audio_token_ids"]), flush=True)
        if validate_runtime(root)[2] != runtime_hash:
            raise ValueError("Runtime changed during generation")
        export_records(root, rows, records, runtime_hash, complete=True)


if __name__ == "__main__":
    main()

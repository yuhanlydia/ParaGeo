"""Generate the one frozen 20 x 2 x 9 multi-attribute audio-input B panel.

Each target uses its own A mean vector with positive alpha=0.5. Its fixed
layer/K/V-norm-matched Random vector is reused across all new sources. N is an
exact zero-strength observation. Only source audio-code positions receive a
direct pre-RoPE delta once. Reference transcripts are evaluation metadata only.
Authored source delivery: native tests and GPU execution remain required.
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

SCOPE = "source_audio_prefill_only_pre_rope"
PHASE = "attribute_audio_generation_confirmation"


def validate_panel(prep, lock):
    # The freeze and the runner share one full-grid/identity validator.
    from attribute_audio_b_runtime import validate_panel as frozen_panel
    frozen_panel(prep, lock)


def expected_scale(row):
    return 0.0 if row["arm"] == "N" else 0.5


def checked_intervention_audit(audit, row):
    """Reject a silent no-effect hook or repeated direct decode intervention."""
    if not audit.get("complete") or audit.get("scale") != expected_scale(row):
        raise ValueError("Intervention audit is incomplete or uses another scale")
    if audit.get("prefill_forwards") != 1 or not audit.get("decode_outputs_identical"):
        raise ValueError("Source intervention must occur once before unmodified decode hooks")
    if not audit.get("q_unchanged") or not audit.get("non_audio_positions_unchanged"):
        raise ValueError("The direct intervention changed Q or a non-audio position")
    if row["arm"] == "N":
        if audit.get("zero_strength_exact_noop") is not True:
            raise ValueError("Zero intervention must be an exact object-identity no-op")
    else:
        observed = sum(float(t.get("k_delta_norm", 0.0)) + float(t.get("v_delta_norm", 0.0))
                       for t in audit.get("trace", []) if t.get("phase") == "prefill")
        if not observed > 0.0:
            raise ValueError("The nonzero frozen direction had no measured source K/V effect")


def checked_existing(record, row, runtime_hash):
    verify_record(record)
    if record.get("runtime_lock_sha256") != runtime_hash or any(record.get(k) != v for k, v in row.items()):
        raise ValueError("Existing record has a different frozen identity")
    if record.get("status") not in ("complete", "generation_failed"):
        raise ValueError("Nonterminal generation record")
    if record.get("intervention_scope") != SCOPE or record.get("intervention_scale") != expected_scale(row):
        raise ValueError("Existing record used a different intervention")
    if record["status"] == "complete":
        checked_intervention_audit(record.get("source_audio_intervention", {}), row)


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
            "intervention_scope": SCOPE, "scope": "fixed multi-attribute generation confirmation; all failures retained"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args(argv).root.resolve()
    from attribute_audio_b_runtime import validate_runtime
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
        from attribute_audio_b_runtime import validate_environment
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
            directions = {key: axes[key].copy() for key in axes.files}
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
                direction=directions[row["direction_key"] or "PG__slow_pace"],
                prompt_token_ids=actual_ids, input_audio_token_ids=row["input_audio_token_ids"],
                audio_offset=backend.audio_offset, audio_vocab_size=backend.audio_vocab_size,
                scale=expected_scale(row), layout="batch_sequence_width", **params)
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
            if reason is None:
                try:
                    checked_intervention_audit(audit, row)
                except Exception as exc:
                    atomic_write_json(folder / "infrastructure_failure.json", {"type": type(exc).__name__,
                        "message": str(exc), "time": time.time(), "audit": audit})
                    raise
            record = seal_record({**row, **payload, "runtime_lock_sha256": runtime_hash,
                "status": "generation_failed" if reason else "complete", "failure_reason": reason,
                "intervention_scope": SCOPE, "intervention_scale": expected_scale(row),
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

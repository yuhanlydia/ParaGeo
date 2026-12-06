"""Prepare 3 outputs by default: one existing ordinary source, N and PG +/-.

This is a new exploratory child experiment. Reuse the A-derived frozen PG axis
and the already encoded development WAV; no new fit, recording, or target text
is supplied to the generation model. Native execution only.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import shutil
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.audio_conditioned_b import audio_repeat_prompt, assert_audio_input
from speech_negotiation_kv.rebuttal_identity import atomic_write_json, file_sha256, output_lock
from source_audio_b_runtime import (
    LAYERS, PHASE, SCHEMA, SCOPE, bind_assets, bind_file,
    historical_development, validate_runtime,
)


def build_items(prior, source_count=1, repeats=1):
    if source_count not in (1, 4) or repeats not in (1, 3):
        raise ValueError("Select the first one or four dev sources, with one or three repeats")
    rows = prior["items"]
    if len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate original item identity")
    old, items = {r["item_id"]: r for r in rows}, []
    for i in range(source_count):
        cid = f"audiob:dev:{i:02d}"
        for repeat in range(1, repeats + 1):
            source = old[f"{cid}::r{repeat}::N"]
            if source["arm"] != "N" or source["content_id"] != cid or source["repeat"] != repeat:
                raise ValueError("Original source identity mismatch")
            if source["prompt"] != audio_repeat_prompt(source["input_audio_token_ids"]):
                raise ValueError("Original prompt is not the uniform audio-only repeat task")
            assert_audio_input(source["prompt"], source["prompt_token_ids"], source["input_audio_token_ids"])
            for arm in ("N", "PG_plus", "PG_minus"):
                row = copy.deepcopy(source)
                pair = f"sourceb:{cid}::r{repeat}"
                row.update(item_id=pair + "::" + arm, pair_id=pair, arm=arm,
                           parent_item_id=source["item_id"], parent_pair_id=source["pair_id"],
                           control="uniform audio repetition; source-prefill-only PG; no pitch text")
                items.append(row)
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sources", type=int, choices=(1, 4), default=1)
    parser.add_argument("--repeats", type=int, choices=(1, 3), default=1)
    args = parser.parse_args(argv)
    parent, root = args.development.resolve(), args.output.resolve()
    if root == parent or parent in root.parents:
        raise ValueError("Use a separate child run directory; leave the historical run untouched")
    root.mkdir(parents=True, exist_ok=True)
    with output_lock(root / "prepare.lock"):
        if any((root / name).exists() for name in ("preparation.json", "runtime_lock.json", "directions.npz")):
            raise FileExistsError("Preparation is immutable; do not overwrite or reset an attempt")
        prior, plock, native, historical, files = historical_development(parent)
        if time.time() >= prior["deadline"]:
            raise RuntimeError("Inherited effective deadline reached (reserve already deducted)")
        if plock["arithmetic"] != "int4_weights_fp32_reference":
            raise ValueError("Reuse the already qualified FP32-reference arithmetic")
        if prior["axes_metadata"]["layers"] != LAYERS:
            raise ValueError("Unexpected original A-derived direction layer order")
        from run_source_audio_b_generation import validate_panel
        prep = dict(schema="source_audio_b_preparation_v1", phase=PHASE, template="repeat_v1",
                    intervention_scope=SCOPE, alpha=0.5, source_count=args.sources, repeats=args.repeats,
                    config=copy.deepcopy(prior["config"]), axes_metadata=copy.deepcopy(prior["axes_metadata"]),
                    axes_source_sha256=file_sha256(parent / "directions.npz"),
                    deadline=prior["deadline"], reserve_seconds_already_deducted=21600,
                    items=build_items(prior, args.sources, args.repeats),
                    selection="fixed first development source(s); original paired seeds; no outcome selection",
                    interpretation="exploratory within-source response; no superiority or generalization claim",
                    created_epoch=time.time())
        prep["planned_outputs"] = len(prep["items"])
        validate_panel(prep, plock)
        import numpy as np
        with np.load(parent / "directions.npz", allow_pickle=False) as axes:
            direction = axes["PG"]
            if direction.size != len(LAYERS) * 2 * 256 or not np.isfinite(direction).all() or not np.any(direction):
                raise ValueError("Invalid frozen PG axis")
        bind_assets(prior, plock, historical, files)
        for row in prep["items"]:
            bind_file(files, row["source_wav_path"], row["source_audio_sha256"])
        shutil.copyfile(parent / "directions.npz", root / "directions.npz")
        atomic_write_json(root / "preparation.json", prep)
        for name in ("preparation.json", "directions.npz"):
            bind_file(files, root / name)
        for directory in (PROJECT / "src", PROJECT / "scripts"):
            for path in sorted(directory.rglob("*.py")):
                bind_file(files, path)
        for path in sorted((PROJECT / "tests").glob("test_source_audio*.py")):
            bind_file(files, path)
        bind_file(files, PROJECT / "rounds/20261205_source_audio_b/PLAN.md")
        lock = dict(schema=SCHEMA, intervention_scope=SCOPE, development_root=str(parent),
                    development_runtime_sha256=file_sha256(parent / "runtime_lock.json"),
                    arithmetic=plock["arithmetic"], evaluation=copy.deepcopy(plock["evaluation"]),
                    inherited_admission=copy.deepcopy(native["admission"]),
                    environments=copy.deepcopy(native["environments"]), owner=copy.deepcopy(native["owner"]),
                    deadline=prep["deadline"], files=files, created_epoch=time.time(),
                    historical_source_policy="old code is provenance; child code frozen separately")
        atomic_write_json(root / "runtime_lock.json", lock)
        validate_runtime(root)
        print("PREPARED", len(prep["items"]), "source-only exploratory outputs", flush=True)


if __name__ == "__main__":
    main()

"""Freeze five-lambda B1 probability-only intervention without regenerating audio.

CPU preflight and train-only direction construction. The original 2026-12-04
B1 selection, reference/Random axes, and 360-score archive remain read-only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT/"src"),str(PROJECT/"scripts")]
from speech_negotiation_kv.rebuttal_geometry import load_feature_bank, normalized_text
from speech_negotiation_kv.lambda_b1 import construct_axes, recover_raw_means, CONDITIONS, LAMBDA_VALUES
from speech_negotiation_kv.rebuttal_identity import file_sha256, atomic_write_json


def fixed_paths(a_run: Path, b1_root: Path):
    return {
        "a_train_records": a_run/"train/records.jsonl",
        "a_train_memory": a_run/"train/memory.npz",
        "a_frozen_contrasts": a_run/"frozen/ab_contrasts.npz",
        "b1_selection": b1_root/"selection.json",
        "b1_prep": b1_root/"preparation.json",
        "b1_runtime_lock": b1_root/"runtime_lock.json",
        "b1_directions": b1_root/"directions.npz",
        "b1_score_records": b1_root/"scores/records.jsonl",
        "b1_score_summary": b1_root/"scores/summary.json",
        "b1_generation_records": b1_root/"generation/records.jsonl",
        "b1_decoded_records": b1_root/"decoded/records.jsonl",
        "b1_asr_records": b1_root/"asr/records.jsonl",
        "b1_acoustics_records": b1_root/"acoustics/records.jsonl",
    }


def source_paths():
    scripts = ("prepare_lambda_b1.py","score_lambda_b1.py","run_rebuttal_gpu.py",
               "run_b_confirmation_generation.py")
    core = ("lambda_b1.py","rebuttal_geometry.py","ab_b2.py",
            "kv_hooks.py","glm_voice.py","ab_protocol.py")
    return [PROJECT/"scripts"/s for s in scripts] + [
        PROJECT/"src/speech_negotiation_kv"/s for s in core]


def checked_selection(paths):
    selection=json.loads(paths["b1_selection"].read_text())
    prep=json.loads(paths["b1_prep"].read_text())
    lock=json.loads(paths["b1_runtime_lock"].read_text())
    previous=json.loads(paths["b1_score_summary"].read_text())
    if (selection.get("candidate_count") != 48 or
        selection.get("eligible_count") != 20 or
        len(selection.get("items",[])) != 20 or
        len({r["content_id"] for r in selection["items"]}) != 20):
        raise ValueError("Original 48-to-20 B1 selection is missing or altered")
    if selection.get("runtime_lock_sha256") != file_sha256(paths["b1_runtime_lock"]):
        raise ValueError("B1 frozen eligibility not bound to the original runtime")
    for stage in ("generation","decoded","asr","acoustics"):
        if file_sha256(paths["b1_"+stage+"_records"]) != selection["source_hashes"][stage]:
            raise ValueError("Original B1 source stage changed: "+stage)
    if (prep.get("directions_sha256") != file_sha256(paths["b1_directions"]) or
        lock.get("deadline") != prep.get("deadline")):
        raise ValueError("Frozen B1 direction/runtime identity mismatch")
    if (previous.get("complete") is not True or
        previous.get("eligible_sentences") != 20 or
        previous.get("observed_scores") != 360 or
        previous.get("planned_scores") != 360 or
        previous.get("selection_sha256") != file_sha256(paths["b1_selection"]) or
        previous.get("records_sha256") != file_sha256(paths["b1_score_records"])):
        raise ValueError("Original complete 360-score B1 evidence is unverified")
    if previous["methods"]["PG"]["both_signs_correct"] != 20:
        raise ValueError("Original B1 PG result identity inconsistent")
    metadata=prep["axes_metadata"]
    if (metadata["layers"] != [16,20,24,28,32,36] or
        metadata["feature_shape"] != [6,2,256] or
        metadata["actual_ranks"]["PG"] != 16):
        raise ValueError("Original B1 architecture is not the frozen 6-layer K/V setup")
    if len(prep["config"]["model"]["name"]) == 0:
        raise ValueError("Original speech model name missing")
    for row in selection["items"]:
        for arm in ("high","low"):
            raw=row["records"][arm]["raw_token_ids"]
            aud=row["records"][arm]["audio_token_ids"]
            if not raw or not aud or "record_hash" not in row["records"][arm]:
                raise ValueError("B1 high/low complete raw continuation unavailable")
    return selection,prep,lock,previous


def freeze(args):
    a_run,b1_root,out=(p.resolve() for p in (args.a_run,args.b1_root,args.output))
    if out.exists():
        raise FileExistsError("Use a fresh B1 lambda child directory")
    if any(out == p or p in out.parents or out in p.parents for p in (a_run,b1_root)):
        raise ValueError("New B1 child must be outside immutable parent runs")
    if not np.isfinite(args.hours) or not 0 < args.hours <= 24:
        raise ValueError("Prospective GPU follow-up window must be within (0,24] hours")
    paths=fixed_paths(a_run,b1_root)
    files=[*paths.values(),*source_paths()]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    selection,prep,lock,previous=checked_selection(paths)
    train=load_feature_bank(paths["a_train_records"],paths["a_train_memory"])
    with np.load(paths["a_frozen_contrasts"],allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    with np.load(paths["b1_directions"],allow_pickle=False) as data:
        prior={k:data[k] for k in data.files}
    recovered = "raw_mean" not in arrays
    if recovered and args.recover_raw_mean_from_training:
        arrays = recover_raw_means(train, arrays)
    new_texts={normalized_text(row["target_text"]) for row in selection["items"]}
    training_texts={normalized_text(row["target_text"]) for row in train.requests}
    if not new_texts or "" in new_texts or new_texts & training_texts:
        raise ValueError("B1 source-sentence text overlaps training, or text is missing")
    axes,metadata=construct_axes(train,arrays,prior)
    if set(axes) != {"L000","L025","L050","L075","L100","R1","R2","R3"}:
        raise ValueError("Unexpected axes inventory")
    # Allow a separately authorized new GPU window. It is never an extension
    # or rewrite of the historical B1 cumulative budget.
    deadline=time.time()+args.hours*3600
    out.mkdir(parents=True)
    np.savez_compressed(out/"directions_PRIVATE.npz",**axes)
    if recovered:
        np.savez_compressed(out/"recovered_contrasts_PRIVATE.npz", **arrays)
    protocol={
        "schema":"parageo_b1_lambda_grid_exploratory_v1",
        "raw_mean_recovery": {"used": recovered,
            "source": "native training paired differences" if recovered else "original artifact",
            "recovered_sha256": file_sha256(out/"recovered_contrasts_PRIVATE.npz") if recovered else None},
        "created_epoch":time.time(),"deadline_epoch":deadline,
        "budget_origin":"prospective_user_authorized_new_gpu_child",
        "gpu_hours_window":args.hours,
        "a_run":str(a_run),"b1_root":str(b1_root),
        "inputs":{str(p):file_sha256(p) for p in paths.values()},
        "sources":{str(p):file_sha256(p) for p in source_paths()},
        "axes_sha256":file_sha256(out/"directions_PRIVATE.npz"),
        "conditions":list(CONDITIONS),"lambda_values":list(LAMBDA_VALUES),
        "qualified_source_pairs":20,"all_source_candidates":48,
        "planned_scores":20*2*len(CONDITIONS),
        "alpha":0.5,"source_pitch_arms":["high","low"],
        "speech_runtime_config":prep["config"],
        "arithmetic":lock["arithmetic"],
        "layers":metadata["layers"],"feature_shape":metadata["shape"],
        "norm_matching":metadata,"original_b1_summary_sha256":
            file_sha256(paths["b1_score_summary"]),
        "original_pg_odd":previous["methods"]["PG"]["odd"]["mean"],
        "original_random_odd":{k:previous["methods"][k]["odd"]["mean"]
                               for k in ("R1","R2","R3")},
        "test_exposure":"already inspected original B1 eligible 20/48; new exploratory lambda sweep",
        "outcome_selection":False,
        "interpretation":"fixed-trajectory conditional audio-token probability only, not free audio",
        "hardware_policy":"one authorized GPU; no paid services or speech generation",
        "private_raw_tokens_saved_to_git":False,
    }
    atomic_write_json(out/"PROTOCOL.json",protocol)
    atomic_write_json(out/"FREEZE_RECEIPT.json",{
        "protocol_sha256":file_sha256(out/"PROTOCOL.json"),
        "axes_sha256":protocol["axes_sha256"],
        "status":"frozen_not_scored","gpu_used":False})
    print(json.dumps({"status":"frozen_not_scored","lambda_grid":protocol["lambda_values"],
        "planned_scores":protocol["planned_scores"],"b1_sources":20,"gpu_used":False}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a-run",type=Path,required=True)
    p.add_argument("--b1-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--hours",type=float,default=12)
    p.add_argument("--recover-raw-mean-from-training", action="store_true",
                   help="Recover legacy missing raw_mean from verified native training pairs in the new child only")
    freeze(p.parse_args())

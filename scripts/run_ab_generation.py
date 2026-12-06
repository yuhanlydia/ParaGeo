#!/usr/bin/env python
"""Paired text-rendering interventions; prompt-only audio is reused from A."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts'))
import run_rebuttal_gpu as gpu
from speech_negotiation_kv.ab_protocol import REFERENCE, matched_random
from speech_negotiation_kv.glm_voice import normalize_transcript
from speech_negotiation_kv.kv_hooks import FusedQKVSteerer
from speech_negotiation_kv.rebuttal_identity import (
    output_lock, append_jsonl, seal_record, verify_record, verify_protocol,
    file_sha256, canonical_hash, stable_seed, model_failure_reason,
)


def generate(run, split, arm, alpha, limit=None):
    f0=gpu.load_json(run/'F0.json')
    deadline=f0['absolute_deadline']-21600
    cfg=gpu.load_json(run/f'configs/{split}.json')
    fit=gpu.load_json(run/'frozen/ab_contrasts.json')
    artifact=run/'frozen/ab_contrasts.npz'
    if file_sha256(artifact)!=fit['artifact_sha256']:
        raise ValueError('Frozen contrast artifact hash mismatch')
    with np.load(artifact,allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    names=arrays['names'].tolist()
    requests=[r for r in gpu.read_jsonl(run/f'{split}/records.jsonl') if r['attribute']!=REFERENCE]
    if len(requests)!=240:
        raise ValueError('Expected 20 held-out/development sentences times 12 attributes')
    if split=='test':
        selected=gpu.load_json(run/'development/selection.json')
        if not (selected.get('passed') or selected.get('diagnostic_only')) or float(selected['alpha'])!=alpha:
            raise ValueError('Test generation requires the frozen development alpha')
    condition=f'{arm}_{alpha:g}'
    folder=run/'generation'/split/condition
    records=folder/'records.jsonl'
    folder.mkdir(parents=True,exist_ok=True)
    audio=gpu.load_script('run_rebuttal_audio')
    with output_lock(str(folder/'writer.lock')):
        old=gpu.read_jsonl(records,missing_ok=True)
        fingerprint=verify_protocol(folder/'protocol.json',{
            'kind':'ab_paired_generation_v1','f0':f0['protocol_hash'],
            'baseline_records_sha256':file_sha256(run/f'{split}/records.jsonl'),
            'artifact_sha256':fit['artifact_sha256'],'condition':condition,'model':cfg['model'],
            'code_sha256':file_sha256(__file__),
            'math_sha256':file_sha256(PROJECT/'src/speech_negotiation_kv/ab_protocol.py'),
            'prompt':'same GLMVoiceBackend.render_exact as A',
            'decode_pairing':'same raw item/bank/branch identity in separate condition directories',
        },prior_output=bool(old))
        existing={r['branch_id']:r for r in old}
        if len(existing)!=len(old): raise ValueError('Duplicate generated record')
        for row in old:
            verify_record(row)
            if row['config_hash']!=fingerprint: raise ValueError('Changed generation config')
        backend=gpu.make_backend(cfg)
        backend._ensure_loaded()
        decoder=gpu.make_decoder(cfg)
        mc=backend.model.config
        completed_now=0

        def decode():
            return audio.main(['decode','--records',str(records),'--output-dir',str(folder/'decoded'),
                '--glm-repo',cfg['official_glm']['repo_root'],'--decoder',cfg['official_glm']['decoder_path'],
                '--device',cfg['model']['device'],'--deadline-epoch',str(deadline)],decoder=decoder)

        for source in requests:
            key=source['branch_id']
            if key in existing: continue
            gpu.boundary(deadline)
            if limit is not None and completed_now>=limit: break
            index=names.index(source['attribute'])
            direction=arrays['mean' if arm=='random' else arm][index].copy()
            random_seed=stable_seed('ab_random',20261203,key)
            if arm=='random':
                direction=matched_random(direction,tuple(arrays['feature_shape']),random_seed)
            direction_file=folder/'directions'/f'{key}.npy'
            direction_file.parent.mkdir(parents=True,exist_ok=True)
            if direction_file.exists():
                if not np.array_equal(np.load(direction_file,allow_pickle=False),direction):
                    raise ValueError('Saved direction differs from deterministic planned direction')
            else:
                with direction_file.open('xb') as stream: np.save(stream,direction,allow_pickle=False)
            start=folder/'attempts'/f'{key}.json'
            start.parent.mkdir(parents=True,exist_ok=True)
            if start.exists():
                raise RuntimeError(f'Unknown previous generation attempt requires reconciliation: {start}')
            started=time.time()
            with start.open('x') as stream:
                json.dump({'started_epoch':started,'seed':source['seed'],'config_hash':fingerprint},stream)
            try:
                with FusedQKVSteerer(backend.model,layer_indices=arrays['layers'].tolist(),direction=direction,
                     num_attention_heads=int(mc.num_attention_heads),kv_channels=int(mc.kv_channels),
                     multi_query_group_num=int(mc.multi_query_group_num),scale=alpha):
                    result=backend.render_exact(source['target_text'],source['control'],seed=source['seed'])
                tokens=[int(x) for x in result.audio_token_ids]
                raw=[int(x) for x in result.raw_token_ids]
                payload={'transcript':result.transcript,'audio_token_ids':tokens,'raw_token_ids':raw,
                    'matched_semantics':normalize_transcript(result.transcript)==normalize_transcript(source['target_text']),
                    'status':'complete' if tokens else 'generation_failed',
                    'failure_reason':None if tokens else 'empty_audio_tokens',
                    'hit_token_limit':len(raw)>=cfg['model']['max_new_tokens']}
            except Exception as error:
                reason=model_failure_reason(error)
                if reason is None: raise
                payload={'transcript':'','audio_token_ids':[],'raw_token_ids':[], 'matched_semantics':False,
                         'status':'generation_failed','failure_reason':reason,'error':str(error)}
            row={k:source[k] for k in ['branch_id','bank_id','content_id','attribute','dimension','control','target_text','seed']}
            row.update(payload,condition=condition,alpha=alpha,config_hash=fingerprint,
                       direction_path=str(direction_file),direction_sha256=file_sha256(direction_file),
                       direction_norm=float(np.linalg.norm(direction)),random_seed=random_seed if arm=='random' else None,
                       elapsed_s=time.time()-started,attempt_started_epoch=started,completed_epoch=time.time())
            row=seal_record(row)
            append_jsonl(records,row)
            existing[key]=row
            completed_now+=1
            if completed_now%26==0:
                decode()
                print(json.dumps({'split':split,'condition':condition,'completed':len(existing),'requested':240}),flush=True)
        summary=decode()
        if len(existing)==len(requests) and summary['pending_in_this_manifest']==0:
            gpu.receipt(run,f'generation_{split}_{condition}',[records,folder/'decoded/records.jsonl'],summary=summary)
        print(json.dumps({'split':split,'condition':condition,'completed':len(existing),'decode':summary}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--arm',choices=['mean','random','full','svd'],required=True)
    p.add_argument('--alpha',type=float,required=True)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    generate(a.run.resolve(),a.split,a.arm,a.alpha,a.limit)

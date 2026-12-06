#!/usr/bin/env python
"""Immutable cohort exports, development selection and paired acoustic summaries."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from speech_negotiation_kv.ab_protocol import REFERENCE
from speech_negotiation_kv.rebuttal_pipeline import atomic_json, atomic_jsonl, read_jsonl, file_hash


def write_manifest(path, rows):
    if path.exists():
        if read_jsonl(path)!=rows: raise ValueError(f'Immutable manifest changed: {path}')
        return
    atomic_jsonl(path,rows)


def export(run, cohort):
    rows=[]
    if cohort=='banks':
        sources=[(run/f'decoded/{split}/records.jsonl',split,'prompt_only') for split in ['train','dev','test']]
    elif cohort.startswith('dev_'):
        alpha=cohort.split('_',1)[1]
        sources=[(run/f'generation/dev/mean_{alpha}/decoded/records.jsonl','dev',f'mean_{alpha}')]
    elif cohort=='test':
        selected=json.loads((run/'development/selection.json').read_text())
        alpha=f"{selected['alpha']:g}"
        sources=[(run/f'generation/test/{arm}_{alpha}/decoded/records.jsonl','test',arm) for arm in ['mean','random','full','svd']]
    else: raise ValueError(cohort)
    for path,split,arm in sources:
        for row in read_jsonl(path):
            # The underlying decoder identity stays in the record for seed auditing.
            rows.append({**row,'source_decode_audio_id':row.get('audio_id'),
                         'split':split,'arm':arm,'source_decode_manifest':str(path),
                         'source_decode_manifest_sha256':file_hash(path)})
    write_manifest(run/f'inputs/audio_{cohort}.jsonl',rows)
    print(json.dumps({'cohort':cohort,'records':len(rows)}),flush=True)


def select(run, alpha):
    baseline=[r for r in read_jsonl(run/'asr/banks/records.jsonl')
              if r['split']=='dev' and r['attribute']!=REFERENCE]
    candidate=read_jsonl(run/f'asr/dev_{alpha:g}/records.jsonl')
    if len(baseline)!=240 or len(candidate)!=240: raise ValueError('Incomplete development cohort')
    b={r['branch_id']:r for r in baseline}
    if set(b)!={r['branch_id'] for r in candidate}: raise ValueError('Unpaired development requests')
    def valid(r): return r['status']=='complete' and r.get('asr',{}).get('normalized_wer',{}).get('wer') is not None
    common=[(b[r['branch_id']],r) for r in candidate if valid(r) and valid(b[r['branch_id']])]
    delta=float(np.mean([r['asr']['normalized_wer']['wer']-base['asr']['normalized_wer']['wer'] for base,r in common])) if common else None
    baseline_valid=sum(valid(r) for r in baseline)
    candidate_valid=sum(valid(r) for r in candidate)
    passed=len(common)>=228 and candidate_valid>=baseline_valid and delta is not None and delta<=.02
    result={'alpha':alpha,'passed':bool(passed),'common_valid':len(common),'planned':240,
            'baseline_valid':baseline_valid,'candidate_valid':candidate_valid,'paired_mean_wer_delta':delta,
            'rule':'first alpha in [0.5,0.25] with >=95% common valid pairs, no validity loss and mean normalized WAV WER delta <=0.02',
            'selection_uses':'development WAV WER and validity only; naturalness and target style not validated',
            'inputs':{f'asr/{c}/records.jsonl':file_hash(run/f'asr/{c}/records.jsonl') for c in ['banks',f'dev_{alpha:g}']}}
    destination=run/f'development/selection_{alpha:g}.json'
    if alpha == .25 and not passed:
        first=json.loads((run/'development/selection_0.5.json').read_text())
        if first['passed']: raise ValueError('Do not tune further after first passing alpha')
        result['diagnostic_only']=True
        result['reason']='both prespecified strengths failed content gate; run weaker strength as failure-inclusive diagnostic'
    if destination.exists() and json.loads(destination.read_text())!=result: raise ValueError('Changed selection inputs')
    atomic_json(destination,result)
    if passed or result.get('diagnostic_only'):
        path=run/'development/selection.json'
        if path.exists() and json.loads(path.read_text())!=result: raise ValueError('Alpha already frozen')
        atomic_json(path,result)
    print(json.dumps(result),flush=True)
    return passed


def mean_ci(values, seed=20261203):
    finite=np.asarray([v for v in values if v is not None and np.isfinite(v)],dtype=float)
    if not len(finite): return {'mean':None,'ci95':None,'contents':0}
    rng=np.random.default_rng(seed)
    samples=finite[rng.integers(len(finite),size=(10000,len(finite)))].mean(axis=1)
    return {'mean':float(finite.mean()),'ci95':np.quantile(samples,[.025,.975]).tolist(),'contents':len(finite)}


def summarize(run):
    rows=read_jsonl(run/'acoustics/all/records.jsonl')
    test=[r for r in rows if r['split']=='test' and r['attribute']!=REFERENCE]
    base={r['branch_id']:r for r in test if r['arm']=='prompt_only'}
    metrics={
        'normalized_wer':lambda r:r.get('asr',{}).get('normalized_wer',{}).get('wer'),
        'duration_s':lambda r:r.get('acoustics',{}).get('duration_s'),
        'f0_hz_median':lambda r:r.get('acoustics',{}).get('f0_hz_median'),
        'rms_dbfs':lambda r:r.get('acoustics',{}).get('rms_dbfs'),
        'asr_words_per_total_second':lambda r:r.get('acoustics',{}).get('asr_words_per_total_second'),
        'voiced_frame_fraction':lambda r:r.get('acoustics',{}).get('voiced_frame_fraction'),
    }
    result={}
    for arm in ['prompt_only','mean','random','full','svd']:
        group=[r for r in test if r['arm']==arm]
        if len(group)!=240: raise ValueError(f'{arm}: expected 240 rows, got {len(group)}')
        summary={'planned':240,'measured':sum(r['status']=='complete' for r in group),'metrics':{},'by_attribute':{}}
        for name,fn in metrics.items():
            cluster,delta={},{}
            for r in group:
                if r['status']!='complete': continue
                value=fn(r)
                if value is None or not np.isfinite(value): continue
                cluster.setdefault(r['content_id'],[]).append(value)
                b=base[r['branch_id']]
                ref=fn(b)
                if b['status']=='complete' and ref is not None and np.isfinite(ref):
                    delta.setdefault(r['content_id'],[]).append(value-ref)
            summary['metrics'][name]={'absolute':mean_ci([np.mean(x) for x in cluster.values()]),
                                    'paired_delta_vs_prompt':mean_ci([np.mean(x) for x in delta.values()]),
                                    'defined_items':sum(map(len,cluster.values())),
                                    'paired_items':sum(map(len,delta.values()))}
        # Attribute-specific acoustics preserve sign: pooling high/low would cancel.
        for attr in sorted({r['attribute'] for r in group}):
            summary['by_attribute'][attr]={}
            subset=[r for r in group if r['attribute']==attr]
            for name,fn in metrics.items():
                vals=[fn(r) for r in subset if r['status']=='complete']
                diffs=[]
                for r in subset:
                    b=base[r['branch_id']]
                    if r['status']=='complete' and b['status']=='complete' and fn(r) is not None and fn(b) is not None:
                        diffs.append(fn(r)-fn(b))
                summary['by_attribute'][attr][name]={'absolute':mean_ci(vals),'paired_delta_vs_prompt':mean_ci(diffs)}
        result[arm]=summary
    atomic_json(run/'reports/audio_summary.json',{'methods':result,'source_sha256':file_hash(run/'acoustics/all/records.jsonl'),
        'interpretation':'objective content/acoustic diagnostics only; no naturalness or emotion success inferred',
        'unit':'source sentence; methods compared on paired valid outputs; all failures retained'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['export','select','merge','summarize'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--cohort')
    p.add_argument('--alpha',type=float)
    a=p.parse_args(); run=a.run.resolve()
    if a.stage=='export': export(run,a.cohort)
    elif a.stage=='select': select(run,a.alpha)
    elif a.stage=='summarize': summarize(run)
    else:
        records=[]
        for path in sorted((run/'asr').glob('*/records.jsonl')):
            records.extend(read_jsonl(path))
        write_manifest(run/'inputs/audio_all_asr.jsonl',records)

"""Frozen eligibility and sentence-level inference for new probability confirmation."""
import math
import statistics
import random


def block_interval(values):
    if not values or any(not math.isfinite(v) for v in values):raise ValueError("Finite nonempty sentence values required")
    rng=random.Random(20261204)
    draws=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(10000))
    def quantile(p):
        k=(len(draws)-1)*p;i=int(k)
        return draws[i]+(k-i)*(draws[min(i+1,len(draws)-1)]-draws[i])
    return {"mean":statistics.mean(values),"ci95":[quantile(.025),quantile(.975)],"blocks":len(values),"unit":"sentence","resamples":10000,"seed":20261204}


CONDITIONS=['zero','PG_plus','PG_minus','R1_plus','R1_minus','R2_plus','R2_minus','R3_plus','R3_minus']
METHODS=['PG','R1','R2','R3']


def eligible_pair(high,low):
    reasons=[]
    if any(any(r['stage_status'].get(s)!='complete' for s in ['generation','decoded','asr','acoustics']) for r in [high,low]):
        return ['incomplete_source_stage']
    if any(r.get('wav_wer')!=0 for r in [high,low]):reasons.append('nonzero_wav_wer')
    if any(r.get('emitted_wer')!=0 for r in [high,low]):reasons.append('nonzero_emitted_text_wer')
    if any(not r.get('acoustic_valid') for r in [high,low]):reasons.append('invalid_acoustics')
    for field in ['praat_hz','pyin_hz']:
        values=[r.get(field) for r in [high,low]]
        if any(not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0 for v in values):
            reasons.append('missing_pitch');continue
        delta=12*math.log2(values[0]/values[1])
        if delta<.5:reasons.append('insufficient_pitch_separation')
        if abs(delta)>=10 and not all(r.get('tracker_resolved') for r in [high,low]):
            reasons.append('unresolved_large_pitch_separation')
    heads=[]
    for row in [high,low]:
        raw=row['raw_token_ids'];indices=[i for i,t in enumerate(raw) if 152353<=t<152353+16384]
        if not indices:raise ValueError('Complete source has no audio tokens')
        if [raw[i]-152353 for i in indices]!=row['audio_token_ids']:raise ValueError('Audio token partition mismatch')
        heads.append(raw[:indices[0]])
    if heads[0]!=heads[1]:reasons.append('different_pre_audio_prefix')
    return sorted(set(reasons))


def summarize_scores(eligible_ids,rows):
    if len(set(eligible_ids))!=len(eligible_ids):raise ValueError('Duplicate eligible sentences')
    expected={(cid,arm,c) for cid in eligible_ids for arm in ['high','low'] for c in CONDITIONS}
    table={}
    for row in rows:
        key=(row['content_id'],row['source_arm'],row['condition'])
        if key in table or key not in expected:raise ValueError('Duplicate or foreign score')
        if not math.isfinite(row['audio_mean']):raise ValueError('Nonfinite score')
        table[key]=row
    if set(table)!=expected:
        return {'complete':False,'planned_scores':len(expected),'observed_scores':len(rows),'statistical_advantage':None}
    details=[]
    for cid in eligible_ids:
        result={'content_id':cid}
        for method in METHODS:
            d={}
            for sign in ['plus','minus']:
                d[sign]=(table[cid,'high',method+'_'+sign]['audio_mean']-table[cid,'high','zero']['audio_mean'])-(table[cid,'low',method+'_'+sign]['audio_mean']-table[cid,'low','zero']['audio_mean'])
            result[method]={**d,'odd':(d['plus']-d['minus'])/2,'even':(d['plus']+d['minus'])/2,'both_signs_correct':d['plus']>0 and d['minus']<0}
        result['PG_minus_mean_Random_odd']=result['PG']['odd']-statistics.mean(result[m]['odd'] for m in METHODS[1:])
        details.append(result)
    enough=len(details)>=12
    primary=block_interval([r['PG_minus_mean_Random_odd'] for r in details]) if details else None
    methods={m:{'both_signs_correct':sum(r[m]['both_signs_correct'] for r in details),'positive_odd':sum(r[m]['odd']>0 for r in details),'odd':block_interval([r[m]['odd'] for r in details]),'mean_even':statistics.mean(r[m]['even'] for r in details)} for m in METHODS} if details else {}
    return {'complete':True,'eligible_sentences':len(details),'planned_scores':len(expected),'observed_scores':len(rows),'primary':primary,'methods':methods,'pairs':details,'statistical_advantage':primary['ci95'][0]>0 if enough else None,'directional_positive_signal':primary['ci95'][0]>0 and methods['PG']['odd']['mean']>0 if enough else None,'interpretation':'Conditional on frozen content/pitch eligibility; sentence-level inference. Not free-generation success.'}

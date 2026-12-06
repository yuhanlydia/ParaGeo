"""Pure contracts for ordinary-tone B confirmation; no model imports."""
import math
import random
import statistics
from .rebuttal_identity import stable_seed

RULES = {
    'normalizer': 'rebuttal_audio.normalize_wer_text: frozen actual-WAV NFKC/casefold/punctuation normalizer; not glm_voice.normalize_transcript',
    'praat': {'pitch_floor':50.,'pitch_ceiling':1000.,'time_step':.01},
    'validity': {'voicing_warning_below':.5,'tracker_disagreement_semitones':6.,'large_pair_separation_semitones':10.,
      'minimum_praat_voiced_frames':10,'resolution_agreement_semitones':1.,'minimum_filtered_frames':10,
      'resolution':'Flagged items: both fixed pYIN probability>=.5 and RMS>=.1*max filters must have >=10 voiced frames and medians within 1 semitone of the unchanged Praat median. Otherwise unresolved. Invalid/missing/out-of-range primary F0 cannot be rescued. Pair |D|>=10 requires both item tracker checks resolved; N-relative flags are secondary and missing N alone never changes J.'},
    'local_review':'Blind transcription of every available WAV with WER>.2, >=2 deleted words, >=1 inserted word, token-limit hit, duration>20s, or unresolved acoustic flag. No reference text is supplied. Keep primary ASR and all disagreements unchanged.',
    'qualification': {'target_logp_abs_tolerance':.0001,'intervention_delta_abs_tolerance':.0001,'zero_hook_abs_tolerance':0.,'repeat_abs_tolerance':0.,'cache_prefix_unchanged':True,'q_unchanged':True},
}

def expand(protocol):
    schema=protocol['schema'];rows=[]
    for sentence in protocol['population']['sentences']:
        for repeat in protocol['design']['repeat_ids']:
            arms=list(protocol['design']['main_arms'])
            if repeat in protocol['design']['prompt_repeat_ids']:arms+=protocol['design']['prompt_arms']
            for arm in arms:
                cid=sentence['content_id'];rows.append({**sentence,'repeat':repeat,'arm':arm,'item_id':f'{cid}::r{repeat}::{arm}',
                    'pair_id':f'{cid}::r{repeat}','seed':stable_seed(schema,'generation',cid,repeat),
                    'decode_seed':stable_seed(schema,'decoder',cid,repeat),
                    'control':protocol['rendering']['prompt_control_styles'].get(arm,protocol['rendering']['common_style'])})
    if len(rows)!=348 or len({r['item_id'] for r in rows})!=348:raise ValueError('Protocol must expand to 348 unique identities')
    return rows

def valid_f0(x):return isinstance(x,(int,float)) and math.isfinite(x) and 50<=x<=1000

def semitones(a,b):
    return 12*math.log2(a/b) if valid_f0(a) and valid_f0(b) else None

def joint(plus,minus,*,exact=False):
    d=semitones(plus.get('praat_hz'),minus.get('praat_hz'))
    for r in [plus,minus]:
        w=r.get('wer')
        if not r.get('stages_complete') or not r.get('acoustic_valid') or not isinstance(w,(int,float)) or not math.isfinite(w) or w>(0 if exact else .2):return False
    if d is None or d<.5:return False
    if abs(d)>=10 and not (plus.get('tracker_resolved') and minus.get('tracker_resolved')):return False
    return True

def percentile(values,q):
    k=(len(values)-1)*q;i=int(k);f=k-i
    return values[i]*(1-f)+values[min(i+1,len(values)-1)]*f

def block_interval(block_values,*,resamples=10000,seed=20261204):
    if len(block_values)!=12 or any(not math.isfinite(x) for x in block_values):raise ValueError('Exactly 12 finite sentence-block means required')
    rng=random.Random(seed);draws=sorted(statistics.mean(rng.choices(block_values,k=12)) for _ in range(resamples))
    return {'mean':statistics.mean(block_values),'ci95':[percentile(draws,.025),percentile(draws,.975)],'unit':'sentence','blocks':12,'resamples':resamples,'seed':seed}

def content_comparison(pg,baseline,ids):
    if len(ids)!=36 or len(set(ids))!=36:raise ValueError('Expected 36 unique sentence/repeat pairs')
    missing=[i for i in ids if any(i not in d or not isinstance(d[i].get('wer'),(int,float)) or not math.isfinite(d[i]['wer']) or not d[i].get('asr_complete') for d in [pg,baseline])]
    if missing:return {'assessable':False,'missing_pairs':missing,'preserved':None}
    groups={}
    for i in ids:groups.setdefault(pg[i]['content_id'],[]).append(pg[i]['wer']-baseline[i]['wer'])
    assert len(groups)==12 and all(len(v)==3 for v in groups.values())
    ci=block_interval([statistics.mean(v) for v in groups.values()]);mean=statistics.mean(pg[i]['wer'] for i in ids)
    errors=sum(pg[i]['wer_counts']['errors'] for i in ids);words=sum(pg[i]['wer_counts']['reference_words'] for i in ids);corpus=errors/words
    return {'assessable':True,'mean_wer':mean,'corpus_wer':corpus,'paired_mean_increase':ci,'preserved':mean<=.05 and corpus<=.05 and ci['ci95'][1]<=.02}

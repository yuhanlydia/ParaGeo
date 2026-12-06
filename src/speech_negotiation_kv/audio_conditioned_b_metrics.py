"""Full-denominator audio-input B endpoints; development results are exploratory."""
from collections import Counter
import math,random,statistics
from .b_confirmation import joint,semitones,percentile,content_comparison

def block_interval(values,resamples=10000,seed=20261204):
    n=len(values)
    if n not in (4,12) or any(not math.isfinite(v) for v in values):raise ValueError('Invalid source blocks')
    rng=random.Random(seed);draws=sorted(statistics.mean(rng.choices(values,k=n)) for _ in range(resamples))
    return dict(mean=statistics.mean(values),ci95=[percentile(draws,.025),percentile(draws,.975)],
                unit='source_sentence',blocks=n,resamples=resamples,seed=seed,exploratory=n==4)

def summarize(items):
    n=len({r['content_id'] for r in items}); total=n*3*9
    if n not in (4,12) or len(items)!=total or len({r['item_id'] for r in items})!=total:
        raise ValueError('Full four- or twelve-source nine-arm panel required')
    lookup={(r['content_id'],r['repeat'],r['arm']):r for r in items}
    sentences=sorted({r['content_id'] for r in items});repeats=sorted({r['repeat'] for r in items})
    if repeats!=[1,2,3]:raise ValueError('Expected repeats 1,2,3')
    required={'N','PG_plus','PG_minus','R1_plus','R1_minus','R2_plus','R2_minus','R3_plus','R3_minus'}
    if any({r['arm'] for r in items if r['content_id']==cid and r['repeat']==rep}!=required for cid in sentences for rep in repeats):raise ValueError('Invalid arm panel')
    methods=['PG','R1','R2','R3'];pairs=[];blocks=[];strict_blocks=[]
    for cid in sentences:
        successes={m:[] for m in methods};strict={m:[] for m in methods}
        for repeat in repeats:
            baseline=lookup[cid,repeat,'N']
            for method in methods:
                plus=lookup[cid,repeat,method+'_plus'];minus=lookup[cid,repeat,method+'_minus']
                success=joint(plus,minus);exact=joint(plus,minus,exact=True)
                successes[method].append(int(success));strict[method].append(int(exact))
                pairs.append(dict(content_id=cid,repeat=repeat,method=method,joint_success=success,
                    exact_wer_zero_joint_success=exact,
                    D_semitones=semitones(plus.get('praat_hz'),minus.get('praat_hz')),
                    plus_vs_N_semitones=semitones(plus.get('praat_hz'),baseline.get('praat_hz')),
                    minus_vs_N_semitones=semitones(minus.get('praat_hz'),baseline.get('praat_hz')),
                    plus_wer=plus.get('wer'),minus_wer=minus.get('wer')))
        blocks.append(dict(content_id=cid,successes={m:sum(v) for m,v in successes.items()},
            paired_gain=statistics.mean(successes['PG'])-statistics.mean(successes['R1']+successes['R2']+successes['R3'])))
        strict_blocks.append(statistics.mean(strict['PG'])-statistics.mean(strict['R1']+strict['R2']+strict['R3']))
    primary=block_interval([b['paired_gain'] for b in blocks]);pg_success=sum(b['successes']['PG'] for b in blocks)
    stable_sentences=sum(b['successes']['PG']>=2 for b in blocks)
    content={}
    ids=[lookup[cid,r,'N']['pair_id'] for cid in sentences for r in repeats]
    baseline={r['pair_id']:r for r in items if r['arm']=='N'}
    for sign in ['plus','minus']:
        content[sign]=content_comparison({r['pair_id']:r for r in items if r['arm']=='PG_'+sign},baseline,ids) if n==12 else {'note':'Development panel; inspect all per-output content errors'}
    continuous={}
    for method in methods:
        values=[r['D_semitones'] for r in pairs if r['method']==method and r['D_semitones'] is not None]
        continuous[method]={'measured_pairs':len(values),'planned_pairs':n*3,
            'signed_mean_semitones':statistics.mean(values) if values else None,
            'absolute_mean_semitones':statistics.mean(abs(v) for v in values) if values else None,
            'joint_successes':sum(r['joint_success'] for r in pairs if r['method']==method),
            'exact_wer_zero_successes':sum(r['exact_wer_zero_joint_success'] for r in pairs if r['method']==method)}
    coverage={stage:dict(Counter(r['stage_status'][stage] for r in items)) for stage in ['generation','decoded','asr','acoustics']}
    incomplete={'missing','unknown','blocked','artifact_blocked'}
    complete=all(not any(status in incomplete for status in counts) and sum(counts.values())==total for counts in coverage.values())
    return {'planned_outputs':total,'evaluation_complete':complete,'coverage':coverage,
        'primary_pg_minus_mean_random':primary,'statistical_advantage':primary['ci95'][0]>0 if complete else None,
        'exact_wer_zero_pg_minus_random':block_interval(strict_blocks),
        'practical_stability':{'pg_successes':pg_success,'planned_pg_pairs':n*3,
            'sentences_with_at_least_two_successes':stable_sentences,
            'achieved':pg_success>=24 and stable_sentences>=9 if complete and n==12 else None},
        'content_preservation':content,'methods':continuous,'sentence_blocks':blocks,'pairs':pairs,
        'note':'All planned failures remain in J denominators. Missing continuous values remain missing. Numeric summaries of an incomplete run are descriptive, not a completed confirmation.'}

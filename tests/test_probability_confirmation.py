import copy
import unittest
from contextlib import contextmanager

@contextmanager
def raises(kind):
    try:
        yield
    except kind:
        return
    raise AssertionError("Expected " + kind.__name__)
from speech_negotiation_kv.probability_confirmation import eligible_pair, summarize_scores


def pair():
    row={'stage_status':{s:'complete' for s in ['generation','decoded','asr','acoustics']},
         'wav_wer':0,'emitted_wer':0,'praat_hz':220.,'pyin_hz':220.,'acoustic_valid':True,
         'tracker_resolved':True,'raw_token_ids':[1,2,152354,151336],'audio_token_ids':[1]}
    low=copy.deepcopy(row);low.update(praat_hz=200.,pyin_hz=200.)
    return row,low


def test_eligibility_content_and_acoustics_before_scores():
    hi,lo=pair();assert eligible_pair(hi,lo)==[]
    hi['wav_wer']=.01;assert 'nonzero_wav_wer' in eligible_pair(hi,lo)
    hi,lo=pair();lo['pyin_hz']=230.;assert 'insufficient_pitch_separation' in eligible_pair(hi,lo)
    hi,lo=pair();lo['raw_token_ids'][0]=3;assert 'different_pre_audio_prefix' in eligible_pair(hi,lo)
    hi,lo=pair();lo['stage_status']['asr']='technical_failed';assert 'incomplete_source_stage' in eligible_pair(hi,lo)
    hi,lo=pair();lo['audio_token_ids']=[2]
    with raises(ValueError):eligible_pair(hi,lo)


def scores(n=12):
    rows=[]
    for i in range(n):
        for arm in ['high','low']:
            for condition in ['zero','PG_plus','PG_minus','R1_plus','R1_minus','R2_plus','R2_minus','R3_plus','R3_minus']:
                value=0.
                if condition.startswith('PG'):value=(1 if arm=='high' else -1)*(1 if condition.endswith('plus') else -1)
                rows.append({'content_id':str(i),'source_arm':arm,'condition':condition,'audio_mean':value})
    return rows


def test_primary_sentence_units_and_missing_not_zero():
    ids=list(map(str,range(12)));rows=scores();s=summarize_scores(ids,rows)
    assert s['primary']['mean']==2 and s['primary']['ci95']==[2,2]
    assert s['primary']['blocks']==12 and s['statistical_advantage'] is True
    assert summarize_scores(ids,rows[:-1])['statistical_advantage'] is None
    assert summarize_scores(['0'],scores(1))['statistical_advantage'] is None
    with raises(ValueError):summarize_scores(ids,rows+[rows[0]])
    changed=copy.deepcopy(rows);changed[0]['content_id']='foreign'
    with raises(ValueError):summarize_scores(ids,changed)

if __name__ == "__main__":
    suite=unittest.TestSuite([unittest.FunctionTestCase(f) for name,f in list(globals().items()) if name.startswith("test_")])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)

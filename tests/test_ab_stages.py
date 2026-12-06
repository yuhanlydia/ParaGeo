import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))


def lines(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def test_generation_pairs_seed_direction_and_resumes(tmp_path,monkeypatch):
    g=module('run_ab_generation')
    names=[f'Family::{i}' for i in range(12)]
    save(tmp_path/'F0.json',{'protocol_hash':'fake','absolute_deadline':9999999999})
    save(tmp_path/'configs/dev.json',{'model':{'max_new_tokens':768,'device':'cuda:0'},
         'official_glm':{'repo_root':'unused','decoder_path':'unused'}})
    artifact=tmp_path/'frozen/ab_contrasts.npz';artifact.parent.mkdir()
    np.savez(artifact,names=names,layers=[0],feature_shape=[1,2,4],mean=np.ones((12,8)))
    save(tmp_path/'frozen/ab_contrasts.json',{'artifact_sha256':g.file_sha256(artifact)})
    requests=[{'branch_id':str(i),'bank_id':'dev','content_id':str(i//12),'attribute':names[i%12],
               'dimension':'Family','control':str(i%12),'target_text':f'sentence {i//12}', 'seed':1000+i}
              for i in range(240)]
    lines(tmp_path/'dev/records.jsonl',requests)
    seen=[];directions=[]
    class Backend:
        model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=1,kv_channels=4,multi_query_group_num=1))
        def _ensure_loaded(self):pass
        def render_exact(self,text,style,seed):
            seen.append((text,style,seed));return SimpleNamespace(transcript=text,audio_token_ids=[1],raw_token_ids=[1])
    class Hook:
        def __init__(self,*args,**kwargs):directions.append(kwargs['direction'])
        def __enter__(self):return self
        def __exit__(self,*args):pass
    monkeypatch.setattr(g,'FusedQKVSteerer',Hook)
    monkeypatch.setattr(g.gpu,'make_backend',lambda cfg:Backend())
    monkeypatch.setattr(g.gpu,'make_decoder',lambda cfg:None)
    monkeypatch.setattr(g.gpu,'load_script',lambda name:SimpleNamespace(main=lambda *args,**kw:{'pending_in_this_manifest':0}))
    g.generate(tmp_path,'dev','random',.5,limit=2)
    g.generate(tmp_path,'dev','random',.5,limit=1)
    assert seen==[(r['target_text'],r['control'],r['seed']) for r in requests[:3]]
    generated=g.gpu.read_jsonl(tmp_path/'generation/dev/random_0.5/records.jsonl')
    assert len(generated)==3
    for i,row in enumerate(generated):
        assert row['branch_id']==requests[i]['branch_id']
        assert 'arm' not in row and 'variant' not in row  # decoder identity matches source
        assert np.allclose(np.linalg.norm(directions[i].reshape(2,4),axis=1),[2,2])
        assert row['direction_sha256']==g.file_sha256(row['direction_path'])


def test_alpha_fallback_and_immutable_selection(tmp_path):
    audio=module('run_ab_audio')
    def rows(wer):
        return [{'branch_id':str(i),'split':'dev','attribute':'Family::a','status':'complete',
                 'asr':{'normalized_wer':{'wer':wer}}} for i in range(240)]
    lines(tmp_path/'asr/banks/records.jsonl',rows(.1))
    lines(tmp_path/'asr/dev_0.5/records.jsonl',rows(.2))
    lines(tmp_path/'asr/dev_0.25/records.jsonl',rows(.11))
    assert not audio.select(tmp_path,.5)
    assert not (tmp_path/'development/selection.json').exists()
    assert audio.select(tmp_path,.25)
    assert audio.select(tmp_path,.25)  # identical resume
    decision=json.loads((tmp_path/'development/selection.json').read_text())
    assert decision['alpha']==.25 and decision['passed']


def test_two_failed_alphas_remain_diagnostic_and_resumable(tmp_path):
    audio=module('run_ab_audio')
    for cohort,wer in [('banks',0),('dev_0.5',.3),('dev_0.25',.2)]:
        lines(tmp_path/f'asr/{cohort}/records.jsonl',[{'branch_id':str(i),'split':'dev','attribute':'Family::a',
              'status':'complete','asr':{'normalized_wer':{'wer':wer}}} for i in range(240)])
    assert not audio.select(tmp_path,.5)
    assert not audio.select(tmp_path,.25)
    assert not audio.select(tmp_path,.25)
    decision=json.loads((tmp_path/'development/selection.json').read_text())
    assert not decision['passed'] and decision['diagnostic_only']


def test_local_judge_keeps_all_planned_cases_and_self_controls():
    judge=module('run_local_ab_judge')
    rows=[]
    for arm in ['prompt_only','mean','random','full','svd']:
        for i in range(240):
            rows.append({'split':'test','arm':arm,'branch_id':str(i),'content_id':str(i//12),
                'attribute':f'family::{i%12}','control':'loudly volume','generation_status':'complete',
                'wav_path':f'/fake/{arm}/{i}.wav','audio_sha256':'fake'})
    rows[-1]['generation_status']='generation_failed'
    jobs=judge.jobs_for(rows)
    assert len(jobs)==3160
    assert len({j['job_id'] for j in jobs})==3160
    assert sum(j['kind']=='self' for j in jobs)==40
    assert sum(not all(c['available'] for c in j['clips']) for j in jobs)==3
    for j in jobs:
        if j['kind']=='pair':
            assert 'loudness is relevant' in j['prompt']
            assert f" {j['arm']} " not in j['prompt']
        if j['kind']=='self':assert j['clips'][0]==j['clips'][1]


def test_geometry_fit_and_evaluate_artifact_round_trip(tmp_path,monkeypatch):
    g=module('run_ab_geometry')
    names=['A::one','A::two','B::three','B::four',g.REFERENCE]
    save(tmp_path/'F0.json',{'catalog':{name:{} for name in names}})
    rng=np.random.default_rng(9)
    style=rng.normal(size=(5,64))
    for split,n in [('train',12),('test',6)]:
        rows=[];memory=[]
        for c in range(n):
            content=rng.normal(size=64)
            for a,name in enumerate(names):
                rows.append({'branch_id':f'{split}-{c}-{a}','content_id':f'{split}-{c}',
                    'attribute':name,'target_text':f'{split} sentence {c}',
                    'matched_semantics':True,'audio_token_ids':[1]})
                memory.append((content+style[a]+rng.normal(scale=.01,size=64)).reshape(1,2,32))
        lines(tmp_path/f'{split}/records.jsonl',rows)
        np.savez(tmp_path/f'{split}/memory.npz',memory=memory,branch_ids=[r['branch_id'] for r in rows],layers=[0])
    original_bootstrap=g.cluster_bootstrap;original_permutation=g.family_permutation
    monkeypatch.setattr(g,'cluster_bootstrap',lambda matrix:original_bootstrap(matrix,repeats=20))
    monkeypatch.setattr(g,'family_permutation',lambda *args:original_permutation(*args,repeats=20))
    g.fit(tmp_path);g.fit(tmp_path)
    g.evaluate(tmp_path)
    summary=json.loads((tmp_path/'geometry/ab_summary.json').read_text())
    assert summary['methods']['parageo_r16']['defined_contrasts']==24
    assert 'pca_r16' in summary['parageo_minus_comparator']
    assert all(c.startswith('test-') for c in summary['test_content_ids'])

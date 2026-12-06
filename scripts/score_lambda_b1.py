"""Exploratory five-lambda B1 replay on original fixed audio-token trajectories.
No new speech generation. Historical B1 source and scores stay read-only.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts')]
from prepare_lambda_b1 import fixed_paths, checked_selection
from speech_negotiation_kv.rebuttal_identity import file_sha256,seal_record,verify_record,atomic_write_json,output_lock
from speech_negotiation_kv.lambda_b1 import CONDITIONS,LAMBDA_KEYS,RANDOM_KEYS,summarize_fixed_probabilities
from run_b_confirmation_generation import configure_arithmetic


def score_identity(root, original):
    """Bind scores to the new protocol and the immutable parent selection."""
    return {"plan_sha256": file_sha256(root / "PROTOCOL.json"),
            "selection_sha256": file_sha256(original / "selection.json")}


def run(root):
    root=Path(root).resolve()
    protocol=json.loads((root/'PROTOCOL.json').read_text())
    freeze=json.loads((root/'FREEZE_RECEIPT.json').read_text())
    if protocol.get('schema')!='parageo_b1_lambda_grid_exploratory_v1':
        raise ValueError('Wrong experiment schema')
    if freeze['protocol_sha256']!=file_sha256(root/'PROTOCOL.json'):
        raise ValueError('Frozen B1 lambda protocol changed')
    if file_sha256(root/'directions_PRIVATE.npz')!=protocol['axes_sha256']:
        raise ValueError('Frozen B1 lambda axes changed')
    for family in ('inputs','sources'):
        for path,digest in protocol[family].items():
            if file_sha256(path)!=digest:raise ValueError('Changed frozen '+family+': '+path)
    if protocol['conditions']!=list(CONDITIONS) or protocol['planned_scores']!=680:
        raise ValueError('Unexpected lambda scoring conditions or denominator')
    if time.time()>=protocol['deadline_epoch']:
        raise RuntimeError('Separate finite GPU budget expired')
    original=Path(protocol['b1_root'])
    selection,prep,lock,prior=checked_selection(fixed_paths(Path(protocol['a_run']),original))
    runtime_hash=file_sha256(original/'runtime_lock.json')
    identity=score_identity(root, original)
    if protocol['arithmetic']!=lock['arithmetic']:
        raise ValueError('Original B1 arithmetic configuration changed')
    plan={'items':selection['items'],'config':prep['config'],
          'axes_path':str(root/'directions_PRIVATE.npz'),
          'axes_metadata':prep['axes_metadata'],'alpha':.5,
          'arms':CONDITIONS,'context_style':'ordinary tone',
          'deadline':protocol['deadline_epoch']}
    (root/'scores').mkdir(exist_ok=False)
    import numpy as np
    import torch
    import run_rebuttal_gpu as gpu
    from speech_negotiation_kv.glm_voice import GLMVoiceBackend
    from speech_negotiation_kv.kv_hooks import FusedQKVSteerer,split_fused_qkv
    torch.set_num_threads(4);backend=gpu.make_backend(plan['config']);backend._ensure_loaded();model=backend.model;configure_arithmetic(model,lock['arithmetic']);tok=backend.tokenizer;mc=model.config
    assert backend.audio_offset==152353
    axes=dict(np.load(plan['axes_path'],allow_pickle=False));device=next(model.parameters()).device
    if set(axes)!={*LAMBDA_KEYS,*RANDOM_KEYS}:raise ValueError('Missing lambda or Random directions')
    class Capture(GLMVoiceBackend):
        def generate(self,prompt,*,seed):return prompt
    class Trace(FusedQKVSteerer):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.trace=[]
        def _hook_for(self,idx):
            parent=super()._hook_for(idx)
            def hook(module,inputs,output):
                changed=parent(module,inputs,output);before=output[0] if isinstance(output,(tuple,list)) else output;after=changed[0] if isinstance(changed,(tuple,list)) else changed
                kw=dict(num_attention_heads=self.num_attention_heads,kv_channels=self.kv_channels,multi_query_group_num=self.multi_query_group_num)
                q,k,v=split_fused_qkv(before,**kw);qa,ka,va=split_fused_qkv(after,**kw)
                assert torch.equal(q,qa), "Q changed"
                self.trace.append(dict(layer=idx,shape=list(before.shape),dtype=str(before.dtype),k_ratio=float((ka.float()-k.float()).norm()/k.float().norm().clamp_min(1e-12)),v_ratio=float((va.float()-v.float()).norm()/v.float().norm().clamp_min(1e-12))))
                return changed
            return hook
    def steerer(method,scale):return Trace(model,layer_indices=plan['axes_metadata']['layers'],direction=axes[method],num_attention_heads=mc.num_attention_heads,kv_channels=mc.kv_channels,multi_query_group_num=mc.multi_query_group_num,scale=scale)
    def forward(ids):
        inputs=torch.tensor([ids],device=device);kwargs=model.prepare_inputs_for_generation(inputs,attention_mask=torch.ones_like(inputs),use_cache=False,is_first_forward=True)
        kwargs['return_last_logit']=False
        return model(**kwargs,return_dict=True).logits[0]
    def score(context,raw,hook=None):
        with hook if hook else nullcontext(),torch.inference_mode():
            logits=forward(context+raw[:-1]);assert logits.shape[0]==len(context)+len(raw)-1
            vals=[]
            for j,target in enumerate(raw):
                vec=logits[len(context)-1+j].float();vals.append(float(vec[target]-torch.logsumexp(vec,dim=-1)))
            del logits
        return vals
    output=root/'scores/records.jsonl';assert not output.exists()
    controls=[]
    with output.open('x') as f:
        for ii,item in enumerate(plan['items']):
            if plan.get('deadline') and time.time()>=plan['deadline']:raise RuntimeError('Deadline reached')
            prompt=Capture().render_exact(item['target_text'],plan['context_style'],seed=0);context=tok([prompt],return_tensors='pt')['input_ids'][0].tolist()
            for arm in ['high','low']:
                raw=item['records'][arm]['raw_token_ids'];audio=[j for j,t in enumerate(raw) if backend.audio_offset<=t<backend.audio_offset+backend.audio_vocab_size]
                assert [raw[j]-backend.audio_offset for j in audio]==item['records'][arm]['audio_token_ids']
                for condition in plan['arms']:
                    hook=None if condition=='zero' else steerer(condition.split('_')[0],plan['alpha']*(1 if condition.endswith('plus') else -1))
                    vals=score(context,raw,hook)
                    if ii==0 and arm=='high' and condition in ['zero','L100_plus']:
                        repeat=score(context,raw,None if condition=='zero' else steerer('L100',plan['alpha']))
                        repeat_error=max(abs(x-y) for x,y in zip(vals,repeat));assert repeat_error<=1e-5
                        zero_error=None
                        if condition=='zero':
                            zv=score(context,raw,steerer('L100',0));zero_error=max(abs(x-y) for x,y in zip(vals,zv));assert zero_error<=1e-5
                        checks=[]
                        for j in [audio[0],audio[len(audio)//2],audio[-1]]:
                            h=None if condition=='zero' else steerer('L100',plan['alpha'])
                            with h if h else nullcontext(),torch.inference_mode():
                                vec=forward(context+raw[:j])[-1].float();lp=float(vec[raw[j]]-torch.logsumexp(vec,dim=-1))
                            checks.append(dict(index=j,full=vals[j],prefix=lp,difference=lp-vals[j]))
                        controls.append(dict(condition=condition,repeat_error=repeat_error,zero_hook_error=zero_error,prefix_checks=checks))
                        (root/'scores/controls.json').write_text(json.dumps(controls,indent=2))
                        assert max(abs(c['difference']) for c in checks)<=1e-4,'Full/prefix numerical disagreement requires investigation'
                    row=seal_record(dict(content_id=item['content_id'],source_arm=arm,condition=condition,prompt=prompt,context_tokens=len(context),source_record_hash=item['records'][arm]['record_hash'],audio_count=len(audio),audio_mean=sum(vals[j] for j in audio)/len(audio),audio_sum=sum(vals[j] for j in audio),full_sum=sum(vals),terminal_log_probability=vals[-1],audio_indices=audio,target_log_probabilities=vals,injection_trace=hook.trace if hook else [],**identity))
                    f.write(json.dumps(row)+'\n');f.flush();print(item['content_id'],arm,condition,row['audio_mean'],flush=True)
    records=[json.loads(line) for line in output.read_text().splitlines()]
    for record in records:verify_record(record)
    summary=summarize_fixed_probabilities(plan['items'],records)
    old_pairs={r['content_id']:r for r in prior['pairs']}
    new_pairs={r['content_id']:r for r in summary['per_sentence']}
    if set(old_pairs)!=set(new_pairs):
        raise ValueError('Original and new B1 source IDs differ')
    drift={}
    for prior_name,new_name in [('PG','L100'),('R1','R1'),('R2','R2'),('R3','R3')]:
        drift[prior_name]=max(abs(float(old_pairs[cid][prior_name]['odd'])-
                                  float(new_pairs[cid]['methods'][new_name]['odd']))
                              for cid in old_pairs)
    summary['original_b1_per_sentence_odd_drift']=drift
    summary['original_b1_numerically_reproduced']=all(v<=1e-4 for v in drift.values())
    summary['original_b1_tolerance_nats_per_audio_token']=1e-4
    summary['complete']=True
    summary['exploratory_old_20_eligible_sentences']=True
    summary.update(candidate_count=48,selection_sha256=file_sha256(original/'selection.json'),
                   records_sha256=file_sha256(output),runtime_lock_sha256=runtime_hash,
                   runner_sha256=file_sha256(__file__),controls=controls,
                   peak_gpu_bytes=int(torch.cuda.max_memory_allocated()))
    from speech_negotiation_kv.rebuttal_identity import atomic_write_json
    public={k:v for k,v in summary.items() if k!='per_sentence'}
    atomic_write_json(root/'scores/SUMMARY_PUBLIC.json',public)
    lines=['# Five-point B1 lambda probability probe','',
           'Exploratory: same 20/48 eligible high/low continuations, identical ordinary-tone prompt and alpha=0.5.',
           'Original three random controls are reused; all per-layer K and V norms match historical PG.',
           'No free speech generation is evaluated.','',
           '| Method | Both signs correct | Mean odd response (nats/audio token) | 95% CI |',
           '|---|---:|---:|---|']
    for key in (*LAMBDA_KEYS,*RANDOM_KEYS):
        m=summary['methods'][key];o=m['odd']
        lines.append(f"| {key} | {m['both_signs_correct']}/20 ({m['both_signs_pct']:.0f}%) | {o['point']:+.6f} | {o['ci95']} |")
    lines+=['','## Paired odd-response contrasts','',
            '| Contrast | Difference | 95% CI | Bonferroni interval |',
            '|---|---:|---|---|']
    for key,c in summary['contrasts'].items():
        lines.append(f"| {key} | {c['point']:+.6f} | {c['ci95']} | {c['ci_bonferroni']} |")
    lines+=['','Historical B1 per-sentence odd drift: '+repr(drift),
            'Historical B1 PG/random numerical replay agrees within 1e-4: '+
            str(summary['original_b1_numerically_reproduced']),
            'The original B1 and source selection were observed before this lambda follow-up.',
            'These conditional probability results do not establish freely generated audio control.']
    (root/'scores/REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if not summary['original_b1_numerically_reproduced']:
        (root/'scores/BASELINE_DRIFT_REQUIRES_REVIEW.txt').write_text(
            'Historical B1 score drift exceeds tolerance; reconcile arithmetic before interpretation.\n')
    atomic_write_json(root/'scores/summary.json',summary)
    atomic_write_json(root/'COMPLETE.json',{'status':'completed_exploratory_lambda_b1',
        'expected_scores':protocol['planned_scores'],'observed_scores':len(records),
        'baseline_reproduced':summary['original_b1_numerically_reproduced'],
        'protocol_sha256':file_sha256(root/'PROTOCOL.json'),
        'records_sha256':file_sha256(output),
        'summary_sha256':file_sha256(root/'scores/summary.json'),
        'gpu_used':True,'finished_epoch':time.time(),
        'private_raw_tokens_kept_off_git':True})
    print('COMPLETE',len(records),'scores',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with output_lock(a.root/'score.owner.lock'):run(a.root.resolve())

if __name__=='__main__':main()

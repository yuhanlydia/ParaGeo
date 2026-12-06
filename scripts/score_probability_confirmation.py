"""All eligible new sequences, frozen PG and three Random axes; no sampling."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts')]
from probability_confirmation_runtime import validate_runtime
from speech_negotiation_kv.rebuttal_identity import file_sha256,seal_record,verify_record,atomic_write_json,output_lock
from speech_negotiation_kv.probability_confirmation import CONDITIONS,summarize_scores
from run_b_confirmation_generation import configure_arithmetic


def run(root):
    prep,lock,runtime_hash=validate_runtime(root)
    selection=json.loads((root/'selection.json').read_text())
    assert selection['runtime_lock_sha256']==runtime_hash
    for stage,digest in selection['source_hashes'].items():assert file_sha256(root/stage/'records.jsonl')==digest
    plan={'items':selection['items'],'config':prep['config'],'axes_path':str(root/'directions.npz'),'axes_metadata':prep['axes_metadata'],'alpha':.5,'arms':CONDITIONS,'context_style':'ordinary tone','deadline':prep['deadline']}
    (root/'scores').mkdir(exist_ok=False)
    import numpy as np
    import torch
    import run_rebuttal_gpu as gpu
    from speech_negotiation_kv.glm_voice import GLMVoiceBackend
    from speech_negotiation_kv.kv_hooks import FusedQKVSteerer,split_fused_qkv
    torch.set_num_threads(4);backend=gpu.make_backend(plan['config']);backend._ensure_loaded();model=backend.model;configure_arithmetic(model,lock['arithmetic']);tok=backend.tokenizer;mc=model.config
    assert backend.audio_offset==152353
    axes=dict(np.load(plan['axes_path'],allow_pickle=False));device=next(model.parameters()).device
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
                    if ii==0 and arm=='high' and condition in ['zero','PG_plus']:
                        repeat=score(context,raw,None if condition=='zero' else steerer('PG',plan['alpha']))
                        repeat_error=max(abs(x-y) for x,y in zip(vals,repeat));assert repeat_error<=1e-5
                        zero_error=None
                        if condition=='zero':
                            zv=score(context,raw,steerer('PG',0));zero_error=max(abs(x-y) for x,y in zip(vals,zv));assert zero_error<=1e-5
                        checks=[]
                        for j in [audio[0],audio[len(audio)//2],audio[-1]]:
                            h=None if condition=='zero' else steerer('PG',plan['alpha'])
                            with h if h else nullcontext(),torch.inference_mode():
                                vec=forward(context+raw[:j])[-1].float();lp=float(vec[raw[j]]-torch.logsumexp(vec,dim=-1))
                            checks.append(dict(index=j,full=vals[j],prefix=lp,difference=lp-vals[j]))
                        controls.append(dict(condition=condition,repeat_error=repeat_error,zero_hook_error=zero_error,prefix_checks=checks))
                        (root/'scores/controls.json').write_text(json.dumps(controls,indent=2))
                        assert max(abs(c['difference']) for c in checks)<=1e-4,'Full/prefix numerical disagreement requires investigation'
                    row=seal_record(dict(content_id=item['content_id'],source_arm=arm,condition=condition,prompt=prompt,context_tokens=len(context),source_record_hash=item['records'][arm]['record_hash'],audio_count=len(audio),audio_mean=sum(vals[j] for j in audio)/len(audio),audio_sum=sum(vals[j] for j in audio),full_sum=sum(vals),terminal_log_probability=vals[-1],audio_indices=audio,target_log_probabilities=vals,injection_trace=hook.trace if hook else [],plan_sha256=file_sha256(root/'selection.json')))
                    f.write(json.dumps(row)+'\n');f.flush();print(item['content_id'],arm,condition,row['audio_mean'],flush=True)
    records=[json.loads(line) for line in output.read_text().splitlines()]
    for record in records:verify_record(record)
    summary=summarize_scores([i['content_id'] for i in plan['items']],records)
    summary.update(candidate_count=48,selection_sha256=file_sha256(root/'selection.json'),records_sha256=file_sha256(output),runtime_lock_sha256=runtime_hash,runner_sha256=file_sha256(__file__),controls=controls,peak_gpu_bytes=torch.cuda.max_memory_allocated())
    atomic_write_json(root/'scores/summary.json',summary)
    print('COMPLETE',len(records),'scores',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with output_lock(a.root/'score.owner.lock'):run(a.root.resolve())

if __name__=='__main__':main()

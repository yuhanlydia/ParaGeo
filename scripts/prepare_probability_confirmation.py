"""Freeze 48 fresh candidates, parent runtime, copied axes and all new source files."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import time
PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts')]
from run_b_confirmation_generation import validate_runtime as validate_parent
from prepare_b_confirmation import decode_record_stream
from speech_negotiation_kv.rebuttal_audio import normalize_wer_text
from speech_negotiation_kv.rebuttal_identity import file_sha256,stable_seed,atomic_write_json,output_lock


def history_audit(roots,excluded,candidates):
    seen={};files=[];errors=[];recoveries=[]
    def add(text,path):
        if isinstance(text,str) and text.strip():seen.setdefault(normalize_wer_text(text),set()).add(str(path))
    def walk(value,path):
        if isinstance(value,dict):
            for k,v in value.items():
                if k in ['target_text','reference_text','exact_text','reference_raw','text'] and isinstance(v,str):add(v,path)
                elif k in ['calibration_sentences','sentences'] and isinstance(v,list):
                    for item in v:
                        if isinstance(item,str):add(item,path)
                        else:walk(item,path)
                elif isinstance(v,dict) or isinstance(v,list) and v and isinstance(v[0],dict):walk(v,path)
        elif isinstance(value,list):
            for item in value:
                if isinstance(item,(dict,list)):walk(item,path)
    paths=set()
    for root in roots:
        assert root.exists()
        for pattern in ['*.json','*.jsonl']:
            paths.update(p for p in root.rglob(pattern) if not p.is_relative_to(excluded))
    for p in sorted(paths):
        try:
            if p.suffix=='.jsonl':
                for number,line in enumerate(p.open(),1):
                    if not line.strip():continue
                    try:values=[json.loads(line)]
                    except json.JSONDecodeError:
                        values=decode_record_stream(line);recoveries.append({'path':str(p),'line':number,'objects':len(values)})
                    for value in values:walk(value,p)
            else:walk(json.loads(p.read_text()),p)
            files.append({'path':str(p),'sha256':file_sha256(p)})
        except (ValueError,OSError) as error:errors.append({'path':str(p),'error':str(error)})
    published=PROJECT/'rounds/20261203_ab/sentences.txt'
    for line in published.read_text().splitlines():add(line,published)
    overlap=[{'content_id':r['content_id'],'text':r['target_text'],'sources':sorted(seen[normalize_wer_text(r['target_text'])])} for r in candidates if normalize_wer_text(r['target_text']) in seen]
    return {'roots':list(map(str,roots)),'files':files,'unique_historical_texts':len(seen),'candidate_count':len(candidates),'overlaps':overlap,'errors':errors,'parser_recoveries':recoveries,'scope':'All historical JSON/JSONL target/reference/text/calibration fields plus original published sentence manifest; excludes only the new run root.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--history',type=Path,action='append',required=True);a=p.parse_args()
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    with output_lock(root/'prepare.lock'):
        if (root/'preparation.json').exists():raise RuntimeError('Immutable preparation exists')
        parent=a.parent.resolve();prior,parent_lock,parent_hash=validate_parent(parent)
        protocol_path=PROJECT/'rounds/20261204_probability_confirmation/PROTOCOL.json';protocol=json.loads(protocol_path.read_text());candidates=protocol['candidate_sentences']
        assert len(candidates)==len({normalize_wer_text(r['target_text']) for r in candidates})==48
        assert all(8<=len(normalize_wer_text(r['target_text']).split())<=12 for r in candidates)
        audit=history_audit([x.resolve() for x in a.history],root,candidates);atomic_write_json(root/'history_audit.json',audit)
        if audit['errors'] or audit['overlaps']:raise ValueError('History audit has errors or overlaps')
        shutil.copyfile(parent/'directions.npz',root/'directions.npz')
        import numpy as np
        axes=dict(np.load(root/'directions.npz',allow_pickle=False));assert set(axes)=={'PG','R1','R2','R3'}
        for axis in axes.values():assert np.allclose(np.linalg.norm(axis.reshape(6,2,256),axis=-1),np.linalg.norm(axes['PG'].reshape(6,2,256),axis=-1),rtol=1e-6,atol=1e-8)
        from transformers import AutoTokenizer
        from speech_negotiation_kv.glm_voice import GLMVoiceBackend
        class Capture(GLMVoiceBackend):
            def generate(self,prompt,*,seed):return prompt
        config=copy.deepcopy(prior['config']);tokenizer=AutoTokenizer.from_pretrained(config['model']['name'],trust_remote_code=True,local_files_only=True)
        assert config['model']['temperature']==.2 and config['model']['top_p']==.8 and config['model']['max_new_tokens']==768
        items=[]
        for candidate in candidates:
            cid=candidate['content_id'];seed=stable_seed(protocol['schema'],'generation',cid);decode_seed=stable_seed(protocol['schema'],'decoder',cid)
            for arm in ['high','low']:
                prompt=Capture().render_exact(candidate['target_text'],arm+' pitch',seed=seed)
                items.append({**candidate,'item_id':cid+'::'+arm,'pair_id':cid,'repeat':1,'arm':arm,'control':arm+' pitch','seed':seed,'decode_seed':decode_seed,'prompt':prompt,'prompt_token_ids':tokenizer([prompt],return_tensors=None)['input_ids'][0]})
        prep={'protocol':protocol,'protocol_sha256':file_sha256(protocol_path),'items':items,'config':config,'axes_metadata':prior['axes_metadata'],'directions_sha256':file_sha256(root/'directions.npz'),'deadline':prior['deadline'],'history_audit_sha256':file_sha256(root/'history_audit.json'),'parent_runtime_sha256':parent_hash,'created_epoch':time.time()}
        assert time.time()<prep['deadline'];atomic_write_json(root/'preparation.json',prep)
        names=['probability_confirmation_runtime.py','prepare_probability_confirmation.py','run_probability_source_generation.py','run_probability_source_audio.py','select_probability_confirmation.py','score_probability_confirmation.py','run_probability_confirmation_pipeline.py']
        files=[PROJECT/'scripts'/n for n in names]+[PROJECT/'src/speech_negotiation_kv/probability_confirmation.py',protocol_path,root/'preparation.json',root/'directions.npz',root/'history_audit.json']
        lock={'schema':'probability_confirmation_runtime_v1','parent_root':str(parent),'parent_runtime_sha256':parent_hash,'arithmetic':parent_lock['arithmetic'],'evaluation':parent_lock['evaluation'],'deadline':prep['deadline'],'files':{str(p.resolve()):file_sha256(p) for p in files},'owner':parent_lock['owner'],'created_epoch':time.time()}
        atomic_write_json(root/'runtime_lock.json',lock);print('PREPARED 96; history',len(audit['files']),'files',audit['unique_historical_texts'],'texts',flush=True)

if __name__=='__main__':main()

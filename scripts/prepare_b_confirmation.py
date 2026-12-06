"""Prepare immutable confirmation inputs and complete historical target-text audit."""
import argparse,json,sys,time,unicodedata
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts')]
from speech_negotiation_kv.rebuttal_identity import file_sha256,stable_seed,atomic_write_json,output_lock
from speech_negotiation_kv.b_confirmation import expand,RULES
from speech_negotiation_kv.rebuttal_audio import normalize_wer_text


def decode_record_stream(line):
    """Consume every JSON object; tolerate literal newline delimiters outside objects."""
    decoder=json.JSONDecoder();cursor=0;values=[]
    while cursor<len(line):
        if line[cursor].isspace():cursor+=1;continue
        if line.startswith('\\n',cursor):cursor+=2;continue
        value,end=decoder.raw_decode(line,cursor);values.append(value);cursor=end
    return values


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--probability-root',type=Path,required=True);p.add_argument('--history',type=Path,action='append',required=True);a=p.parse_args();root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
 with output_lock(root/'prepare.lock'):
  if (root/'preparation.json').exists():raise RuntimeError('Preparation is immutable; reconcile before rerun')
  protocol_path=PROJECT/'rounds/20261204_b_confirmation/PROTOCOL.json';protocol=json.loads(protocol_path.read_text());rows=expand(protocol)
  new={normalize_wer_text(r['target_text']):r['content_id'] for r in protocol['population']['sentences']};assert len(new)==12
  assert all(8<=len(x.split())<=12 for x in new)
  seen={};file_manifest=[];errors=[];recoveries=[]
  def add(text,path):
   if isinstance(text,str) and text.strip():seen.setdefault(normalize_wer_text(text),set()).add(str(path))
  def walk(value,path,key=''):
   if isinstance(value,dict):
    for k,v in value.items():
     if k in ['target_text','reference_text','exact_text','reference_raw','text'] and isinstance(v,str):add(v,path)
     elif k in ['calibration_sentences','sentences'] and isinstance(v,list):
      for item in v:
       if isinstance(item,str):add(item,path)
       elif isinstance(item,dict):walk(item,path)
     elif isinstance(v,dict) or isinstance(v,list) and v and isinstance(v[0],dict):walk(v,path,k)
   elif isinstance(value,list):
    for item in value:
     if isinstance(item,(dict,list)):walk(item,path)
  paths=set()
  for directory in a.history:
   directory=directory.resolve();assert directory.exists()
   for ext in ['*.json','*.jsonl']:
    for path in directory.rglob(ext):
     if not path.is_relative_to(root):paths.add(path)
  for path in sorted(paths):
   try:
    if path.suffix=='.jsonl':
     with path.open() as f:
      for line_no,line in enumerate(f,1):
       if line.strip():
        try:values=[json.loads(line)]
        except json.JSONDecodeError:
         values=decode_record_stream(line);recoveries.append({'path':str(path),'line':line_no,'decoded_objects':len(values),'reason':'literal newline or concatenated JSON delimiters; every object consumed without altering source'})
        for value in values:walk(value,path)
    else:walk(json.loads(path.read_text()),path)
    file_manifest.append({'path':str(path),'sha256':file_sha256(path)})
   except (ValueError,OSError) as exc:errors.append({'path':str(path),'error':str(exc)})
  published=PROJECT/'rounds/20261203_ab/sentences.txt'
  for text in published.read_text().splitlines():add(text,published)
  overlaps=[{'content_id':cid,'text':text,'historical_sources':sorted(seen[text])} for text,cid in new.items() if text in seen]
  audit={'roots':[str(x.resolve()) for x in a.history],'files':file_manifest,'unique_historical_normalized_texts':len(seen),'candidate_texts':12,'overlaps':overlaps,'parse_errors':errors,'parser_recoveries':recoveries,'normalizer':'rebuttal_audio.normalize_wer_text','scope':'All historical JSON/JSONL target/reference/text/calibration fields under specified run/evidence roots plus published sentence manifest; current confirmation root excluded.'}
  atomic_write_json(root/'history_audit.json',audit)
  if overlaps or errors:raise RuntimeError('History audit requires reconciliation before new generation')
  old=json.loads((a.probability_root/'plan.json').read_text());metadata=old['axes_metadata'];assert old['axes_sha256']==protocol['intervention']['direction_artifact_sha256']==file_sha256(old['axes_path'])
  assert metadata['feature_shape']==[6,2,256] and metadata['actual_ranks']['PG']==16 and metadata['layers']==protocol['intervention']['layers']
  assert not set(metadata['training_ids'])&set(new.values())
  import numpy as np
  from speech_negotiation_kv.ab_protocol import matched_random
  source=dict(np.load(old['axes_path'],allow_pickle=False));directions={'PG':source['PG'].copy(),'R1':source['Random'].copy()};random_seeds={}
  for name in ['R2','R3']:
   random_seeds[name]=stable_seed(protocol['schema'],'random_axis',name);directions[name]=matched_random(directions['PG'],[6,2,256],random_seeds[name])
  norms={}
  for name,direction in directions.items():
   assert direction.size==3072 and np.isfinite(direction).all();norms[name]=np.linalg.norm(direction.reshape(6,2,256),axis=-1)
   assert (norms[name]>0).all();assert np.allclose(norms[name],norms['PG'],rtol=1e-6,atol=1e-8)
  np.savez(root/'directions.npz',**directions)
  config=old['config'];config['model'].update(temperature=.2,top_p=.8,max_new_tokens=768)
  from transformers import AutoTokenizer
  from speech_negotiation_kv.glm_voice import GLMVoiceBackend
  class Capture(GLMVoiceBackend):
   def generate(self,prompt,*,seed):return prompt
  tokenizer=AutoTokenizer.from_pretrained(config['model']['name'],trust_remote_code=True,local_files_only=True)
  for row in rows:
   row['prompt']=Capture().render_exact(row['target_text'],row['control'],seed=row['seed']);row['prompt_token_ids']=tokenizer([row['prompt']],return_tensors=None)['input_ids'][0]
  for cid in new.values():
   main=[r for r in rows if r['content_id']==cid and r['arm'] in protocol['design']['main_arms']];assert len({r['prompt'] for r in main})==1 and len({tuple(r['prompt_token_ids']) for r in main})==1
  f0=PROJECT/'runs/ab_20261203/F0.json';budget=json.loads(f0.read_text());deadline=float(budget['absolute_deadline'])-21600;assert deadline==old['deadline'] and time.time()<deadline
  prep=dict(protocol=protocol,protocol_sha256=file_sha256(protocol_path),items=rows,config=config,deadline=deadline,parent_F0_sha256=file_sha256(f0),parent_F0=budget,
     rules=RULES,history_audit_sha256=file_sha256(root/'history_audit.json'),axes_source_sha256=old['axes_sha256'],axes_metadata=metadata,directions_sha256=file_sha256(root/'directions.npz'),random_seeds=random_seeds,block_norms={k:v.tolist() for k,v in norms.items()},source_probability_plan_sha256=file_sha256(a.probability_root/'plan.json'),prepare_runner_sha256=file_sha256(__file__),created_epoch=time.time())
  atomic_write_json(root/'preparation.json',prep);print('PREPARED',len(rows),'historical files',len(file_manifest),'texts',len(seen),flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python
"""Serial native host controller for the already-authorized A/B computation."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from speech_negotiation_kv.rebuttal_identity import output_lock, file_sha256
from speech_negotiation_kv.rebuttal_pipeline import atomic_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--after-pid',type=int)
    args=p.parse_args()
    run=args.run.resolve()
    f0=json.loads((run/'F0.json').read_text())
    deadline=f0['absolute_deadline']-21600
    glm='/opt/conda/envs/parageo-glm/bin/python'
    asr='/opt/conda/envs/parageo-asr/bin/python'
    logdir=run/'logs/pipeline'
    logdir.mkdir(parents=True,exist_ok=True)
    state=run/'pipeline_state.json'
    sources=[*PROJECT.glob('scripts/run_ab_*.py'),PROJECT/'src/speech_negotiation_kv/ab_protocol.py',
             PROJECT/'scripts/run_local_ab_judge.py',PROJECT/'scripts/run_local_qwen_audio_judge.py']
    source_hashes={str(x.relative_to(PROJECT)):file_sha256(x) for x in sources}
    contract=run/'pipeline_contract.json'
    protocol={'source_hashes':source_hashes,'deadline':deadline,'f0':f0['protocol_hash'],
              'development':{'candidate_order':[.5,.25],'min_common_pairs':228,'max_wer_delta':.02,
                 'allow_validity_loss':False,'both_failed':'weaker_alpha_diagnostic_only'},
              'no_paid_api':True,'serial_gpu':True}
    if contract.exists() and json.loads(contract.read_text())!=protocol:
        raise ValueError('Pipeline source/config differs from pinned contract')
    atomic_json(contract,protocol)
    env=dict(os.environ,PYTHONPATH=str(PROJECT/'src'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')

    def call(name,script,argv,python=glm):
        if time.time()>=deadline: raise RuntimeError('Cumulative deadline reached')
        for source,digest in source_hashes.items():
            if file_sha256(PROJECT/source)!=digest: raise ValueError(f'Pinned source changed: {source}')
        receipt=run/f'pipeline_receipts/{name}.json'
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['exit_code']==0: return
            raise RuntimeError(f'Previous failed stage requires reviewed recovery: {name}')
        command=[python,str(PROJECT/'scripts'/script),*map(str,argv)]
        start=time.time()
        atomic_json(state,{'stage':name,'status':'running','started_epoch':start,'command':command})
        with (logdir/f'{name}.log').open('a') as log:
            completed=subprocess.run(command,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
        atomic_json(receipt,{'command':command,'started_epoch':start,'finished_epoch':time.time(),
                             'exit_code':completed.returncode,'contract_sha256':file_sha256(contract)})
        if completed.returncode:
            atomic_json(state,{'stage':name,'status':'failed','exit_code':completed.returncode})
            raise RuntimeError(f'{name} failed; inspect {logdir/name}.log')
        print(json.dumps({'stage':name,'exit_code':0}),flush=True)

    def export_and_asr(cohort):
        call('export_'+cohort,'run_ab_audio.py',['export','--run',run,'--cohort',cohort])
        call('asr_'+cohort,'run_rebuttal_audio.py',['asr','--records',run/f'inputs/audio_{cohort}.jsonl',
            '--output-dir',run/f'asr/{cohort}','--model-path',PROJECT/'assets/models/whisper-large-v3-turbo',
            '--device','cuda:0','--deadline-epoch',deadline],python=asr)

    with output_lock(str(run/'pipeline.lock')):
        if args.after_pid:
            proc=Path(f'/proc/{args.after_pid}/stat')
            identity=proc.read_text().split()[21] if proc.exists() else None
            while proc.exists() and proc.read_text().split()[21]==identity:
                if time.time()>=deadline: raise RuntimeError('Deadline while waiting for acquisition')
                atomic_json(state,{'stage':'waiting_acquisition','pid':args.after_pid,'proc_start_ticks':identity,'observed_epoch':time.time()})
                time.sleep(20)
        for split in ['train','dev','test']:
            receipt=json.loads((run/f'receipts/{split}.json').read_text())
            for name,digest in receipt['files'].items():
                if file_sha256(run/name)!=digest: raise ValueError(f'Changed acquisition {name}')
        call('fit','run_ab_geometry.py',['fit','--run',run])
        call('geometry','run_ab_geometry.py',['evaluate','--run',run])
        export_and_asr('banks')
        for alpha in [.5,.25]:
            tag=f'{alpha:g}'
            call('dev_generation_'+tag,'run_ab_generation.py',['--run',run,'--split','dev','--arm','mean','--alpha',tag])
            export_and_asr('dev_'+tag)
            call('select_'+tag,'run_ab_audio.py',['select','--run',run,'--alpha',tag])
            if (run/'development/selection.json').exists(): break
        selection=json.loads((run/'development/selection.json').read_text())
        for arm in ['mean','random','full','svd']:
            call('test_'+arm,'run_ab_generation.py',['--run',run,'--split','test','--arm',arm,'--alpha',selection['alpha']])
        export_and_asr('test')
        call('merge_asr','run_ab_audio.py',['merge','--run',run])
        call('acoustics','run_rebuttal_audio.py',['acoustics','--records',run/'inputs/audio_all_asr.jsonl',
            '--output-dir',run/'acoustics/all','--deadline-epoch',deadline],python=asr)
        call('audio_summary','run_ab_audio.py',['summarize','--run',run])
        atomic_json(state,{'stage':'objective_computation_complete','status':'complete',
                           'local_audio_judge':'pending_auxiliary','finished_epoch':time.time()})
        call('local_audio_judge','run_local_ab_judge.py',['--run',run,'--model-dir',
             PROJECT/'assets/models/qwen2-audio-7b-modelscope'],python=asr)
        atomic_json(state,{'stage':'computation_and_local_diagnostic_complete','status':'complete',
                           'finished_epoch':time.time(),'scientific_review':'pending'})


if __name__=='__main__': main()

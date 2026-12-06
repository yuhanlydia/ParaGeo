"""Finite single-owner acquisition, eligibility freeze and probability confirmation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts')]
from probability_confirmation_runtime import validate_runtime
from speech_negotiation_kv.rebuttal_identity import output_lock,atomic_write_json,file_sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    with output_lock(root/'pipeline.owner.lock'):
        prep,lock,digest=validate_runtime(root);glm=lock['owner']['glm_python'];asr=lock['owner']['asr_python']
        folder=root/'owner';folder.mkdir(exist_ok=False);jobs=[];receipt={'status':'running','runtime_lock_sha256':digest,'jobs':jobs,'started_epoch':time.time()}
        def save():atomic_write_json(folder/'receipt.json',receipt)
        steps=[('generation',glm,'run_probability_source_generation.py',[],20000)]
        for cli,stage,prior,python,guard in [('decode','decoded','generation',glm,12000),('asr','asr','decoded',asr,12000),('acoustics','acoustics','asr',asr,0)]:
            steps.append((stage,python,'run_probability_source_audio.py',['--stage',cli,'--records',str(root/prior/'records.jsonl'),'--output',str(root/stage)],guard))
        steps += [('selection',asr,'select_probability_confirmation.py',[],0),('scores',glm,'score_probability_confirmation.py',[],20000)]
        try:
            for name,python,script,extra,guard in steps:
                if time.time()>=prep['deadline']:raise RuntimeError('Inherited deadline reached')
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])
                if free<guard:raise RuntimeError('Insufficient measured VRAM for '+name)
                command=[python,str(PROJECT/'scripts'/script),'--root',str(root),*extra]
                with (folder/(name+'.log')).open('x') as stream:
                    process=subprocess.Popen(command,cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'))
                    job={'stage':name,'pid':process.pid,'command':command,'started_epoch':time.time(),'free_mib':free};jobs.append(job);save()
                    try:code=process.wait(timeout=max(1,prep['deadline']-time.time()))
                    except BaseException:
                        process.terminate()
                        try:process.wait(timeout=15)
                        except subprocess.TimeoutExpired:process.kill();process.wait()
                        raise
                job.update(exit_code=code,finished_epoch=time.time());save()
                if code:raise RuntimeError(name+' failed; inspect retained attempts/logs before reconciliation')
            s=json.loads((root/'scores/summary.json').read_text());assert s['complete']
            receipt.update(status='pipeline_complete_audit_backup_publication_pending',finished_epoch=time.time(),summary_sha256=file_sha256(root/'scores/summary.json'));save()
        except BaseException as error:
            receipt.update(status='failed',error=repr(error),finished_epoch=time.time());save();raise

if __name__=='__main__':main()

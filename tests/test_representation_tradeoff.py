import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
from speech_negotiation_kv.representation_metrics import energy_components, paired_bootstrap, correlations, alignment, paired_alignment_summary
PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('tradeoff_runner',PROJECT/'scripts/analyze_representation_tradeoff.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
class MetricsTests(unittest.TestCase):
 def test_known_decomposition_and_translation(self):
  s=np.array([-1.,1.])[:,None,None];a=np.array([-2.,2.])[None,:,None]
  z=np.concatenate([np.broadcast_to(s,(2,2,1)),np.broadcast_to(a,(2,2,1)),s*a],axis=-1)
  self.assertEqual(energy_components(z),dict(sentence=1.,reading=4.,residual=4.,total=9.))
  self.assertEqual(energy_components(z),energy_components(z+[12,-4,100]))
 def test_zero_projection_cannot_claim_reading_preservation(self):
  z=np.arange(24.).reshape(3,2,4)
  v=paired_bootstrap({'full':z,'parageo16':z[:,:,:0],'pca16':z},repeats=12)
  self.assertEqual(v['retention']['parageo16']['reading']['ci95'],[0,0])
  self.assertEqual(v['pg_minus_pca_retention']['reading']['ci95'],[-1,-1])
 def test_deadline_and_invalid_panel(self):
  z=np.ones((3,2,2))
  with self.assertRaises(RuntimeError):paired_bootstrap({'full':z,'parageo16':z,'pca16':z},repeats=1,deadline_epoch=0)
  z[0,0,0]=np.nan
  with self.assertRaises(ValueError):energy_components(z)
 def test_within_sentence_not_between_sentence_correlation(self):
  r=correlations([0,1,100,101],[0,-1,100,99],['a','a','b','b'])
  self.assertGreater(r['overall']['r'],.99);self.assertAlmostEqual(r['within_sentence']['r'],-1)
 def test_zero_axis_remains_undefined(self):
  self.assertTrue(np.isnan(alignment(np.arange(12.).reshape(2,3,2),np.zeros((3,2)),0)).all())
 def test_audio_identity_and_conflicting_measurements(self):
  request=dict(branch_id='b',bank_id='test',audio_token_ids=[1]);r=dict(request,audio_sha256='x',status='complete',measurement_stage='acoustics',asr={'wer':0},acoustics={'f0_hz_median':100})
  self.assertIsNotNone(runner.matched_audio({'b':[r]},request,'acoustics')[0])
  self.assertEqual(runner.matched_audio({'b':[r,dict(r,acoustics={'f0_hz_median':200})]},request,'acoustics')[1],'conflicting_measurements')
  self.assertIsNone(runner.matched_audio({'b':[dict(r,audio_token_ids=[2])]},request,'asr')[0])
  self.assertEqual(runner.matched_audio({'b':[dict(r,status='failed')]},request,'acoustics')[1],'measurement_not_complete')
  self.assertEqual(runner.matched_audio({'b':[dict(r,acoustics=None)]},request,'acoustics')[1],'measurement_payload_missing')
 def test_paired_alignment_never_compares_different_cells(self):
  r=paired_alignment_summary([[1,np.nan]],[[np.nan,1]],repeats=2)
  self.assertIsNone(r['mean_sentence_paired_cosine_difference'])
  self.assertEqual(r['shared_cells_per_sentence'],[0])
 def test_duplicate_training_cell_rejected(self):
  b=argparse.Namespace(rows=[dict(content_id='a',attribute='x')]*2,features=np.zeros((2,3)))
  with self.assertRaises(ValueError):runner.paired_mean(b,'x','y')
class SyntheticPipelineTests(unittest.TestCase):
 def test_freeze_run_resume_and_changed_input(self):
  with tempfile.TemporaryDirectory() as tmp:
   base=Path(tmp);parent=base/'parent';parent.mkdir();out=base/'analysis'
   names=sorted({runner.REFERENCE,*[x for f in runner.FAMILIES.values() for x in f[:2]]});all_audio=[]
   for split,n in [('train',60),('test',4)]:
    folder=parent/split;folder.mkdir();records=[];vectors=[];ids=[]
    for i in range(n):
     for j,name in enumerate(names):
      bid=f'{split}:{i}:{j}';r=dict(branch_id=bid,content_id=f'{split}:{i}',attribute=name,bank_id=split,target_text=f'{split} sentence {i}',matched_semantics=True,audio_token_ids=[i,j,1 if split=='train' else 2])
      if split=='test' and i==3 and j==0:r['matched_semantics']=False
      records.append(r);ids.append(bid);v=j-(len(names)-1)/2
      vectors.append([float(i),float(i*i)/100,v,v*v,v*v*v,0,0,0])
      all_audio.append(dict(r,audio_sha256=f'hash:{bid}',asr={'normalized_wer':{'wer':1. if split=='test' and i==0 and j==0 else 0.}},acoustics={'asr_words_per_total_second':2+j/10,'f0_hz_median':100+j*20,'rms_dbfs':-30+j}))
    (folder/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    np.savez(folder/'memory.npz',memory=np.asarray(vectors).reshape(-1,1,2,4),branch_ids=np.asarray(ids),layers=np.array([0]))
   (parent/'F0.json').write_text(json.dumps({'absolute_deadline':time.time()+30000}))
   audio=base/'asr.jsonl';acoustic=base/'acoustics.jsonl'
   audio.write_text(''.join(json.dumps(dict(r,status='complete',measurement_stage='asr'))+'\n' for r in all_audio))
   acoustic.write_text(''.join(json.dumps(dict(r,status='complete',measurement_stage='acoustics'))+'\n' for r in all_audio))
   runner.freeze(argparse.Namespace(parent=parent,output=out,asr=audio,acoustics=acoustic))
   protocol=json.loads((out/'PROTOCOL.json').read_text())
   # Synthetic test fixture only; never edit an actual frozen scientific protocol.
   protocol['bootstrap_repeats']=8;(out/'PROTOCOL.json').write_text(json.dumps(protocol))
   for seed in runner.SEEDS:
    jobs=[j for j in protocol['jobs'] if j['permutation_seed']==seed]
    for left,right in zip(jobs,jobs[1:]):self.assertLess(set(left['sentence_ids']),set(right['sentence_ids']))
   args=argparse.Namespace(output=out,stage='a3');runner.run(args);runner.run(args)
   panel=json.loads((out/'PANEL.json').read_text());self.assertEqual(len(panel['balanced_sentences']),3);self.assertEqual(len(panel['ledger']),28)
   self.assertTrue(any(r['ASR_above_0_20'] and r['in_common_panel'] for r in panel['ledger']))
   result=json.loads(next((out/'fits').glob('*/RESULT.json')).read_text());self.assertEqual(result['training_sentences'],60)
   self.assertIn('random16',result['methods'])
   runner.run(argparse.Namespace(output=out,stage='a4'))
   self.assertEqual(len(list((out/'fits').iterdir())),10)
   for job in protocol['jobs']:
    mapping=json.loads((out/'jobs'/(job['id']+'.json')).read_text())
    folder=out/'fits'/mapping['fit_key'];jr=json.loads((folder/'RESULT.json').read_text())
    self.assertEqual(jr['training_sentences'],job['n'])
    expected=np.mean([int(c.split(':')[1]) for c in job['sentence_ids']])
    with np.load(folder/'parageo16_fit.npz') as f:self.assertAlmostEqual(float(f['mu_train'][0]),expected)
   a3key=json.loads((out/'jobs/a3_all60.json').read_text())['fit_key']
   with np.load(out/'fits'/a3key/'parageo16_fit.npz') as fit:self.assertAlmostEqual(float(fit['mu_train'][0]),29.5)
   es=importlib.util.spec_from_file_location('tradeoff_export',PROJECT/'scripts/export_representation_tradeoff.py')
   em=importlib.util.module_from_spec(es);es.loader.exec_module(em);em.export(out,base/'export')
   self.assertTrue((base/'export/a3_tradeoff.pdf').is_file())
   self.assertTrue((base/'export/a4_learning_curves.png').is_file())
   with audio.open('a') as f:f.write('\n')
   with self.assertRaises(ValueError):runner.run(args)
if __name__=='__main__':unittest.main()

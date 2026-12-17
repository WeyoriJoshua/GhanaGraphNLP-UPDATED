#!/usr/bin/env python3
"""Standalone post-hoc active permutation DIAGNOSTIC, validation only; never test."""
import argparse, copy, hashlib, json, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from run_p4_06d import Encoder, evaluate_task, SHA, DIRECTIONS, PIN, stablehash

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--backend', choices=['e5','hash-smoke'], default='e5')
 p.add_argument('--device', default='cuda');p.add_argument('--batch-size',type=int,default=32)
 p.add_argument('--chunk-size',type=int,default=48);p.add_argument('--rewires',type=int,default=5)
 p.add_argument('--smoke-train',type=int,default=50);p.add_argument('--smoke-validation',type=int,default=12)
 p.add_argument('--output', default='outputs/active_permutation')
 a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 status=out/'RUN_STATUS.json';status.write_text(json.dumps({'status':'STARTED','test_evaluation_authorized':False}))
 try:
  root=Path(__file__).resolve().parent.parent
  lock=json.loads((root/'inputs/P4_06D_FROZEN_LOCK.json').read_text())
  assert lock['status']=='DEVELOPMENT_CONFIGURATION_LOCKED_TEST_BLOCKED' and lock['test_evaluation_authorized'] is False
  assert lock['encoder_revision']==PIN and lock['methods']['permuted']['graph_alpha']==0
  assert lock['methods']['graph']['graph_alpha']==0.01
  for fn,key in [('train.csv','train_sha256'),('validation.csv','validation_sha256')]:
   if SHA(root/'inputs'/fn)!=lock['source_data'][key]:raise ValueError('Data hash mismatch '+fn)
  for fn,h in lock['source_sha256'].items():
   if SHA(root/'reference_source'/fn)!=h:raise ValueError('Reference source changed '+fn)
  tr=pd.read_csv(root/'inputs/train.csv',keep_default_na=False,dtype={'overlap_group_id':str})
  va=pd.read_csv(root/'inputs/validation.csv',keep_default_na=False,dtype={'overlap_group_id':str})
  assert len(tr)==18561 and len(va)==2078
  assert (tr.partition=='train').all() and (va.partition=='validation').all()
  assert not(set(tr.overlap_group_id)&set(va.overlap_group_id))
  methods=copy.deepcopy(lock['methods'])
  # Prespecified diagnostic: use ACTIVE graph's 0.01 coefficient; do not optimize this on validation.
  methods['permuted']['graph_alpha']=methods['graph']['graph_alpha']
  if a.backend=='hash-smoke':
   tr=tr.groupby('language',group_keys=False).head(a.smoke_train)
   va=va.groupby('language',group_keys=False).head(a.smoke_validation)
  enc=Encoder(a); rows=[]
  for lang in sorted(va.language.unique()):
   for direction in DIRECTIONS:
    sub=list(evaluate_task(tr[tr.language==lang],va[va.language==lang],enc,lang,direction,methods,a.rewires,20261111,a.chunk_size))
    rows += [dict(r, method='permuted_active_diagnostic') for r in sub if r['method']=='permuted']
    print(f'{lang} {direction}: {len(sub)//8} queries',flush=True)
  df=pd.DataFrame(rows)
  assert len(df)==df[['language','direction','query_key']].drop_duplicates().shape[0]
  assert (df.graph_alpha==0.01).all() and (df.partition=='validation').all()
  fname='ACTIVE_PERMUTATION_DIAGNOSTIC.csv' if a.backend=='e5' else 'SMOKE_ONLY_NOT_SCIENTIFIC.csv'
  df.to_csv(out/fname,index=False)
  if a.backend=='e5':
   prior=pd.read_csv(root/'inputs/validation_confidence_evidence.csv')
   text=prior[prior.method=='text'].copy()
   key=['language','direction','query_key']
   chk=df.merge(text,on=key,how='outer',suffixes=('_active','_text'),indicator=True,validate='one_to_one')
   if len(chk)!=4155 or not(chk._merge=='both').all():raise ValueError('Mismatch against 4155 frozen validation queries')
   same=(chk.predicted_candidate_key_active==chk.predicted_candidate_key_text)
   changes=int((~same).sum());improved=int(((chk.success_at_1_active==1)&(chk.success_at_1_text==0)).sum());worsened=int(((chk.success_at_1_active==0)&(chk.success_at_1_text==1)).sum())
  else: changes=improved=worsened=None
  st={'stage':'P4_07C','status':'POSTHOC_VALIDATION_DIAGNOSTIC_COMPLETE' if a.backend=='e5' else 'SMOKE_ONLY_NOT_SCIENTIFIC','backend':a.backend,'rows':len(df),'graph_alpha':0.01,'policy_frozen_unchanged':True,'test_evaluation_authorized':False,'changed_predictions_vs_text':changes,'improved_vs_text':improved,'worsened_vs_text':worsened,'not_independent_validation':True}
  status.write_text(json.dumps(st,indent=2)); print(json.dumps(st,indent=2))
 except Exception as e:
  status.write_text(json.dumps({'status':'FAILED','error':str(e),'traceback':traceback.format_exc(),'test_evaluation_authorized':False},indent=2));raise
if __name__=='__main__':main()

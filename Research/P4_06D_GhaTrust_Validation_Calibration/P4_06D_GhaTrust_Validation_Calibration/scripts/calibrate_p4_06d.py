#!/usr/bin/env python3
"""Validation-only descriptive screening; never inspect test data."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import beta

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cp(k,n,delta):
 if n<=0 or k==n:return 1.0
 return float(beta.ppf(1-delta,k+1,n-k))
def run(args):
 lock=json.loads(Path(args.lock).read_text())
 if lock.get('test_evaluation_authorized') is not False:raise ValueError('Test authorization must remain false')
 status=json.loads(Path(args.run_status).read_text())
 if status.get('status')!='COMPLETED_VALIDATION_E5_UNCALIBRATED':raise ValueError('Calibration requires real completed pinned E5 validation evidence; smoke data refused')
 path=Path(args.evidence)
 if path.name!='validation_confidence_evidence.csv':raise ValueError('Expected exact validation evidence filename')
 if str(path.resolve())!=str(Path(status['evidence_file']).resolve()):raise ValueError('Evidence must match completed E5 run')
 df=pd.read_csv(path,dtype={'group_key':str,'query_key':str})
 fields=['partition','method','language','direction','query_key','group_key','margin','candidate_count','success_at_1']
 if df[fields].isna().any().any():raise ValueError('Null required fields')
 if set(df.partition)!={'validation'}:raise ValueError('Nonvalidation evidence')
 if set(df.method)!=set(lock['methods']):raise ValueError('Method mismatch')
 if df.duplicated(['method','language','direction','query_key']).any():raise ValueError('Duplicated queries')
 if not np.isfinite(df.margin).all() or not (df.margin>=-1e-6).all():raise ValueError('Invalid margins')
 if not df.success_at_1.isin([0,1]).all() or not (df.candidate_count>=2).all():raise ValueError('Invalid labels / pools')
 if len(df)!=status['rows']:raise ValueError('Evidence count mismatch')
 expected_tasks=set((l,d) for l in ['Ewe','Fante','Ga','Kusaal','Twi'] for d in ['en_to_local','local_to_en'])
 results=[]
 for (m,l,d),t in df.groupby(['method','language','direction'],sort=True):
  margin=t.margin.to_numpy(float)
  grid=np.unique(np.r_[np.nextafter(margin.min(),-np.inf),np.quantile(margin,np.linspace(0,1,101)),margin.max()])
  delta=float(lock['nominal_alpha'])/len(grid)
  candidates=[]
  for cutoff in grid:
   a=t[t.margin>cutoff]
   n=a.group_key.nunique()
   if n==0:continue
   k=int(a.groupby('group_key').success_at_1.apply(lambda x:(x==0).any()).sum())
   ub=cp(k,n,delta)
   if ub<=float(lock['primary_target_group_any_error']):candidates.append((len(a),float(cutoff),n,k,ub))
  if candidates:
   num,threshold,ng,k,ub=max(candidates,key=lambda x:(x[0],-x[1]))
   verdict='CALIBRATION_SCREEN_PASSED'
  else:
   num,threshold,ng,k,ub=0,None,0,None,None
   verdict='ABSTAIN_ALL'
  results.append(dict(method=m,language=l,direction=d,status=verdict,threshold=threshold,
          n_validation_queries=len(t),accepted_queries=num,accepted_groups=ng,error_groups=k,
          screening_upper_bound=ub,grid_cutoffs=len(grid)))
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 if len(results)!=80 or set((x['language'],x['direction']) for x in results)!=expected_tasks:raise ValueError('Incomplete calibration tasks')
 pd.DataFrame(results).to_csv(out/'VALIDATION_SCREENING_THRESHOLDS.csv',index=False)
 report={'status':'VALIDATION_SCREENING_COMPLETED_NO_GUARANTEE','method_tasks':len(results),'zero_accept_tasks':sum(x['status']=='ABSTAIN_ALL' for x in results),
         'input_evidence_sha256':sha(path),'locked_revision':lock['encoder_revision'],'test_evaluation_authorized':False,
         'limitations':['Calibration and reporting both use validation labels: optimistic descriptive coverage/risk',
         'No independent test has been evaluated','Clopper-Pearson assumptions for selected group risk unverified',
         'Group membership shared by distinct queries and candidate pools can affect exchangeability']}
 (out/'CALIBRATION_STATUS.json').write_text(json.dumps(report,indent=2))
 print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--evidence',default='outputs/p4_06d_full/validation_confidence_evidence.csv')
 p.add_argument('--run-status',default='outputs/p4_06d_full/RUN_STATUS.json')
 p.add_argument('--lock',default='inputs/P4_06D_FROZEN_LOCK.json')
 p.add_argument('--output',default='outputs/p4_06d_calibration')
 run(p.parse_args())

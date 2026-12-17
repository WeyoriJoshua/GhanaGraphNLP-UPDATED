#!/usr/bin/env python3
"""Validation-only risk screening. No test access, no deployment guarantee."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import beta
REQ={'method','language','direction','group_key','query_key','margin','success_at_1','candidate_count'}
def upper_cp(k,n,delta):
 if n<=0:return 1.0
 if k==n:return 1.0
 return float(beta.ppf(1-delta,k+1,n-k))
def main(evidence,config,out):
 cfg=json.loads(config.read_text(encoding='utf-8'))
 if cfg.get('test_evaluation_authorized') is not False:raise ValueError('Freeze status mismatch')
 if 'validation' not in evidence.name.lower():raise ValueError('Require an explicitly named validation evidence file')
 if not evidence.is_file():raise FileNotFoundError('No validation confidence evidence yet; generate it using locked retrieval configurations')
 df=pd.read_csv(evidence)
 if not REQ.issubset(df.columns):raise ValueError('Missing columns: '+str(sorted(REQ-set(df.columns))))
 if 'partition' not in df.columns or not (df.partition=='validation').all():
  raise ValueError('Partition column must label every row validation')
 if df[list(REQ)].isna().any().any():raise ValueError('Missing query values')
 if df.duplicated(['method','language','direction','query_key']).any():raise ValueError('Duplicate query-method record')
 if not np.isfinite(df.margin.to_numpy(dtype=float)).all():raise ValueError('Non-finite margins')
 if not df.success_at_1.isin([0,1]).all():raise ValueError('Invalid correctness')
 if not (df.candidate_count>=2).all():raise ValueError('Candidate pool must contain >=2')
 methods=set(cfg['methods'])
 if set(df.method)!=methods:raise ValueError('Expected all eight frozen methods, no others')
 # Identity validation: 2078 pairs * 2 directions * 8 methods = 33248 rows
 if len(df)!=2078*2*len(methods):raise ValueError('Incorrect validation query count; expected 33,248')
 sizes=df.groupby(['method','language','direction']).size()
 if len(sizes)!=len(methods)*10:raise ValueError('Missing method-language-direction task')
 out.mkdir(parents=True,exist_ok=True)
 result=[]
 for (m,lang,direction),part in df.groupby(['method','language','direction'],sort=True):
  margin=part.margin.to_numpy(dtype=float)
  grid=np.unique(np.r_[np.nextafter(margin.min(),-np.inf), np.quantile(margin,np.linspace(0,1,101)),margin.max()])
  # This yields up to 103 cutoffs; count actual candidates before Bonferroni
  delta=.05/len(grid)
  candidates=[]
  for cut in grid:
   a=part.loc[part.margin>cut]
   ng=a.group_key.nunique()
   if ng==0:continue
   k=int(a.groupby('group_key').success_at_1.apply(lambda x:(x==0).any()).sum())
   bound=upper_cp(k,ng,delta)
   if bound<=.10:candidates.append((len(a),float(cut),ng,k,bound))
  if candidates:
   size,cut,ng,k,bound=max(candidates,key=lambda z:(z[0],-z[1]))
   result.append({'method':m,'language':lang,'direction':direction,'status':'CALIBRATION_SCREEN_PASSED',
                  'threshold':cut,'n_calibration_queries':len(part),'accepted_queries':size,
                  'accepted_groups':ng,'error_groups':k,'upper_cp_screening_bound':bound,
                  'number_grid_cutoffs':len(grid)})
  else:
   result.append({'method':m,'language':lang,'direction':direction,'status':'ABSTAIN_ALL',
                  'threshold':None,'n_calibration_queries':len(part),'accepted_queries':0,
                  'accepted_groups':0,'error_groups':None,'upper_cp_screening_bound':None,
                  'number_grid_cutoffs':len(grid)})
 outdf=pd.DataFrame(result)
 outdf.to_csv(out/'VALIDATION_SCREENING_THRESHOLDS.csv',index=False)
 status={'status':'VALIDATION_ONLY_CALIBRATION_COMPLETED_NO_GUARANTEE','validation_rows':len(df),
        'tasks':len(result),'test_evaluation_authorized':False,'assumptions_unverified':
        ['group exchangeability','selection-valid confidence bounds for conditional selected-group risk',
         'candidate pool comparability','test dataset governance']}
 (out/'CALIBRATION_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
 print(json.dumps(status,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,default=Path('inputs/validation_confidence_evidence.csv'))
 p.add_argument('--config',type=Path,default=Path('outputs/p4_06c_freeze/P4_06C_LOCK.json'))
 p.add_argument('--output',type=Path,default=Path('outputs/p4_06c_calibration'))
 a=p.parse_args()
 try:main(a.evidence,a.config,a.output)
 except Exception as e:print(json.dumps({'status':'CALIBRATION_NOT_COMPLETED','error':str(e)}));sys.exit(1)

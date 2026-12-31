#!/usr/bin/env python3
"""P3_03 multi-seed guarded orchestration. Subprocesses are isolated/resumable."""
import argparse,csv,hashlib,json,subprocess,sys,time
from pathlib import Path
from collections import defaultdict
import pandas as pd

def main():
 p=argparse.ArgumentParser(description='Run guarded GhaAdaptiveGraph replicates in one command')
 p.add_argument('--output',default='outputs/p3_03_stability')
 p.add_argument('--seeds',default='20261113,20261114,20261115')
 p.add_argument('--controls',default='original,rewired,no_edges')
 p.add_argument('--control-all-seeds',action='store_true',help='By default only original runs all seeds; controls run first seed')
 a,rest=p.parse_known_args()
 if '--output' in rest or '--seed' in rest or '--graph-control' in rest:raise ValueError('Set output, seeds and controls on the outer runner, not the forwarded arguments')
 seeds=[int(x) for x in a.seeds.split(',') if x.strip()]; controls=[x.strip() for x in a.controls.split(',') if x.strip()]
 if not seeds or not controls:raise ValueError('Provide at least one seed and control')
 if len(set(seeds))!=len(seeds) or len(set(controls))!=len(controls):raise ValueError('Seeds and controls must be unique')
 if any(c not in ('original','rewired','no_edges') for c in controls):raise ValueError('Invalid control')
 root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
 failures=[];runs=[]
 for control in controls:
  for seed in (seeds if control=='original' or a.control_all_seeds else seeds[:1]):
   out=root/f'{control}_seed{seed}'
   cmd=[sys.executable,str(Path(__file__).with_name('run_paper3.py')),'--output',str(out),'--seed',str(seed),'--graph-control',control,*rest]
   print('\nRUN:', ' '.join(cmd),flush=True)
   t=time.time();r=subprocess.run(cmd,check=False)
   status=out/'RUN_STATUS.json'
   report=json.loads(status.read_text()) if status.exists() else {'status':'NO_STATUS'}
   row={'control':control,'seed':seed,'output':str(out),'return_code':r.returncode,'status':report.get('status','unknown'),'wall_seconds':time.time()-t}
   runs.append(row)
   if r.returncode!=0 or not str(row['status']).startswith('COMPLETED'):
    failures.append(row)
    break
  if failures:break
 pd.DataFrame(runs).to_csv(root/'RUN_REGISTER.csv',index=False)
 if failures:
  (root/'FINAL_STATUS.json').write_text(json.dumps({'status':'FAILED','runs':runs,'failures':failures},indent=2))
  raise RuntimeError('One or more guarded replicates failed; inspect corresponding RUN_STATUS.json; no combined result produced')
 allrows=[]
 for row in runs:
  df=pd.read_csv(Path(row['output'])/'all_task_metrics.csv')
  df['control']=row['control'];df['seed']=row['seed'];allrows.append(df)
 concat=pd.concat(allrows,ignore_index=True)
 concat.to_csv(root/'all_seed_task_metrics.csv',index=False)
 task=concat.groupby(['control','seed','method','language','direction'],as_index=False)[['success1','mrr','recall10']].mean()
 per_seed=task.groupby(['control','seed','method'],as_index=False)[['success1','mrr','recall10']].mean()
 per_seed.to_csv(root/'per_seed_macro.csv',index=False)
 summary=per_seed.groupby(['control','method'])[['success1','mrr','recall10']].agg(['mean','std','count'])
 summary.columns=['_'.join(col) for col in summary.columns]
 summary.reset_index().to_csv(root/'descriptive_summary.csv',index=False)
 (root/'FINAL_STATUS.json').write_text(json.dumps({'status':'COMPLETED_DEVELOPMENT','runs':runs,'cautions':['Control runs default to one seed; do not infer structural robustness across seeds without --control-all-seeds','Models are trained on outer-training pairs with prespecified hyperparameters; inner split checks are not nested tuning','Seed means are descriptive, not inferential confidence intervals','Source model differs from Paper 1 graph topology','No protected test or independent language judgments']},indent=2))
 print('COMPLETE:',root/'descriptive_summary.csv',flush=True)
if __name__=='__main__':main()

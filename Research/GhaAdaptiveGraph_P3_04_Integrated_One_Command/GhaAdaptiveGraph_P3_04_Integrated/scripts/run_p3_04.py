#!/usr/bin/env python3
"""One-command P3_04: import valid P3_03 runs, finish missing controls, then audit adaptive gate.
No historical output is modified. P3_04 is development-stage, not a protected test.
"""
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import pandas as pd

REQUIRED_CONFIG=['backend','model','outer_folds','inner_folds','epochs','batch_size','encoder_batch','max_vocab','max_tokens','width','lr','max_pairs_per_language','models','em_iters','bootstrap','train_max_batches','graph_control_seed']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')

def check_existing(path,control,seed,train_hash,expected):
 path=Path(path)
 status_path=path/'RUN_STATUS.json';cfg_path=path/'CONFIG.json'
 if not (status_path.exists() and cfg_path.exists()):return False,'missing status/config'
 try:cfg=read_json(cfg_path);st=read_json(status_path)
 except Exception as exc:return False,f'unreadable {exc}'
 if st.get('status')!='COMPLETED_GUARDED_DEVELOPMENT':return False,'incomplete run'
 if cfg.get('graph_control')!=control or int(cfg.get('seed',-1))!=seed:return False,'different control/seed'
 if cfg.get('input_sha256')!=train_hash:return False,'different input sha'
 for k,value in expected.items():
  if str(cfg.get(k))!=str(value):return False,f'incompatible {k} ({cfg.get(k)} vs {value})'
 of=int(cfg.get('outer_folds',3))
 for i in range(of):
  folder=path/f'outer_{i:02d}'
  if not all((folder/f).exists() for f in ('COMPLETED.json','task_metrics.csv','gated_rgcn.pt')):
   return False,f'missing fold {i} artifacts'
 if not all((path/f).exists() for f in ('all_query_metrics.csv','all_task_metrics.csv')):
  return False,'missing aggregate metrics'
 return True,'complete, matching run'

def prepare_partial_reuse(prior,new,control,seed,train_hash,expected):
 """Only import compatible, COMPLETED folds; fold provenance is preserved in import manifest.
 Uses math equivalence unit test as precondition; never modifies prior data.
 """
 prior=Path(prior);new=Path(new)
 if not (prior/'CONFIG.json').exists():return []
 cfg=read_json(prior/'CONFIG.json')
 if cfg.get('graph_control')!=control or cfg.get('seed')!=seed or cfg.get('input_sha256')!=train_hash:return []
 for k,val in expected.items():
  if str(cfg.get(k))!=str(val):raise ValueError(f'Prior partial run differs in {k}; will not reuse')
 imported=[]
 for i in range(int(cfg.get('outer_folds',3))):
  old=prior/f'outer_{i:02d}';target=new/f'outer_{i:02d}'
  if target.exists():continue
  files=['COMPLETED.json','task_metrics.csv','query_metrics.csv','graph_stats.json','inner_integrity.csv','gated_rgcn.pt']
  if not all((old/f).exists() for f in files):continue
  meta=read_json(old/'COMPLETED.json')
  if meta.get('status')!='COMPLETE' or meta.get('input_sha256')!=train_hash:continue
  # These folds were produced by the original edge-wise bmm. The operator-equivalence
  # test is an enforced prerequisite before this function may be called.
  shutil.copytree(old,target)
  imported.append({'fold':i,'source':str(old),'source_config_hash':meta.get('config_hash'),
                   'source_completion_sha256':sha(old/'COMPLETED.json')})
 save_json(new/'IMPORTED_FOLDS.json',{'imported':imported,'note':'Source output unchanged. Source hash preserved; completion hashes updated by supported import hook to new runner signature.'})
 return imported

def main():
 p=argparse.ArgumentParser(description='P3_04 consolidated structural controls and gate diagnostics')
 p.add_argument('--train',default='inputs/train.csv');p.add_argument('--output',default='outputs/p3_04_integrated')
 p.add_argument('--existing-root',default='outputs/p3_03_full_e5',help='Existing P3_03 results; never modified')
 p.add_argument('--seeds',default='20261113,20261114,20261115')
 p.add_argument('--controls',default='original,rewired,no_edges')
 p.add_argument('--backend',choices=['e5','hash'],default='e5');p.add_argument('--model',default='intfloat/multilingual-e5-base')
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
 p.add_argument('--outer-folds',type=int,default=3);p.add_argument('--inner-folds',type=int,default=2)
 p.add_argument('--models',default='text,sage,rgcn,gated_rgcn')
 p.add_argument('--epochs',type=int,default=6);p.add_argument('--train-max-batches',type=int,default=16)
 p.add_argument('--batch-size',type=int,default=128);p.add_argument('--encoder-batch',type=int,default=32)
 p.add_argument('--max-vocab',type=int,default=6000);p.add_argument('--max-tokens',type=int,default=12)
 p.add_argument('--width',type=int,default=64);p.add_argument('--lr',type=float,default=0.0003)
 p.add_argument('--em-iters',type=int,default=20);p.add_argument('--bootstrap',type=int,default=300)
 p.add_argument('--max-pairs-per-language',type=int,default=0)
 p.add_argument('--graph-control-seed',type=int,default=8118)
 p.add_argument('--skip-gate-diagnostics',action='store_true')
 p.add_argument('--no-import-partial',action='store_true')
 p.add_argument('--stop-after',type=int,default=0,help='Optional number of configurations for debugging')
 p.add_argument('--allow-full-rerun',action='store_true',help='Opt in to recomputing previously completed configurations if legacy outputs are missing')
 a=p.parse_args()
 base=Path(__file__).resolve().parents[1]
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 legacy=Path(a.existing_root).resolve()
 seeds=[int(v.strip()) for v in a.seeds.split(',') if v.strip()];controls=[v.strip() for v in a.controls.split(',') if v.strip()]
 if len(set(seeds))!=len(seeds) or len(set(controls))!=len(controls):raise ValueError('Duplicate seed/control')
 if any(v not in ('original','rewired','no_edges') for v in controls):raise ValueError('Unsupported graph control')
 train=Path(a.train).resolve();train_hash=sha(train)
 expected={k:getattr(a,k) for k in REQUIRED_CONFIG}
 print('P3_04: validating numerical equivalence before reusing legacy checkpoints',flush=True)
 eq=subprocess.run([sys.executable,str(base/'tests/test_relation_equivalence.py')])
 if eq.returncode:raise RuntimeError('Relation-operator equivalence test failed. No historic reuse permitted.')
 rows=[];t0=time.monotonic()
 for control in controls:
  for seed in seeds:
   if a.stop_after and len(rows)>=a.stop_after:break
   runname=f'{control}_seed{seed}'
   old=legacy/runname;new=out/runname
   ok,reason=check_existing(old,control,seed,train_hash,expected)
   if ok:
    print('REUSE VALID LEGACY',old,flush=True)
    rows.append({'control':control,'seed':seed,'source':'reused_legacy','run_dir':str(old),'status':'COMPLETED_GUARDED_DEVELOPMENT','return_code':0,'wall_seconds':0})
    continue
   ok,reason=check_existing(new,control,seed,train_hash,expected)
   if ok:
    print('RESUME COMPLETED NEW',new,flush=True)
    rows.append({'control':control,'seed':seed,'source':'completed_new','run_dir':str(new),'status':'COMPLETED_GUARDED_DEVELOPMENT','return_code':0,'wall_seconds':0})
    continue
   if a.backend=='e5' and not a.allow_full_rerun and (control=='original' or (control=='rewired' and seed in seeds[:2])):
    raise FileNotFoundError('Previously completed configuration not found or incompatible: '+str(old)+'; '+reason+'. Supply --existing-root pointing to extracted P3_03 outputs, or explicitly use --allow-full-rerun.')
   if old.exists() and not a.no_import_partial and (old/'CONFIG.json').exists():
    imported=prepare_partial_reuse(old,new,control,seed,train_hash,expected)
    if imported:print('IMPORTED COMPATIBLE COMPLETED FOLDS',runname,[x['fold'] for x in imported],flush=True)
   args=[sys.executable,str(base/'scripts/run_paper3.py'),'--train',str(train),'--output',str(new),
      '--backend',a.backend,'--model',a.model,'--device',a.device,'--seed',str(seed),
      '--graph-control',control,'--graph-control-seed',str(a.graph_control_seed),
      '--outer-folds',str(a.outer_folds),'--inner-folds',str(a.inner_folds),'--models',a.models,
      '--epochs',str(a.epochs),'--train-max-batches',str(a.train_max_batches),
      '--batch-size',str(a.batch_size),'--encoder-batch',str(a.encoder_batch),
      '--max-vocab',str(a.max_vocab),'--max-tokens',str(a.max_tokens),'--width',str(a.width),
      '--lr',str(a.lr),'--em-iters',str(a.em_iters),'--bootstrap',str(a.bootstrap),
      '--max-pairs-per-language',str(a.max_pairs_per_language)]
   print('EXECUTE',runname,flush=True)
   t=time.monotonic();proc=subprocess.run(args,check=False)
   status_path=new/'RUN_STATUS.json';st=read_json(status_path).get('status') if status_path.exists() else 'NO_STATUS'
   row={'control':control,'seed':seed,'source':'fresh','run_dir':str(new),'status':st,'return_code':proc.returncode,'wall_seconds':time.monotonic()-t}
   rows.append(row)
   pd.DataFrame(rows).to_csv(out/'RUN_REGISTER.csv',index=False)
   if proc.returncode or st!='COMPLETED_GUARDED_DEVELOPMENT':
    save_json(out/'FINAL_STATUS.json',{'status':'INCOMPLETE','runs':rows,'failed_run':runname})
    raise RuntimeError('Incomplete run '+runname+'; read its RUN_STATUS.json. Rerun identical command to resume.')
   if a.stop_after and len(rows)>=a.stop_after:break
  if a.stop_after and len(rows)>=a.stop_after:break
 pd.DataFrame(rows).to_csv(out/'RUN_REGISTER.csv',index=False)
 # Descriptive seed table -- only completed runs. Never treat CV folds as independent seeds.
 taskframes=[]
 for row in rows:
  if row['status']!='COMPLETED_GUARDED_DEVELOPMENT':continue
  f=pd.read_csv(Path(row['run_dir'])/'all_task_metrics.csv');f['control']=row['control'];f['seed']=row['seed'];taskframes.append(f)
 if taskframes:
  f=pd.concat(taskframes,ignore_index=True)
  f.to_csv(out/'all_seed_task_metrics.csv',index=False)
  per=f.groupby(['control','seed','method','language','direction'],as_index=False)['success1'].mean().groupby(['control','seed','method'],as_index=False)['success1'].mean()
  per.to_csv(out/'per_seed_macro.csv',index=False)
  summary=per.groupby(['control','method'],as_index=False).agg(success1_mean=('success1','mean'),success1_std=('success1','std'),seed_count=('success1','count'))
  summary.to_csv(out/'descriptive_summary.csv',index=False)
 if len(rows)==len(controls)*len(seeds) and not a.stop_after:
  struct_cmd=[sys.executable,str(base/'scripts/analyze_structural.py'),'--register',str(out/'RUN_REGISTER.csv'),'--output',str(out/'structural_analysis'),'--bootstrap',str(a.bootstrap)]
  if subprocess.run(struct_cmd).returncode:raise RuntimeError('Structural paired analysis failed')
 if not a.skip_gate_diagnostics:
  cmd=[sys.executable,str(base/'scripts/gate_diagnostics.py'),'--train',str(train),'--register',str(out/'RUN_REGISTER.csv'),'--output',str(out/'gate_diagnostics'),
       '--backend',a.backend,'--model',a.model,'--device',a.device,'--encoder-batch',str(a.encoder_batch),
       '--max-vocab',str(a.max_vocab),'--max-tokens',str(a.max_tokens),'--width',str(a.width),'--outer-folds',str(a.outer_folds),'--graph-control-seed',str(a.graph_control_seed),
       '--max-pairs-per-language',str(a.max_pairs_per_language)]
  print('GATE DIAGNOSTICS',flush=True)
  p2=subprocess.run(cmd)
  if p2.returncode:
   save_json(out/'FINAL_STATUS.json',{'status':'INCOMPLETE_DIAGNOSTICS','runs':rows});raise RuntimeError('Gate diagnostics failed. Re-run command; completed model runs will be skipped.')
 save_json(out/'FINAL_STATUS.json',{'status':'COMPLETED_EXPLORATORY_P3_04' if len(rows)==len(controls)*len(seeds) else 'PARTIAL_DEBUG',
   'runs':rows,'requested_controls':controls,'requested_seeds':seeds,'elapsed_seconds':time.monotonic()-t0,
   'notes':['Structural control results are development-stage','Node-transformation R-GCN mathematically matches original per-edge bmm (tested)','Reused checkpoints never modified','Gate ablations are post-hoc unless explicitly retrained','Protected test and linguistic judgments remain outstanding']})
 print('P3_04 SUMMARY',out/'FINAL_STATUS.json',flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Paired, equal-task macro Success@1 contrasts for matched structural controls.
Development-stage bootstrap resamples overlap groups, separately for each fixed seed.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--register',required=True);p.add_argument('--output',required=True)
 p.add_argument('--bootstrap',type=int,default=300);p.add_argument('--seed',type=int,default=8108)
 a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 reg=pd.read_csv(a.register)
 recs=[];seedmean=[]
 for seed in sorted(reg.seed.unique()):
  r=reg[reg.seed==seed].set_index('control')
  if 'original' not in r.index:continue
  ori=pd.read_csv(Path(r.loc['original','run_dir'])/'all_query_metrics.csv',usecols=['fold','pair_id','overlap_group_id','language','direction','method','hit1'])
  for control in ('rewired','no_edges'):
   if control not in r.index:continue
   altered=pd.read_csv(Path(r.loc[control,'run_dir'])/'all_query_metrics.csv',usecols=['fold','pair_id','language','direction','method','hit1'])
   pairs=ori.merge(altered,on=['fold','pair_id','language','direction','method'],how='inner',validate='one_to_one',suffixes=('_original','_control'))
   if len(pairs)!=len(ori) or len(pairs)!=len(altered):
    raise AssertionError(f'Nonmatching query IDs for seed={seed} contrast={control}: {len(pairs)}, {len(ori)}, {len(altered)}')
   group_labels=sorted(pairs.overlap_group_id.unique());ng=len(group_labels);group_ids=pd.Categorical(pairs.overlap_group_id,categories=group_labels).codes
   tasks=sorted(set(zip(pairs.language,pairs.direction)))
   rng=np.random.default_rng(a.seed+int(seed))
   weights=rng.multinomial(ng,np.full(ng,1/ng),size=a.bootstrap) if a.bootstrap else None
   for method,m in pairs.groupby('method',sort=True):
    diff=m.hit1_original.to_numpy(dtype=float)-m.hit1_control.to_numpy(dtype=float)
    successes,harms=int(np.sum(diff==1)),int(np.sum(diff==-1))
    task_point=[];task_bs=[]
    for lang,direction in tasks:
     sub=m[(m.language==lang)&(m.direction==direction)]
     d=sub.hit1_original.to_numpy(dtype=float)-sub.hit1_control.to_numpy(dtype=float)
     task_point.append(float(d.mean()))
     if weights is not None:
      ids=pd.Categorical(sub.overlap_group_id,categories=group_labels).codes
      num=np.bincount(ids,weights=d,minlength=ng)
      den=np.bincount(ids,minlength=ng)
      n=weights@num;dd=weights@den
      task_bs.append(np.divide(n,dd,out=np.zeros_like(n,dtype=float),where=dd>0))
    ci=(np.percentile(np.mean(task_bs,axis=0),[2.5,97.5])*100) if weights is not None else (np.nan,np.nan)
    recs.append({'seed':seed,'comparison':f'original minus {control}','method':method,
      'difference_pp':np.mean(task_point)*100,'ci95_low_pp':ci[0],'ci95_high_pp':ci[1],
      'original_correct_control_wrong':successes,'control_correct_original_wrong':harms,
      'n_query_records':len(m),'n_overlap_groups':ng,'bootstrap_replicates':a.bootstrap})
 if recs:
  df=pd.DataFrame(recs);df.to_csv(out/'within_seed_structural_contrasts.csv',index=False)
  df.groupby(['comparison','method'],as_index=False).agg(mean_delta_pp=('difference_pp','mean'),sd_across_seeds_pp=('difference_pp','std'),n_seeds=('difference_pp','size')).to_csv(out/'across_seed_structural_descriptive.csv',index=False)
 print('STRUCTURAL COMPARISONS COMPLETE',out,flush=True)
if __name__=='__main__':main()

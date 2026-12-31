"""Finite-population stratified SRS estimates for the frozen top-1 sample."""
from pathlib import Path
import argparse, json, math
import pandas as pd
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--review',type=Path,default=Path('review')); p.add_argument('--output',type=Path,default=Path('dual_relevance_results')); args=p.parse_args(); r=args.review
sample=pd.read_csv(r/'COORDINATOR_query_sample.csv'); key=pd.read_csv(r/'COORDINATOR_item_key.csv'); design=pd.read_csv(r/'COORDINATOR_sampling_design.csv'); final=pd.read_csv(r/'COORDINATOR_final_adjudications.csv',keep_default_na=False)
allowed={'equivalent','not_equivalent','uncertain'}
assert final.item_id.is_unique and set(final.item_id)==set(key.item_id), 'Final item IDs inconsistent'
for reviewer in ['A','B']:
 parts=[pd.read_csv(f,keep_default_na=False) for f in sorted(r.glob(f'*_reviewer_{reviewer}.csv'))]; assert parts, 'Missing reviewer files'; x=pd.concat(parts); assert x.item_id.is_unique and set(x.item_id)==set(key.item_id), 'Reviewer IDs inconsistent'; assert set(x.decision)<=allowed and x.reason.str.strip().ne('').all(), 'Incomplete reviewer judgments'
assert set(final.decision)<={'equivalent','not_equivalent'}, 'Resolve uncertain or blank final decisions before analysis'
assert final.adjudicator.str.strip().ne('').all() and final.reason.str.strip().ne('').all(), 'Missing final adjudication documentation'
k=key.merge(final[['item_id','decision']],on='item_id',validate='one_to_one'); k['human']=(k.decision=='equivalent').astype(int)
for side in ['graph','lexical']:
 d=k[k['is_'+side]==1].set_index('sample_id').human; assert d.index.is_unique and set(d.index)==set(sample.sample_id); sample[side+'_human']=sample.sample_id.map(d)
sample['human_gap']=sample.graph_human-sample.lexical_human; sample['publisher_gap']=sample.graph_publisher-sample.lexical_publisher; sample['psi']=sample.human_gap-sample.publisher_gap
metrics=['graph_human','lexical_human','human_gap','publisher_gap','psi']; rows=[]
assert not design.duplicated(['task','stratum']).any(); assert set(map(tuple,design[['task','stratum']].to_numpy()))==set(map(tuple,sample[['task','stratum']].drop_duplicates().to_numpy()))
for task,d in design.groupby('task'):
 N=d.N_h.sum()
 for m in metrics:
  est=var=0.
  for h in d.itertuples():
   a=sample[(sample.task==task)&(sample.stratum==h.stratum)][m]; assert len(a)==h.n_h and h.n_h<=h.N_h; w=h.N_h/N; est+=w*a.mean()
   if h.n_h<h.N_h:
    assert h.n_h>=2; var+=w*w*(1-h.n_h/h.N_h)*a.var(ddof=1)/h.n_h
  rows.append([task,m,est,var])
t=pd.DataFrame(rows,columns=['task','metric','estimate','design_variance']); macro=t.groupby('metric').agg(estimate=('estimate','mean'),design_variance=('design_variance',lambda x:x.sum()/len(x)**2)).reset_index(); macro['standard_error']=np.sqrt(macro.design_variance); macro['ci_low']=macro.estimate-1.96*macro.standard_error; macro['ci_high']=macro.estimate+1.96*macro.standard_error
args.output.mkdir(exist_ok=False,parents=True); t.to_csv(args.output/'task_estimates.csv',index=False); macro.to_csv(args.output/'macro_estimates.csv',index=False); print(macro.to_string(index=False)); print('Estimates conditional on fixed validation frame and adjudicated labels; normal intervals approximate.')

#!/usr/bin/env python3
"""Group-clustered paired bootstrap on existing validation evidence; descriptive only."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--evidence',default='inputs/validation_confidence_evidence.csv');p.add_argument('--output',default='outputs/paired_stats');p.add_argument('--replicates',type=int,default=1000);p.add_argument('--seed',type=int,default=20261124);args=p.parse_args()
 if args.replicates<200:raise ValueError('Use >=200 bootstrap replicates')
 d=pd.read_csv(args.evidence,dtype={'group_key':str,'query_key':str})
 if set(d.partition)!= {'validation'} or d.groupby('method').size().nunique()!=1:raise ValueError('Expected complete validation evidence')
 methods=['text','graph','rewired_mean','lexical','graph_lexical','aligned_direct','aligned_direct_char']
 d=d[d.method.isin(methods)]
 idx=['language','direction','query_key'];wide=d.pivot(index=idx,columns='method',values='success_at_1')
 meta=d[d.method=='text'].set_index(idx)[['group_key']]
 joined=wide.join(meta).reset_index()
 if len(joined)!=4155 or joined[methods].isna().any().any():raise ValueError('Pairwise rows are incomplete')
 # Group_key can encode >1 sorted overlap_group_id, but each query has a primary normalized group string.
 # Resample across the 1133 observed group-key clusters, preserving all their language/direction query rows.
 a=joined.groupby('group_key')[methods].agg(['sum','count']);groups=sorted(joined.group_key.unique());ng=len(groups)
 sums=np.stack([[a.loc[g,(m,'sum')] for m in methods] for g in groups]).astype(float)
 counts=np.stack([[a.loc[g,(m,'count')] for m in methods] for g in groups]).astype(float)
 rng=np.random.default_rng(args.seed);den=int(len(joined))
 base=joined[methods].mean();comparisons=[('graph','text'),('rewired_mean','text'),('aligned_direct','text'),('aligned_direct_char','text'),('aligned_direct_char','aligned_direct')]
 results=[]
 for m,b in comparisons:
  i=methods.index(m);j=methods.index(b)
  res=[]
  for k in range(args.replicates):
   ids=rng.integers(0,ng,size=ng);s=sums[ids].sum(axis=0);n=counts[ids].sum(axis=0)
   res.append(s[i]/n[i]-s[j]/n[j])
  observed=float(base[m]-base[b]); lo,hi=np.quantile(res,[0.025,0.975]);
  results.append({'method':m,'comparator':b,'observed_difference_pp':round(observed*100,4),'bootstrap_ci95_lower_pp':round(lo*100,4),'bootstrap_ci95_upper_pp':round(hi*100,4),'bootstrap_replicates':args.replicates,'cluster_count':ng})
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True);pd.DataFrame(results).to_csv(out/'PAIRED_CLUSTER_BOOTSTRAP.csv',index=False)
 task=d.groupby(['method','language','direction']).success_at_1.agg(['mean','count']).reset_index();task.to_csv(out/'TASK_ACCURACY.csv',index=False)
 status={'status':'COMPLETE_DESCRIPTIVE_VALIDATION_ONLY','queries':den,'clusters':ng,'replicates':args.replicates,'confidence_intervals':'exploratory group-cluster bootstrap; reuse of validation labels and selection not accounted for','test_evaluation_authorized':False,'results':results}
 (out/'STATISTICAL_STATUS.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2))
if __name__=='__main__':main()

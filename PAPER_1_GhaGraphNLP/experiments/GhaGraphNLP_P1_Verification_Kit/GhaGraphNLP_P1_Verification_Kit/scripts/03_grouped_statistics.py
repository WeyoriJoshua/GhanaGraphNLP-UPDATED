"""Grouped paired bootstrap + whole-group sign randomization (independent verifier).
Input: 02_verify_retrieval query_metrics.csv; compare TWO methods on an identical task/query set.
This verifier does not assert exact equivalence to manuscript's original P1_09 scripts.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def task_macro(df,metric):
    return float(df.groupby(['language','direction'])[metric].mean().mean())

def main():
    p=argparse.ArgumentParser();p.add_argument('--queries',required=True);p.add_argument('--method-a',required=True);p.add_argument('--method-b',required=True)
    p.add_argument('--metric',choices=['s1','mrr','s5','s10','ndcg10','recall10'],default='s1')
    p.add_argument('--bootstrap',type=int,default=5000);p.add_argument('--permutations',type=int,default=9999)
    p.add_argument('--seed',type=int,default=20261102);p.add_argument('--out',default='outputs/paired_stats.json');a=p.parse_args()
    df=pd.read_csv(a.queries,dtype={'query_id':str,'group_id':str},keep_default_na=False)
    key=['language','direction','query_id']
    va=df[df.method==a.method_a];vb=df[df.method==a.method_b]
    if va.duplicated(key).any() or vb.duplicated(key).any():raise ValueError('Repeated query in a method')
    j=va[key+['group_id',a.metric]].merge(vb[key+['group_id',a.metric]],on=key,how='outer',suffixes=('_a','_b'),indicator=True)
    if (j._merge!='both').any() or j.group_id_a.ne(j.group_id_b).any():raise ValueError('Methods differ in query or group membership')
    j['diff']=j[f'{a.metric}_a']-j[f'{a.metric}_b']
    observed=task_macro(j.rename(columns={'diff':a.metric}),a.metric)
    groups=j.group_id_a.unique(); ng=len(groups)
    rng=np.random.default_rng(a.seed)
    # Aggregate per group and task, including multiplicity of queries within each group.
    tasks=j[['language','direction']].drop_duplicates().sort_values(['language','direction']).reset_index(drop=True)
    taskmap={(r.language,r.direction):i for i,r in tasks.iterrows()}
    groupmap={g:i for i,g in enumerate(groups)}
    numer=np.zeros((ng,len(tasks)));denom=np.zeros_like(numer)
    for r in j.itertuples(index=False):
        gi=groupmap[r.group_id_a];ti=taskmap[(r.language,r.direction)]
        numer[gi,ti]+=r.diff;denom[gi,ti]+=1
    if np.any(denom.sum(axis=0)==0):raise ValueError('Empty task')
    def agg(n,d):
        if np.any(d==0):return np.nan
        return float(np.mean(n/d))
    boot=[]
    for _ in range(a.bootstrap):
        draw=rng.integers(0,ng,ng)
        n=numer[draw].sum(axis=0);d=denom[draw].sum(axis=0)
        val=agg(n,d)
        if np.isfinite(val):boot.append(val)
    if len(boot)<a.bootstrap*.95:raise ValueError('Too many empty-task bootstraps; reconsider groups')
    ci=np.quantile(boot,[.025,.975]).tolist()
    obs_abs=abs(observed);extreme=0
    base_d=denom.sum(axis=0)
    for _ in range(a.permutations):
        signs=rng.choice([-1,1],size=ng)
        stat=agg((numer*signs[:,None]).sum(axis=0),base_d)
        extreme+=abs(stat)>=obs_abs-1e-14
    pval=(extreme+1)/(a.permutations+1)
    o={'method_a':a.method_a,'method_b':a.method_b,'metric':a.metric,'effect':observed,
       'interval_95_percentile':ci,'unadjusted_p_value':pval,'groups':ng,'queries':len(j),
       'bootstrap_replicates':len(boot),'permutations':a.permutations,'seed':a.seed,
       'note':'p-value is unadjusted. Reproduce the full 22-test / 8-test families and apply Holm in joint output for manuscript comparisons.'}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(o,indent=2),encoding='utf8');print(json.dumps(o,indent=2))
if __name__=='__main__':main()

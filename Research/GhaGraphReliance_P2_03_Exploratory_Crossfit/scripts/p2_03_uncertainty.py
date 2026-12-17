"""Exploratory grouped bootstrap for P2_03 cross-fitted validation predictions."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd

def run(a):
    out=Path(a.out);rows=[]
    for alpha in ['0p005','0p02']:
        df=pd.read_csv(out/f'oof_predictions_alpha_{alpha}.csv',dtype={'group_id':str,'query_id':str})
        tasks=sorted(set(zip(df.language,df.direction)))
        gids=sorted(df.group_id.unique()); gm={x:i for i,x in enumerate(gids)}
        tm={x:i for i,x in enumerate(tasks)}
        g=np.array([gm[v] for v in df.group_id]);t=np.array([tm[v] for v in zip(df.language,df.direction)])
        cols=['text_only_selector_s1','graph_aware_selector_s1','always_fuse_s1']
        baseline=df.always_text_s1.to_numpy(float)
        delta=np.column_stack([df[c].to_numpy(float)-baseline for c in cols]+[df.graph_aware_selector_s1.to_numpy(float)-df.text_only_selector_s1.to_numpy(float)])
        sums=np.zeros((len(gids),len(tasks),4));counts=np.zeros((len(gids),len(tasks)))
        np.add.at(sums,(g,t),delta);np.add.at(counts,(g,t),1)
        obs=(sums.sum(axis=0)/counts.sum(axis=0)[:,None]).mean(axis=0)
        rng=np.random.default_rng(20261110);draws=[]
        for _ in range(2000):
            w=rng.multinomial(len(gids),np.full(len(gids),1/len(gids)))
            den=w@counts
            if np.any(den==0):continue
            draws.append(((np.einsum('g,gtm->tm',w,sums))/den[:,None]).mean(axis=0))
        ci=np.quantile(draws,[.025,.975],axis=0)
        labels=['Text-only selector − E5','Graph-aware selector − E5','Always fusion − E5','Graph-aware − text-only selector']
        for i,name in enumerate(labels):
            rows.append(dict(alpha=float(alpha.replace('p','.')),comparison=name,difference_pp=100*obs[i],ci95_low_pp=100*ci[0,i],ci95_high_pp=100*ci[1,i],bootstrap_replications=len(draws),sampling_unit='English-pivot group',scope='Exploratory, post-selection validation'))
    pd.DataFrame(rows).to_csv(out/'grouped_exploratory_intervals.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',default='results');run(p.parse_args())

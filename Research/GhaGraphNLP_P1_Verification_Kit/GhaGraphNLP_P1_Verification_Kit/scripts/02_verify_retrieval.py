"""Calculate rank metrics directly from exported candidate-level scores.
Required CSV: method,language,direction,query_id,candidate_id,score,is_positive,group_id
Optional: split (filter by --split), candidate_rank is NOT trusted. Query IDs may recur across tasks.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def metrics(ranked, positives):
    hits=np.array([v in positives for v in ranked],dtype=bool)
    positions=np.flatnonzero(hits)+1
    if not len(positions):return {'s1':0.,'s5':0.,'s10':0.,'mrr':0.,'ndcg10':0.,'recall10':0.}
    best=positions[0]
    dcg=sum(1/np.log2(pos+1) for pos in positions if pos<=10)
    ideal=sum(1/np.log2(j+2) for j in range(min(len(positives),10)))
    return {'s1':float(best<=1),'s5':float(best<=5),'s10':float(best<=10),
       'mrr':1./best,'ndcg10':dcg/ideal,'recall10':float((positions<=10).sum()/len(positives))}

def calculate(df):
    required={'method','language','direction','query_id','candidate_id','score','is_positive','group_id'}
    if not required.issubset(df.columns):raise ValueError(f'Missing {sorted(required-set(df.columns))}')
    df=df.copy()
    df['score']=pd.to_numeric(df['score'],errors='raise')
    if not np.isfinite(df.score).all():raise ValueError('Non-finite candidate scores')
    df['is_positive']=df['is_positive'].astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if df.is_positive.isna().any():raise ValueError('is_positive requires true/false or 1/0')
    if df.duplicated(['method','language','direction','query_id','candidate_id']).any():raise ValueError('Duplicate scored candidates')
    groups=['method','language','direction','query_id']
    out=[]
    for (method,lang,direction,qid),g in df.groupby(groups,sort=False):
        if g.group_id.nunique()!=1:raise ValueError(f'Inconsistent group_id for query {qid}')
        pos=set(g.loc[g.is_positive,'candidate_id'].astype(str))
        if not pos:raise ValueError(f'No observed positive for query {qid}')
        # Stable candidate-id tie breaks. Check original project uses identical ID sort semantics.
        g=g.assign(candidate_id=g.candidate_id.astype(str)).sort_values(['score','candidate_id'],ascending=[False,True],kind='mergesort')
        row={'method':method,'language':lang,'direction':direction,'query_id':qid,'group_id':str(g.group_id.iloc[0]),
             'candidate_count':len(g),'positive_count':len(pos)}
        row.update(metrics(g.candidate_id.tolist(),pos));out.append(row)
    q=pd.DataFrame(out)
    # A task is language+direction. Each task weighted equally in macro.
    tasks=q.groupby(['method','language','direction'],as_index=False)[['s1','s5','s10','mrr','ndcg10','recall10']].mean()
    macro=tasks.groupby('method',as_index=False)[['s1','s5','s10','mrr','ndcg10','recall10']].mean()
    return q,tasks,macro

def main():
    p=argparse.ArgumentParser();p.add_argument('--scores',required=True);p.add_argument('--outdir',default='outputs/retrieval');p.add_argument('--split',default='validation');a=p.parse_args()
    df=pd.read_csv(a.scores,keep_default_na=False)
    if 'split' in df:df=df.loc[df.split==a.split]
    if df.empty:raise ValueError('No scored rows')
    q,t,m=calculate(df)
    # Check identical tasks, IDs, labels and pools across methods.
    diagnostics=[]
    keys=['language','direction','query_id']
    methods=sorted(df.method.unique())
    for _,g in df.groupby(keys,sort=False):
        present=set(g.method)
        if present!=set(methods):diagnostics.append(f'Method missing in query {tuple(g[keys].iloc[0])}');continue
        fingerprints=[]
        for _,gm in g.groupby('method'):
            fingerprints.append(tuple(sorted(zip(gm.candidate_id.astype(str),gm.is_positive.astype(bool)))))
        if len(set(fingerprints))!=1:diagnostics.append(f'Candidate/positive mismatch: {tuple(g[keys].iloc[0])}')
    if diagnostics: raise ValueError('Unmatched comparison: '+ '; '.join(diagnostics[:5]))
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    q.to_csv(out/'query_metrics.csv',index=False);t.to_csv(out/'task_metrics.csv',index=False);m.to_csv(out/'macro_metrics.csv',index=False)
    print('\nMACRO METRICS (x100 for Success percentage):\n'+m.to_string(index=False));print(f'Files saved to {out}')
if __name__=='__main__':main()

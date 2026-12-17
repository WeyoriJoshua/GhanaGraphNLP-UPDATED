"""Additional independent degree-preserving rewiring controls for GhaGraphNLP P1.
No neural training, no candidate-test access. Original code is imported unchanged.
Outputs do not overwrite original experiment runs.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',required=True,help='Directory containing graph_utility.py, resource_monitor.py, paired_analysis.py, train.csv, queries.csv, candidates.csv, observed_qrels.csv')
    ap.add_argument('--output',required=True)
    ap.add_argument('--seeds',type=int,default=30)
    ap.add_argument('--first-seed',type=int,default=20261201)
    a=ap.parse_args()
    inp=Path(a.inputs).resolve(); out=Path(a.output).resolve()
    if out==inp or inp in out.parents: raise ValueError('Select a separate output directory outside input folder')
    if a.seeds<2:raise ValueError('At least two seeds required')
    sys.path.insert(0,str(inp)); import graph_utility as g
    out.mkdir(parents=True,exist_ok=True)
    required=['train.csv','queries.csv','candidates.csv','observed_qrels.csv','graph_utility.py','paired_analysis.py','resource_monitor.py']
    for f in required:
        if not (inp/f).is_file():raise FileNotFoundError(inp/f)
    gatefile=inp/'gate.json'
    if gatefile.exists():
        gate=json.loads(gatefile.read_text())
        for f in ['train.csv','queries.csv','candidates.csv','observed_qrels.csv']:
            if sha(inp/f)!=gate['artifact_sha256'][f]: raise ValueError('Input hash mismatch: '+f)
    tr=g.read(inp/'train.csv'); q=g.read(inp/'queries.csv'); c=g.read(inp/'candidates.csv'); rel=g.read(inp/'observed_qrels.csv')
    if len(tr)!=18561 or set(tr.partition)!={'train'}: raise ValueError('Unexpected training partition')
    q=q[q.partition=='validation'];c=c[c.partition=='validation'];rel=rel[rel.partition=='validation']
    if q.empty or c.empty or rel.empty:raise ValueError('Missing validation data')
    seeds=list(range(a.first_seed,a.first_seed+a.seeds))
    result=[]; diagnostics=[]; ts=time.perf_counter()
    for lang,training in tr.groupby('language',sort=True):
        en=sorted(set(training.english));loc=sorted(set(training.target));ei={v:i for i,v in enumerate(en)};li={v:i for i,v in enumerate(loc)}
        ve=g.vectorizer();vl=g.vectorizer();Be=ve.fit_transform(en);Bl=vl.fit_transform(loc)
        T=sp.csr_matrix((np.ones(len(training)),([ei[z] for z in training.english],[li[z] for z in training.target])),shape=(len(en),len(loc)))
        if T.nnz!=len(training): raise ValueError('Nonunique translation edges: '+lang)
        tasks=[]
        for direction in ['en_to_local','local_to_en']:
            qq=q[(q.language==lang)&(q.direction==direction)].sort_values('query_id')
            cc=c[(c.language==lang)&(c.direction==direction)].sort_values('candidate_id')
            rr=rel[(rel.language==lang)&(rel.direction==direction)]
            cid={s:i for i,s in enumerate(cc.candidate_id)}; posmap=rr.groupby('query_id').candidate_id.apply(set).to_dict()
            positives=[{cid[p] for p in posmap[x]} for x in qq.query_id]
            if direction=='en_to_local':vs,vt,Bs,Bt=ve,vl,Be,Bl
            else:vs,vt,Bs,Bt=vl,ve,Bl,Be
            Q=vs.transform(qq.text);C=vt.transform(cc.text)
            original=g.scores(Q,Bs,T if direction=='en_to_local' else T.T,Bt,C)
            rows,_=g.evaluate(original,positives)
            result.append(dict(seed='original',language=lang,direction=direction,query_count=len(rows),success_at_1=np.mean([r['success@1'] for r in rows]),mrr=np.mean([r['mrr'] for r in rows])))
            tasks.append((direction,Q,Bs,Bt,C,positives))
        for seed in seeds:
            R,info=g.rewire(T,seed)
            if info['accepted_swaps']!=info['requested_swaps']:raise ValueError('Incomplete swaps: '+lang+' '+str(seed))
            diagnostics.append(dict(language=lang,**info))
            for direction,Q,Bs,Bt,C,positives in tasks:
                S=g.scores(Q,Bs,R if direction=='en_to_local' else R.T,Bt,C)
                rows,_=g.evaluate(S,positives)
                result.append(dict(seed=str(seed),language=lang,direction=direction,query_count=len(rows),success_at_1=np.mean([r['success@1'] for r in rows]),mrr=np.mean([r['mrr'] for r in rows])))
        print('Completed:',lang,'elapsed seconds:',round(time.perf_counter()-ts,2),flush=True)
    results=pd.DataFrame(result); results.to_csv(out/'per_task_rewiring.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'rewiring_diagnostics.csv',index=False)
    macro=results.groupby('seed',sort=False)[['success_at_1','mrr']].mean().reset_index()
    macro.to_csv(out/'per_seed_macro.csv',index=False)
    orig=macro[macro.seed=='original'].iloc[0]
    rew=macro[macro.seed!='original']
    summary={'protocol':'EXPLORATORY_REWIRING_EXTENSION','training_pairs':int(len(tr)),'validation_queries_per_seed':int(len(q)),'independent_rewiring_seeds':seeds,'original_macro_success_at_1':float(orig.success_at_1),'original_macro_mrr':float(orig.mrr),'rewired_success_at_1_mean':float(rew.success_at_1.mean()),'rewired_success_at_1_sd':float(rew.success_at_1.std(ddof=1)),'rewired_success_at_1_min':float(rew.success_at_1.min()),'rewired_success_at_1_max':float(rew.success_at_1.max()),'rewired_success_at_1_quantiles_025_975':rew.success_at_1.quantile([.025,.975]).tolist(),'rewired_mrr_mean':float(rew.mrr.mean()),'rewired_mrr_sd':float(rew.mrr.std(ddof=1)),'observed_minus_rewired_mean_pp':float(100*(orig.success_at_1-rew.success_at_1.mean())),'elapsed_seconds':round(time.perf_counter()-ts,2),'source_sha256':{f:sha(inp/f) for f in required},'limitations':['Randomization distribution is across graph constructions, not a confidence interval for population retrieval quality.','No protected final test evaluation.','Not a trained GNN, and degree-preserving swaps only alter translation edges.','No claims about full Markov-chain mixing or independent linguistic validity.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('source_sha256','limitations','independent_rewiring_seeds')},indent=2))
if __name__=='__main__':main()

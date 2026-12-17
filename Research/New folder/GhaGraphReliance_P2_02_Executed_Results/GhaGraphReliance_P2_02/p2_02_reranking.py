"""P2_02 exploratory candidate-level complementarity and fixed-fusion analysis.

Inputs are read-only. No tuning, fitting, training or candidate-test use.
"""
import argparse, hashlib, io, json, zipfile, time
from pathlib import Path
import numpy as np
import pandas as pd
LANGS=['Ewe','Fante','Ga','Kusaal','Twi']
DIRECTIONS=['en_to_local','local_to_en']
KS=[1,5,10,20]
ALPHAS=[0,.0001,.0005,.001,.002,.005,.01,.02,.05,.10,.25,.50,1]

def arr(z,filename):
    with np.load(io.BytesIO(z.read(filename)),allow_pickle=False) as f:
        return f['scores'],f['query_ids'].astype(str),f['candidate_ids'].astype(str)

def rank_percentile(s):
    # Larger is better, deterministic stable candidate-id order on ties.
    order=np.argsort(-s,axis=1,kind='stable')
    ranks=np.empty_like(order)
    ranks[np.arange(s.shape[0])[:,None],order]=np.arange(s.shape[1])[None,:]
    return 1.-ranks/(max(1,s.shape[1]-1)),order,ranks

def evaluate(order,rel):
    hit=rel[np.arange(len(order))[:,None],order]
    rank=hit.argmax(axis=1)+1
    assert hit.any(axis=1).all()
    return dict(s1=(rank==1).astype(float),mrr=(1/rank).astype(float),s5=(rank<=5).astype(float),s10=(rank<=10).astype(float),s20=(rank<=20).astype(float))

def restricted_order(score,initial_order,k):
    # Reorder ONLY E5 top-k. Preserve membership of the initial E5 top-k.
    top=initial_order[:,:k]
    idx=np.argsort(-np.take_along_axis(score,top,axis=1),axis=1,kind='stable')
    out=initial_order.copy()
    out[:,:k]=np.take_along_axis(top,idx,axis=1)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',required=True)
    p.add_argument('--splits',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args(); t0=time.perf_counter()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.bundle) as z:
        names=set(z.namelist())
        root='Revised_Split_Run_1\\observed_qrels.csv'
        with zipfile.ZipFile(a.splits) as splits:
            assert root in splits.namelist()
            qrels_bytes=splits.read(root)
        qrels=pd.read_csv(io.BytesIO(qrels_bytes),keep_default_na=False)
        with zipfile.ZipFile(a.splits) as splits:
            split_gate=json.loads(splits.read('Revised_Split_Run_1\\gate.json'))
            expected=split_gate['artifact_sha256']['observed_qrels.csv']
            if hashlib.sha256(qrels_bytes).hexdigest()!=expected:
                raise ValueError('Revised relevance checksum mismatch')
        qrels=qrels[(qrels.partition=='validation') & (qrels.relevance==1)]
        gates={n:json.loads(z.read(n)) for n in ['P1_08_Models\\gate.json','P1_07_Graph\\gate.json']}
        rows=[];details=[];checks=[]
        for lang in LANGS:
          for direction in DIRECTIONS:
            key=f'{lang}_{direction}'
            ename=f'P1_08_Models\\intfloat__multilingual-e5-base_original_{key}_scores.npz'
            gname=f'P1_07_Graph\\{key}_graph_paths_scores.npz'
            for nm,stage in [(ename,'P1_08_Models\\gate.json'),(gname,'P1_07_Graph\\gate.json')]:
                expected=gates[stage]['artifact_sha256'][nm.split('\\')[-1]]
                actual=hashlib.sha256(z.read(nm)).hexdigest()
                if expected!=actual:raise ValueError(f'Checksum mismatch: {nm}')
            E,eq,ec=arr(z,ename);G,gq,gc=arr(z,gname)
            if not (np.array_equal(eq,gq) and np.array_equal(ec,gc)):
                raise ValueError('Mismatch in candidate/query order: '+key)
            if not (np.isfinite(E).all() and np.isfinite(G).all()):raise ValueError('Nonfinite score')
            relevant=qrels[(qrels.language==lang)&(qrels.direction==direction)]
            relset=relevant.groupby('query_id').candidate_id.apply(set).to_dict()
            assert set(eq)==set(relset)
            rel=np.array([[cid in relset[qid] for cid in ec] for qid in eq],dtype=bool)
            assert rel.any(axis=1).all()
            er,eo,eranks=rank_percentile(E)
            gr,go,granks=rank_percentile(G)
            em=evaluate(eo,rel); gm=evaluate(go,rel)
            checks.append(dict(language=lang,direction=direction,queries=len(eq),candidates=len(ec),e5_success_at_1=float(em['s1'].mean()),graph_success_at_1=float(gm['s1'].mean()),e5_graph_score_correlation_mean=float(np.nanmean([np.corrcoef(E[i],G[i])[0,1] if np.std(G[i])>0 and np.std(E[i])>0 else np.nan for i in range(len(eq))]))))
            correct_graph_top1=rel[np.arange(len(eq)),go[:,0]]
            for k in KS:
                top=eo[:,:min(k,len(ec))];avail=rel[np.arange(len(eq))[:,None],top].any(axis=1)
                # Fraction of relevant E5 top-k candidates outranked by graph top candidate within that pool
                local_scores=np.take_along_axis(G,top,axis=1)
                graph_within=top[np.arange(len(top)),np.argsort(-local_scores,axis=1,kind='stable')[:,0]]
                graph_local_success=rel[np.arange(len(eq)),graph_within]
                for i,q in enumerate(eq):
                    details.append(dict(language=lang,direction=direction,query_id=q,k=k,e5_topk_contains_positive=int(avail[i]),graph_choice_within_e5_topk_correct=int(graph_local_success[i]),e5_top1_correct=int(em['s1'][i]),graph_top1_correct=int(gm['s1'][i]),graph_can_rescue_e5_top1=int((not em['s1'][i]) and avail[i]),graph_raw_top1_rescue=int((not em['s1'][i]) and gm['s1'][i])))
                rows.append(dict(language=lang,direction=direction,method=f'graph_top1_within_e5_top{k}',alpha=np.nan,k=k,**{x:float(y.mean()) for x,y in evaluate(restricted_order(G,eo,min(k,len(ec))),rel).items()}))
                rows.append(dict(language=lang,direction=direction,method=f'oracle_e5_top{k}_ceiling',alpha=np.nan,k=k,s1=float(avail.mean()),mrr=np.nan,s5=np.nan,s10=np.nan,s20=np.nan))
            # Fixed full-pool rank-percentile fusion and restricted rerank, no fitting.
            for alpha in ALPHAS:
                fused=(1-alpha)*er+alpha*gr
                order=np.argsort(-fused,axis=1,kind='stable')
                rows.append(dict(language=lang,direction=direction,method='fullpool_rank_fusion',alpha=alpha,k=0,**{x:float(y.mean()) for x,y in evaluate(order,rel).items()}))
                for k in [5,10,20]:
                    k=min(k,len(ec));o=restricted_order(fused,eo,k)
                    rows.append(dict(language=lang,direction=direction,method=f'e5_top{k}_rank_fusion',alpha=alpha,k=k,**{x:float(y.mean()) for x,y in evaluate(o,rel).items()}))
        results=pd.DataFrame(rows)
        results.to_csv(out/'task_results.csv',index=False)
        pd.DataFrame(checks).to_csv(out/'input_score_checks.csv',index=False)
        pd.DataFrame(details).to_csv(out/'query_level_candidate_analysis.csv',index=False)
        macros=results.groupby(['method','alpha','k'],dropna=False)[['s1','mrr','s5','s10','s20']].mean().reset_index()
        macros.to_csv(out/'macro_results.csv',index=False)
        desc=pd.DataFrame(details)
        candidate=desc.groupby(['language','direction','k'],sort=False).agg(queries=('query_id','size'),candidate_recall=('e5_topk_contains_positive','mean'),graph_correct_within=('graph_choice_within_e5_topk_correct','mean'),oracle_rescue=('graph_can_rescue_e5_top1','mean')).reset_index()
        candidate.to_csv(out/'candidate_complementarity.csv',index=False)
        def get(method,alpha=None):
            t=macros[macros.method==method];
            if alpha is not None:t=t[np.isclose(t.alpha,alpha)]
            return float(t.s1.iloc[0])
        e5=get('fullpool_rank_fusion',0);graph=get('fullpool_rank_fusion',1)
        if abs(e5-0.4226343152010973)>1e-10 or abs(graph-0.015741946953890404)>1e-10:
            raise ValueError('Score/label verification failed against Paper 1 baselines')
        # Strictly descriptive: all alpha values were examined on previously inspected validation.
        variants=macros[(~macros.method.str.startswith('oracle_')) & (macros.method!='graph_top1_within_e5_top1')]
        best=variants.sort_values('s1',ascending=False).iloc[0].to_dict()
        summary=dict(scope='Previously inspected validation, exploratory only',validation_queries=4155,language_direction_tasks=10,e5_s1=e5,graph_s1=graph,best_observed_descriptive=best,original_scores_frozen=True,parameter_fitting_performed=False,candidate_test_used=False,elapsed_seconds=round(time.perf_counter()-t0,2),limitations=['Top-k oracle candidate recall depends on publisher-observed labels.','Best observed fusion is selected post hoc on the same validation set; no generalization inference.','Graph-only top-1 oracle ceiling does not limit candidate rerank fusion.','No independent linguistic annotation.'])
        (out/'summary.json').write_text(json.dumps(summary,indent=2,default=float))
        print(json.dumps(summary,indent=2,default=float))

if __name__=='__main__':main()

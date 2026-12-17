"""P2_03: grouped cross-fitted selective graph-score reranking.

EXPLORATORY: previously inspected Paper 1 validation queries; no graph rebuilt and
no protected final evaluation. Fold exclusions prevent selector-label leakage within
this diagnostic, not data re-use across the research programme.
"""
import argparse, hashlib, io, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

LANGS=['Ewe','Fante','Ga','Kusaal','Twi']; DIRS=['en_to_local','local_to_en']
KEY=['language','direction','query_id']

def read_matrix(z,name,gate):
    payload=z.read(name)
    filename=name.split('\\')[-1]
    if hashlib.sha256(payload).hexdigest()!=gate['artifact_sha256'][filename]:
        raise ValueError('SHA256 mismatch: '+name)
    with np.load(io.BytesIO(payload),allow_pickle=False) as a:
        return a['scores'].astype(np.float64),a['query_ids'].astype(str),a['candidate_ids'].astype(str)

def rank_pct(a):
    order=np.argsort(-a,axis=1,kind='stable')
    ranks=np.empty_like(order)
    ranks[np.arange(len(a))[:,None],order]=np.arange(a.shape[1])[None,:]
    return 1-ranks/max(1,a.shape[1]-1),order

def predict_on_topk(e,g,alpha,k=10):
    er,eo=rank_pct(e);gr,_=rank_pct(g)
    fused=(1-alpha)*er+alpha*gr
    top=eo[:,:min(k,e.shape[1])]
    idx=np.argsort(-np.take_along_axis(fused,top,axis=1),axis=1,kind='stable')
    return np.take_along_axis(top,idx,axis=1)[:,0]

def features(e,g):
    eo=np.argsort(-e,axis=1,kind='stable');go=np.argsort(-g,axis=1,kind='stable')
    er,_=rank_pct(e);gr,_=rank_pct(g)
    top_e=eo[:,:10];es=np.take_along_axis(e,eo[:,:2],axis=1)
    gs=np.take_along_axis(g,go[:,:2],axis=1)
    graph_e=np.take_along_axis(g,top_e,axis=1)
    graph_r=np.take_along_axis(gr,top_e,axis=1)
    overlap=np.array([len(set(x).intersection(y))/10 for x,y in zip(top_e,go[:,:10])])
    # Text-only features are a strict subset of the full features.
    t=np.column_stack([es[:,0], es[:,0]-es[:,1], np.std(e,axis=1), np.mean(e,axis=1),
                        np.log1p(e.shape[1])*np.ones(len(e))])
    x=np.column_stack([t,gs[:,0],gs[:,0]-gs[:,1],np.std(g,axis=1),
                       np.mean(g!=0,axis=1),graph_e[:,0],
                       graph_e.max(axis=1)-graph_e[:,0],
                       graph_r[:,0],np.mean(graph_r,axis=1),overlap,
                       (eo[:,0]==go[:,0]).astype(float)])
    return t,x

def run(args):
    t0=time.time();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.bundle) as z, zipfile.ZipFile(args.splits) as sz:
        names=set(z.namelist());snames=set(sz.namelist())
        prefix='Revised_Split_Run_1\\'
        qrels_file=prefix+'observed_qrels.csv'
        if qrels_file not in snames: raise ValueError('Missing revised split relevance')
        qb=sz.read(qrels_file);sg=json.loads(sz.read(prefix+'gate.json'))
        assert hashlib.sha256(qb).hexdigest()==sg['artifact_sha256']['observed_qrels.csv']
        qrels=pd.read_csv(io.BytesIO(qb),keep_default_na=False)
        qrels=qrels[(qrels.partition=='validation')&(qrels.relevance==1)]
        eb='P1_08_Models\\'; gb='P1_07_Graph\\'
        gate_e=json.loads(z.read(eb+'gate.json'));gate_g=json.loads(z.read(gb+'gate.json'))
        df=pd.read_csv(io.BytesIO(z.read(eb+'query_metrics.csv')),keep_default_na=False)
        df=df[(df.model=='intfloat/multilingual-e5-base')&(df.regime=='original')]
        if df.empty:
            print('Available E5 model/regimes:',pd.read_csv(io.BytesIO(z.read(eb+'query_metrics.csv')))[['model','regime']].drop_duplicates().to_string(index=False))
            raise ValueError('Cannot locate original E5 query-level grouping')
        lookup=df.set_index(KEY)['group_id'].to_dict()
        records=[];tfeat=[];xfeat=[];checks=[]
        for language in LANGS:
          for direction in DIRS:
            key=f'{language}_{direction}'
            ename=eb+f'intfloat__multilingual-e5-base_original_{key}_scores.npz'
            gname=gb+f'{key}_graph_paths_scores.npz'
            E,eq,ec=read_matrix(z,ename,gate_e);G,gq,gc=read_matrix(z,gname,gate_g)
            if not (np.array_equal(eq,gq) and np.array_equal(ec,gc)):raise ValueError('Score ID mismatch '+key)
            if not np.isfinite(E).all() or not np.isfinite(G).all():raise ValueError('Non-finite score '+key)
            relevant=qrels[(qrels.language==language)&(qrels.direction==direction)]
            relmap=relevant.groupby('query_id').candidate_id.apply(set).to_dict()
            if set(eq)!=set(relmap): raise ValueError('Query relevance mismatch '+key)
            ridx={s:i for i,s in enumerate(ec)}
            hits=[{ridx[c] for c in relmap[q]} for q in eq]
            eo=np.argsort(-E,axis=1,kind='stable')
            base=np.array([int(eo[i,0] in h) for i,h in enumerate(hits)])
            T,X=features(E,G)
            for alpha in [0.005,0.02]:
                new=predict_on_topk(E,G,alpha)
                new_s1=np.array([int(new[i] in h) for i,h in enumerate(hits)])
                for i,qid in enumerate(eq):
                    group=lookup.get((language,direction,qid))
                    if group is None:raise ValueError('Missing group ID '+key)
                    records.append(dict(language=language,direction=direction,query_id=qid,group_id=group,alpha=alpha,
                        base_s1=int(base[i]),fusion_s1=int(new_s1[i]),delta=int(new_s1[i]-base[i]),
                        original_e5_top_candidate_id=str(ec[eo[i,0]]),fixed_fusion_top_candidate_id=str(ec[new[i]]),
                        changed=int(eo[i,0]!=new[i]),local_index=i))
                    tfeat.append(T[i]);xfeat.append(X[i])
            checks.append(dict(language=language,direction=direction,queries=len(eq),
              e5_s1=float(base.mean()),graph_s1=float(np.mean([int(np.argsort(-G[i],kind='stable')[0] in hits[i]) for i in range(len(eq))]))))
    data=pd.DataFrame(records);text_feat=np.array(tfeat);full_feat=np.array(xfeat)
    assert len(data)==8310 and data.groupby('alpha').size().eq(4155).all()
    outrows=[]; foldrows=[]
    for alpha in [0.005,0.02]:
        idx=np.flatnonzero(np.isclose(data.alpha.to_numpy(),alpha));d=data.iloc[idx].reset_index(drop=True)
        groups=d.group_id.to_numpy();gkf=GroupKFold(n_splits=5)
        pred_t=np.full(len(d),np.nan);pred_g=np.full(len(d),np.nan);folds=np.full(len(d),-1)
        y=d.delta.to_numpy(float);xt=text_feat[idx];xf=full_feat[idx]
        for fold,(tr,te) in enumerate(gkf.split(xf,y,groups)):
            if set(groups[tr]).intersection(groups[te]):raise AssertionError('Group leakage')
            for x,preds in [(xt,pred_t),(xf,pred_g)]:
                model=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
                model.fit(x[tr],y[tr]);preds[te]=model.predict(x[te])
            folds[te]=fold
            foldrows.append(dict(alpha=alpha,fold=fold,train_queries=len(tr),eval_queries=len(te),
                                 train_groups=len(set(groups[tr])),eval_groups=len(set(groups[te])),
                                 group_overlap=0,train_positive=int((y[tr]>0).sum()),train_negative=int((y[tr]<0).sum())))
        if np.isnan(pred_t).any() or np.isnan(pred_g).any():raise RuntimeError('Unscored queries')
        # Predeclared decision threshold = zero estimated conditional delta. No eval-label tuning.
        for label,preds in [('text_only_selector',pred_t),('graph_aware_selector',pred_g)]:
            active=preds>0
            correct=d.base_s1.to_numpy()+active*y
            if not set(np.unique(correct)).issubset({0.,1.}): raise AssertionError('Bad correctness')
            outrows.append(dict(alpha=alpha,method=label,macro_success=np.nan,
                     pooled_success=float(correct.mean()),changed_fraction=float(active.mean()),
                     beneficial_activated=int(((y>0)&active).sum()),harmful_activated=int(((y<0)&active).sum())))
            d[label+'_estimate']=preds;d[label+'_activate']=active.astype(int);d[label+'_s1']=correct.astype(int)
        d['fold']=folds
        d['always_text_s1']=d.base_s1
        d['always_fuse_s1']=d.fusion_s1
        macro={c:float(d.groupby(['language','direction'])[c].mean().mean()) for c in ['always_text_s1','always_fuse_s1','text_only_selector_s1','graph_aware_selector_s1']}
        for method,col in [('always_text','always_text_s1'),('always_fuse','always_fuse_s1'),('text_only_selector','text_only_selector_s1'),('graph_aware_selector','graph_aware_selector_s1')]:
            row=next((r for r in outrows if r['alpha']==alpha and r['method']==method),None)
            if row is None:
                row=dict(alpha=alpha,method=method,pooled_success=float(d[col].mean()),changed_fraction=1 if method=='always_fuse' else 0,
                         beneficial_activated=int((d.delta>0).sum()) if method=='always_fuse' else 0,
                         harmful_activated=int((d.delta<0).sum()) if method=='always_fuse' else 0)
                outrows.append(row)
            row['macro_success']=macro[col]
        d.drop(columns=['local_index']).to_csv(out/f'oof_predictions_alpha_{str(alpha).replace(".","p")}.csv',index=False)
    results=pd.DataFrame(outrows).sort_values(['alpha','method']);results.to_csv(out/'crossfit_summary.csv',index=False)
    pd.DataFrame(foldrows).to_csv(out/'fold_integrity.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'source_retrieval_checks.csv',index=False)
    e5=pd.DataFrame(checks).e5_s1.mean()
    if abs(e5-0.4226343152010973)>1e-10:raise ValueError(f'Original E5 macro differs: {e5}')
    report={'scope':'Exploratory cross-fitting on previously inspected validation; NOT train-partition-derived OOF and NOT confirmatory.',
            'queries':4155,'groups':int(data[data.alpha==0.005].group_id.nunique()),'folds':5,
            'model':'StandardScaler + Ridge(alpha=10) predicting per-query incremental Success@1',
            'decision':'activate fixed graph fusion iff out-of-fold expected delta > 0',
            'fusion_conditions':[0.005,0.02], 'rerank_top_k':10,
            'feature_count_text':int(text_feat.shape[1]),'feature_count_graph_aware':int(full_feat.shape[1]),
            'crossfit_group_overlap':0,'original_e5_macro_s1':float(e5),
            'runtime_seconds':round(time.time()-t0,2),
            'limitations':['The fixed weights came from previously explored P2_02 validation settings; no independent selection.',
                           'The selector is trained with labels from the historically inspected validation partition, so cross-fitting does not undo prior research-level data reuse.',
                           'No graph is rebuilt per fold; underlying graph was trained on Paper 1 training partition and contains no validation translation edges.',
                           'True train-derived nested out-of-fold graph/text scores and a new protected test remain future work.',
                           'Publisher-observed relevance has not undergone independent linguistic adjudication.',
                           'Rare benefit/harm events can make utility prediction unstable; these are exploratory point estimates.']}
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(results.to_string(index=False));print('Wrote:',out)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--splits',required=True);p.add_argument('--out',default='results');run(p.parse_args())

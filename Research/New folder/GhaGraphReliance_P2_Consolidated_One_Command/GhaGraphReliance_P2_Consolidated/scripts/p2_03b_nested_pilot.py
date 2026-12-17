"""P2_03b nested grouped pilot. TRAINING PAIRS ONLY. TF-IDF text control; no E5 result claimed."""
import argparse,hashlib,json,time,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from graph_utility import vectorizer,scores

def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def groupsplit(df,mod,offset=0):
    return df.overlap_group_id.astype(str).map(lambda s:int(sha('GhaGraphP2:'+str(offset)+':'+s)[:12],16)%mod).to_numpy()
def task_eval(tr,ev, max_features=30000,alpha=0.005):
    """For a language and fold, fit all features on tr; no validation labels used for scoring."""
    out=[]
    en=sorted(set(tr.english)); local=sorted(set(tr.target));ei={v:i for i,v in enumerate(en)};li={v:i for i,v in enumerate(local)}
    ve=vectorizer();vl=vectorizer();Be=ve.fit_transform(en);Bl=vl.fit_transform(local)
    import scipy.sparse as sp
    T=sp.csr_matrix((np.ones(len(tr)),([ei[v] for v in tr.english],[li[v] for v in tr.target])),shape=(len(en),len(local)))
    if T.nnz!=len(tr):raise RuntimeError('duplicate translation graph endpoints')
    tf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=max_features,lowercase=False,sublinear_tf=True,dtype=np.float32)
    tf.fit(pd.concat([tr.english,tr.target],ignore_index=True))
    for direction in ['en_to_local','local_to_en']:
        qs=ev.english if direction=='en_to_local' else ev.target
        cs=ev.target if direction=='en_to_local' else ev.english
        qtexts=sorted(set(qs));ctexts=sorted(set(cs)); cix={v:i for i,v in enumerate(ctexts)}
        positives={}
        for r in ev.itertuples(index=False):
            qtext=r.english if direction=='en_to_local' else r.target
            ctext=r.target if direction=='en_to_local' else r.english
            positives.setdefault(qtext,set()).add(cix[ctext])
        if direction=='en_to_local':vs,vt,Bs,Bt,trans=ve,vl,Be,Bl,T
        else:vs,vt,Bs,Bt,trans=vl,ve,Bl,Be,T.T
        Q=vs.transform(qtexts); C=vt.transform(ctexts)
        Sg=scores(Q,Bs,trans,Bt,C).astype(np.float32)
        St=(normalize(tf.transform(qtexts))@normalize(tf.transform(ctexts)).T).toarray().astype(np.float32)
        Sf=St+alpha*Sg # predeclared small positive graph adjustment, not tuned on these folds
        for i,q in enumerate(qtexts):
            t=int(np.argmax(St[i])); g=int(np.argmax(Sg[i]));f=int(np.argmax(Sf[i])); pos=positives[q]
            mt=float(St[i,t]-np.partition(St[i],-2)[-2]) if len(ctexts)>1 else 1.
            mg=float(Sg[i,g]-np.partition(Sg[i],-2)[-2]) if len(ctexts)>1 else 1.
            out.append(dict(language=str(tr.language.iloc[0]),direction=direction,query_key=sha(q),candidate_count=len(ctexts),group_key=','.join(sorted(set(ev.loc[qs==q,'overlap_group_id'].astype(str)))),text_success=int(t in pos),graph_success=int(g in pos),fusion_success=int(f in pos),text_margin=mt,graph_margin=mg,graph_nonzero_frac=float(np.count_nonzero(Sg[i])/len(ctexts)),top1_agree=int(t==g),score_graph_at_text_top=float(Sg[i,t]),npositives=len(pos)))
    return out

def run(args):
    path=Path(args.train);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(path,keep_default_na=False,dtype={'overlap_group_id':str});assert (df.partition=='train').all();source_rows=len(df);assert source_rows==18561
    if args.languages: df=df[df.language.isin(args.languages.split(','))].copy()
    assert df.pair_id.is_unique
    labels=groupsplit(df,args.outer_folds)
    results=[];foldcheck=[];t0=time.time()
    for outer in range(args.outer_folds):
        a=df[labels!=outer].copy(); b=df[labels==outer].copy()
        assert set(a.overlap_group_id).isdisjoint(b.overlap_group_id)
        innerlabels=groupsplit(a,args.inner_folds,offset=outer+1)
        inner=[]
        for innerfold in range(args.inner_folds):
            it=a[innerlabels!=innerfold];iv=a[innerlabels==innerfold]
            assert set(it.overlap_group_id).isdisjoint(iv.overlap_group_id)
            for lang in sorted(df.language.unique()):
                tt=it[it.language==lang];vv=iv[iv.language==lang]
                if len(vv)<2 or len(tt)<2:continue
                rr=task_eval(tt,vv,args.max_features,args.alpha)
                for r in rr:r['inner_fold']=innerfold
                inner.extend(rr)
        inner=pd.DataFrame(inner)
        # Group by exact query string if it repeats across different rows, but each inner-fold query is unique to its group partition.
        X=['text_margin','graph_margin','graph_nonzero_frac','top1_agree','score_graph_at_text_top','candidate_count']
        inner['utility']=inner.fusion_success-inner.text_success
        # Explicitly predict positive incremental utility vs nonpositive utility (rare class).
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        def learner(cols):
            return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=500,class_weight='balanced',random_state=20261110))
        learned={};fallback={}
        for nm,cols in [('text_only',['text_margin','candidate_count']),('graph_aware',X)]:
            y=(inner.utility>0).astype(int)
            if y.nunique()<2:
                learned[nm]=None;fallback[nm]=float(y.iloc[0]);continue
            m=learner(cols);m.fit(inner[cols],y);learned[nm]=m;fallback[nm]=None
        evalrows=[]
        for lang in sorted(df.language.unique()):
            rr=task_eval(a[a.language==lang],b[b.language==lang],args.max_features,args.alpha)
            evalrows.extend(rr)
        ev=pd.DataFrame(evalrows)
        ev['outer_fold']=outer
        for nm,cols in [('text_only',['text_margin','candidate_count']),('graph_aware',X)]:
            ev[nm+'_prob']=learned[nm].predict_proba(ev[cols])[:,1] if learned[nm] is not None else fallback[nm]
            ev[nm+'_activate']=(ev[nm+'_prob']>0.5).astype(int)
            ev[nm+'_success']=np.where(ev[nm+'_activate']==1,ev.fusion_success,ev.text_success)
        ev['alpha']=args.alpha
        results.append(ev)
        foldcheck.append(dict(outer_fold=outer,outer_train_pairs=len(a),outer_eval_pairs=len(b),inner_meta_queries=len(inner),inner_positive_utility=int((inner.utility>0).sum()),shared_groups=0,outer_eval_queries=len(ev)))
        print(f'outer {outer+1}/{args.outer_folds}: {len(ev)} evaluated queries; inner utility-positive {int((inner.utility>0).sum())} / {len(inner)}',flush=True)
    full=pd.concat(results,ignore_index=True)
    full.to_csv(out/'nested_oof_query_metrics.csv',index=False)
    pd.DataFrame(foldcheck).to_csv(out/'fold_integrity.csv',index=False)
    metrics=['text_success','graph_success','fusion_success','text_only_success','graph_aware_success']
    task=full.groupby(['language','direction'])[metrics].mean().reset_index()
    task.to_csv(out/'task_metrics.csv',index=False)
    macro=task[metrics].mean().to_dict();macro={k:float(v) for k,v in macro.items()}
    report=dict(protocol='P2_03b_TRAINING_DERIVED_NESTED_PILOT',evaluation='training-derived grouped outer folds, inner cross-fitting for selector training',text_baseline='TRAIN-FITTED CHAR TF-IDF, NOT E5',languages=sorted(df.language.unique()),source_training_pairs=source_rows,selection_bias='alpha=0.005 inherited from historically examined Paper 1 validation; pilot only',alpha=args.alpha,outer_folds=args.outer_folds,inner_folds=args.inner_folds,training_pairs=len(df),outer_evaluated_queries=len(full),macro=macro,fold_records=foldcheck,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),elapsed_seconds=time.time()-t0,limitations=['Candidate pools are fold-specific; cannot compare scores directly with Paper 1 validation candidate pools.','Original graph path is retrained within each fold; no held-out translation edge used.','Score-level and selection weights derive from prior exploratory choice; not protected confirmatory evaluation.','Text baseline is char TF-IDF rather than neural E5; this is a computational method pilot.','Unvalidated publisher relevance remains a limitation.'])
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['macro'],indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--output',required=True);p.add_argument('--outer-folds',type=int,default=3);p.add_argument('--inner-folds',type=int,default=2);p.add_argument('--alpha',type=float,default=.005);p.add_argument('--max-features',type=int,default=30000);p.add_argument('--languages',default='',help='Optional comma-separated subset for smoke testing');args=p.parse_args()
    from resource_monitor import Recorder
    recorder=Recorder(Path(args.output));
    try: recorder.call('nested_training_derived_evaluation',lambda:run(args),count=18561,unit='source_training_pairs')
    finally: recorder.finish()

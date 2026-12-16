"""GhaGraphReliance P2 E5: nested grouped out-of-fold frozen-text/graph experiment.

No tuning on inspected validation. Runs exclusively on Paper 1 TRAIN pairs.
Smoke mode (--backend hash-smoke) is plumbing validation, NEVER research evidence.
"""
import argparse, csv, hashlib, json, os, platform, sys, time, traceback
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

SEED=20261110
TEXT_FEATURES=['text_margin','text_top1','text_entropy','candidate_count','query_len','text_top5_gap','text_top10_concentration']
GRAPH_FEATURES=['graph_margin','graph_top1','graph_nonzero_frac','graph_at_text_top','top1_agree','top10_overlap','graph_entropy']

def checksum(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def stablehash(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()

def fold_labels(df,n,salt):
    g=df.overlap_group_id.astype(str)
    return g.map(lambda s:int(stablehash(f'GhaGraphP2E5:{salt}:{s}')[:12],16)%n).to_numpy()

class Monitor:
    def __init__(self,out):self.out=out;self.phases=[]
    @contextmanager
    def step(self,name,**extra):
        t=time.perf_counter();r0=self.mem()
        try:yield
        finally:self.phases.append({'phase':name,'seconds':round(time.perf_counter()-t,3),'rss_start_mib':r0,'rss_end_mib':self.mem(),**extra})
    @staticmethod
    def mem():
        try:
            import psutil
            return round(psutil.Process().memory_info().rss/(1024**2),2)
        except ImportError:return None
    def save(self):pd.DataFrame(self.phases).to_csv(self.out/'resource_phases.csv',index=False)

class Encoder:
    def __init__(self,args,out):
        self.args=args;self.out=out;self.model=None;self.cache={};self.dim=None
        if args.backend=='e5':
            try:from sentence_transformers import SentenceTransformer
            except ImportError as e:raise RuntimeError('Install requirements.txt (sentence-transformers) for real E5.') from e
            self.model=SentenceTransformer(args.model,device=args.device,trust_remote_code=False)
            self.dim=self.model.get_sentence_embedding_dimension()
        else:
            self.hv=HashingVectorizer(analyzer='char',ngram_range=(3,5),n_features=512,alternate_sign=False,norm='l2',lowercase=False)
            self.dim=512
    def encode(self,texts,role):
        keys=[(role,str(t)) for t in texts]
        missing=list(dict.fromkeys(k for k in keys if k not in self.cache))
        if missing:
            values=[f'{role}: {t}' for _,t in missing]
            if self.model is not None:
                emb=self.model.encode(values,batch_size=self.args.batch_size,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype(np.float32)
            else:emb=self.hv.transform(values).toarray().astype(np.float32)
            emb=normalize(emb,norm='l2',axis=1)
            for k,v in zip(missing,emb):self.cache[k]=v
        return np.stack([self.cache[k] for k in keys]).astype(np.float32)

# Reproduce the original training-only graph path operator; use sparse matrices.
def build_graph(train):
    en=sorted(set(train.english));lo=sorted(set(train.target))
    ei={x:i for i,x in enumerate(en)};li={x:i for i,x in enumerate(lo)}
    ve=CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,dtype=np.float64)
    vl=CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,dtype=np.float64)
    Be=ve.fit_transform(en);Bl=vl.fit_transform(lo)
    T=sp.csr_matrix((np.ones(len(train)),([ei[x] for x in train.english],[li[x] for x in train.target])),shape=(len(en),len(lo)))
    if T.nnz!=len(train):raise RuntimeError('Duplicate translation edge endpoints: investigate before proceeding.')
    return ve,vl,Be,Bl,T

def graph_score_matrix(g,queries,candidates,direction):
    ve,vl,Be,Bl,T=g
    if direction=='en_to_local':vs,vt,Bs,Bt,trans=ve,vl,Be,Bl,T
    else:vs,vt,Bs,Bt,trans=vl,ve,Bl,Be,T.T
    Q=vs.transform(queries);C=vt.transform(candidates)
    # Original operator: L1 queries -> L1 training token overlap -> L1 translation -> L1 token pool -> L2 -> L2 candidates.
    a=normalize(Q,norm='l1')@normalize(Bs.T,norm='l1')
    a=a@normalize(trans,norm='l1')@normalize(Bt,norm='l1')
    a=normalize(a,norm='l2')
    return (a@normalize(C,norm='l2').T).toarray().astype(np.float32)

def norm_entropy(a):
    z=a-a.max()
    p=np.exp(z/0.05);p/=max(p.sum(),1e-15)
    return float(-(p*np.log(np.maximum(p,1e-15))).sum()/max(np.log(len(a)),1))

def evaluate_task(tr,ev,enc,alpha,language,direction,chunk_size=64):
    if len(tr)<3 or len(ev)<3:return []
    g=build_graph(tr)
    qs=ev.english if direction=='en_to_local' else ev.target
    cs=ev.target if direction=='en_to_local' else ev.english
    qtexts=sorted(set(qs));ctexts=sorted(set(cs));ci={x:i for i,x in enumerate(ctexts)}
    qpositive={};qgroups={}
    for r in ev.itertuples(index=False):
        q=r.english if direction=='en_to_local' else r.target
        c=r.target if direction=='en_to_local' else r.english
        qpositive.setdefault(q,set()).add(ci[c]);qgroups.setdefault(q,set()).add(str(r.overlap_group_id))
    ce=enc.encode(ctexts,'passage')
    qe=enc.encode(qtexts,'query')
    out=[]
    for start in range(0,len(qtexts),chunk_size):
        stop=min(start+chunk_size,len(qtexts));batch=qtexts[start:stop]
        G=graph_score_matrix(g,batch,ctexts,direction)
        E=qe[start:stop]@ce.T
        # Candidate-pool, per-query minmax normalized graph scores for modest additive fusion.
        # This is a PREDECLARED exploratory rule, not chosen using held-out labels.
        Gmin=G.min(axis=1,keepdims=True);Gmax=G.max(axis=1,keepdims=True)
        Gn=np.divide(G-Gmin,Gmax-Gmin,out=np.zeros_like(G),where=(Gmax-Gmin)>1e-12)
        fused=E+alpha*Gn
        for j,q in enumerate(batch):
            te=E[j];gr=G[j];fu=fused[j];tk=np.argsort(-te,kind='stable');gk=np.argsort(-gr,kind='stable');fk=np.argsort(-fu,kind='stable')
            pos=qpositive[q];n=len(ctexts)
            def mrr(order):
                return 1.0/(next(k for k,z in enumerate(order,1) if z in pos))
            k=min(10,n)
            row={'language':language,'direction':direction,'query_key':stablehash(q),'group_key':'|'.join(sorted(qgroups[q])),'candidate_count':n,
                 'text_success':int(tk[0] in pos),'graph_success':int(gk[0] in pos),'fusion_success':int(fk[0] in pos),
                 'text_mrr':mrr(tk),'graph_mrr':mrr(gk),'fusion_mrr':mrr(fk),
                 'text_recall10':int(any(v in pos for v in tk[:k])),'fusion_recall10':int(any(v in pos for v in fk[:k])),
                 'text_margin':float(te[tk[0]]-te[tk[1]]) if n>1 else 1.,'text_top1':float(te[tk[0]]),'text_entropy':norm_entropy(te),
                 'query_len':len(q.split()),'text_top5_gap':float(te[tk[0]]-te[tk[min(4,n-1)]]),
                 'text_top10_concentration':float(np.mean(te[tk[:k]])-np.mean(te)),
                 'graph_margin':float(gr[gk[0]]-gr[gk[1]]) if n>1 else 1.,'graph_top1':float(gr[gk[0]]),
                 'graph_nonzero_frac':float(np.count_nonzero(gr)/n),'graph_at_text_top':float(gr[tk[0]]),
                 'top1_agree':int(tk[0]==gk[0]),'top10_overlap':float(len(set(tk[:k])&set(gk[:k]))/k),
                 'graph_entropy':norm_entropy(gr)}
            out.append(row)
    return out

def model_factory():
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=700,class_weight='balanced',random_state=SEED))

def train_selectors(meta):
    y=(meta.fusion_success-meta.text_success).astype(int)
    # Explicit 3-way utility: beneficial (+1), harmful (-1), neutral (0). Approx expected-utility by separate P(positive) - P(negative).
    feature_sets={'text_only':TEXT_FEATURES,'graph_aware':TEXT_FEATURES+GRAPH_FEATURES}
    models={}
    for name,cols in feature_sets.items():
        mm={}
        for klass,label in [('benefit',1),('harm',-1)]:
            target=(y==label).astype(int)
            if target.nunique()<2:mm[klass]=float(target.iloc[0])
            else:
                mdl=model_factory();mdl.fit(meta[cols],target);mm[klass]=mdl
        models[name]=(cols,mm)
    return models, {'meta_queries':len(meta),'beneficial':int((y==1).sum()),'harmful':int((y==-1).sum()),'neutral':int((y==0).sum())}

def apply_selectors(rows,models,threshold=0.0):
    for name,(cols,parts) in models.items():
        def p(z):return np.full(len(rows),parts[z]) if isinstance(parts[z],float) else parts[z].predict_proba(rows[cols])[:,1]
        prob=p('benefit')-p('harm');activate=(prob>threshold)
        rows[name+'_utility_score']=prob;rows[name+'_activate']=activate.astype(int)
        rows[name+'_success']=np.where(activate,rows.fusion_success,rows.text_success)
        rows[name+'_mrr']=np.where(activate,rows.fusion_mrr,rows.text_mrr)
    return rows

def grouped_bootstrap(frame,metrics,B=500,seed=SEED):
    # Nonempty groups, equal task weights; maintain entire shared group rows together in resampling.
    frame=frame.copy();frame['task']=frame.language+'|'+frame.direction
    tasks=sorted(frame.task.unique());ng=frame.group_key.nunique();groups=sorted(frame.group_key.unique())
    ids={g:i for i,g in enumerate(groups)};tid={t:i for i,t in enumerate(tasks)}
    g=frame.group_key.map(ids).to_numpy();t=frame.task.map(tid).to_numpy()
    sums=np.zeros((ng,len(tasks),len(metrics)),np.float64);counts=np.zeros((ng,len(tasks)),np.int64)
    np.add.at(counts,(g,t),1)
    for j,m in enumerate(metrics):np.add.at(sums[:,:,j],(g,t),frame[m].to_numpy(float))
    observed=(sums.sum(axis=0)/counts.sum(axis=0)[:,None]).mean(axis=0)
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(B):
        w=rng.multinomial(ng,np.full(ng,1/ng));den=w@counts
        if np.any(den==0):continue
        draws.append(((np.einsum('g,gtm->tm',w,sums)/den[:,None])).mean(axis=0))
    if not draws:return {'status':'insufficient groups'}
    d=np.stack(draws);ci=np.quantile(d,[.025,.975],axis=0)
    return {'units':'fraction, equal-task macro','group_count':ng,'bootstrap_successful':len(draws),'estimates':{m:{'mean':float(observed[j]),'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j])} for j,m in enumerate(metrics)}}

def execute(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);mon=Monitor(out);t0=time.time()
    report={'experiment':'P2_04_E5_TRAINING_DERIVED_GROUPED_NESTED','backend':args.backend,'model':args.model if args.backend=='e5' else 'HASH-SMOKE_NONRESEARCH','status':'RUNNING','args':vars(args),'warnings':['Previously selected fusion alpha and candidate construction remain exploratory.','Publisher-observed relevance, not independently linguistically validated.','No untouched protected test is used.']}
    (out/'RUN_STATUS.json').write_text(json.dumps(report,indent=2))
    try:
        with mon.step('preflight'):
            df=pd.read_csv(args.train,encoding='utf-8-sig',keep_default_na=False,dtype={'overlap_group_id':str})
            required={'pair_id','language','english','target','overlap_group_id','partition'}
            assert required.issubset(df.columns),f'Missing columns: {required-set(df.columns)}'
            assert (df.partition=='train').all(),'Only original TRAIN records are allowed'
            assert df.pair_id.is_unique,'Duplicate pair IDs'
            assert (df.english.astype(str).str.strip()!='').all() and (df.target.astype(str).str.strip()!='').all()
            input_sha=checksum(args.train)
            if args.languages:df=df[df.language.isin(args.languages.split(','))].copy()
            if args.max_pairs_per_language:
                df=df.sort_values('pair_id').groupby('language',group_keys=False).head(args.max_pairs_per_language).copy()
            assert len(df)>=12
            outerlab=fold_labels(df,args.outer_folds,'outer')
            (out/'PREFLIGHT.json').write_text(json.dumps({'input_sha256':input_sha,'input_rows':len(df),'languages':sorted(df.language.unique()),'groups':int(df.overlap_group_id.nunique()),'backend':args.backend,'smoke_test':args.backend!='e5','no_candidate_test_used':True},indent=2))
        with mon.step('load_encoder'):
            enc=Encoder(args,out)
        rows=[];fold_report=[]
        for outer in range(args.outer_folds):
            a=df[outerlab!=outer].copy();b=df[outerlab==outer].copy()
            assert set(a.overlap_group_id).isdisjoint(b.overlap_group_id),'Outer overlap!'
            innerlab=fold_labels(a,args.inner_folds,f'inner-{outer}')
            meta=[]
            with mon.step('inner_meta_generation',outer=outer):
                for infold in range(args.inner_folds):
                    it=a[innerlab!=infold];iv=a[innerlab==infold]
                    assert set(it.overlap_group_id).isdisjoint(iv.overlap_group_id),'Inner overlap!'
                    for lang in sorted(df.language.unique()):
                        tr=it[it.language==lang];ev=iv[iv.language==lang]
                        for direction in ('en_to_local','local_to_en'):
                            meta+=evaluate_task(tr,ev,enc,args.alpha,lang,direction,args.chunk_size)
                if not meta:raise RuntimeError('Empty inner fold data: increase sample size')
                meta=pd.DataFrame(meta)
                models,counts=train_selectors(meta)
            with mon.step('outer_evaluation',outer=outer):
                pred=[]
                for lang in sorted(df.language.unique()):
                    tr=a[a.language==lang];ev=b[b.language==lang]
                    for direction in ('en_to_local','local_to_en'):
                        pred+=evaluate_task(tr,ev,enc,args.alpha,lang,direction,args.chunk_size)
                if not pred:raise RuntimeError('Empty outer fold: group imbalance')
                outerdf=apply_selectors(pd.DataFrame(pred),models,args.utility_threshold)
                outerdf['outer_fold']=outer;rows.append(outerdf)
            fold_report.append({'fold':outer,'train_pairs':len(a),'eval_pairs':len(b),'train_groups':a.overlap_group_id.nunique(),'eval_groups':b.overlap_group_id.nunique(),'shared_groups':0,'eval_queries':len(outerdf),**counts})
            pd.DataFrame(fold_report).to_csv(out/'fold_integrity.csv',index=False)
            print(f'outer fold {outer+1}/{args.outer_folds}: {len(outerdf)} queries; meta benefits={counts["beneficial"]}, harms={counts["harmful"]}',flush=True)
        result=pd.concat(rows,ignore_index=True)
        result.to_csv(out/'nested_oof_query_metrics.csv',index=False)
        metrics=['text_success','graph_success','fusion_success','text_only_success','graph_aware_success','text_mrr','fusion_mrr','text_only_mrr','graph_aware_mrr','text_recall10','fusion_recall10']
        task=result.groupby(['language','direction'],sort=True)[metrics].mean().reset_index();task.to_csv(out/'task_metrics.csv',index=False)
        task['graph_aware_vs_text_only']=task.graph_aware_success-task.text_only_success
        language=task.groupby('language',sort=True)[metrics+['graph_aware_vs_text_only']].mean().reset_index();language.to_csv(out/'language_summary.csv',index=False)
        boot=grouped_bootstrap(result,['text_success','fusion_success','text_only_success','graph_aware_success'],args.bootstrap)
        (out/'grouped_bootstrap.json').write_text(json.dumps(boot,indent=2))
        delta=float(task.graph_aware_success.mean()-task.text_only_success.mean())
        macro={x:float(task[x].mean()) for x in metrics}
        report.update(status='SMOKE_TEST_COMPLETED_NOT_RESEARCH' if args.backend!='e5' else 'COMPLETED_EXPLORATORY_E5',train_pairs=len(df),evaluated_queries=len(result),unique_evaluated_groups=int(result.group_key.nunique()),input_sha256=input_sha,macro=macro,graph_vs_text_only_delta_pp=100*delta,folds=fold_report,elapsed_seconds=round(time.time()-t0,2),cache_embeddings=len(enc.cache),bootstrap=boot)
        (out/'EXECUTION_REPORT.md').write_text('# P2 E5 execution report\n\n'+ ('**NON-RESEARCH HASH SMOKE TEST — NOT E5.**\n\n' if args.backend!='e5' else '**Frozen multilingual E5; exploratory training-derived nested evaluation.**\n\n')+f'Pairs: {len(df)}. Queries: {len(result)}. Shared outer groups: 0.\n\nMacro Success@1:\n'+''.join(f'\n- {k}: {100*macro[k]:.4f}%' for k in ['text_success','graph_success','fusion_success','text_only_success','graph_aware_success'])+f'\n\nGraph-aware minus text-only = {100*delta:.4f} percentage points.\n\nHistorical alpha selection, no independent linguistic validation or untouched test.\n')
        print(json.dumps({'status':report['status'],'macro':macro,'delta_pp':100*delta},indent=2),flush=True)
    except Exception as e:
        report.update(status='FAILED',error=str(e),traceback=traceback.format_exc())
        raise
    finally:
        mon.save();(out/'RUN_STATUS.json').write_text(json.dumps(report,indent=2,default=str))

def main():
    p=argparse.ArgumentParser(description='Nested E5+graph five-language one-command pipeline')
    p.add_argument('--train',default='inputs/train.csv');p.add_argument('--output',default='outputs/e5_all_five')
    p.add_argument('--backend',choices=['e5','hash-smoke'],default='e5')
    p.add_argument('--model',default='intfloat/multilingual-e5-base');p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--chunk-size',type=int,default=64)
    p.add_argument('--outer-folds',type=int,default=3);p.add_argument('--inner-folds',type=int,default=2)
    p.add_argument('--alpha',type=float,default=0.005);p.add_argument('--utility-threshold',type=float,default=0.)
    p.add_argument('--bootstrap',type=int,default=500)
    p.add_argument('--languages',default='');p.add_argument('--max-pairs-per-language',type=int,default=0,help='Only for smoke checks, never final research.')
    a=p.parse_args()
    if a.backend=='hash-smoke' and not a.max_pairs_per_language:
        raise SystemExit('Use --max-pairs-per-language for synthetic smoke; not scientific evaluation.')
    if a.backend=='e5' and a.max_pairs_per_language:
        raise SystemExit('Do not run incomplete subsets as E5 research; remove --max-pairs-per-language.')
    if a.outer_folds<2 or a.inner_folds<2:raise SystemExit('Need at least two outer and inner folds.')
    execute(a)
if __name__=='__main__':main()

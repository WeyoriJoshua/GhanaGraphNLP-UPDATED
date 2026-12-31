"""P2_05 structural attribution: existing paired audit + nested E5 graph perturbation controls.

Original inputs read-only; all graph alterations applied to copy of training-only relation.
"""
import argparse, json, time, hashlib, sys, traceback
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from p2_04_reference import (Encoder, fold_labels, build_graph, graph_score_matrix,
                             grouped_bootstrap, Monitor, checksum, stablehash)

SEED=20261110
METRICS=['text_success','original_success','rewired_success','permuted_success','lexical_success','ablated_success',
         'text_mrr','original_mrr','rewired_mrr','permuted_mrr','lexical_mrr','ablated_mrr']
PAIRS=[('original','text'),('original','rewired'),('original','permuted'),('original','lexical'),('original','ablated'),('original','text_only_selector')]

def group_paired_bootstrap(df, comparisons, n, seed):
    frame=df.copy();frame['task']=frame.language.astype(str)+'|'+frame.direction.astype(str)
    tasks=sorted(frame.task.unique());groups=sorted(frame.group_key.astype(str).unique());ng=len(groups)
    g=pd.Categorical(frame.group_key.astype(str),categories=groups).codes
    t=pd.Categorical(frame.task,categories=tasks).codes
    counts=np.zeros((ng,len(tasks)),np.int32);np.add.at(counts,(g,t),1)
    delta=np.zeros((ng,len(tasks),len(comparisons)),np.float64)
    for k,(a,b) in enumerate(comparisons):
        np.add.at(delta[:,:,k],(g,t),frame[a].to_numpy(float)-frame[b].to_numpy(float))
    observed=np.mean(delta.sum(axis=0)/counts.sum(axis=0)[:,None],axis=0)
    rng=np.random.default_rng(seed);sample=np.empty((n,len(comparisons)))
    for i in range(n):
        weights=rng.multinomial(ng,np.full(ng,1/ng));den=weights@counts
        sample[i]=np.mean(np.einsum('g,gtk->tk',weights,delta)/np.maximum(den[:,None],1),axis=0)
    low,high=np.quantile(sample,[.025,.975],axis=0)
    records=[]
    for j,(a,b) in enumerate(comparisons):
        v=observed[j];pv=(1+np.sum(sample[:,j]<=0))/(n+1) if v>0 else (1+np.sum(sample[:,j]>=0))/(n+1)
        scale=1. if ('mrr' in a or 'mrr' in b) else 100.
        unit='MRR difference' if scale==1. else 'percentage points'
        records.append({'comparison':f'{a} - {b}','delta':scale*v,'ci95_low':scale*low[j],
                        'ci95_high':scale*high[j],'difference_unit':unit,'bootstrap_directional_tail_descriptive':float(pv),
                        'bootstrap_replications':n,'unit':'global group','claim':'exploratory; not a confirmatory p-value'})
    return pd.DataFrame(records)

def audit(previous,out,B):
    o=out/'audit';o.mkdir(parents=True,exist_ok=True)
    p=Path(previous);df=pd.read_csv(p)
    need=['language','direction','group_key','outer_fold','text_success','fusion_success','text_only_success','graph_aware_success','text_mrr','fusion_mrr']
    missing=set(need)-set(df)
    if missing:raise ValueError('Prior E5 file lacks '+str(sorted(missing)))
    for c in ['text_success','fusion_success','text_only_success','graph_aware_success']:
        if not df[c].isin([0,1]).all():raise ValueError('Expected binary '+c)
    if df.duplicated(['language','direction','query_key']).any():raise ValueError('Duplicated query keys within tasks')
    comps=[('fusion_success','text_success'),('fusion_success','text_only_success'),
           ('graph_aware_success','text_only_success'),('fusion_mrr','text_mrr')]
    result=group_paired_bootstrap(df,comps,B,SEED)
    result.to_csv(o/'paired_bootstrap.csv',index=False)
    met=['text_success','fusion_success','text_only_success','graph_aware_success','text_mrr','fusion_mrr']
    df.groupby(['language','direction'])[met].mean().reset_index().to_csv(o/'task_summary.csv',index=False)
    s={'mode':'independent audit of previously uploaded E5 predictions','status':'AUDITED',
       'n_queries':len(df),'groups':df.group_key.nunique(),'tasks':df.groupby(['language','direction']).ngroups,
       'input_sha256':checksum(p),'macro':df.groupby(['language','direction'])[met].mean().mean().to_dict(),
       'limitations':'No underlying graph scores in this CSV; cannot conduct structural rewiring from summaries alone. Previously chosen alpha remains exploratory.'}
    (o/'AUDIT_STATUS.json').write_text(json.dumps(s,indent=2))
    return s

def rewire_translation(g,seed,swap_multiplier=10):
    """Endpoint double swaps; preserve every source and target degree exactly."""
    ve,vl,Be,Bl,T=g;z=T.tocoo();rr=z.row.copy();cc=z.col.copy();n=len(rr)
    rng=np.random.default_rng(seed);edges=set(zip(map(int,rr),map(int,cc)))
    accepted=0
    for _ in range(max(1,int(swap_multiplier*n))):
        i,j=rng.integers(0,n,size=2)
        if i==j or rr[i]==rr[j] or cc[i]==cc[j]:continue
        u,v=(int(rr[i]),int(cc[i]));x,y=(int(rr[j]),int(cc[j]))
        if (u,y) in edges or (x,v) in edges:continue
        edges.remove((u,v));edges.remove((x,y));edges.add((u,y));edges.add((x,v))
        cc[i],cc[j]=cc[j],cc[i];accepted+=1
    T2=sp.csr_matrix((np.ones(n),(rr,cc)),shape=T.shape)
    if T2.nnz!=T.nnz:raise AssertionError('Rewiring changed edge count')
    if not np.array_equal(np.asarray(T.sum(axis=0)),np.asarray(T2.sum(axis=0))):raise AssertionError('Target degrees changed')
    if not np.array_equal(np.asarray(T.sum(axis=1)),np.asarray(T2.sum(axis=1))):raise AssertionError('Source degrees changed')
    return (ve,vl,Be,Bl,T2),{'edges':n,'accepted_swaps':accepted,'attempted_swaps':int(swap_multiplier*n),'degrees_preserved':True}

def normalized_scores(G):
    amin=G.min(axis=1,keepdims=True);amax=G.max(axis=1,keepdims=True)
    return np.divide(G-amin,amax-amin,out=np.zeros_like(G),where=amax-amin>1e-12)

def lexical_score(queries,cands,vectorizer=None):
    # Unlike graph paths: direct same-character sequence overlap across languages, no alignment edges.
    if vectorizer is None: vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=1,lowercase=False,dtype=np.float32)
    docs=list(queries)+list(cands)
    try:M=vectorizer.fit_transform(docs)
    except ValueError:return np.zeros((len(queries),len(cands)),np.float32)
    return (M[:len(queries)]@M[len(queries):].T).toarray().astype(np.float32)

def evaluate_controls(tr,ev,enc,lang,direction,alphas,rewires,seed,chunk_size,include_query=False):
    if len(tr)<3 or len(ev)<3:return [],[]
    g=build_graph(tr);gs=[];diags=[]
    for rep in range(rewires):
        gg,diag=rewire_translation(g,seed+rep*1009)
        gs.append(gg);diags.append(diag)
    qs=ev.english if direction=='en_to_local' else ev.target
    cs=ev.target if direction=='en_to_local' else ev.english
    qtexts=sorted(set(qs));ctexts=sorted(set(cs));ci={x:i for i,x in enumerate(ctexts)}
    positives={};qgroups={}
    for r in ev.itertuples(index=False):
        q=r.english if direction=='en_to_local' else r.target
        c=r.target if direction=='en_to_local' else r.english
        positives.setdefault(q,set()).add(ci[c]);qgroups.setdefault(q,set()).add(str(r.overlap_group_id))
    ce=enc.encode(ctexts,'passage');qe=enc.encode(qtexts,'query')
    records=[]
    for begin in range(0,len(qtexts),chunk_size):
        end=min(begin+chunk_size,len(qtexts));qbatch=qtexts[begin:end]
        E=qe[begin:end]@ce.T
        G=normalized_scores(graph_score_matrix(g,qbatch,ctexts,direction))
        RW=[normalized_scores(graph_score_matrix(gg,qbatch,ctexts,direction)) for gg in gs]
        W=np.mean(RW,axis=0) if RW else np.zeros_like(G)
        Lex=normalized_scores(lexical_score(qbatch,ctexts))
        # One deterministic candidate-score permutation per query, preserving score distribution.
        Perm=np.zeros_like(G)
        for i,q in enumerate(qbatch):
            sr=int(stablehash(f'P2_05:perm:{seed}:{lang}:{direction}:{q}')[:15],16)
            Perm[i]=G[i,np.random.default_rng(sr).permutation(len(ctexts))]
        controls={'original':G,'rewired':W,'permuted':Perm,'lexical':Lex,'ablated':np.zeros_like(G)}
        for j,q in enumerate(qbatch):
            pos=positives[q]
            for alpha in alphas:
                row={'language':lang,'direction':direction,'group_key':'|'.join(sorted(qgroups[q])),
                     'query_key':stablehash(q),'candidate_count':len(ctexts),'alpha':alpha}
                T=E[j]
                for name,score in [('text',T)]+[(name,T+alpha*A[j]) for name,A in controls.items()]:
                    rank=np.argsort(-score,kind='stable');correct=np.isin(rank,list(pos));idx=int(np.argmax(correct))
                    row[name+'_success']=int(idx==0);row[name+'_mrr']=1./(idx+1)
                    row[name+'_recall10']=int(correct[:10].any())
                records.append(row)
    return records,[{'language':lang,'direction':direction,'seed':seed,'rewire':i,**d} for i,d in enumerate(diags)]

def success_macro(df,col):return float(df.groupby(['language','direction'])[col].mean().mean())

def pick_alphas(inner,alphas,variants):
    # Tuning uses solely INNER queries from outer training groups.
    options=[]
    for v in variants:
        for alpha in alphas:
            sub=inner[inner.alpha==alpha];score=success_macro(sub,v+'_success')
            options.append({'control':v,'alpha':alpha,'inner_macro_s1':score})
    opts=pd.DataFrame(options)
    picks={}
    for v in variants:
        w=opts[opts.control==v].sort_values(['inner_macro_s1','alpha'],ascending=[False,True]).iloc[0]
        picks[v]=float(w.alpha)
    return picks,opts

def structural(args,out,mon):
    df=pd.read_csv(args.train,encoding='utf-8-sig',keep_default_na=False,dtype={'overlap_group_id':str})
    required={'pair_id','language','english','target','overlap_group_id','partition'}
    if not required.issubset(df):raise ValueError('Missing '+str(required-set(df)))
    if not (df.partition=='train').all():raise ValueError('TRAIN-only restriction violated')
    if df.pair_id.duplicated().any():raise ValueError('Duplicate IDs')
    if args.languages:df=df[df.language.isin(args.languages.split(','))].copy()
    if args.max_pairs_per_language:df=df.sort_values('pair_id').groupby('language',group_keys=False).head(args.max_pairs_per_language).copy()
    if len(df)<12:raise ValueError('Need at least 12 pairs')
    alphas=sorted(set(float(x) for x in args.alphas.split(',')))
    if any(x<0 or x>0.2 for x in alphas) or 0. not in alphas:raise ValueError('Alpha grid must include zero and be in [0,0.2]')
    enc=Encoder(args,out);outerlab=fold_labels(df,args.outer_folds,'outer')
    controls=['original','rewired','permuted','lexical','ablated']
    (out/'preflight.json').write_text(json.dumps({'sha256':checksum(args.train),'pairs':len(df),
       'groups':df.overlap_group_id.nunique(),'languages':sorted(df.language.unique()),'backend':args.backend,
       'alpha_grid':alphas,'rewire_replicates':args.rewires,'max_pairs_per_language':args.max_pairs_per_language},indent=2))
    predictions=[];tuning=[];fold_report=[];rewire_log=[]
    for fold in range(args.outer_folds):
        tr=df[outerlab!=fold].copy();ev=df[outerlab==fold].copy()
        if not set(tr.overlap_group_id).isdisjoint(ev.overlap_group_id):raise AssertionError('Outer leakage')
        innerlab=fold_labels(tr,args.inner_folds,f'inner-{fold}')
        inner_rows=[]
        with mon.step('inner_rewire_and_alpha_selection',fold=fold):
            for ik in range(args.inner_folds):
                itr=tr[innerlab!=ik];iev=tr[innerlab==ik]
                if not set(itr.overlap_group_id).isdisjoint(iev.overlap_group_id):raise AssertionError('Inner leakage')
                for language in sorted(df.language.unique()):
                    for direction in ('en_to_local','local_to_en'):
                        seed=SEED+fold*100000+ik*10000+int(stablehash(language+direction)[:6],16)
                        records,diagnostics=evaluate_controls(itr[itr.language==language],iev[iev.language==language],enc,language,direction,alphas,args.rewires,seed,args.chunk_size)
                        inner_rows.extend(records);rewire_log.extend([{'scope':'inner','fold':fold,'inner':ik,**d} for d in diagnostics])
            if not inner_rows:raise ValueError('No inner records')
            selected,options=pick_alphas(pd.DataFrame(inner_rows),alphas,controls)
            options['outer_fold']=fold;tuning.append(options)
        with mon.step('outer_structural_evaluation',fold=fold):
            fold_rows=[]
            for language in sorted(df.language.unique()):
                for direction in ('en_to_local','local_to_en'):
                    seed=SEED+fold*100000+int(stablehash(language+direction)[:6],16)
                    records,diagnostics=evaluate_controls(tr[tr.language==language],ev[ev.language==language],enc,language,direction,alphas,args.rewires,seed,args.chunk_size)
                    fold_rows.extend(records);rewire_log.extend([{'scope':'outer','fold':fold,'inner':-1,**d} for d in diagnostics])
            frame=pd.DataFrame(fold_rows)
            if frame.empty:raise ValueError('No outer records')
            # Each method uses only its inner-selected alpha; E5 is a common denominator.
            key_cols=['language','direction','query_key','group_key','candidate_count']
            ref=frame[frame.alpha==0][key_cols+['text_success','text_mrr','text_recall10']].copy()
            for name in controls:
                chosen=frame[frame.alpha==selected[name]][key_cols+[name+'_success',name+'_mrr',name+'_recall10']]
                ref=ref.merge(chosen,on=key_cols,how='inner',validate='one_to_one')
            ref['outer_fold']=fold;predictions.append(ref)
            fold_report.append({'outer_fold':fold,'train_pairs':len(tr),'eval_pairs':len(ev),'inner_queries':len(inner_rows)//len(alphas),
                                'outer_queries':len(ref),'shared_outer_groups':0,**{'selected_alpha_'+k:v for k,v in selected.items()}})
        print(f'outer {fold+1}/{args.outer_folds}: {len(ref)} queries; selected original alpha={selected["original"]}',flush=True)
        pd.DataFrame(fold_report).to_csv(out/'fold_integrity.csv',index=False)
    result=pd.concat(predictions,ignore_index=True)
    result.to_csv(out/'structural_query_metrics.csv',index=False)
    pd.concat(tuning).to_csv(out/'inner_alpha_selection.csv',index=False)
    pd.DataFrame(rewire_log).to_csv(out/'rewiring_checks.csv',index=False)
    tmetrics=result.groupby(['language','direction'],sort=True)[METRICS].mean().reset_index();tmetrics.to_csv(out/'task_metrics.csv',index=False)
    tmetrics.groupby('language').mean(numeric_only=True).reset_index().to_csv(out/'language_summary.csv',index=False)
    comps=[(a+'_success',b+'_success') for a,b in [('original','text'),('original','rewired'),('original','permuted'),('original','lexical'),('original','ablated')]]
    comps+=[('original_mrr','text_mrr'),('original_mrr','rewired_mrr')]
    paired=group_paired_bootstrap(result,comps,args.bootstrap,SEED);paired.to_csv(out/'paired_group_bootstrap.csv',index=False)
    status={'status':'SMOKE_TEST_NOT_E5' if args.backend!='e5' or args.max_pairs_per_language else 'COMPLETED_EXPLORATORY_STRUCTURAL',
            'evaluated_queries':len(result),'groups':result.group_key.nunique(),'folds':args.outer_folds,
            'macro':{m:success_macro(result,m) for m in METRICS},'pairs':len(df),
            'provenance':'Training-derived groups; graph edges reconstructed exclusively from training groups; fusion weights selected on inner data.',
            'limitations':['Not an independent untouched test; original research decisions informed by earlier exploratory development.',
            'Pseudo-rewired negative control is an average of degree-preserving independently rewired graph scores.',
            'Lexical control is direct char ngram similarity fitted on evaluation candidate texts, label-free but transductive.',
            'Original graph scores and E5 scores are recomputed; saved query outcomes alone are insufficient for perturbations.',
            'No independent human linguistic validity or public artifact/license verification.']}
    (out/'STRUCTURAL_STATUS.json').write_text(json.dumps(status,indent=2))
    return status

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['audit','structural','all'],default='all')
    p.add_argument('--previous',default='inputs/previous_e5_oof.csv')
    p.add_argument('--train',default='inputs/train.csv');p.add_argument('--output',default='outputs/full')
    p.add_argument('--backend',choices=['e5','hash-smoke'],default='e5')
    p.add_argument('--model',default='intfloat/multilingual-e5-base');p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--chunk-size',type=int,default=64)
    p.add_argument('--outer-folds',type=int,default=3);p.add_argument('--inner-folds',type=int,default=2)
    p.add_argument('--alphas',default='0,0.001,0.003,0.005,0.01')
    p.add_argument('--rewires',type=int,default=3);p.add_argument('--bootstrap',type=int,default=1500)
    p.add_argument('--languages',default='');p.add_argument('--max-pairs-per-language',type=int,default=0)
    a=p.parse_args();o=Path(a.output);o.mkdir(parents=True,exist_ok=True);mon=Monitor(o)
    if a.outer_folds<2 or a.inner_folds<2 or a.rewires<1 or a.bootstrap<20:raise SystemExit('Check fold, rewire, bootstrap settings')
    if a.backend=='hash-smoke' and a.mode!='audit' and not a.max_pairs_per_language:raise SystemExit('Hash mode requires --max-pairs-per-language')
    state={'status':'RUNNING','parameters':vars(a),'started_utc':pd.Timestamp.utcnow().isoformat()};(o/'PIPELINE_STATUS.json').write_text(json.dumps(state,indent=2))
    try:
        if a.mode in ('audit','all'):
            with mon.step('previous_oof_audit'):state['audit']=audit(a.previous,o,a.bootstrap)
        if a.mode in ('structural','all'):
            with mon.step('nested_structural_controls'):state['structural']=structural(a,o,mon)
        state['status']='SUCCESS';state['completed_utc']=pd.Timestamp.utcnow().isoformat()
    except Exception as e:
        state['status']='FAILED';state['error']=str(e);state['traceback']=traceback.format_exc()
        raise
    finally:
        mon.save();(o/'PIPELINE_STATUS.json').write_text(json.dumps(state,indent=2,default=str))
    print(json.dumps({'status':state['status'],'audit':state.get('audit',{}).get('n_queries'),
       'structural':state.get('structural',{}).get('status')},indent=2))
if __name__=='__main__':main()

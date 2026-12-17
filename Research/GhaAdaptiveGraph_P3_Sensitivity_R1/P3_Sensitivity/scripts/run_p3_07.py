#!/usr/bin/env python3
"""P3_07: three-fold, nested-dev lexical-alignment vs graph-diffusion retrieval.

Development-only. No GNN is trained. This program never reads human annotations
or outer-test labels while estimating alignments or selecting fusion weights.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import normalize

from alignment_core import (build_alignment_graph, canonical_metrics, diffusion,
                            lexical_cosine, rewire_bipartite, tokens)

LANGS = ('Ewe', 'Fante', 'Ga', 'Kusaal', 'Twi')
EXPECTED_DATA_SHA = 'e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5'
PAIR_METHODS = ('direct', 'graph3', 'rewired_0', 'rewired_1')
PLANNED_CONTRASTS = (
    ('e5_plus_direct', 'e5_plus_graph3'),
    ('e5_plus_direct', 'frozen_e5'),
    ('e5_plus_graph3', 'frozen_e5'),
    ('e5_plus_graph3', 'e5_plus_rewired_0'),
    ('e5_plus_graph3', 'e5_plus_rewired_1'),
    ('e5_plus_graph3', 'e5_plus_rewired_0_matched_graphbeta'),
    ('e5_plus_graph3', 'e5_plus_rewired_1_matched_graphbeta'),
    ('e5_plus_direct', 'e5_plus_graph3_matched_directbeta'),
    ('e5_plus_direct_fixed01', 'e5_plus_graph3_fixed01'),
)


def sha256(path):
    h=hashlib.sha256()
    with open(path, 'rb') as f:
        for x in iter(lambda:f.read(1<<20), b''):
            h.update(x)
    return h.hexdigest()


def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,default=str).encode('utf-8')).hexdigest()


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    temp.replace(path)


def load_corpus(path):
    d=pd.read_csv(path,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    req={'pair_id','language','english','target','overlap_group_id','partition'}
    if not req.issubset(d.columns):raise ValueError(f'Missing required dataset columns {req-set(d.columns)}')
    if d.pair_id.duplicated().any():raise ValueError('Duplicate pair IDs')
    if set(d.partition)!={'train'}:raise ValueError('Only historical training partition permitted')
    if d[['pair_id','language','english','target','overlap_group_id']].eq('').any().any():raise ValueError('Empty text or group field')
    if set(d.language)!=set(LANGS):raise ValueError('Language mismatch')
    return d


def validate_review(corpus, review):
    required={'pair_id','language','english','target'}
    if not required.issubset(review.columns):raise ValueError('Blind review template missing columns')
    if len(review)!=150 or review.pair_id.duplicated().any():raise ValueError('Expected 150 unique P3_06 review pairs')
    if review.groupby('language').size().to_dict()!={x:30 for x in LANGS}:
        raise ValueError('Expected 30 blind samples per language')
    joined=review.merge(corpus,on='pair_id',suffixes=('_review','_corpus'),validate='one_to_one')
    if len(joined)!=150:raise ValueError('Review sample pair IDs missing from corpus')
    for col in ('language','english','target'):
        if not joined[f'{col}_review'].equals(joined[f'{col}_corpus']):
            raise ValueError(f'P3_06 review sample text mismatch ({col})')
    return joined['overlap_group_id'].astype(str).unique().tolist()


def verify_history(base05,base06,data_sha):
    req05=('FINAL_STATUS.json','P3_05_CONFIG.json','per_configuration_macro.csv','seed_level_effects.csv')
    req06=('FINAL_STATUS.json','P3_06_CONFIG.json','macro_success1.csv','paired_group_bootstrap.csv')
    for p,required in [(base05,req05),(base06,req06)]:
        for x in required:
            if not (p/x).is_file():raise FileNotFoundError(f'Missing frozen historical evidence {p/x}')
    status05=json.loads((base05/'FINAL_STATUS.json').read_text(encoding='utf-8'))
    conf05=json.loads((base05/'P3_05_CONFIG.json').read_text(encoding='utf-8'))
    conf06=json.loads((base06/'P3_06_CONFIG.json').read_text(encoding='utf-8'))
    status06=json.loads((base06/'FINAL_STATUS.json').read_text(encoding='utf-8'))
    if status05.get('status')!='COMPLETED_EXPLORATORY_P3_05':raise ValueError('Historical P3_05 not completed')
    if conf05['parameters']['input_sha256']!=data_sha or conf06['parameters']['input_sha256']!=data_sha:
        raise ValueError('Historical dataset identity mismatch')
    if not (status06.get('completed_outer_folds')==1 and not status06.get('software_smoke_only')):
        raise ValueError('Historical P3_06 not a completed pretrained one-fold pilot')
    return {'P3_05':{f:sha256(base05/f) for f in req05},'P3_06':{f:sha256(base06/f) for f in req06}}


class FrozenEncoder:
    """Unsupervised frozen encoder; no retrieval labels enter the encoder.
    Reuses P3_06 cached E5 vectors if their full corpus identity matches.
    """
    def __init__(self,df,args):
        texts=list(dict.fromkeys(df.english.astype(str).tolist()+df.target.astype(str).tolist()))
        self.idx={s:i for i,s in enumerate(texts)}
        self.backend=args.backend
        # P3_06 signature uses json.dumps(sort_keys=True) with ASCII-escaping default.
        # Preserve that exact convention for verified reuse of historical E5 arrays.
        content_spec={'pairs':df.pair_id.astype(str).tolist(),
                      'en':df.english.astype(str).tolist(),
                      'target':df.target.astype(str).tolist()}
        content_id=hashlib.sha256(json.dumps(content_spec,sort_keys=True).encode('utf-8')).hexdigest()
        meta={'content_id':content_id,'backend':args.backend,'model':args.model,
              'hash_dim':args.hash_dim if args.backend=='hash' else None,
              'prefixes':['query: ','passage: '],'cache_format':'p3_06_1'}
        self.source='new_p3_07_cache'
        if args.p3_06_cache:
            if args.backend!='e5':raise ValueError('P3_06 cache reuse is for e5 only')
            p=Path(args.p3_06_cache)
            old=json.loads((p/'metadata.json').read_text(encoding='utf-8'))
            if old.get('config')!=meta or old.get('unique_texts')!=len(texts):
                raise ValueError('P3_06 cache does not match exact input/model; use new cache')
            # Cache stores unique corpus texts in first occurrence order, identical above.
            self.source='verified_p3_06_cache'
            self.cache=str(p.resolve())
        else:
            p=Path(args.cache_dir);p.mkdir(parents=True,exist_ok=True)
            self.cache=str(p.resolve())
            previous=p/'metadata.json'
            if previous.exists():
                obj=json.loads(previous.read_text(encoding='utf-8'))
                if obj.get('config')!=meta or obj.get('unique_texts')!=len(texts):
                    raise ValueError('Encoder cache metadata mismatch; select a fresh cache path')
            else:
                for role in ('query','passage'):
                    if args.backend=='hash':
                        v=HashingVectorizer(n_features=args.hash_dim,analyzer='char',
                            ngram_range=(2,5),alternate_sign=False,norm='l2',lowercase=False)
                        emb=normalize(v.transform(texts).toarray().astype(np.float32),axis=1)
                    else:
                        from sentence_transformers import SentenceTransformer
                        if role=='query':model=SentenceTransformer(args.model,device=args.device)
                        prefix='query: ' if role=='query' else 'passage: '
                        chunks=[]
                        for k in range(0,len(texts),256):
                            chunks.append(model.encode([prefix+s for s in texts[k:k+256]],
                                batch_size=args.encoder_batch,convert_to_numpy=True,
                                normalize_embeddings=True,show_progress_bar=False).astype(np.float32))
                        emb=np.concatenate(chunks)
                    tmp=p/f'{role}.tmp.npy';np.save(tmp,emb);tmp.replace(p/f'{role}.npy')
                write_json(previous,{'config':meta,'unique_texts':len(texts)})
        self.arr={}
        for role in ('query','passage'):
            path=p/f'{role}.npy'
            if not path.is_file():raise FileNotFoundError(f'Encoder cache missing {path}')
            a=np.load(path,mmap_mode='r')
            if a.ndim!=2 or a.shape[0]!=len(texts) or not np.isfinite(a).all():
                raise ValueError(f'Invalid {role} cache size/values')
            self.arr[role]=a
        if self.arr['query'].shape[1]!=self.arr['passage'].shape[1]:raise ValueError('Encoder role dimension mismatch')
        self.cache_metadata=meta

    def encode(self,texts,role):
        keys=[self.idx[str(s)] for s in texts]
        return np.asarray(self.arr[role][keys],dtype=np.float32)


def make_smoke_subset(corpus,pairs_per_lang=75):
    if pairs_per_lang<24:raise ValueError('Smoke requires at least 24 rows per language')
    return pd.concat([g.sort_values('pair_id').head(pairs_per_lang) for _,g in corpus.groupby('language')],ignore_index=True)


def choose_smoke_review(corpus,per_lang=2):
    rows=[]
    for lang in LANGS:
        sub=corpus[corpus.language==lang].sort_values('pair_id').drop_duplicates('overlap_group_id')
        rows.extend(sub.head(per_lang).pair_id.tolist())
    return corpus[corpus.pair_id.isin(rows)].copy()


def partition(corpus,review_groups):
    review_set=set(review_groups)
    review_all=corpus[corpus.overlap_group_id.isin(review_set)].copy()
    pool=corpus[~corpus.overlap_group_id.isin(review_set)].copy().reset_index(drop=True)
    if len(pool)==0 or len(review_all)==0:raise ValueError('No data after review holdout')
    if pool.overlap_group_id.isin(review_set).any():raise AssertionError('Review group leakage')
    return pool,review_all


def ensure_no_overlap(a,b,label):
    if set(a.overlap_group_id)&set(b.overlap_group_id):raise AssertionError(f'{label}: overlap groups')
    if set(a.english)&set(b.english):raise AssertionError(f'{label}: exact English sentence leakage')
    if set(a.target)&set(b.target):raise AssertionError(f'{label}: exact target sentence leakage')


def matrices_for_language(fit,args,lang,fold,stage):
    sub=fit[fit.language==lang]
    if len(sub)<8:raise ValueError(f'{lang}: insufficient {stage} training rows ({len(sub)})')
    en,tgt,W,edges,diag=build_alignment_graph(sub,cap=args.max_tokens,
        max_vocab=args.max_vocab,iters=args.ibm_iters,min_support=args.min_support,
        min_score=args.min_link_score,top_k=args.top_k)
    if W.nnz==0:raise ValueError(f'No alignment edges retained for {lang} in fold {fold} stage {stage}')
    matrices={'direct':normalize(W,norm='l1',axis=1).tocsr(),
              'graph3':diffusion(W,args.diffusion_topk)}
    rep_diag=[]
    for rep in range(2):
        # Keep rewire seeds fixed by (fold, language, replicate) across stages.
        Wre,info=rewire_bipartite(W,args.rewire_seed+fold*1000+LANGS.index(lang)*100+rep)
        matrices[f'rewired_{rep}']=diffusion(Wre,args.diffusion_topk)
        rep_diag.append({'language':lang,'fold':fold,'stage':stage,'replicate':rep,**info})
    diag.update({'language':lang,'fold':fold,'stage':stage,'fit_pairs':len(sub)})
    return en,tgt,matrices,edges,diag,rep_diag


def task_scores(sub,direction,en,tgt,mats,encoder,cap):
    sub=sub.reset_index(drop=True)
    if direction=='en_to_target':
        qs=sub.english.astype(str).tolist();cs=sub.target.astype(str).tolist()
        def projection(M):return lexical_cosine(qs,cs,en,tgt,M,cap)
    else:
        qs=sub.target.astype(str).tolist();cs=sub.english.astype(str).tolist()
        def projection(M):return lexical_cosine(qs,cs,tgt,en,M.T.tocsr(),cap)
    e5=(encoder.encode(qs,'query')@encoder.encode(cs,'passage').T).astype(np.float32)
    lexical={method:projection(M) for method,M in mats.items()}
    for S in (e5,*lexical.values()):
        if not np.isfinite(S).all():raise FloatingPointError('Invalid retrieval score')
    return e5,lexical


def tune_weights(inner_fit,inner_val,args,encoder,fold):
    grid=tuple(float(x) for x in args.beta_grid.split(','))
    if not grid or grid[0]!=0. or any(x<0 or x>1 for x in grid) or list(grid)!=sorted(set(grid)):
        raise ValueError('Beta grid must begin with 0 and be strictly ascending inside [0,1]')
    accum=defaultdict(list);records=[]
    for lang in LANGS:
        en,tgt,mats,_,_,_=matrices_for_language(inner_fit,args,lang,fold,'inner_fit')
        sub=inner_val[inner_val.language==lang]
        if len(sub)<2:raise ValueError(f'Insufficient inner-validation candidates for {lang}')
        for direction in ('en_to_target','target_to_en'):
            e5,lex=task_scores(sub,direction,en,tgt,mats,encoder,args.max_tokens)
            for method,L in lex.items():
                for beta in grid:
                    hit=canonical_metrics(e5+np.float32(beta)*L)[0]
                    score=float(hit.mean())
                    accum[(method,beta)].append(score)
                    records.append({'fold':fold,'language':lang,'direction':direction,
                        'method':method,'beta':beta,'n_queries':len(sub),'success1':score})
    for k,v in accum.items():
        if len(v)!=len(LANGS)*2:raise AssertionError('Not all inner-validation tasks represented')
    summary=[];chosen={}
    for method in PAIR_METHODS:
        choices=[{'fold':fold,'method':method,'beta':beta,
                  'mean_inner_success1':float(np.mean(accum[(method,beta)]))} for beta in grid]
        # Deterministic choice: highest macro, then smallest beta.
        best=max(choices,key=lambda x:(x['mean_inner_success1'],-x['beta']))
        chosen[method]=best['beta']
        for row in choices:
            row['selected']=bool(row['beta']==best['beta']);summary.append(row)
    return chosen,pd.DataFrame(summary),pd.DataFrame(records)


def evaluate_fold(pool,train_i,eval_i,encoder,args,out,fold,review,review_groups):
    train=pool.iloc[train_i].copy();ev=pool.iloc[eval_i].copy()
    ensure_no_overlap(train,ev,'Outer train/eval')
    if set(train.overlap_group_id)&set(review_groups) or set(ev.overlap_group_id)&set(review_groups):
        raise AssertionError('Human review leaked into a fold')
    inner=GroupShuffleSplit(n_splits=1,test_size=args.inner_fraction,random_state=args.inner_seed+fold)
    fi,vi=next(inner.split(train,groups=train.overlap_group_id))
    inner_fit=train.iloc[fi].copy();inner_val=train.iloc[vi].copy()
    ensure_no_overlap(inner_fit,inner_val,'Inner fit/validation')
    ensure_no_overlap(inner_val,ev,'Inner validation/outer evaluation')
    ensure_no_overlap(review,train,'Review/outer training')
    ensure_no_overlap(review,ev,'Review/outer evaluation')
    ensure_no_overlap(review,inner_fit,'Review/inner training')
    ensure_no_overlap(review,inner_val,'Review/inner validation')
    if set(train.language)!=set(LANGS) or set(ev.language)!=set(LANGS) or set(inner_fit.language)!=set(LANGS) or set(inner_val.language)!=set(LANGS):
        raise ValueError('A grouped split has missing languages')
    beta,tune_table,tune_tasks=tune_weights(inner_fit,inner_val,args,encoder,fold)
    tune_table.to_csv(out/'inner_beta_selection.csv',index=False)
    tune_tasks.to_csv(out/'inner_beta_task_scores.csv',index=False)
    rows=[];queries=[];all_edges=[];align_diag=[];rew_diag=[];preds=[]
    for lang in LANGS:
        en,tgt,mats,edges,diag,rd=matrices_for_language(train,args,lang,fold,'outer_fit')
        diag.update({'outer_eval_pairs':len(ev[ev.language==lang]),'review_pairs':len(review[review.language==lang])})
        align_diag.append(diag);rew_diag.extend(rd)
        all_edges.extend({'language':lang,**r} for r in edges)
        # Human blind template comes from P3_06 unchanged; predictions stay separate.
        retained={(r['english_word'],r['target_word']):r['weight'] for r in edges}
        for r in review[review.language==lang].itertuples():
            links=[]
            for i,sw in enumerate(tokens(r.english,args.max_tokens)):
                potential=[(j,retained[(sw,tw)]) for j,tw in enumerate(tokens(r.target,args.max_tokens))
                           if (sw,tw) in retained]
                if potential:
                    j,conf=max(potential,key=lambda x:(x[1],-x[0]));links.append((i,j,conf))
            preds.append({'pair_id':r.pair_id,'language':lang,'fold':fold,
                'suggested_links':' '.join(f'{i}-{j}' for i,j,_ in links),
                'mean_uncalibrated_score':float(np.mean([x[2] for x in links])) if links else 0.})
        sub=ev[ev.language==lang].sort_values('pair_id').reset_index(drop=True)
        for direction in ('en_to_target','target_to_en'):
            e5,lex=task_scores(sub,direction,en,tgt,mats,encoder,args.max_tokens)
            S={'frozen_e5':e5}
            for method,L in lex.items():
                S['lexical_'+method]=L
                S['e5_plus_'+method]=e5+np.float32(beta[method])*L
            # Equal-nuisance topology comparisons: same beta as graph3, despite
            # separately tuned beta also being available for each rewired control.
            for rep in (0,1):
                S[f'e5_plus_rewired_{rep}_matched_graphbeta']=e5+np.float32(beta['graph3'])*lex[f'rewired_{rep}']
            # Equal-nuisance operator comparison: graph3 receives direct beta.
            S['e5_plus_graph3_matched_directbeta']=e5+np.float32(beta['direct'])*lex['graph3']
            for method in ('direct','graph3'):
                S['e5_plus_'+method+'_fixed01']=e5+np.float32(.10)*lex[method]
            for method,score in S.items():
                hit,mrr,r10=canonical_metrics(score)
                rows.append({'fold':fold,'language':lang,'direction':direction,'method':method,
                    'n_queries':len(sub),'success1':float(hit.mean()),
                    'mrr':float(mrr.mean()),'recall10':float(r10.mean())})
                queries.extend({'fold':fold,'pair_id':sub.pair_id.iloc[i],
                    'overlap_group_id':sub.overlap_group_id.iloc[i],
                    'language':lang,'direction':direction,'method':method,
                    'success1':int(hit[i]),'mrr':float(mrr[i]),'recall10':int(r10[i])}
                    for i in range(len(sub)))
    task=pd.DataFrame(rows);query=pd.DataFrame(queries)
    task.to_csv(out/'task_metrics.csv',index=False)
    query.to_csv(out/'query_metrics.csv.gz',index=False,compression='gzip')
    pd.DataFrame(align_diag).to_csv(out/'alignment_graph_diagnostics.csv',index=False)
    pd.DataFrame(rew_diag).to_csv(out/'rewiring_diagnostics.csv',index=False)
    pd.DataFrame(all_edges).to_csv(out/'estimated_alignment_edges.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(preds).to_csv(out/'linguistic_review_predictions_SEPARATE.csv',index=False,encoding='utf-8-sig')
    manifest=pd.concat([
        inner_fit.assign(role='inner_alignment_fit'),
        inner_val.assign(role='inner_tuning_only'),
        ev.assign(role='outer_retrieval_eval'),
        review.assign(role='human_review_blind')
    ],ignore_index=True)
    manifest[['pair_id','overlap_group_id','language','role']].to_csv(out/'partition_manifest.csv',index=False)
    fold_stats={'outer_fit_pairs':len(train),'inner_fit_pairs':len(inner_fit),
        'inner_tune_pairs':len(inner_val),'outer_eval_pairs':len(ev),
        'human_review_pairs':len(review),'outer_train_groups':train.overlap_group_id.nunique(),
        'inner_fit_groups':inner_fit.overlap_group_id.nunique(),'inner_val_groups':inner_val.overlap_group_id.nunique(),
        'outer_eval_groups':ev.overlap_group_id.nunique(),
        'betas_selected':beta,'candidate_protocol':'within-language and direction, aligned parallel pair index; equal-task macro'}
    return task,query,fold_stats


def grouped_bootstrap(query,a,b,n_boot,seed):
    left=query[query.method==a][['pair_id','overlap_group_id','language','direction','success1']].rename(columns={'success1':'a'})
    right=query[query.method==b][['pair_id','direction','success1']].rename(columns={'success1':'b'})
    m=left.merge(right,on=['pair_id','direction'],validate='one_to_one')
    if len(m)!=len(left) or len(m)!=len(right):raise AssertionError('Unpaired retrieval predictions')
    m['task']=m.language+'|'+m.direction
    m['delta']=m.a-m.b
    point=100*float(m.groupby('task').delta.mean().mean())
    groups=sorted(m.overlap_group_id.unique());task_names=sorted(m.task.unique())
    gidx={x:i for i,x in enumerate(groups)};tidx={x:i for i,x in enumerate(task_names)}
    totals=np.zeros((len(groups),len(task_names)),dtype=np.float64);counts=np.zeros_like(totals)
    for (g,t),chunk in m.groupby(['overlap_group_id','task']):
        i=gidx[g];j=tidx[t];totals[i,j]=chunk.delta.sum();counts[i,j]=len(chunk)
    rng=np.random.default_rng(seed);vals=[]
    for _ in range(n_boot):
        idx=rng.integers(len(groups),size=len(groups))
        dn=counts[idx].sum(axis=0)
        if np.any(dn==0):continue
        vals.append(100*float(np.mean(totals[idx].sum(axis=0)/dn)))
    if len(vals)<max(30,int(.95*n_boot)):raise ValueError('Insufficient valid bootstrap replicates')
    return {'method_a':a,'method_b':b,'delta_pp':point,'ci95_low_pp':float(np.percentile(vals,2.5)),
        'ci95_high_pp':float(np.percentile(vals,97.5)),
        'n_queries':len(m),'n_groups':len(groups),'resamples':len(vals),
        'scope':'development-only: three nonoverlapping grouped folds of the same corpus; models differ by fold'}


def summarize(tasks,queries,output,args):
    # Pooled query counts for each task (lang x direction) and method, not weighted by corpus imbalance.
    task_pooled=queries.groupby(['language','direction','method'],as_index=False).agg(
        n_queries=('success1','size'),success1=('success1','mean'),mrr=('mrr','mean'),recall10=('recall10','mean'))
    task_pooled.to_csv(output/'per_task_pooled.csv',index=False)
    method=task_pooled.groupby('method',as_index=False).agg(
        success1=('success1','mean'),mrr=('mrr','mean'),recall10=('recall10','mean')).sort_values('success1',ascending=False)
    method.to_csv(output/'three_fold_macro_metrics.csv',index=False)
    by_lang=task_pooled.groupby(['language','method'],as_index=False).agg(success1=('success1','mean'),mrr=('mrr','mean'),recall10=('recall10','mean'))
    by_lang.to_csv(output/'per_language_macro.csv',index=False)
    by_fold=tasks.groupby(['fold','method'],as_index=False).agg(success1=('success1','mean'),mrr=('mrr','mean'),recall10=('recall10','mean'))
    by_fold.to_csv(output/'per_fold_macro.csv',index=False)
    pooled_id=queries[['pair_id','direction','method']]
    if pooled_id.duplicated().any():raise AssertionError('An evaluation query was repeated across folds')
    all_methods=set(method.method)
    n_expected=queries.pair_id.nunique()*2
    for m in all_methods:
        if sum(queries.method==m)!=n_expected:raise AssertionError(f'Incomplete query coverage for {m}')
    comparisons=[]
    for k,(a,b) in enumerate(PLANNED_CONTRASTS):
        comparisons.append(grouped_bootstrap(queries,a,b,args.bootstrap,args.bootstrap_seed+k))
    pd.DataFrame(comparisons).to_csv(output/'paired_group_bootstrap.csv',index=False)
    return method,comparisons


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',default='inputs/train.csv')
    p.add_argument('--review',default='review/P3_06_150_BLIND_review.csv')
    p.add_argument('--p3-05-dir',default='baseline_P3_05')
    p.add_argument('--p3-06-dir',default='baseline_P3_06')
    p.add_argument('--output',default='outputs/p3_07_threefold_e5')
    p.add_argument('--cache-dir',default='outputs/p3_07_e5_cache')
    p.add_argument('--p3-06-cache',default='',help='Optional P3_06 E5 cache folder containing metadata.json, query.npy, passage.npy')
    p.add_argument('--backend',choices=('e5','hash'),default='e5')
    p.add_argument('--model',default='intfloat/multilingual-e5-base')
    p.add_argument('--device',default='cuda')
    p.add_argument('--encoder-batch',type=int,default=32)
    p.add_argument('--hash-dim',type=int,default=256)
    p.add_argument('--max-tokens',type=int,default=12)
    p.add_argument('--max-vocab',type=int,default=2000)
    p.add_argument('--ibm-iters',type=int,default=5)
    p.add_argument('--min-support',type=int,default=2)
    p.add_argument('--min-link-score',type=float,default=.025)
    p.add_argument('--top-k',type=int,default=6)
    p.add_argument('--diffusion-topk',type=int,default=12)
    p.add_argument('--rewire-seed',type=int,default=8118)
    p.add_argument('--inner-fraction',type=float,default=.2)
    p.add_argument('--inner-seed',type=int,default=9307)
    p.add_argument('--beta-grid',default='0,0.025,0.05,0.075,0.1,0.125,0.15,0.2,0.3')
    p.add_argument('--bootstrap',type=int,default=600)
    p.add_argument('--bootstrap-seed',type=int,default=20261118)
    p.add_argument('--smoke-pairs-per-lang',type=int,default=0,help='Software test ONLY; select e.g. 75 per language')
    args=p.parse_args()
    started=time.monotonic()
    out=Path(args.output).resolve();out.mkdir(exist_ok=True,parents=True)
    if not 0<args.inner_fraction<.5:raise ValueError('Inner holdout must be (0,0.5)')
    if args.bootstrap<50:raise ValueError('At least 50 bootstraps required')
    if args.smoke_pairs_per_lang and args.backend!='hash':raise ValueError('Small-data smoke requires hash backend')
    full=load_corpus(args.train)
    input_sha=sha256(args.train)
    if input_sha!=EXPECTED_DATA_SHA:raise ValueError('Unexpected data SHA; P3_07 restricted to known train.csv')
    prior_hashes=verify_history(Path(args.p3_05_dir),Path(args.p3_06_dir),input_sha)
    human_template=pd.read_csv(args.review,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    global_groups=validate_review(full,human_template)
    smoke=bool(args.backend=='hash' or args.smoke_pairs_per_lang)
    if smoke:
        if not args.smoke_pairs_per_lang:raise ValueError('hash backend allowed only with --smoke-pairs-per-lang')
        frame=make_smoke_subset(full,args.smoke_pairs_per_lang)
        # Software smoke uses a nonresearch review sample, never the 150 real labels.
        review=choose_smoke_review(frame)
        groups=review.overlap_group_id.unique().tolist()
    else:
        frame=full
        review=full[full.pair_id.isin(human_template.pair_id)].copy()
        groups=global_groups
    pool,group_excluded=partition(frame,groups)
    if not smoke and (len(frame)!=18561 or len(pool)!=18109 or len(review)!=150):
        raise AssertionError('Unexpected full-size P3_07 partition counts')
    code_files=['run_p3_07.py','alignment_core.py','evaluate_linguistic_review.py']
    hashes={f:sha256(Path(__file__).with_name(f)) for f in code_files}
    spec={'parameters':{k:v for k,v in vars(args).items() if k not in ('train','review','p3_05_dir','p3_06_dir',
        'output','cache_dir','p3_06_cache','device','encoder_batch')},
        'dataset_sha256':input_sha,'review_template_sha256':sha256(args.review),
        'historic_baseline_sha256':prior_hashes,'code_sha256':hashes,
        'fixed_review_count':len(review),'excluded_group_member_count':len(group_excluded),
        'pooled_pairs':len(pool),'smoke_only':smoke}
    cfg_hash=fingerprint(spec)
    config=out/'P3_07_CONFIG.json'
    if config.is_file():
        if json.loads(config.read_text(encoding='utf-8'))['config_hash']!=cfg_hash:
            raise ValueError('Output already contains another P3_07 configuration; choose a new directory')
    else:write_json(config,{'config_hash':cfg_hash,'specification':spec})
    write_json(out/'HISTORICAL_EVIDENCE_READ_ONLY.json',{'p3_05_and_p3_06_sha256':prior_hashes,
        'warning':'P3_07 excludes entire P3_06 review groups before outer splits. Its candidate sets differ. Do not directly compare P3_05, P3_06 and P3_07 percentages.'})
    if not smoke:
        # Copy the blind template unchanged. DO NOT copy model predictions into this file.
        blind_copy=out/'linguistic_review_BLIND_150.csv'
        if blind_copy.exists() and sha256(blind_copy)!=sha256(args.review):
            raise ValueError('Previously exported blind review sheet modified; refusing to overwrite')
        if not blind_copy.exists():shutil.copyfile(args.review,blind_copy)
    all_task=[];all_query=[];register=[]
    expected=('task_metrics.csv','query_metrics.csv.gz','inner_beta_selection.csv',
        'inner_beta_task_scores.csv','alignment_graph_diagnostics.csv','rewiring_diagnostics.csv',
        'estimated_alignment_edges.csv','linguistic_review_predictions_SEPARATE.csv','partition_manifest.csv')
    try:
        encoder=FrozenEncoder(frame,args)
        folds=list(GroupKFold(n_splits=3).split(pool,groups=pool.overlap_group_id.astype(str)))
        for fold,(train_i,eval_i) in enumerate(folds):
            d=out/f'outer_{fold:02d}';d.mkdir(parents=True,exist_ok=True)
            done=d/'COMPLETED.json'
            if done.is_file():
                saved=json.loads(done.read_text(encoding='utf-8'))
                if saved.get('config_hash')!=cfg_hash or saved.get('status')!='COMPLETED':
                    raise ValueError('Incompatible or invalid fold completion marker')
                if saved.get('sha256')!={name:sha256(d/name) for name in expected}:
                    raise ValueError('Previously completed fold artifacts changed or missing')
                print(f'RESUME VERIFIED P3_07 fold {fold}',flush=True)
                task=pd.read_csv(d/'task_metrics.csv')
                query=pd.read_csv(d/'query_metrics.csv.gz',dtype={'pair_id':str,'overlap_group_id':str})
                partition_stats=saved.get('split_stats')
            else:
                print(f'RUN P3_07 fold {fold} (nested development tuning)',flush=True)
                task,query,partition_stats=evaluate_fold(pool,train_i,eval_i,encoder,args,d,fold,review,groups)
                write_json(done,{'status':'COMPLETED','fold':fold,'config_hash':cfg_hash,
                    'sha256':{name:sha256(d/name) for name in expected},'split_stats':partition_stats})
            all_task.append(task);all_query.append(query)
            register.append({'fold':fold,'status':'COMPLETE','n_eval_pairs':partition_stats['outer_eval_pairs'],
                'n_eval_queries_per_method':2*partition_stats['outer_eval_pairs'],
                'inner_tune_pairs':partition_stats['inner_tune_pairs']})
            pd.DataFrame(register).to_csv(out/'RUN_REGISTER.csv',index=False)
        tasks=pd.concat(all_task,ignore_index=True);queries=pd.concat(all_query,ignore_index=True)
        tasks.to_csv(out/'all_task_metrics.csv',index=False)
        queries.to_csv(out/'all_query_metrics.csv.gz',index=False,compression='gzip')
        method,contrasts=summarize(tasks,queries,out,args)
        if not smoke and set(queries.pair_id)&set(review.pair_id):
            raise AssertionError('Any blinded linguistic-review pair appeared in outer evaluation')
        write_json(out/'FINAL_STATUS.json',{'status':'COMPLETED_EXPLORATORY_P3_07_PENDING_HUMAN_REVIEW',
            'completed_outer_folds':len(register),'expected_outer_folds':3,
            'software_smoke_only':smoke,'pretrained_e5':bool(args.backend=='e5'),
            'encoder_source':encoder.source,'immutable_prior_baselines':True,
            'historical_comparability':'Not directly comparable due to global review exclusion and inner fusion tuning',
            'input_sha256':input_sha,'config_hash':cfg_hash,
            'original_corpus_pairs':len(full),'review_selected':len(review),
            'review_groups':len(set(groups)),'review_excluded_all_group_members':len(group_excluded),
            'pooled_outer_eval_pairs':len(pool),'n_eval_queries_per_method':2*len(pool),
            'methods':method.to_dict(orient='records'),'contrasts':contrasts,
            'elapsed_seconds':time.monotonic()-started,'linguistic_validation_completed':False,
            'protected_test_accessed':False,'publication_ready':False,
            'limitations':['Same development corpus under 3 group-disjoint folds; not independent external replications',
              'Alignments are uncalibrated IBM1-style hypotheses, not independently verified word links',
              'No trained GNN: graph treatment is deterministic sparse diffusion',
              'Inner GroupShuffleSplit tunes fusion beta using only outer-training groups',
              'Graph rewiring preserves binary degrees, not weighted degrees',
              'Reviewer judgments and protected external test not yet supplied',
              'Bootstrap conditional on the three computed fold models and corpus']})
        print('P3_07 three-fold development replication complete. Human validation pending.',flush=True)
    except Exception as exc:
        write_json(out/'FINAL_STATUS.json',{'status':'FAILED_OR_INTERRUPTED','error':str(exc),
            'traceback':traceback.format_exc(),'completed_folds':len(register),
            'instruction':'Rerun the identical command; verified completed folds will be reused.'})
        raise


if __name__=='__main__':main()

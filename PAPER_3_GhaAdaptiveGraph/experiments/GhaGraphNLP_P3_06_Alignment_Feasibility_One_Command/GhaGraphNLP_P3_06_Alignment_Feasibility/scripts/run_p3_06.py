#!/usr/bin/env python3
"""P3_06 one-command alignment feasibility pilot, development only.
This intentionally does not train a GNN. All lexical and graph-diffusion scores
use the same train-only alignment evidence. No test labels or gold links are fit.
"""
import argparse, hashlib, json, os, shutil, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from alignment_core import (build_alignment_graph,fit_ibm1,rewire_bipartite,diffusion,
                            lexical_cosine,canonical_metrics,suggested_links,tokens)

LANGS=['Ewe','Fante','Ga','Kusaal','Twi']

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()

def signature(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def write_json(path,obj):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8');tmp.replace(path)

def data_load(path,cap_pairs):
    df=pd.read_csv(path,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    need=['pair_id','language','english','target','overlap_group_id','partition']
    if not set(need).issubset(df):raise ValueError('Missing columns: '+str(set(need)-set(df)))
    if df.pair_id.duplicated().any():raise ValueError('Duplicate pair_id')
    if not set(df.partition.unique())=={'train'}:raise ValueError('Only original training partition is allowed')
    if df[['language','english','target','overlap_group_id']].eq('').any().any():raise ValueError('Empty required text/group')
    if set(df.language.unique())!=set(LANGS):raise ValueError('Unexpected languages')
    if cap_pairs:
        # Explicit nonrepresentative small-data software smoke mode.
        df=pd.concat([g.sort_values('pair_id').head(cap_pairs) for _,g in df.groupby('language')],ignore_index=True)
    return df

class TextEncoder:
    def __init__(self,df,args):
        self.df=df;self.backend=args.backend;self.model_id=args.model
        self.hash_dim=args.hash_dim;self.device=args.device;self.batch=args.encoder_batch
        self.path=Path(args.cache_dir);self.path.mkdir(parents=True,exist_ok=True)
        self.texts=list(dict.fromkeys(df.english.astype(str).tolist()+df.target.astype(str).tolist()))
        self.keys={s:i for i,s in enumerate(self.texts)}
        # P3_05 input identity is calculated using file-order pair_id and both fields.
        content=signature({'pairs':df.pair_id.astype(str).tolist(),
                           'en':df.english.astype(str).tolist(),'target':df.target.astype(str).tolist()})
        self.meta={'content_id':content,'backend':self.backend,'model':self.model_id,
                   'hash_dim':self.hash_dim if self.backend=='hash' else None,
                   'prefixes':['query: ','passage: '], 'cache_format':'p3_06_1'}
        self.array={}
        if args.p3_05_cache and self.backend=='e5':
            prior=Path(args.p3_05_cache)
            meta=json.loads((prior/'metadata.json').read_text(encoding='utf-8'))
            spec=meta['config']
            if spec.get('dataset_content_id')!=content or spec.get('model')!=self.model_id or spec.get('backend')!='e5':
                raise ValueError('P3_05 E5 cache does not match corpus/model; REFUSING cache reuse')
            prior_texts=json.loads((prior/'texts.json').read_text(encoding='utf-8'))
            prior_keys={s:i for i,s in enumerate(prior_texts)}
            order=np.array([prior_keys[s] for s in self.texts],dtype=np.int32)
            for role in ('query','passage'):
                arr=np.load(prior/f'{role}.npy',mmap_mode='r')
                self.array[role]=arr
            self.key_order=order
            self.meta['source']='verified_p3_05_cache';self.meta['prior_path']=str(prior)
        else:
            meta_path=self.path/'metadata.json'
            if meta_path.exists():
                old=json.loads(meta_path.read_text(encoding='utf-8'))
                if old['config']!=self.meta:raise ValueError('Incompatible P3_06 cache; choose a new --cache-dir')
            else:
                if self.backend=='hash':
                    vectorizer=HashingVectorizer(n_features=self.hash_dim,analyzer='char',ngram_range=(2,5),
                                                alternate_sign=False,norm='l2',lowercase=False)
                    for role in ('query','passage'):
                        v=vectorizer.transform(self.texts).toarray().astype(np.float32)
                        np.save(self.path/f'{role}.npy',normalize(v,axis=1))
                else:
                    from sentence_transformers import SentenceTransformer
                    model=SentenceTransformer(self.model_id,device=self.device)
                    for role in ('query','passage'):
                        chunks=[];prefix='query: ' if role=='query' else 'passage: '
                        for begin in range(0,len(self.texts),256):
                            chunks.append(model.encode([prefix+x for x in self.texts[begin:begin+256]],
                                batch_size=self.batch,convert_to_numpy=True,normalize_embeddings=True,
                                show_progress_bar=False).astype(np.float32))
                        np.save(self.path/f'{role}.npy',np.concatenate(chunks))
                write_json(meta_path,{'config':self.meta,'unique_texts':len(self.texts)})
            self.key_order=np.arange(len(self.texts),dtype=np.int32)
            for role in ('query','passage'):self.array[role]=np.load(self.path/f'{role}.npy',mmap_mode='r')
            self.meta['source']='p3_06_cache'
        if any(x.ndim!=2 for x in self.array.values()):raise ValueError('Malformed cache arrays')
        if not all(self.array[x].shape[0]>max(self.key_order) for x in ('query','passage')):
            raise ValueError('Cache text index out of bounds')

    def encode(self,texts,role):
        ids=self.key_order[[self.keys[str(x)] for x in texts]]
        out=np.asarray(self.array[role][ids],dtype=np.float32)
        if not np.isfinite(out).all():raise FloatingPointError('Nonfinite frozen embeddings')
        return out


def review_split(train,per_lang,seed):
    rng=np.random.default_rng(seed)
    selected=[]
    for language in LANGS:
        sub=train[train.language==language].sort_values('pair_id')
        # Sample unique groups and a single visible pair per group.
        distinct=sub.drop_duplicates('overlap_group_id')
        n=min(per_lang,len(distinct))
        if n<1:raise ValueError('No groups to sample for language '+language)
        picks=rng.choice(len(distinct),size=n,replace=False)
        selected.extend(distinct.iloc[picks].pair_id.tolist())
    review=train[train.pair_id.isin(selected)].copy()
    review_groups=set(review.overlap_group_id)
    fit=train[~train.overlap_group_id.isin(review_groups)].copy()
    if set(fit.overlap_group_id)&review_groups:raise AssertionError('Linguistic review leakage')
    return fit,review


def score_task(ev,lang,direction,W,en_vocab,tgt_vocab,method_matrix,encoder,beta,cap):
    sub=ev[ev.language==lang].reset_index(drop=True)
    if direction=='en_to_target':
        qs=sub.english.astype(str).tolist();cs=sub.target.astype(str).tolist()
        lex=lambda M:lexical_cosine(qs,cs,en_vocab,tgt_vocab,M,cap)
        bases=(encoder.encode(qs,'query'),encoder.encode(cs,'passage'))
    else:
        qs=sub.target.astype(str).tolist();cs=sub.english.astype(str).tolist()
        lex=lambda M:lexical_cosine(qs,cs,tgt_vocab,en_vocab,M.T.tocsr(),cap)
        bases=(encoder.encode(qs,'query'),encoder.encode(cs,'passage'))
    e5=bases[0]@bases[1].T
    scores={'frozen_e5':e5}
    for name,mat in method_matrix.items():
        s=lex(mat)
        scores['lexical_'+name]=s
        scores['e5_plus_'+name]=(e5+beta*s).astype(np.float32)
    tasks=[];queries=[]
    for method,S in scores.items():
        hit,mrr,r10=canonical_metrics(S)
        tasks.append({'language':lang,'direction':direction,'method':method,'n_queries':len(sub),
                      'success1':float(hit.mean()),'mrr':float(mrr.mean()),'recall10':float(r10.mean())})
        for i in range(len(sub)):
            row=sub.iloc[i]
            queries.append({'pair_id':row.pair_id,'overlap_group_id':row.overlap_group_id,
                'language':lang,'direction':direction,'method':method,
                'success1':int(hit[i]),'mrr':float(mrr[i]),'recall10':int(r10[i])})
    return tasks,queries


def paired_bootstrap(query,method_a,method_b,reps,seed):
    l=query[query.method==method_a].drop(columns='method').rename(columns={'success1':'a'})
    r=query[query.method==method_b][['pair_id','direction','success1']].rename(columns={'success1':'b'})
    j=l.merge(r,on=['pair_id','direction'],validate='one_to_one')
    if len(j)!=len(l) or len(j)!=len(r):raise ValueError('Unpaired query contrast')
    j['task']=j.language+'|'+j.direction
    j['delta']=(j.a-j.b).astype(float)
    point=float(j.groupby('task').delta.mean().mean()*100)
    groups=sorted(j.overlap_group_id.unique());gidx={g:i for i,g in enumerate(groups)}
    tasks=sorted(j.task.unique());tidx={x:i for i,x in enumerate(tasks)}
    sums=np.zeros((len(groups),len(tasks)));counts=np.zeros_like(sums)
    for (g,t),z in j.groupby(['overlap_group_id','task']):
        i=gidx[g];k=tidx[t];sums[i,k]=float(z.delta.sum());counts[i,k]=len(z)
    rng=np.random.default_rng(seed);res=[]
    for _ in range(reps):
        draw=rng.integers(0,len(groups),size=len(groups))
        count=counts[draw].sum(0);s=sums[draw].sum(0)
        if np.any(count==0):continue
        res.append(float(np.mean(s/count)*100))
    if not res:raise RuntimeError('No valid group bootstrap replications')
    return {'method_a':method_a,'method_b':method_b,'difference_pp':point,
            'ci95_low_pp':float(np.percentile(res,2.5)),
            'ci95_high_pp':float(np.percentile(res,97.5)),
            'n_groups':len(groups),'n_queries':len(j),'bootstrap_reps':len(res),
            'ci_scope':'conditional on this pilot fold and fixed learned lexicon; not an independent protected-test inference'}


def execute_fold(df,fold_indices,args,enc,out,fold):
    train_idx,ev_idx=fold_indices
    train=df.iloc[train_idx].copy();ev=df.iloc[ev_idx].copy()
    if set(train.overlap_group_id)&set(ev.overlap_group_id):raise AssertionError('Outer group overlap')
    fit,review=review_split(train,args.review_per_lang,args.review_seed+fold)
    if set(fit.overlap_group_id)&set(ev.overlap_group_id):raise AssertionError('Fit/eval group overlap')
    if set(review.overlap_group_id)&set(ev.overlap_group_id):raise AssertionError('Review/eval group overlap')
    split=pd.concat([fit.assign(role='alignment_fit'),review.assign(role='linguistic_review_selected'),ev.assign(role='retrieval_eval')])
    # All group members of selected review groups must remain excluded; mark them as excluded in manifest.
    excluded=train[~train.overlap_group_id.isin(fit.overlap_group_id) & ~train.pair_id.isin(review.pair_id)]
    if len(excluded):split=pd.concat([split,excluded.assign(role='linguistic_review_group_excluded')])
    split[['pair_id','overlap_group_id','language','role']].sort_values('pair_id').to_csv(out/'partition_manifest.csv',index=False)
    review[['pair_id','overlap_group_id','language','english','target']].sort_values(['language','pair_id']).to_csv(out/'linguistic_review_pairs.csv',index=False,encoding='utf-8-sig')
    blind=review[['pair_id','language','english','target']].copy()
    blind['en_tokens']=blind.english.map(lambda x:' | '.join(f'{i}:{w}' for i,w in enumerate(tokens(x,args.max_tokens))))
    blind['target_tokens']=blind.target.map(lambda x:' | '.join(f'{i}:{w}' for i,w in enumerate(tokens(x,args.max_tokens))))
    blind['reviewer_id']='';blind['sure_links']='';blind['possible_links']='';blind['linguistic_notes']=''
    blind.to_csv(out/'linguistic_review_BLIND_template.csv',index=False,encoding='utf-8-sig')
    model_summ=[];edge_tables=[];prediction_rows=[];tasks=[];queries=[]
    for lang in LANGS:
        langfit=fit[fit.language==lang]
        if len(langfit)<10:raise ValueError(f'{lang}: insufficient fit pairs in pilot')
        en,tgt,W,edges,stats=build_alignment_graph(langfit,cap=args.max_tokens,max_vocab=args.max_vocab,
            iters=args.ibm_iters,min_support=args.min_support,min_score=args.min_link_score,top_k=args.top_k)
        stats.update({'language':lang,'fold':fold,'outer_fit_pairs':len(langfit),
                      'outer_eval_pairs':len(ev[ev.language==lang]),
                      'review_pairs':len(review[review.language==lang])})
        model_summ.append(stats)
        edge_tables.extend(dict(x,language=lang) for x in edges)
        # Optional blinded review predictions NEVER merged into blank template.
        retained={(x['english_word'],x['target_word']):x['weight'] for x in edges}
        for r in review[review.language==lang].itertuples():
            sug=[]
            for i,sw in enumerate(tokens(r.english,args.max_tokens)):
                potential=[(j,retained[(sw,tw)]) for j,tw in enumerate(tokens(r.target,args.max_tokens))
                           if (sw,tw) in retained]
                if potential:
                    j,sc=max(potential,key=lambda z:(z[1],-z[0]));sug.append((i,j,sc))
            sugg=sug
            prediction_rows.append({'pair_id':r.pair_id,'language':lang,
                'suggested_links':' '.join(f'{i}-{j}' for i,j,_ in sugg),
                'suggested_score_mean':float(np.mean([s for _,_,s in sugg])) if sugg else 0.,
                'suggestion_type':'retained graph edge, uncalibrated training-only hypothesis; not gold'})
        rew=[]
        for k in range(args.rewire_replicates):
            wr,info=rewire_bipartite(W,args.rewire_seed+fold*1000+LANGS.index(lang)*100+k)
            rew.append((f'rewired_{k}',diffusion(wr,args.diffusion_topk)))
            stats['rewire_'+str(k)]=info
        matrices={'direct':normalize(W,norm='l1',axis=1).tocsr(),'graph3':diffusion(W,args.diffusion_topk),
                  **dict(rew)}
        for direction in ('en_to_target','target_to_en'):
            tt,qq=score_task(ev,lang,direction,W,en,tgt,matrices,enc,args.beta,args.max_tokens)
            for x in tt:x['fold']=fold
            for x in qq:x['fold']=fold
            tasks.extend(tt);queries.extend(qq)
    pd.DataFrame(model_summ).to_csv(out/'alignment_graph_diagnostics.csv',index=False)
    pd.DataFrame(edge_tables).to_csv(out/'estimated_alignment_edges.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(prediction_rows).to_csv(out/'linguistic_review_predictions_SEPARATE.csv',index=False,encoding='utf-8-sig')
    task=pd.DataFrame(tasks);query=pd.DataFrame(queries)
    task.to_csv(out/'task_metrics.csv',index=False)
    query.to_csv(out/'query_metrics.csv.gz',index=False,compression='gzip')
    return task,query,{'fit_pairs':len(fit),'review_selected':len(review),'review_excluded_group_mates':len(excluded),
                       'eval_pairs':len(ev),'fit_groups':fit.overlap_group_id.nunique(),
                       'review_groups':review.overlap_group_id.nunique(),
                       'eval_groups':ev.overlap_group_id.nunique()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',default='inputs/train.csv');p.add_argument('--baseline-dir',default='baseline_P3_05')
    p.add_argument('--output',default='outputs/p3_06_feasibility');p.add_argument('--cache-dir',default='outputs/p3_06_encoder_cache')
    p.add_argument('--p3-05-cache',default='',help='Optional existing P3_05 outputs/p3_05_e5_cache directory; content+model verified')
    p.add_argument('--backend',choices=['e5','hash'],default='e5');p.add_argument('--model',default='intfloat/multilingual-e5-base')
    p.add_argument('--device',default='cuda');p.add_argument('--encoder-batch',type=int,default=32);p.add_argument('--hash-dim',type=int,default=256)
    p.add_argument('--eval-folds',type=int,default=1,help='Pilot one of the same P3_05 GroupKFold folds; 1-3')
    p.add_argument('--max-pairs-per-language',type=int,default=0,help='Nonzero is smoke-only')
    p.add_argument('--max-vocab',type=int,default=2000);p.add_argument('--max-tokens',type=int,default=12)
    p.add_argument('--ibm-iters',type=int,default=5);p.add_argument('--min-support',type=int,default=2)
    p.add_argument('--min-link-score',type=float,default=.025);p.add_argument('--top-k',type=int,default=6)
    p.add_argument('--diffusion-topk',type=int,default=12);p.add_argument('--beta',type=float,default=.10)
    p.add_argument('--rewire-replicates',type=int,default=2);p.add_argument('--rewire-seed',type=int,default=8118)
    p.add_argument('--review-per-lang',type=int,default=30);p.add_argument('--review-seed',type=int,default=20261117)
    p.add_argument('--bootstrap',type=int,default=300)
    args=p.parse_args();start=time.monotonic();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if not 1<=args.eval_folds<=3:raise ValueError('eval-folds must be in 1..3')
    if not 1<=args.rewire_replicates<=5:raise ValueError('rewire-replicates must be in 1..5')
    if args.beta<0 or args.beta>1:raise ValueError('beta outside [0,1]')
    df=data_load(args.train,args.max_pairs_per_language)
    sh=digest(args.train)
    base=Path(args.baseline_dir)
    required=['FINAL_STATUS.json','P3_05_CONFIG.json','per_configuration_macro.csv','seed_level_effects.csv']
    if any(not (base/x).is_file() for x in required):raise ValueError('Frozen P3_05 baseline files missing')
    baseline={x:digest(base/x) for x in required}
    prior=json.loads((base/'FINAL_STATUS.json').read_text(encoding='utf-8'))
    conf=json.loads((base/'P3_05_CONFIG.json').read_text(encoding='utf-8'))
    assert prior['status']=='COMPLETED_EXPLORATORY_P3_05'
    expected_sha=conf['parameters']['input_sha256']
    if sh!=expected_sha:raise RuntimeError('P3_05 input SHA does not match P3_06; stop')
    spec={k:v for k,v in vars(args).items() if k not in ('train','output','cache_dir','p3_05_cache','device','encoder_batch')}
    spec['input_sha256']=sh;spec['baseline_sha256']=baseline
    spec['runner_sha256']=digest(__file__)
    spec['alignment_core_sha256']=digest(Path(__file__).with_name('alignment_core.py'))
    spec['annotation_evaluator_sha256']=digest(Path(__file__).with_name('evaluate_linguistic_review.py'))
    cfg_hash=signature(spec)
    config=out/'P3_06_CONFIG.json'
    if config.exists():
        if json.loads(config.read_text())['config_hash']!=cfg_hash:raise ValueError('Output already used by a different protocol; choose another --output')
    else:write_json(config,{'config_hash':cfg_hash,'parameters':spec,'baseline_reviewed':True})
    # P3_05 source metrics are reference-only. They are never combined in pilot statistical tests.
    write_json(out/'P3_05_FROZEN_EVIDENCE.json',{'baseline_file_hashes':baseline,
        'baseline_input_sha':expected_sha,'pilot_comparability':'Historical context only; pilot linguistic-review holdout reduces alignment fit and may change candidate protocol.'})
    log=[]
    try:
        enc=TextEncoder(df,args)
        folds=list(GroupKFold(n_splits=3).split(df,groups=df.overlap_group_id.astype(str)))
        for fold in range(args.eval_folds):
            path=out/f'outer_{fold:02d}';path.mkdir(exist_ok=True)
            done=path/'COMPLETED.json'
            expected=['task_metrics.csv','query_metrics.csv.gz','alignment_graph_diagnostics.csv','estimated_alignment_edges.csv',
                      'linguistic_review_BLIND_template.csv','linguistic_review_predictions_SEPARATE.csv','partition_manifest.csv']
            if done.exists():
                record=json.loads(done.read_text())
                if record.get('config_hash')!=cfg_hash or any(not (path/f).is_file() for f in expected):
                    raise RuntimeError('Existing completion marker does not match files or experiment hash')
                hashes={f:digest(path/f) for f in expected}
                if hashes!=record.get('sha256'):raise RuntimeError('Historical completed pilot artifacts modified; no silent reuse')
                print('RESUME P3_06 outer fold',fold,flush=True)
                task=pd.read_csv(path/'task_metrics.csv');query=pd.read_csv(path/'query_metrics.csv.gz')
            else:
                print('RUN P3_06 outer fold',fold,flush=True)
                task,query,split_stats=execute_fold(df,folds[fold],args,enc,path,fold)
                write_json(done,{'status':'COMPLETED_COMPUTATIONAL_PILOT','config_hash':cfg_hash,
                    'fold':fold,'split_stats':split_stats,'sha256':{f:digest(path/f) for f in expected}})
            metrics=task.groupby('method',as_index=False).success1.mean().sort_values('success1',ascending=False)
            metrics['fold']=fold;metrics.to_csv(path/'macro_success1.csv',index=False)
            pairs=[('e5_plus_graph3','e5_plus_direct'),('e5_plus_graph3','frozen_e5'),
                   ] + [('e5_plus_graph3',f'e5_plus_rewired_{i}') for i in range(args.rewire_replicates)]
            rows=[paired_bootstrap(query,a,b,args.bootstrap,20261117+fold*100+i) for i,(a,b) in enumerate(pairs)]
            pd.DataFrame(rows).to_csv(path/'paired_group_bootstrap.csv',index=False)
            log.append({'fold':fold,'status':'COMPLETE','eval_queries':int(len(query)/len(query.method.unique())),
                        'macro_success1':dict(zip(metrics.method,metrics.success1))})
            pd.DataFrame([{'fold':x['fold'],'status':x['status'],'eval_queries':x['eval_queries']} for x in log]).to_csv(out/'RUN_REGISTER.csv',index=False)
        write_json(out/'FINAL_STATUS.json',{'status':'COMPLETED_COMPUTATIONAL_FEASIBILITY_AWAITING_HUMAN_REVIEW',
            'backend':args.backend,'software_smoke_only':bool(args.backend=='hash' or args.max_pairs_per_language),
            'completed_outer_folds':len(log),'expected_outer_folds':args.eval_folds,'results':log,
            'baseline_immutable':True,'linguistic_review_completed':False,
            'publication_claims_allowed':False,'elapsed_seconds':time.monotonic()-start,
            'limitations':['Automated IBM1 hypotheses are not gold alignments',
                 'Pilot performs fixed-weight graph diffusion, not a trainable GNN',
                 'No protected evaluation; one fold by default',
                 'No human language review until separate annotations collected',
                 'Uncalibrated edge confidence; no superiority claims without held-out validation',
                 'Bootstrap conditional on pilot partition; multiple comparisons exploratory']})
        print('P3_06 computational pilot complete. Human alignment review is still required.',flush=True)
    except Exception as exc:
        write_json(out/'FINAL_STATUS.json',{'status':'FAILED_OR_INTERRUPTED','error':str(exc),
            'traceback':traceback.format_exc(),'completed_folds':len(log),
            'instruction':'Rerun identical configuration; completed fold hashes are verified.'})
        raise

if __name__=='__main__':main()

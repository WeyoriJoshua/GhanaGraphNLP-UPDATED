"""P4_02 evidence-only export derived from P2_06 development attribution experiment; not a protected test.
All model/feature fitting and weight selection is inside grouped training folds.
Read-only inputs. One command produces strict integrity, inference, controls, and stats.
"""
import argparse, hashlib, json, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from p2_04_reference import Encoder, fold_labels, build_graph, graph_score_matrix, Monitor, checksum, stablehash
from p2_05_reference import rewire_translation, normalized_scores, group_paired_bootstrap
from alignment_core import build_alignment_graph, lexical_cosine
from sklearn.preprocessing import normalize as sparse_normalize

SEED=20261111
DIRECTIONS=('en_to_local','local_to_en')
METHODS=('text','graph','rewired_mean','permuted','lexical','graph_lexical','aligned_direct','aligned_direct_char')

def rank_metrics(score, positive, k=10):
    # Deterministic tie handling: candidate IDs are lexical order and argmax first.
    order=np.argsort(-score,kind='stable')
    correct=np.isin(order,positive)
    idx=int(np.flatnonzero(correct)[0])
    return int(idx==0),float(1/(idx+1)),int(correct[:k].any())

def fit_lexical(tr,direction):
    # Entire lexical vocabulary and IDF estimated from OUTER or INNER train ONLY.
    source=tr.english.astype(str).tolist() if direction=='en_to_local' else tr.target.astype(str).tolist()
    target=tr.target.astype(str).tolist() if direction=='en_to_local' else tr.english.astype(str).tolist()
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False,dtype=np.float32)
    vec.fit(source+target)
    return vec

def task_scores(tr,ev,enc,lang,direction,rewires,seed,chunk):
    if len(tr)<3 or len(ev)<3:return
    graph=build_graph(tr)
    # Same language-pair outer/inner training records as the original graph.
    # An independent, non-graph bilingual lexical operator; no label or eval pair is fitted.
    en_vocab,tgt_vocab,W,links,align_diag=build_alignment_graph(
        tr,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=0.025,top_k=6)
    if direction=='en_to_local':
        q_vocab,c_vocab=en_vocab,tgt_vocab
        lexical_W=sparse_normalize(W,norm='l1',axis=1)
    else:
        q_vocab,c_vocab=tgt_vocab,en_vocab
        lexical_W=sparse_normalize(W.T.tocsr(),norm='l1',axis=1)
    gs=[];diags=[]
    for r in range(rewires):
        re,diag=rewire_translation(graph,seed+1009*r)
        gs.append(re);diags.append({'language':lang,'direction':direction,'replicate':r,'seed':seed+1009*r,**diag})
    vec=fit_lexical(tr,direction)
    qs=ev.english if direction=='en_to_local' else ev.target
    cs=ev.target if direction=='en_to_local' else ev.english
    qtexts=sorted(set(qs.astype(str)));ctexts=sorted(set(cs.astype(str)))
    ci={v:i for i,v in enumerate(ctexts)};positives={};groups={}
    for row in ev.itertuples(index=False):
        q=str(row.english if direction=='en_to_local' else row.target)
        c=str(row.target if direction=='en_to_local' else row.english)
        positives.setdefault(q,set()).add(ci[c]);groups.setdefault(q,set()).add(str(row.overlap_group_id))
    ce=enc.encode(ctexts,'passage');qe=enc.encode(qtexts,'query')
    c_lex=vec.transform(ctexts)
    for start in range(0,len(qtexts),chunk):
        end=min(start+chunk,len(qtexts));batch=qtexts[start:end]
        E=qe[start:end]@ce.T
        G=normalized_scores(graph_score_matrix(graph,batch,ctexts,direction))
        RW=np.stack([normalized_scores(graph_score_matrix(g,batch,ctexts,direction)) for g in gs],axis=0)
        Lex=normalized_scores((vec.transform(batch)@c_lex.T).toarray().astype(np.float32))
        Direct=normalized_scores(lexical_cosine(batch,ctexts,q_vocab,c_vocab,lexical_W,cap=12))
        Perm=np.zeros_like(G)
        for j,q in enumerate(batch):
            s=int(stablehash(f'P2_06:perm:{seed}:{lang}:{direction}:{q}')[:15],16)
            Perm[j]=G[j,np.random.default_rng(s).permutation(len(ctexts))]
        for j,q in enumerate(batch):
            key={'language':lang,'direction':direction,'query_key':stablehash(q),
                 'group_key':'|'.join(sorted(groups[q])),'candidate_count':len(ctexts)}
            # Return one compact query row + float score vectors, no labels in tunable features.
            yield key, E[j],G[j],RW[:,j,:],Perm[j],Lex[j],Direct[j],sorted(positives[q]),diags if start==0 and j==0 else None,ctexts

def configs(ag,al):
    vals={'text':[(0.,0.)], 'graph':[(a,0.) for a in ag],
          'rewired_mean':[(a,0.) for a in ag],
          'permuted':[(a,0.) for a in ag],
          'lexical':[(0.,b) for b in al],
          'graph_lexical':[(a,b) for a in ag for b in al],
          'aligned_direct':[(a,0.) for a in ag],
          'aligned_direct_char':[(a,b) for a in ag for b in al]}
    return vals

def accumulate(tr,ev,enc,langs,configs_by,rewires,seed,chunk,mode,choice=None):
    # Within-fold aggregate tuning over language-direction tasks, NOT pooled query macro.
    scores={m:{} for m in METHODS}; counts={}; output=[];rewire_log=[]
    for lang in langs:
        for direction in DIRECTIONS:
            task=f'{lang}|{direction}';counts[task]=0
            s=seed+int(stablehash(lang+'|'+direction)[:6],16)
            for row in task_scores(tr[tr.language==lang],ev[ev.language==lang],enc,lang,direction,rewires,s,chunk):
                key,E,G,R,Perm,Lex,Direct,pos,diagnostics,candidates=row
                if diagnostics is not None:rewire_log.extend(diagnostics)
                counts[task]+=1
                A={'text': E, 'graph': G,'rewired_mean':R.mean(axis=0),
                   'permuted':Perm,'lexical':Lex,'aligned_direct':Direct}
                if mode=='tune':
                    for m in METHODS:
                        for alpha,beta in configs_by[m]:
                            if m=='text':scr=E
                            elif m=='graph_lexical':scr=E+alpha*G+beta*Lex
                            elif m=='aligned_direct_char':scr=E+alpha*Direct+beta*Lex
                            elif m=='aligned_direct':scr=E+alpha*Direct
                            elif m=='lexical':scr=E+beta*Lex
                            else:scr=E+alpha*A[m]
                            v=rank_metrics(scr,pos)[0]
                            z=scores[m].setdefault((task,alpha,beta),[0,0]);z[0]+=v;z[1]+=1
                else:
                    p={'outer_fold':choice['_fold'],**key}
                    for m in METHODS:
                        alpha,beta=choice[m]
                        if m=='text':scr=E
                        elif m=='graph_lexical':scr=E+alpha*G+beta*Lex
                        elif m=='aligned_direct_char':scr=E+alpha*Direct+beta*Lex
                        elif m=='aligned_direct':scr=E+alpha*Direct
                        elif m=='lexical':scr=E+beta*Lex
                        else:scr=E+alpha*A[m]
                        if not np.isfinite(scr).all():
                            raise FloatingPointError(f'Non-finite scores in {m}, {lang}/{direction}, query={key["query_key"]}')
                        s1,mrr,rec=rank_metrics(scr,pos)
                        p[m+'_success']=s1;p[m+'_mrr']=mrr;p[m+'_recall10']=rec
                        # Rank with the same stable tie handling as rank_metrics.
                        ranked=np.argsort(-scr,kind='stable')
                        first=int(ranked[0]);second=int(ranked[1]) if len(ranked)>1 else None
                        p[m+'_top1_score']=float(scr[first])
                        p[m+'_top2_score']=float(scr[second]) if second is not None else np.nan
                        p[m+'_margin']=float(scr[first]-scr[second]) if second is not None else np.nan
                        p[m+'_predicted_candidate_key']=stablehash(str(candidates[first]))
                        p[m+'_top1_tied']=int(second is not None and scr[first]==scr[second])
                        p[m+'_valid_margin']=int(second is not None)
                        p[m+'_selected_graph_alpha']=float(alpha)
                        p[m+'_selected_lexical_beta']=float(beta)
                    # Individual REWIRED replica controls at shared inner-selected alpha.
                    ar=choice['rewired_mean'][0]
                    for r in range(rewires):
                        s1,mrr,rec=rank_metrics(E+ar*R[r],pos)
                        p[f'rewired_{r:02d}_success']=s1;p[f'rewired_{r:02d}_mrr']=mrr;p[f'rewired_{r:02d}_recall10']=rec
                    p['graph_corrects_e5']=int(p['graph_success']==1 and p['text_success']==0)
                    p['graph_harms_e5']=int(p['graph_success']==0 and p['text_success']==1)
                    p['lexical_corrects_e5']=int(p['lexical_success']==1 and p['text_success']==0)
                    p['lexical_harms_e5']=int(p['lexical_success']==0 and p['text_success']==1)
                    output.append(p)
    return scores,counts,output,rewire_log

def select_params(all_scores,config_by,langs):
    picks={};rows=[];tasks=[f'{la}|{d}' for la in langs for d in DIRECTIONS]
    for m in METHODS:
        options=[]
        for alpha,beta in config_by[m]:
            avgs=[]
            for task in tasks:
                good,n=all_scores[m].get((task,alpha,beta),(0,0))
                if n:avgs.append(good/n)
            if len(avgs)!=len(tasks):raise ValueError(f'Missing inner task {m} alpha={alpha} beta={beta} ({len(avgs)}/{len(tasks)})')
            score=float(np.mean(avgs));options.append((score,alpha,beta))
            rows.append({'method':m,'graph_alpha':alpha,'lexical_beta':beta,'inner_macro_success1':score})
        # Tie breaker: prefer lower total weight; no use of outer labels.
        best=sorted(options,key=lambda v:(-v[0],v[1]+v[2],v[1],v[2]))[0]
        picks[m]=(float(best[1]),float(best[2]))
    return picks,rows

def run(args):
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    state={'status':'STARTED','backend':args.backend,'requested_model':args.model,'config':vars(args),
           'scientific_scope':'EXPLORATORY DEVELOPMENT; NOT INDEPENDENT TEST'}
    statusfile=root/'RUN_STATUS.json';statusfile.write_text(json.dumps(state,indent=2))
    mon=Monitor(root);start=time.time()
    try:
        df=pd.read_csv(args.train,keep_default_na=False,encoding='utf-8-sig',dtype={'overlap_group_id':str})
        need={'pair_id','language','english','target','overlap_group_id','partition'}
        if not need.issubset(df):raise ValueError(f'Missing columns: {need-set(df)}')
        if not (df.partition=='train').all():raise ValueError('TRAIN partition only; do not use validation/test here')
        if df.pair_id.duplicated().any():raise ValueError('Duplicate pair IDs')
        if not df[['english','target','overlap_group_id']].astype(str).apply(lambda x:x.str.strip().ne('').all()).all():raise ValueError('Blank text/group identifiers')
        if args.languages:df=df[df.language.isin(args.languages.split(','))].copy()
        if args.max_pairs_per_language:df=df.sort_values('pair_id').groupby('language',group_keys=False).head(args.max_pairs_per_language).copy()
        langs=sorted(df.language.unique())
        if len(langs)==0:raise ValueError('No languages selected')
        alphas=sorted(set(float(v) for v in args.graph_alphas.split(',')))
        betas=sorted(set(float(v) for v in args.lexical_betas.split(',')))
        if alphas[0]!=0 or betas[0]!=0 or min(alphas+betas)<0 or max(alphas+betas)>0.2:raise ValueError('Grids must include 0 and stay in [0,0.2]')
        cfg=configs(alphas,betas)
        if args.backend=='hash-smoke' and not args.max_pairs_per_language:raise ValueError('Smoke mode requires --max-pairs-per-language')
        pre={'input_sha256':checksum(args.train),'pairs':len(df),'global_groups':int(df.overlap_group_id.nunique()),
             'languages':langs,'graph_alphas':alphas,'lexical_betas':betas,'inductive_lexical':True,'same_supervision_non_graph_bilingual_control':True,
             'fold_specific_graph':True,'candidate_test_used':False,'backend':args.backend}
        (root/'PREFLIGHT.json').write_text(json.dumps(pre,indent=2))
        # Independent recheck of the P2_05 outcomes, without treating them as new P2_06 evidence.
        if args.previous and Path(args.previous).exists():
            old=pd.read_csv(args.previous)
            expected={'language','direction','query_key','group_key','text_success','original_success','lexical_success'}
            if not expected.issubset(old):raise ValueError(f'P2_05 audit missing columns: {expected-set(old)}')
            if old.duplicated(['language','direction','query_key']).any():raise ValueError('P2_05 contains duplicate task/query keys')
            if old[list(expected & set(old))].isna().any().any():raise ValueError('P2_05 key fields contain missing values')
            check={'status':'READ_ONLY_RECHECK','rows':len(old),'groups':old.group_key.nunique(),
                   'tasks':old.groupby(['language','direction']).ngroups,
                   'sha256':checksum(args.previous),
                   'macro_success1':old.groupby(['language','direction'])[['text_success','original_success','lexical_success']].mean().mean().to_dict(),
                   'scope':'Previously executed P2_05; not a fresh E5 run'}
            (root/'PREVIOUS_P2_05_AUDIT.json').write_text(json.dumps(check,indent=2))
            state['previous_audit']=check
        with mon.step('load_encoder'):enc=Encoder(args,root)
        outer=fold_labels(df,args.outer_folds,'outer')
        total=[];folds=[];tunes=[];rewire=[]
        for f in range(args.outer_folds):
            tr=df[outer!=f].copy();ev=df[outer==f].copy()
            if set(tr.overlap_group_id)&set(ev.overlap_group_id):raise AssertionError('Outer group overlap')
            inner=fold_labels(tr,args.inner_folds,f'inner-{f}')
            summ={m:{} for m in METHODS};innum=0
            with mon.step('inner_fold_tuning',outer_fold=f):
                for k in range(args.inner_folds):
                    it=tr[inner!=k];iv=tr[inner==k]
                    if set(it.overlap_group_id)&set(iv.overlap_group_id):raise AssertionError('Inner group overlap')
                    metrics,counts,unused,log=accumulate(it,iv,enc,langs,cfg,args.rewires,SEED+f*100000+k*10000,args.chunk_size,'tune')
                    innum+=sum(counts.values());rewire.extend([{'scope':'inner','outer_fold':f,'inner_fold':k,**x} for x in log])
                    for m in METHODS:
                        for key,(hits,n) in metrics[m].items():
                            z=summ[m].setdefault(key,[0,0]);z[0]+=hits;z[1]+=n
                selected,options=select_params(summ,cfg,langs)
                tunes.extend([{'outer_fold':f,**row,'selected':int((row['graph_alpha'],row['lexical_beta'])==selected[row['method']])} for row in options])
            with mon.step('outer_evaluation',outer_fold=f):
                _,counts,preds,log=accumulate(tr,ev,enc,langs,cfg,args.rewires,SEED+f*100000, args.chunk_size,'evaluate',{**selected,'_fold':f})
                if not preds:raise RuntimeError('No outer predictions')
                total.extend(preds);rewire.extend([{'scope':'outer','outer_fold':f,'inner_fold':-1,**x} for x in log])
            folds.append({'fold':f,'train_pairs':len(tr),'eval_pairs':len(ev),'inner_queries':innum,'outer_queries':len(preds),
                          'train_groups':tr.overlap_group_id.nunique(),'eval_groups':ev.overlap_group_id.nunique(),
                          'shared_outer_groups':0,**{f'{m}_alpha':selected[m][0] for m in METHODS},
                          **{f'{m}_beta':selected[m][1] for m in METHODS}})
            pd.DataFrame(folds).to_csv(root/'fold_integrity.csv',index=False)
            print(f'outer {f+1}/{args.outer_folds}: {len(preds)} queries, selected graph={selected["graph"]}, lexical={selected["lexical"]}, hybrid={selected["graph_lexical"]}',flush=True)
        result=pd.DataFrame(total)
        keys=['language','direction','query_key']
        if result.duplicated(keys).any():raise AssertionError('Repeated query identifiers across outer folds')
        result.to_csv(root/'query_metrics.csv',index=False)
        # Dedicated Paper 4 query-method evidence. Identifiers and scores are
        # exported only from outer-fold predictions; no test data is inspected.
        shared=['outer_fold','language','direction','query_key','group_key','candidate_count']
        evidence=[]
        for method in METHODS:
            cols={
                'top1_score':method+'_top1_score',
                'top2_score':method+'_top2_score',
                'margin':method+'_margin',
                'predicted_candidate_key':method+'_predicted_candidate_key',
                'top1_tied':method+'_top1_tied',
                'valid_margin':method+'_valid_margin',
                'selected_graph_alpha':method+'_selected_graph_alpha',
                'selected_lexical_beta':method+'_selected_lexical_beta',
                'success_at_1':method+'_success',
                'mrr':method+'_mrr',
                'recall_at_10':method+'_recall10',
            }
            frame=result[shared+list(cols.values())].rename(columns={v:k for k,v in cols.items()}).copy()
            frame.insert(0,'method',method)
            evidence.append(frame)
        evidence=pd.concat(evidence,ignore_index=True)
        if evidence.duplicated(['method','language','direction','query_key']).any():
            raise AssertionError('Duplicate query-method evidence rows')
        if (evidence.margin.dropna() < -1e-7).any():
            raise AssertionError('Negative top-1/top-2 margin')
        if not np.isfinite(evidence.top1_score.to_numpy(dtype=float)).all():
            raise FloatingPointError('Non-finite top-1 scores')
        if int((evidence.candidate_count >= 2).sum()) != int(evidence.valid_margin.sum()):
            raise AssertionError('Inconsistent margin validity')
        evidence.to_csv(root/'P4_02_confidence_evidence.csv',index=False)
        integrity={'scope':'GROUPED DEVELOPMENT OOF; NOT INDEPENDENT TEST',
                   'backend':args.backend,'input_sha256':pre['input_sha256'],
                   'queries':int(len(result)),'methods':list(METHODS),
                   'evidence_rows':int(len(evidence)),'task_count':int(result.groupby(['language','direction']).ngroups),
                   'unique_query_method_keys':int(evidence[['method','language','direction','query_key']].drop_duplicates().shape[0]),
                   'n_missing_top2':int(evidence.top2_score.isna().sum()),
                   'n_top1_ties':int(evidence.top1_tied.sum()),
                   'confidence_type':'raw within-pool score and top-1/top-2 margin, NOT calibrated probability',
                   'candidate_pool':'outer-evaluation-fold task-specific candidate set',
                   'original_artifacts_modified':False}
        (root/'P4_02_INTEGRITY.json').write_text(json.dumps(integrity,indent=2))
        pd.DataFrame(tunes).to_csv(root/'inner_weight_selection.csv',index=False)
        rw=pd.DataFrame(rewire);rw.to_csv(root/'rewiring_integrity.csv',index=False)
        if not rw.empty and not rw.degrees_preserved.astype(bool).all():raise AssertionError('Degree preservation failed')
        outcomes=[x for x in result.columns if x.endswith(('_success','_mrr','_recall10'))]
        task=result.groupby(['language','direction'],sort=True)[outcomes].mean().reset_index()
        task.to_csv(root/'task_metrics.csv',index=False)
        task.groupby('language').mean(numeric_only=True).reset_index().to_csv(root/'language_summary.csv',index=False)
        comparisons=[('graph_success','text_success'),('graph_success','rewired_mean_success'),
                     ('graph_success','permuted_success'),('graph_success','lexical_success'),
                     ('graph_lexical_success','lexical_success'),('graph_lexical_success','graph_success'),
                     ('aligned_direct_success','graph_success'),
                     ('aligned_direct_char_success','graph_lexical_success'),
                     ('aligned_direct_char_success','lexical_success'),
                     ('lexical_success','text_success'),('graph_mrr','text_mrr'),('graph_lexical_mrr','lexical_mrr')]
        for r in range(args.rewires):comparisons.append(('graph_success',f'rewired_{r:02d}_success'))
        paired=group_paired_bootstrap(result,comparisons,args.bootstrap,SEED)
        # Multiplicity correction for descriptive p-like bootstrap tails; not a protected test.
        raw=paired.bootstrap_directional_tail_descriptive.to_numpy(float)
        order=np.argsort(raw);adj=np.zeros(len(raw));hold=0
        for rank,j in enumerate(order):
            hold=max(hold,min(1.,raw[j]*(len(raw)-rank)));adj[j]=hold
        paired['holm_adjusted_descriptive_tail']=adj
        paired.to_csv(root/'paired_bootstrap.csv',index=False)
        macro={m:float(task[m].mean()) for m in outcomes}
        status='SMOKE_TEST_NOT_E5' if args.backend!='e5' or args.max_pairs_per_language else 'COMPLETED_EXPLORATORY_E5'
        state.update(status=status,preflight=pre,query_count=len(result),task_count=len(task),folds=folds,macro=macro,
                     elapsed_seconds=round(time.time()-start,2),encoder_cache=len(enc.cache),
                     limitations=['Development experiment, not an untouched confirmatory test',
                     'Model architecture and feature choices informed by previous exploratory findings',
                     'Rewiring replicas are finite randomized controls, not a claim of Markov mixing',
                     'Publisher-observed relevance has not been independently linguistically validated',
                     'Lexical model is fitted on training texts only; candidate pools are fold-specific',
                     'Results for E5 cannot be inferred from a hash-mode smoke test',
                     'Aligned direct operator is IBM1-style lexical alignment learned on the same fold training pairs, not human-validated links'])
        (root/'FINAL_DEVELOPMENT_REPORT.md').write_text('# P2_06 final development experiment\n\n'+
            f'**Status:** {status}. **Queries:** {len(result):,}. **Tasks:** {len(task)}. **Groups:** {result.group_key.nunique():,}.\n\n'+
            '## Macro Success@1\n\n'+''.join(f'- {m}: {100*macro[m+"_success"]:.4f}%\n' for m in METHODS)+
            '\n## Interpretation limits\n\nThis is a grouped training-derived exploratory development result, not a new protected test. The inductive lexical vectorizer is fitted only on fold training text. Graph rewiring is applied only to copies of fold training translation edges.\n')
        return state
    except Exception as ex:
        state.update(status='FAILED',error=str(ex),traceback=traceback.format_exc());raise
    finally:
        mon.save();statusfile.write_text(json.dumps(state,indent=2,default=str))

def main():
    p=argparse.ArgumentParser(description='Paper 4 GhaTrust: out-of-fold confidence evidence export from matched P2 runner')
    p.add_argument('--train',default='inputs/train.csv');p.add_argument('--output',default='outputs/full')
    p.add_argument('--previous',default='inputs/previous_p2_05_query_metrics.csv')
    p.add_argument('--backend',choices=['e5','hash-smoke'],default='e5');p.add_argument('--model',default='intfloat/multilingual-e5-base')
    p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--chunk-size',type=int,default=48)
    p.add_argument('--outer-folds',type=int,default=3);p.add_argument('--inner-folds',type=int,default=2)
    p.add_argument('--graph-alphas',default='0,0.003,0.01,0.03,0.06');p.add_argument('--lexical-betas',default='0,0.003,0.01,0.03,0.06')
    p.add_argument('--rewires',type=int,default=5);p.add_argument('--bootstrap',type=int,default=1500)
    p.add_argument('--languages',default='');p.add_argument('--max-pairs-per-language',type=int,default=0)
    a=p.parse_args()
    if a.outer_folds<2 or a.inner_folds<2 or a.rewires<1 or a.bootstrap<20:raise SystemExit('Invalid fold, rewire or bootstrap settings')
    state=run(a)
    print(json.dumps({'status':state['status'],'queries':state['query_count'],'macro_success1':{m:state['macro'][m+'_success'] for m in METHODS}},indent=2))

if __name__=='__main__':main()

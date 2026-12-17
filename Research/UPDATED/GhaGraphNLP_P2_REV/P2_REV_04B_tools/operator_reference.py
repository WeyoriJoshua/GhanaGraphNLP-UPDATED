"""P2-01 stricter matched-W operator comparison; development only."""
import argparse, json, sys, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd

GRID=(0.,.003,.01,.03,.06)
METHODS={'E':(None,False),'EC':(None,True),'EG':('G',False),'EGC':('G',True),'ED':('D',False),'EDC':('D',True),'EW':('Wdiff',False),'EWC':('Wdiff',True),'EU':('U',False),'EUC':('U',True),'EV':('V',False),'EVC':('V',True)}
CONTRASTS=[('EW','ED'),('EWC','EDC'),('EW_FIX','ED'),('EWC_FIX','EDC'),('ED','EG'),('EDC','EGC'),('EU','ED'),('EUC','EDC'),('EU_FIX','ED'),('EUC_FIX','EDC'),('EV_FIX','EU_FIX'),('EVC_FIX','EUC_FIX'),('EW_FIX','EV_FIX'),('EWC_FIX','EVC_FIX')]
KEYS=['outer_fold','language','direction','query_key']
def grid(m):
    s,c=METHODS[m];return [(a,b) for a in (GRID if s else (0.,)) for b in (GRID if c else (0.,))]
def score(z,m,a,b):
    s,c=METHODS[m]; v=z['E'].copy()
    if s:v+=a*z[s]
    if c:v+=b*z['C']
    return v

def outcomes(s,pp):
    # Stable lexical candidate ordering: first maximum wins, and MRR is first relevant rank.
    ranks=[]
    for row,p in zip(s,pp):
        best=max(row[i] for i in p); i=min(i for i in p if row[i]==best)
        ranks.append(1+np.count_nonzero(row>best)+np.count_nonzero(row[:i]==best))
    r=np.asarray(ranks);return np.column_stack((r==1,1/r,r<=10))

def boot(pred,contrasts,reps,seed):
    # Global group cluster resampling, same draws across tasks and contrasts.
    tasks=sorted(set(zip(pred.language,pred.direction))); groups=sorted(pred.group_key.unique()); gi={g:i for i,g in enumerate(groups)}; ti={t:i for i,t in enumerate(tasks)}
    g=pred.group_key.map(gi).to_numpy(); t=np.array([ti[x] for x in zip(pred.language,pred.direction)]); count=np.zeros((len(groups),len(tasks)));np.add.at(count,(g,t),1)
    ds=np.stack([pred[a+'_success'].to_numpy()-pred[b+'_success'].to_numpy() for a,b in contrasts],axis=1)
    num=np.zeros((len(groups),len(tasks),len(contrasts)));np.add.at(num,(g,t),ds)
    rng=np.random.default_rng(seed); samples=[]
    for start in range(0,reps,32):
        w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=min(32,reps-start)); den=w@count; valid=(den>0).all(1)
        n=(w@num.reshape(len(groups),-1)).reshape(len(w),len(tasks),len(contrasts)); samples.extend((n[valid]/den[valid,:,None]).mean(axis=1))
    samples=np.asarray(samples); assert len(samples)>0
    rows=[]
    for j,(a,b) in enumerate(contrasts):
        x=pred[a+'_success'].to_numpy();y=pred[b+'_success'].to_numpy();d=ds[:,j]; corr=(x==1)&(y==0);harm=(x==0)&(y==1)
        def macro(v):return float(np.array([v[t==k].mean() for k in range(len(tasks))]).mean())
        rows.append(dict(contrast=f'{a}-{b}',delta_pp=100*macro(d),ci95_low_pp=100*float(np.quantile(samples[:,j],.025)),ci95_high_pp=100*float(np.quantile(samples[:,j],.975)),corrections=int(corr.sum()),regressions=int(harm.sum()),ties=int((x==y).sum()),macro_correction_pct=100*macro(corr),macro_regression_pct=100*macro(harm),bootstrap_valid=len(samples)))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('cache',type=Path);p.add_argument('--replay',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--matched',type=Path,required=True);p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--allow-smoke',action='store_true');p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args(); assert a.bootstrap>=100
    sys.path.insert(0,str(a.engine.resolve()));import score_engine as e
    from alignment_core import build_alignment_graph, row_topk, lexical_cosine, diffusion
    from sklearn.preprocessing import normalize
    cfg=e.load_json(a.cache/'CONFIG.json');status=e.load_json(a.cache/'RUN_STATUS.json');replay=e.load_json(a.replay);smoke=cfg['backend']=='hash-smoke';e.require(not smoke or a.allow_smoke,'Smoke requires --allow-smoke')
    e.require(smoke or (cfg['backend']=='e5' and cfg['revision']=='d128750597153bb5987e10b1c3493a34e5a4502a' and replay['historical_comparison']['exact_output_reproduction_within_1e-12']),'Full pinned E5 replay required')
    e.require(replay['cache_status_sha256']==e.digest(a.cache/'RUN_STATUS.json') and replay['cache_config_sha256']==e.digest(a.cache/'CONFIG.json')==status['config_sha256'],'Replay/cache provenance mismatch')
    e.require(cfg['engine_sha256']==e.digest(a.engine/'score_engine.py') and cfg['sources']==e.SOURCES and cfg['train_sha256']==e.TRAIN and cfg['archive_sha256']==e.ARCHIVE,'Engine or source provenance mismatch'); df=e.load_data(a.archive)
    if smoke:
        gs=set()
        for _,d in df.groupby('language'):gs.update(sorted(d.overlap_group_id.unique(),key=e.stablehash)[:cfg['smoke_groups_per_language']])
        df=df[df.overlap_group_id.isin(gs)].copy()
    e.require(len(df)==cfg['pairs'] and df.overlap_group_id.nunique()==cfg['groups'],'Population mismatch')
    matched=e.load_json(a.matched);e.require(matched['cache_status_sha256']==e.digest(a.cache/'RUN_STATUS.json') and matched['replay_sha256']==e.digest(a.replay) and matched['historical_anchor_weight_agreement'],'Matched-W provenance mismatch')
    out=a.output;out.mkdir(parents=True,exist_ok=True); e.require(not (out/'OPERATOR_STATUS.json').exists(),'Completed output exists; choose a new directory')
    picks={}; tuning=[];frames=[];checked=0;chunks=0; diagnostics=[]; max_anchor={"D":0.,"Wdiff":0.}
    for f,k,tr,ev in e.split_iter(df):
        e.check_split(tr,ev)
        if k==0:totals={m:{} for m in METHODS}
        if k==-1:
            chosen={}
            for m in METHODS:
                opts=[]
                for alpha,beta in grid(m):
                    rows=[v for (t,x,y),v in totals[m].items() if (x,y)==(alpha,beta)];e.require(len(rows)==10,'Missing inner task'); val=float(np.mean([good/n for good,n in rows]));opts.append((val,alpha,beta));tuning.append(dict(outer_fold=f,method=m,alpha=alpha,beta=beta,inner_macro_success=val))
                _,aa,bb=min(opts,key=lambda v:(-v[0],v[1]+v[2],v[1],v[2]));chosen[m]=(aa,bb)
            picks[str(f)]={m:list(v) for m,v in chosen.items()};
        for lang in sorted(df.language.unique()):
            fit=tr[tr.language==lang];en,tgt,W,_,_=build_alignment_graph(fit,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=.025,top_k=6)
            for direction in e.DIRECTIONS:
                qv,cv,w=(en,tgt,W) if direction=='en_to_local' else (tgt,en,W.T.tocsr())
                T=normalize(w,norm='l1',axis=1).tocsr(); left=T@T.T; U=normalize(left@T,norm='l1',axis=1).tocsr(); pruned=row_topk(row_topk(left,12)@T,12); V=normalize(pruned,norm='l1',axis=1).tocsr(); H=diffusion(w,k=12)
                for op in (T,U,V):
                    sums=np.asarray(op.sum(1)).ravel(); e.require(np.isfinite(op.data).all() and (op.data>=0).all() and np.allclose(sums[sums>0],1,atol=1e-6),'L1 operator invariant')
                e.require(U.shape==V.shape==H.shape==T.shape,'Operator shape mismatch')
                name=f'outer{f}_'+('eval' if k==-1 else f'inner{k}')+f'_{lang}_{direction}';folder=a.cache/name;rec=e.load_json(folder/'COMPLETE.json');inv=e.load_json(folder/'inventory.json');fit=tr[tr.language==lang];qs,cs,groups,pos=e.inventory(ev[ev.language==lang],direction)
                expected={'query_sha256':[e.stablehash(x) for x in qs],'candidate_sha256':[e.stablehash(x) for x in cs],'group_ids':groups,'positive_indices':pos,'fit_pair_ids_sha256':e.stablehash(json.dumps(sorted(fit.pair_id.tolist())))}
                e.require(inv==expected and e.digest(folder/'inventory.json')==rec['inventory_sha256'] and e.digest(folder/'COMPLETE.json')==status['tasks_detail'][name]['receipt_sha256'],'Inventory/receipt mismatch '+name);checked+=1; t=(lang,direction);end=0
                diag=dict(task=name,fit_pairs=len(fit),direct_nnz=int(T.nnz),unpruned_nnz=int(U.nnz),pruned_nnz=int(V.nnz),historical_nnz=int(H.nnz),D_max_error=0.,Wdiff_max_error=0.)
                for fn,h in sorted(rec['chunks'].items()):
                    lo,hi=map(int,fn.removesuffix('.npz').split('_')[1:]);e.require(lo==end and lo<hi<=len(qs) and e.digest(folder/fn)==h,'Chunk integrity');end=hi;chunks+=1;pp=pos[lo:hi]
                    with np.load(folder/fn,allow_pickle=False) as z:arr={n:z[n] for n in ('E','G','C','D','Wdiff')}
                    for key,op in [('D',T),('Wdiff',H),('U',U),('V',V)]:
                        v=e.normalized_scores(lexical_cosine(qs[lo:hi],cs,qv,cv,op,cap=12))
                        if key in max_anchor:
                            err=float(np.max(np.abs(arr[key]-v))); diag[key+'_max_error']=max(diag[key+'_max_error'],err);max_anchor[key]=max(max_anchor[key],err);e.require(err<=1e-5,'Reconstructed anchor score mismatch '+key+' '+name)
                        else:arr[key]=v
                    e.require(all(v.shape==(hi-lo,len(cs)) and v.dtype==np.float32 and np.isfinite(v).all() for v in arr.values()),'Invalid scores')
                    if k>=0:
                        for m in METHODS:
                            for aa,bb in grid(m):
                                top=score(arr,m,aa,bb).argmax(1);good=sum(i in p for i,p in zip(top,pp));acc=totals[m].setdefault((t,aa,bb),[0,0]);acc[0]+=good;acc[1]+=hi-lo
                    else:
                        frame=pd.DataFrame(dict(outer_fold=f,language=lang,direction=direction,query_key=inv['query_sha256'][lo:hi],group_key=groups[lo:hi],candidate_count=len(cs)))
                        for m in METHODS:
                            met=outcomes(score(arr,m,*chosen[m]),pp)
                            for j,s in enumerate(('success','mrr','hit10')):frame[m+'_'+s]=met[:,j]
                        for m,b in [('EW','ED'),('EWC','EDC'),('EU','ED'),('EUC','EDC'),('EV','ED'),('EVC','EDC')]:
                            met=outcomes(score(arr,m,*chosen[b]),pp)
                            for j,s in enumerate(('success','mrr','hit10')):frame[m+'_FIX_'+s]=met[:,j]
                        frames.append(frame)
                e.require(end==len(qs),'Incomplete chunks '+name);diagnostics.append(diag)
        print(f'Fold {f} role {k}: complete',flush=True)
    pred=pd.concat(frames,ignore_index=True);e.require(checked==90 and len(pred)==replay['outer_queries'] and not pred.duplicated(KEYS).any(),'Coverage mismatch')
    cols=[c for c in pred if c.endswith(('_success','_mrr','_hit10'))]; task=pred.groupby(['language','direction'])[cols].mean();macro=task.mean().to_dict()
    mapping={'E':'text','EC':'lexical','EG':'graph','EGC':'graph_lexical','ED':'aligned_direct','EDC':'aligned_direct_char'}; diff={}
    for m,old in mapping.items():
        for s,os in [('success','success'),('mrr','mrr'),('hit10','recall10')]:diff[m+'_'+s]=abs(macro[m+'_'+s]-replay['macro'][old+'_'+os])
    e.require(max(diff.values())<=1e-12 and all(picks[f][m]==replay['selected_weights'][f][old] for f in picks for m,old in mapping.items()),'Historical anchors did not reproduce')
    mdiff={c:abs(macro[c]-v) for c,v in matched['macro'].items()};e.require(max(mdiff.values())<=1e-12 and all(picks[f][m]==v for f,ms in matched['selected_weights'].items() for m,v in ms.items()),'P2_REV_03A anchors mismatch')
    pd.DataFrame(diagnostics).to_csv(out/'operator_diagnostics.csv',index=False)
    rows=boot(pred,CONTRASTS,a.bootstrap,20261208)
    pred.to_csv(out/'query_metrics.csv',index=False);task.to_csv(out/'task_metrics.csv');pd.DataFrame(tuning).to_csv(out/'inner_weight_selection.csv',index=False);pd.DataFrame(rows).to_csv(out/'contrasts.csv',index=False)
    result=dict(scope='SMOKE_ONLY_NOT_RESEARCH' if smoke else 'DEVELOPMENT_OPERATOR_ISOLATION_NOT_CONFIRMATORY',matched_sha256=e.digest(a.matched),matched_anchor_max_abs_error=max(mdiff.values()),reconstructed_score_max_abs_error=max_anchor,score_anchor_tolerance=1e-5,cache_status_sha256=e.digest(a.cache/'RUN_STATUS.json'),replay_sha256=e.digest(a.replay),script_sha256=e.digest(Path(__file__)),inventory_checks=checked,chunks=chunks,outer_queries=len(pred),groups=int(pred.group_key.nunique()),selected_weights=picks,macro=macro,historical_anchor_max_abs_error=max(diff.values()),historical_anchor_weight_agreement=True,contrasts=rows,bootstrap=dict(reps=a.bootstrap,seed=20261208,interval='pointwise percentile 95%; descriptive development, not multiplicity-adjusted'),limitations=['EU uses unpruned L1(T T^T T), direct uses T=L1(W); both use identical final row-L1 convention and lexical cosine. EV applies historical two-stage top-k pruning with L1 final normalization; EW uses historical L2 final normalization. Fixed comparisons share direct-selected weights. This is a conditional operator contrast, not universal graph necessity.','Historical grid only; boundary-sensitive weights must be revisited in P2-03 fair optimization.','Fixed comparison uses direct-selected alpha and beta, held unchanged for diffusion.','No protected evaluation.'],artifacts={n:e.digest(out/n) for n in ['query_metrics.csv','task_metrics.csv','inner_weight_selection.csv','contrasts.csv','operator_diagnostics.csv']})
    e.write_json(out/'OPERATOR_STATUS.json',result);print(json.dumps({k:result[k] for k in ['scope','outer_queries','inventory_checks','historical_anchor_max_abs_error','contrasts']},indent=2))
if __name__=='__main__':main()

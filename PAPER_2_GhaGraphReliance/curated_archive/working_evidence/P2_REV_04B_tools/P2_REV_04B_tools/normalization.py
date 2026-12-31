"""P2-03 B: supplementary-score scaling, equal nested grid, fixed E5 reference."""
import argparse, json, sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from operator_reference import METHODS, KEYS, score, outcomes, boot
GRID=(0.,.003,.01,.03,.06,.10,.20,.40,.80)
CONDS=('N1','N2','N3','N4')
SUP=('G','C','D','U','V','Wdiff')
EPS=1e-6

def grid(m):
    s,c=METHODS[m]; return list(itertools.product(GRID if s else (0.,), GRID if c else (0.,)))
GRIDS={m:grid(m) for m in METHODS}

def row_z(x):
    y=x.astype(np.float64); mu=y.mean(1,keepdims=True); sd=y.std(1,keepdims=True)
    return ((y-mu)/np.maximum(sd,EPS)).astype(np.float32)

def moments(x):
    y=x.astype(np.float64); return float(y.mean()),float(y.std())

def scaled(raw, historical, stats, condition):
    if condition=='N1': return historical
    if condition=='N2': return raw
    if condition=='N3': return {'E':raw['E'],**{k:row_z(raw[k]) for k in SUP}}
    return {'E':raw['E'],**{k:((raw[k].astype(np.float64)-stats[k][0])/max(stats[k][1],EPS)).astype(np.float32) for k in SUP}}

def choose(rows): return min(rows,key=lambda v:(-v[0],v[1]+v[2],v[1],v[2]))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('cache',type=Path);p.add_argument('--fair',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--allow-smoke',action='store_true');p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args()
    sys.path.insert(0,str(a.engine.resolve()));import score_engine as e
    from alignment_core import build_alignment_graph,row_topk,lexical_cosine,diffusion
    e.require(a.bootstrap>=100,'Bootstrap must be >=100');cfg=e.load_json(a.cache/'CONFIG.json');status=e.load_json(a.cache/'RUN_STATUS.json');old=e.load_json(a.fair);smoke=cfg['backend']=='hash-smoke'
    e.require((smoke and a.allow_smoke and old['scope']=='SMOKE_ONLY_NOT_RESEARCH') or (not smoke and cfg['backend']=='e5' and cfg['revision']=='d128750597153bb5987e10b1c3493a34e5a4502a' and old['scope']=='DEVELOPMENT_FAIR_GRID_NOT_CONFIRMATORY'),'Pinned full E5 or explicit smoke required')
    e.require(e.digest(a.cache/'CONFIG.json')==status['config_sha256'] and e.digest(a.cache/'RUN_STATUS.json')==old['cache_status_sha256'] and status['status']=='SCORE_CACHE_COMPLETE','Cache provenance mismatch')
    e.require(cfg['engine_sha256']==e.digest(a.engine/'score_engine.py') and cfg['sources']==e.SOURCES and cfg['train_sha256']==e.TRAIN and cfg['archive_sha256']==e.ARCHIVE,'Engine provenance mismatch')
    e.require(old['expanded_grid']==list(GRID),'Unexpected prior grid'); oldq=a.fair.parent/'query_metrics.csv';e.require(e.digest(oldq)==old['artifacts']['query_metrics.csv'],'Fair-grid query artifact hash mismatch')
    df=e.load_data(a.archive)
    if smoke:
        gs=set()
        for _,d in df.groupby('language'):gs.update(sorted(d.overlap_group_id.unique(),key=e.stablehash)[:cfg['smoke_groups_per_language']])
        df=df[df.overlap_group_id.isin(gs)].copy()
    e.require(len(df)==cfg['pairs'] and df.overlap_group_id.nunique()==cfg['groups'],'Population mismatch')
    out=a.output;out.mkdir(parents=True,exist_ok=True);e.require(not (out/'NORMALIZATION_STATUS.json').exists(),'Completed output exists; inspect it or use new directory')
    picks={};tuning=[];frames=[];calibration=[];bound=[];checked=chunks=0;max_anchor={k:0. for k in ('G','C','D','Wdiff')};zero_rows={k:0 for k in SUP};
    for f,k,tr,ev in e.split_iter(df):
        e.check_split(tr,ev)
        if k==0: totals={n:{m:{} for m in METHODS} for n in CONDS}
        if k==-1:
            chosen={}
            for n in CONDS:
                chosen[n]={}
                for m in METHODS:
                    opts=[]
                    for aa,bb in GRIDS[m]:
                        v=[v for (t,x,y),v in totals[n][m].items() if (x,y)==(aa,bb)];e.require(len(v)==10,'Missing inner tasks');val=float(np.mean([g/nn for g,nn in v]));opts.append((val,aa,bb));tuning.append(dict(outer_fold=f,condition=n,method=m,alpha=aa,beta=bb,inner_macro_success=val))
                    best=choose(opts);chosen[n][m]=best[1:];s,c=METHODS[m];bound.append(dict(outer_fold=f,condition=n,method=m,alpha=best[1],beta=best[2],inner_macro_success=best[0],alpha_upper_boundary=bool(s and best[1]==GRID[-1]),beta_upper_boundary=bool(c and best[2]==GRID[-1]),alpha_zero=bool(s and best[1]==0),beta_zero=bool(c and best[2]==0),alpha_smallest_positive=bool(s and best[1]==GRID[1]),beta_smallest_positive=bool(c and best[2]==GRID[1])))
                    if n=='N1':e.require(list(best[1:])==old['selected_weights'][str(f)]['expanded'][m],'Historical N1 weight mismatch '+m)
            picks[str(f)]={n:{m:list(v) for m,v in methods.items()} for n,methods in chosen.items()}
        for lang in sorted(df.language.unique()):
            fit=tr[tr.language==lang];en,tgt,W,_,_=build_alignment_graph(fit,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=.025,top_k=6);graph=e.build_graph(fit)
            for direction in e.DIRECTIONS:
                qv,cv,w=(en,tgt,W) if direction=='en_to_local' else (tgt,en,W.T.tocsr());T=normalize(w,norm='l1',axis=1).tocsr();left=T@T.T;U=normalize(left@T,norm='l1',axis=1).tocsr();V=normalize(row_topk(row_topk(left,12)@T,12),norm='l1',axis=1).tocsr();H=diffusion(w,k=12);ops={'D':T,'U':U,'V':V,'Wdiff':H};vec=e.fit_lexical(fit,direction)
                name=f'outer{f}_'+('eval' if k==-1 else f'inner{k}')+f'_{lang}_{direction}';folder=a.cache/name;rec=e.load_json(folder/'COMPLETE.json');inv=e.load_json(folder/'inventory.json');qs,cs,groups,pos=e.inventory(ev[ev.language==lang],direction)
                expected={'query_sha256':[e.stablehash(x) for x in qs],'candidate_sha256':[e.stablehash(x) for x in cs],'group_ids':groups,'positive_indices':pos,'fit_pair_ids_sha256':e.stablehash(json.dumps(sorted(fit.pair_id.tolist())))}
                e.require(inv==expected and e.digest(folder/'inventory.json')==rec['inventory_sha256'] and e.digest(folder/'COMPLETE.json')==status['tasks_detail'][name]['receipt_sha256'],'Inventory/receipt mismatch '+name);checked+=1;t=(lang,direction);end=0
                # N4: deterministic sample of unique fitting-side surfaces, no relevance labels used for calibration.
                src,tgtcol=('english','target') if direction=='en_to_local' else ('target','english');tq=sorted(fit[src].unique(),key=lambda x:e.stablehash('P2_N4_q:'+x))[:128];tc=sorted(fit[tgtcol].unique(),key=lambda x:e.stablehash('P2_N4_c:'+x))[:256];e.require(not set(tq)&set(qs) and not set(tc)&set(cs),'Calibration surface leakage')
                cvfit=vec.transform(tc);cal={'G':e.graph_score_matrix(graph,tq,tc,direction),'C':(vec.transform(tq)@cvfit.T).toarray().astype(np.float32),**{j:lexical_cosine(tq,tc,qv,cv,op,cap=12) for j,op in ops.items()}};stats={j:moments(v) for j,v in cal.items()};e.require(all(np.isfinite(v).all() and v.shape==(len(tq),len(tc)) for v in cal.values()),'Invalid calibration scores')
                for j,(mu,sd) in stats.items():calibration.append(dict(task=name,component=j,fit_pair_ids_sha256=expected['fit_pair_ids_sha256'],calibration_query_sha256=e.stablehash(json.dumps(tq)),calibration_candidate_sha256=e.stablehash(json.dumps(tc)),calibration_queries=len(tq),calibration_candidates=len(tc),mean=mu,std=sd,effective_std=max(sd,EPS)))
                cvec=vec.transform(cs)
                for fn,h in sorted(rec['chunks'].items()):
                    lo,hi=map(int,fn.removesuffix('.npz').split('_')[1:]);e.require(lo==end and lo<hi<=len(qs) and e.digest(folder/fn)==h,'Chunk integrity');end=hi;chunks+=1;pp=pos[lo:hi];batch=qs[lo:hi]
                    with np.load(folder/fn,allow_pickle=False) as z:hist={n:z[n] for n in ('E','G','C','D','Wdiff')};raw={'E':z['E'],'G':z['G_raw']}
                    raw['C']=(vec.transform(batch)@cvec.T).toarray().astype(np.float32)
                    for j,op in ops.items():raw[j]=lexical_cosine(batch,cs,qv,cv,op,cap=12)
                    for j in SUP:
                        v=e.normalized_scores(raw[j]);zero_rows[j]+=int(np.count_nonzero(raw[j].astype(np.float64).std(1)<EPS));
                        if j in max_anchor:
                            er=float(np.max(abs(v-hist[j])));max_anchor[j]=max(max_anchor[j],er);e.require(er<=1e-5,'Raw reconstruction anchor mismatch '+j+' '+name)
                        else:hist[j]=v
                    e.require(all(v.shape==(hi-lo,len(cs)) and v.dtype==np.float32 and np.isfinite(v).all() for v in raw.values()),'Invalid raw scores')
                    if k>=0:
                        mask=np.zeros((hi-lo,len(cs)),dtype=bool)
                        for j,pidx in enumerate(pp):mask[j,pidx]=True
                        ix=np.arange(hi-lo)
                    else:frame=dict(outer_fold=f,language=lang,direction=direction,query_key=inv['query_sha256'][lo:hi],group_key=groups[lo:hi],candidate_count=len(cs))
                    for n in CONDS:
                        arr=scaled(raw,hist,stats,n);e.require(all(np.isfinite(v).all() for v in arr.values()),'Nonfinite scaled scores')
                        if k>=0:
                            for m in METHODS:
                                for aa,bb in GRIDS[m]:
                                    good=int(mask[ix,score(arr,m,aa,bb).argmax(1)].sum());acc=totals[n][m].setdefault((t,aa,bb),[0,0]);acc[0]+=good;acc[1]+=hi-lo
                        else:
                            for m in METHODS:
                                met=outcomes(score(arr,m,*chosen[n][m]),pp)
                                for j,suffix in enumerate(('success','mrr','hit10')):frame[n+'_'+m+'_'+suffix]=met[:,j]
                    if k==-1:frames.append(pd.DataFrame(frame))
                e.require(end==len(qs),'Incomplete chunks '+name)
        print(f'Fold {f}, role {k}: complete',flush=True)
    pred=pd.concat(frames,ignore_index=True);e.require(checked==90 and len(pred)==old['outer_queries'] and pred.group_key.nunique()==old['groups'] and not pred.duplicated(KEYS).any(),'Coverage mismatch');cols=[c for c in pred if c.endswith(('_success','_mrr','_hit10'))];task=pred.groupby(['language','direction'])[cols].mean();macro=task.mean().to_dict();err=max(abs(macro['N1_'+m+'_'+s]-old['macro']['X_'+m+'_'+s]) for m in METHODS for s in ('success','mrr','hit10'));e.require(err<=1e-12,'Historical N1 macro mismatch')
    prev=pd.read_csv(oldq);join=pred.merge(prev,on=KEYS,validate='one_to_one',suffixes=('','_old'));e.require(len(join)==len(pred) and (join.group_key==join.group_key_old).all() and (join.candidate_count==join.candidate_count_old).all(),'N1 inventory anchor mismatch');queryerr=max(float(np.max(abs(join['N1_'+m+'_'+s]-join['X_'+m+'_'+s]))) for m in METHODS for s in ('success','mrr','hit10'));e.require(queryerr<=1e-12,'N1 query anchor mismatch');del join,prev
    contrasts=[(n+'_'+m,'N1_'+m) for n in CONDS[1:] for m in METHODS if m!='E']+[(n+'_'+m,n+'_'+ref) for n in CONDS for m,ref in [('EGC','EDC'),('EUC','EDC'),('EVC','EDC'),('EWC','EDC'),('EG','ED'),('EU','ED'),('EV','ED'),('EW','ED')]]
    rows=boot(pred,contrasts,a.bootstrap,20261208)
    for n,v in [('query_metrics.csv',pred),('inner_weight_selection.csv',pd.DataFrame(tuning)),('boundary_audit.csv',pd.DataFrame(bound)),('calibration_diagnostics.csv',pd.DataFrame(calibration)),('contrasts.csv',pd.DataFrame(rows))]:v.to_csv(out/n,index=False)
    task.to_csv(out/'task_metrics.csv');artifacts={n:e.digest(out/n) for n in ('query_metrics.csv','inner_weight_selection.csv','boundary_audit.csv','calibration_diagnostics.csv','contrasts.csv','task_metrics.csv')}
    result=dict(scope='SMOKE_ONLY_NOT_RESEARCH' if smoke else 'DEVELOPMENT_NORMALIZATION_NOT_CONFIRMATORY',fair_sha256=e.digest(a.fair),cache_status_sha256=e.digest(a.cache/'RUN_STATUS.json'),script_sha256=e.digest(Path(__file__)),operator_reference_sha256=e.digest(Path(__file__).with_name('operator_reference.py')),grid=list(GRID),conditions={'N1':'raw E5 + historical per-query minmax supplementary','N2':'raw E5 + raw supplementary cosine','N3':'raw E5 + per-query supplementary z-score, std floor 1e-6','N4':'raw E5 + task-specific training-fitted supplementary z-score, std floor 1e-6'},calibration={'max_queries':128,'max_candidates':256,'selection':'deterministic SHA256 order of unique fitting surfaces; all sampled cross products, no relevance labels','std_floor':EPS},inventory_checks=checked,chunks=chunks,outer_queries=len(pred),groups=int(pred.group_key.nunique()),N1_macro_anchor_error=err,N1_query_anchor_error=queryerr,reconstructed_score_max_abs_error=max_anchor,low_variance_row_counts=zero_rows,selected_weights=picks,upper_boundary_count_by_condition={n:sum(int(x['alpha_upper_boundary'])+int(x['beta_upper_boundary']) for x in bound if x['condition']==n) for n in CONDS},macro=macro,contrasts=rows,bootstrap={'reps':a.bootstrap,'seed':20261208,'interval':'pointwise percentile 95%; conditional development'},artifacts=artifacts,limitations=['Raw E5 held fixed across conditions; N3 and N4 standardize supplementary scores only. N3 uses unlabelled evaluation candidate scores and is candidate-pool dependent. N4 uses in-sample fitting-surface scores, not out-of-sample calibration; fitting-only sampling may alter moments.','Same discrete nine-point grid per active coefficient; different scales imply different effective coefficient coverage. Boundary or smallest-positive selection warrants sensitivity review.','No residual graph augmentation or protected evaluation. No new E5 inference. New raw scores not persisted.'])
    e.write_json(out/'NORMALIZATION_STATUS.json',result);print(json.dumps({k:result[k] for k in ('scope','inventory_checks','outer_queries','N1_macro_anchor_error','N1_query_anchor_error','upper_boundary_count_by_condition')},indent=2))
if __name__=='__main__':main()

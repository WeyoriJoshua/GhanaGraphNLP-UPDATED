"""P2-03 stage A: historical scaling, common expanded fusion grid. Development only."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from operator_reference import METHODS, GRID, KEYS, score, outcomes, boot
EXPANDED=(0.,.003,.01,.03,.06,.10,.20,.40,.80)

def grid(m):
    s,c=METHODS[m]
    return [(a,b) for a in (EXPANDED if s else (0.,)) for b in (EXPANDED if c else (0.,))]

def choose(rows):
    return min(rows,key=lambda v:(-v[0],v[1]+v[2],v[1],v[2]))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('cache',type=Path);p.add_argument('--operator',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--allow-smoke',action='store_true');p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args()
    sys.path.insert(0,str(a.engine.resolve()));import score_engine as e
    from alignment_core import build_alignment_graph,row_topk,lexical_cosine
    e.require(a.bootstrap>=100,'Bootstrap must be >=100');cfg=e.load_json(a.cache/'CONFIG.json');status=e.load_json(a.cache/'RUN_STATUS.json');old=e.load_json(a.operator);smoke=cfg['backend']=='hash-smoke'
    e.require(smoke and a.allow_smoke or (not smoke and cfg['backend']=='e5' and cfg['revision']=='d128750597153bb5987e10b1c3493a34e5a4502a' and old['scope']=='DEVELOPMENT_OPERATOR_ISOLATION_NOT_CONFIRMATORY'),'Pinned full E5 or explicit smoke required')
    e.require(e.digest(a.cache/'CONFIG.json')==status['config_sha256'] and e.digest(a.cache/'RUN_STATUS.json')==old['cache_status_sha256'],'Cache provenance mismatch')
    e.require(cfg['engine_sha256']==e.digest(a.engine/'score_engine.py') and cfg['sources']==e.SOURCES and cfg['train_sha256']==e.TRAIN and cfg['archive_sha256']==e.ARCHIVE,'Engine provenance mismatch')
    df=e.load_data(a.archive)
    if smoke:
        gs=set()
        for _,d in df.groupby('language'):gs.update(sorted(d.overlap_group_id.unique(),key=e.stablehash)[:cfg['smoke_groups_per_language']])
        df=df[df.overlap_group_id.isin(gs)].copy()
    e.require(len(df)==cfg['pairs'] and df.overlap_group_id.nunique()==cfg['groups'],'Population mismatch')
    out=a.output;out.mkdir(parents=True,exist_ok=True);e.require(not (out/'FAIR_GRID_STATUS.json').exists(),'Completed output exists; inspect it or use new directory')
    picks={};tuning=[];frames=[];checked=chunks=0;max_anchor=0.;bound=[]
    for f,k,tr,ev in e.split_iter(df):
        e.check_split(tr,ev)
        if k==0: totals={m:{} for m in METHODS}
        if k==-1:
            chosen={};historic={}
            for m in METHODS:
                opts=[]
                for aa,bb in grid(m):
                    v=[v for (t,x,y),v in totals[m].items() if (x,y)==(aa,bb)];e.require(len(v)==10,'Missing inner tasks');val=float(np.mean([g/n for g,n in v]));opts.append((val,aa,bb));tuning.append(dict(outer_fold=f,method=m,alpha=aa,beta=bb,inner_macro_success=val,in_historical_grid=aa in GRID and bb in GRID))
                prev=choose([x for x in opts if x[1] in GRID and x[2] in GRID]);new=choose(opts);historic[m]=prev[1:];chosen[m]=new[1:];e.require(list(historic[m])==old['selected_weights'][str(f)][m],'Historical weight mismatch '+m)
                bound.append(dict(outer_fold=f,method=m,old_alpha=prev[1],old_beta=prev[2],new_alpha=new[1],new_beta=new[2],old_inner_success=prev[0],new_inner_success=new[0],alpha_upper_boundary=bool(METHODS[m][0] and new[1]==EXPANDED[-1]),beta_upper_boundary=bool(METHODS[m][1] and new[2]==EXPANDED[-1])))
            picks[str(f)]={'historical':{m:list(v) for m,v in historic.items()},'expanded':{m:list(v) for m,v in chosen.items()}}
        for lang in sorted(df.language.unique()):
            fit=tr[tr.language==lang];en,tgt,W,_,_=build_alignment_graph(fit,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=.025,top_k=6)
            for direction in e.DIRECTIONS:
                qv,cv,w=(en,tgt,W) if direction=='en_to_local' else (tgt,en,W.T.tocsr());T=normalize(w,norm='l1',axis=1).tocsr();left=T@T.T;U=normalize(left@T,norm='l1',axis=1).tocsr();V=normalize(row_topk(row_topk(left,12)@T,12),norm='l1',axis=1).tocsr()
                name=f'outer{f}_'+('eval' if k==-1 else f'inner{k}')+f'_{lang}_{direction}';folder=a.cache/name;rec=e.load_json(folder/'COMPLETE.json');inv=e.load_json(folder/'inventory.json');qs,cs,groups,pos=e.inventory(ev[ev.language==lang],direction)
                expected={'query_sha256':[e.stablehash(x) for x in qs],'candidate_sha256':[e.stablehash(x) for x in cs],'group_ids':groups,'positive_indices':pos,'fit_pair_ids_sha256':e.stablehash(json.dumps(sorted(fit.pair_id.tolist())))}
                e.require(inv==expected and e.digest(folder/'inventory.json')==rec['inventory_sha256'] and e.digest(folder/'COMPLETE.json')==status['tasks_detail'][name]['receipt_sha256'],'Inventory/receipt mismatch '+name);checked+=1;t=(lang,direction);end=0
                for fn,h in sorted(rec['chunks'].items()):
                    lo,hi=map(int,fn.removesuffix('.npz').split('_')[1:]);e.require(lo==end and lo<hi<=len(qs) and e.digest(folder/fn)==h,'Chunk integrity');end=hi;chunks+=1;pp=pos[lo:hi]
                    with np.load(folder/fn,allow_pickle=False) as z:arr={n:z[n] for n in ('E','G','C','D','Wdiff')}
                    for key,op in [('D',T),('U',U),('V',V)]:
                        v=e.normalized_scores(lexical_cosine(qs[lo:hi],cs,qv,cv,op,cap=12))
                        if key=='D':max_anchor=max(max_anchor,float(np.max(abs(v-arr[key]))));e.require(max_anchor<=1e-5,'Direct anchor mismatch')
                        else:arr[key]=v
                    e.require(all(v.shape==(hi-lo,len(cs)) and v.dtype==np.float32 and np.isfinite(v).all() for v in arr.values()),'Invalid scores')
                    if k>=0:
                        mask=np.zeros((hi-lo,len(cs)),dtype=bool)
                        for j,pidx in enumerate(pp):mask[j,pidx]=True
                        ix=np.arange(hi-lo)
                        for m in METHODS:
                            for aa,bb in grid(m):
                                good=int(mask[ix,score(arr,m,aa,bb).argmax(1)].sum());acc=totals[m].setdefault((t,aa,bb),[0,0]);acc[0]+=good;acc[1]+=hi-lo
                    else:
                        frame=pd.DataFrame(dict(outer_fold=f,language=lang,direction=direction,query_key=inv['query_sha256'][lo:hi],group_key=groups[lo:hi],candidate_count=len(cs)))
                        for m in METHODS:
                            for prefix,weights in [('H_',historic),('X_',chosen)]:
                                met=outcomes(score(arr,m,*weights[m]),pp)
                                for j,suffix in enumerate(('success','mrr','hit10')):frame[prefix+m+'_'+suffix]=met[:,j]
                        frames.append(frame)
                e.require(end==len(qs),'Incomplete chunks '+name)
        print(f'Fold {f}, role {k}: complete',flush=True)
    pred=pd.concat(frames,ignore_index=True);e.require(checked==90 and len(pred)==old['outer_queries'] and pred.group_key.nunique()==old['groups'] and not pred.duplicated(KEYS).any(),'Coverage mismatch');cols=[c for c in pred if c.endswith(('_success','_mrr','_hit10'))];task=pred.groupby(['language','direction'])[cols].mean();macro=task.mean().to_dict();err=max(abs(macro['H_'+m+'_'+s]-old['macro'][m+'_'+s]) for m in METHODS for s in ('success','mrr','hit10'));e.require(err<=1e-12,'Historical operator anchor mismatch')
    contrasts=[('X_'+m,'H_'+m) for m in METHODS if m!='E']+[('X_'+m,'X_EDC') for m in ('EGC','EUC','EVC','EWC')]+[('X_'+m,'X_ED') for m in ('EG','EU','EV','EW')]
    rows=boot(pred,contrasts,a.bootstrap,20261208)
    for n,v in [('query_metrics.csv',pred),('inner_weight_selection.csv',pd.DataFrame(tuning)),('boundary_audit.csv',pd.DataFrame(bound)),('contrasts.csv',pd.DataFrame(rows))]:v.to_csv(out/n,index=False)
    task.to_csv(out/'task_metrics.csv');artifacts={n:e.digest(out/n) for n in ('query_metrics.csv','inner_weight_selection.csv','boundary_audit.csv','contrasts.csv','task_metrics.csv')}
    result=dict(scope='SMOKE_ONLY_NOT_RESEARCH' if smoke else 'DEVELOPMENT_FAIR_GRID_NOT_CONFIRMATORY',operator_sha256=e.digest(a.operator),cache_status_sha256=e.digest(a.cache/'RUN_STATUS.json'),script_sha256=e.digest(Path(__file__)),operator_reference_sha256=e.digest(Path(__file__).with_name('operator_reference.py')),historical_grid=list(GRID),expanded_grid=list(EXPANDED),score_scaling='historical: raw E5 cosine, row min-max supplementary scores',inventory_checks=checked,chunks=chunks,outer_queries=len(pred),groups=int(pred.group_key.nunique()),historical_anchor_max_abs_error=err,reconstructed_direct_max_abs_error=max_anchor,selected_weights=picks,upper_boundary_count=sum(x['alpha_upper_boundary']+x['beta_upper_boundary'] for x in bound),macro=macro,contrasts=rows,bootstrap={'reps':a.bootstrap,'seed':20261208,'interval':'pointwise percentile 95%; conditional development'},artifacts=artifacts,limitations=['Expanded grid fixed before new outer analysis; no retuning on outer outcomes. Upper-bound selection remains possible.','Historical scaling only; raw cosine and per-query z scaling are separate P2_REV_04B.','U and V refitted from fold-specific training only. No new E5 inference. No protected evaluation.'])
    e.write_json(out/'FAIR_GRID_STATUS.json',result);print(json.dumps({k:result[k] for k in ('scope','inventory_checks','outer_queries','historical_anchor_max_abs_error','upper_boundary_count')},indent=2))
if __name__=='__main__':main()

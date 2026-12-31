"""Historical fusion replay on verified cached scores (not new model fitting)."""
import argparse, json, sys, zipfile, io, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

def fused(z,m,a,b):
    E=z['E']
    if m=='text':return E
    if m=='graph_lexical':return E+a*z['G']+b*z['C']
    if m=='aligned_direct_char':return E+a*z['D']+b*z['C']
    if m=='lexical':return E+b*z['C']
    if m=='rewired_mean':return E+a*z['RW'].mean(axis=0)
    if m.startswith('rewired_'):return E+a*z['RW'][int(m.split('_')[-1])]
    return E+a*z[{'graph':'G','permuted':'P','aligned_direct':'D'}[m]]

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('cache',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--allow-smoke',action='store_true');a=p.parse_args()
    sys.path.insert(0,str(a.engine.resolve()));import score_engine as e
    from run_p2_matched import configs,select_params,rank_metrics,METHODS
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    cfg=e.load_json(a.cache/'CONFIG.json');smoke=cfg['backend']=='hash-smoke'
    e.require(not smoke or a.allow_smoke,'Smoke requires explicit --allow-smoke')
    e.require(smoke or (cfg['backend']=='e5' and cfg['revision'] and cfg['rewires']==5 and cfg['chunk_size']==48 and cfg['batch_size']==32),'Historical replay requires pinned E5 and original settings')
    subprocess.run([sys.executable,str(a.engine/'verify_cache.py'),str(a.cache),'--output',str(out/'cache_verification.json')],check=True,stdout=subprocess.DEVNULL)
    df=e.load_data(a.archive);e.require(cfg['archive_sha256']==e.ARCHIVE and cfg['train_sha256']==e.TRAIN and cfg['engine_sha256']==e.digest(a.engine/'score_engine.py') and cfg['sources']==e.SOURCES,'Provenance mismatch')
    if smoke:
        groups=set()
        for _,d in df.groupby('language'):groups.update(sorted(d.overlap_group_id.unique(),key=e.stablehash)[:cfg['smoke_groups_per_language']])
        df=df[df.overlap_group_id.isin(groups)].copy()
    e.require(len(df)==cfg['pairs'] and df.overlap_group_id.nunique()==cfg['groups'],'Population mismatch')
    grid=[0.,.003,.01,.03,.06];grids=configs(grid,grid);langs=sorted(df.language.unique());picks={};tuning=[];frames=[];checked=0
    for f,k,tr,ev in e.split_iter(df):
        e.check_split(tr,ev)
        if k==0: totals={m:{} for m in METHODS}
        if k==-1:
            chosen,rows=select_params(totals,grids,langs);picks[str(f)]={m:list(v) for m,v in chosen.items()};tuning.extend({'outer_fold':f,**r,'selected':int((r['graph_alpha'],r['lexical_beta'])==chosen[r['method']])} for r in rows)
        for lang in langs:
            for direction in e.DIRECTIONS:
                task=f'outer{f}_'+('eval' if k==-1 else f'inner{k}')+f'_{lang}_{direction}';folder=a.cache/task;receipt=e.load_json(folder/'COMPLETE.json');inv=e.load_json(folder/'inventory.json');fit=tr[tr.language==lang];qs,cs,groups,pos=e.inventory(ev[ev.language==lang],direction)
                expected={'query_sha256':[e.stablehash(x) for x in qs],'candidate_sha256':[e.stablehash(x) for x in cs],'group_ids':groups,'positive_indices':pos,'fit_pair_ids_sha256':e.stablehash(json.dumps(sorted(fit.pair_id.tolist())))}
                e.require(inv==expected,'Archive inventory mismatch: '+task);checked+=1;t=f'{lang}|{direction}'
                for name in sorted(receipt['chunks']):
                    lo,hi=map(int,name.removesuffix('.npz').split('_')[1:]);pp=pos[lo:hi]
                    with np.load(folder/name,allow_pickle=False) as z: arrays={n:z[n] for n in ['E','G','D','C','RW','P']}
                    if k>=0:
                        for m in METHODS:
                            for alpha,beta in grids[m]:
                                top=fused(arrays,m,alpha,beta).argmax(axis=1);v=sum(int(i in p) for i,p in zip(top,pp));acc=totals[m].setdefault((t,alpha,beta),[0,0]);acc[0]+=v;acc[1]+=hi-lo
                    else:
                        frame=pd.DataFrame({'outer_fold':f,'language':lang,'direction':direction,'query_key':inv['query_sha256'][lo:hi],'group_key':groups[lo:hi],'candidate_count':len(cs)})
                        for m in list(METHODS)+[f'rewired_{r:02d}' for r in range(cfg['rewires'])]:
                            alpha,beta=chosen[m] if m in chosen else chosen['rewired_mean'];scr=fused(arrays,m,alpha,beta);met=np.asarray([rank_metrics(row,p) for row,p in zip(scr,pp)])
                            for j,suffix in enumerate(['success','mrr','recall10']):frame[m+'_'+suffix]=met[:,j]
                        frames.append(frame)
        print(f'Fold {f}, role {k}: done',flush=True)
    pred=pd.concat(frames,ignore_index=True);keys=['outer_fold','language','direction','query_key'];e.require(not pred.duplicated(keys).any() and checked==90,'Coverage failure');pred.to_csv(out/'query_metrics.csv',index=False);pd.DataFrame(tuning).to_csv(out/'inner_weight_selection.csv',index=False)
    metcols=[c for c in pred if c.endswith(('_success','_mrr','_recall10'))];task=pred.groupby(['language','direction'])[metcols].mean();task.to_csv(out/'task_metrics.csv');macro=task.mean().to_dict();comparison=None
    if not smoke:
        with zipfile.ZipFile(a.archive) as z:
            n=next(n for n in z.namelist() if n.endswith('/p2_matched_full_e5/query_metrics.csv'));hist=pd.read_csv(io.BytesIO(z.read(n)),dtype={'query_key':str,'group_key':str});old=json.loads(z.read(n.replace('query_metrics.csv','RUN_STATUS.json')))
        e.require(len(pred)==len(hist)==37080 and not hist.duplicated(keys).any(),'Historical coverage mismatch');join=pred.merge(hist,on=keys,how='outer',suffixes=('_new','_old'),indicator=True,validate='one_to_one');e.require(join['_merge'].eq('both').all(),'Query key mismatch')
        for c in ['group_key','candidate_count']:e.require(join[c+'_new'].eq(join[c+'_old']).all(),'Metadata mismatch: '+c)
        oldmacro=hist.groupby(['language','direction'])[metcols].mean().mean();diffs={c:{'differing_query_rows':int(np.count_nonzero(~np.isclose(join[c+'_new'],join[c+'_old'],rtol=0,atol=1e-12))),'max_abs_query_delta':float(np.max(np.abs(join[c+'_new']-join[c+'_old']))),'macro_delta':float(macro[c]-oldmacro[c])} for c in metcols};weights={str(r['fold']):{m:picks[str(r['fold'])][m]==[r[m+'_alpha'],r[m+'_beta']] for m in METHODS} for r in old['folds']}
        comparison={'metric_differences':diffs,'weight_agreement':weights,'exact_output_reproduction_within_1e-12':all(x['differing_query_rows']==0 for x in diffs.values()) and all(all(v.values()) for v in weights.values()),'note':'Historical checkpoint unknown; deviations require investigation, not retuning on outer results.'}
    summary={'scope':'SMOKE_ONLY_NOT_RESEARCH' if smoke else 'DEVELOPMENT_REPLAY_NOT_CONFIRMATORY','cache_status_sha256':e.digest(a.cache/'RUN_STATUS.json'),'cache_config_sha256':e.digest(a.cache/'CONFIG.json'),'inventory_checks':checked,'outer_queries':len(pred),'groups':int(pred.group_key.nunique()),'selected_weights':picks,'macro':macro,'historical_comparison':comparison,'artifacts':{n:e.digest(out/n) for n in ['cache_verification.json','query_metrics.csv','inner_weight_selection.csv','task_metrics.csv']}}
    e.write_json(out/'REPLAY_STATUS.json',summary);print(json.dumps({k:summary[k] for k in ['scope','inventory_checks','outer_queries','historical_comparison']},indent=2))
if __name__=='__main__':main()

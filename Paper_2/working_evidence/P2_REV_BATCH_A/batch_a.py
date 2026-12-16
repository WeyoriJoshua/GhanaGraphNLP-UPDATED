"""Combined P2-02/P2-04/P2-05. Development only; read-only original cache."""
import argparse, itertools, json, os, sys, time, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from importlib.metadata import version

BASE=(0.,.003,.01,.03,.06,.1,.2,.4,.8)
FINE=(0.,.0003,.001,.002,.003,.01,.03,.06,.1,.2,.4,.8)
CONDS=('N1','N2','N3','N4')
GRIDS={n:(BASE if n in ('N1','N2') else FINE) for n in CONDS}
NULLS=20; DELETIONS=5; SHORTLIST=6; EPS=1e-6; SEED=20261209; PROBE=.01
CORE=('R2','R3','R4','R5'); DELETE=('I6_25','I6_50','I6_75')
KEYS=['outer_fold','language','direction','query_key','group_key','candidate_count']

def scale(x,n,stat=None):
    if n=='N1':return e.normalized_scores(x)
    if n=='N2':return x
    y=x.astype(np.float64)
    if n=='N3':mu=y.mean(1,keepdims=True);sd=y.std(1,keepdims=True)
    else:mu,sd=stat
    return ((y-mu)/np.maximum(sd,EPS)).astype(np.float32)
def moments(x):
    y=x.astype(np.float64);return float(y.mean()),float(y.std())
def metrics(s,pos):
    ranks=[]
    for row,p in zip(s,pos):
        v=max(row[i] for i in p); i=min(i for i in p if row[i]==v)
        ranks.append(1+np.count_nonzero(row>v)+np.count_nonzero(row[:i]==v))
    r=np.asarray(ranks);return r

def write_csv(p,d):
    # Stable schemas and row order across fresh and checkpoint-restored objects.
    order={'inner_weight_selection.csv':['outer_fold','condition','method','alpha','beta','gamma'],'boundary_audit.csv':['outer_fold','condition','method','coefficient'],'calibration_diagnostics.csv':['task','component'],'intervention_diagnostics.csv':['task','intervention','rep']}
    if p.name in order:d=d.sort_values(order[p.name],kind='stable').reindex(columns=sorted(d.columns))
    tmp=p.with_suffix(p.suffix+'.tmp'); d.to_csv(tmp,index=False);os.replace(tmp,p)
def keyseed(*args):return int(e.stablehash('|'.join(map(str,args)))[:15],16)
def prepare_graph(g,qs,cs,d):
    ve,vl,Be,Bl,T=g
    vs,vt,Bs,Bt=(ve,vl,Be,Bl) if d=='en_to_local' else (vl,ve,Bl,Be)
    left=normalize(vs.transform(qs),norm='l1')@normalize(Bs.T,norm='l1');right=normalize(Bt,norm='l1');cand=normalize(vt.transform(cs),norm='l2').T
    def calc(t,lo=0,hi=None):
        z=normalize(t if d=='en_to_local' else t.T,norm='l1');return (normalize(left[lo:hi]@z@right,norm='l2')@cand).toarray().astype(np.float32)
    return calc

def inventory(a,f,k,lang,d,fit,ev,status):
    name=f'outer{f}_'+('eval' if k==-1 else f'inner{k}')+f'_{lang}_{d}';folder=a.cache/name
    rec=e.load_json(folder/'COMPLETE.json');inv=e.load_json(folder/'inventory.json');qs,cs,groups,pos=e.inventory(ev,d)
    expected={'query_sha256':[e.stablehash(x) for x in qs],'candidate_sha256':[e.stablehash(x) for x in cs],'group_ids':groups,'positive_indices':pos,'fit_pair_ids_sha256':e.stablehash(json.dumps(sorted(fit.pair_id.tolist())))}
    e.require(inv==expected and e.digest(folder/'inventory.json')==rec['inventory_sha256'] and e.digest(folder/'COMPLETE.json')==status['tasks_detail'][name]['receipt_sha256'],'Inventory/receipt mismatch '+name)
    return name,folder,rec,inv,qs,cs,groups,pos

def task_data(a,f,k,lang,d,fit,ev,status,intervene):
    from alignment_core import build_alignment_graph, lexical_cosine
    name,folder,rec,inv,qs,cs,groups,pos=inventory(a,f,k,lang,d,fit,ev,status)
    en,loc,W,_,_=build_alignment_graph(fit,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=.025,top_k=6)
    qv,cv,w=(en,loc,W) if d=='en_to_local' else (loc,en,W.T.tocsr());T=normalize(w,norm='l1',axis=1);vec=e.fit_lexical(fit,d);cvec=vec.transform(cs)
    graph=e.build_graph(fit);t0=graph[-1];e.require(np.all(t0.data==1),'Expected unit translation weights; weight/strength aliases invalid otherwise')
    src,tgt=('english','target') if d=='en_to_local' else ('target','english');tq=sorted(fit[src].unique(),key=lambda x:e.stablehash('P2_N4_q:'+x))[:128];tc=sorted(fit[tgt].unique(),key=lambda x:e.stablehash('P2_N4_c:'+x))[:256];e.require(not set(tq)&set(qs) and not set(tc)&set(cs),'Calibration leakage')
    calcalc=prepare_graph(graph,tq,tc,d);stats={'D':moments(lexical_cosine(tq,tc,qv,cv,T,cap=12)),'C':moments((vec.transform(tq)@vec.transform(tc).T).toarray().astype(np.float32)),'G':moments(calcalc(t0))};stats['F']=stats['G']
    diagnostics=[];null=[];deleted={};seed=e.SEED+f*100000+(k*10000 if k>=0 else 0)+int(e.stablehash(lang+'|'+d)[:6],16)
    if intervene:
        # First five use precisely the historical graph swap seeds. All 20 independently initialized from original.
        for r in range(NULLS):
            s=seed+1009*r;g,log=e.rewire_translation(graph,s);t=g[-1];overlap=t0.multiply(t).nnz/t0.nnz
            e.require(np.array_equal(np.asarray(t0.sum(0)),np.asarray(t.sum(0))) and np.array_equal(np.asarray(t0.sum(1)),np.asarray(t.sum(1))),'Degree/strength failed');null.append(t);stats[f'RW{r}']=moments(calcalc(t));diagnostics.append(dict(task=name,intervention='I1_I5',rep=r,seed=s,edges=t.nnz,edge_fraction_changed=1-overlap,degree_preserved=True,strength_preserved=True,accepted_swaps=log['accepted_swaps'],attempted_swaps=log['attempted_swaps'],isolated_source=int(np.sum(np.asarray(t.sum(1))==0)),isolated_target=int(np.sum(np.asarray(t.sum(0))==0))))
        z=t0.tocoo()
        for r in range(DELETIONS):
            s=keyseed(SEED,name,'deletion',r);order=np.random.default_rng(s).permutation(t0.nnz)
            for fraction,id in zip((.25,.5,.75),DELETE):
                # nested deletion severity per replica; retain at least one edge
                ix=order[min(int(fraction*t0.nnz),t0.nnz-1):];t=sp.csr_matrix((z.data[ix],(z.row[ix],z.col[ix])),shape=z.shape);deleted.setdefault(id,[]).append(t);e.require(t0.multiply(t).nnz==t.nnz,'Deletion changed retained endpoints');diagnostics.append(dict(task=name,intervention=id,rep=r,seed=s,edges=t.nnz,edge_fraction_changed=1-t.nnz/t0.nnz,degree_preserved=bool(t.nnz==t0.nnz),strength_preserved=bool(t.nnz==t0.nnz),isolated_source=int(np.sum(np.asarray(t.sum(1))==0)),isolated_target=int(np.sum(np.asarray(t.sum(0))==0))))
        diagnostics.append(dict(task=name,intervention='I2_UNIT_WEIGHT_IDENTITY',rep=0,edges=t0.nnz,edge_fraction_changed=0.,degree_preserved=True,strength_preserved=True))
    calc=prepare_graph(graph,qs,cs,d) if intervene else None
    def chunks():
        end=0
        for fn,h in sorted(rec['chunks'].items()):
            lo,hi=map(int,fn.removesuffix('.npz').split('_')[1:]);e.require(lo==end and lo<hi<=len(qs) and e.digest(folder/fn)==h,'Chunk hash/coverage '+name);end=hi
            with np.load(folder/fn,allow_pickle=False) as z:
                arr={x:z[x] for x in ('E','G','F','C','D','G_raw','F_raw','P','RW')}
            raw={'D':lexical_cosine(qs[lo:hi],cs,qv,cv,T,cap=12),'C':(vec.transform(qs[lo:hi])@cvec.T).toarray().astype(np.float32),'G':arr['G_raw'],'F':arr['F_raw']}
            for j in ('D','C','G','F'):e.require(np.max(abs(scale(raw[j],'N1')-arr[j]))<=1e-5,'Score anchor '+j)
            if intervene:
                e.require(np.max(abs(calc(t0,lo,hi)-raw['G']))<=1e-7,'Prepared graph anchor')
                rws=[calc(t,lo,hi) for t in null];perms=[]
                for r in range(NULLS):
                    mat=np.empty_like(raw['G'])
                    for j,q in enumerate(qs[lo:hi]):
                        s=int(e.stablehash(f'P2_06:perm:{seed}:{lang}:{d}:{q}')[:15],16) if r==0 else keyseed(SEED,name,'perm',r,q)
                        mat[j]=raw['G'][j,np.random.default_rng(s).permutation(len(cs))]
                    e.require(np.array_equal(np.sort(mat,axis=1),np.sort(raw['G'],axis=1)),'Permutation invariant');perms.append(mat)
                e.require(np.max(abs(scale(perms[0],'N1')-arr['P']))<=1e-5,'Historical permutation anchor')
                for r in range(min(arr['RW'].shape[0],NULLS)):e.require(np.max(abs(scale(rws[r],'N1')-arr['RW'][r]))<=1e-5,'Historical rewire anchor')
                dels={id:[scale(calc(t,lo,hi),'N1') for t in ts] for id,ts in deleted.items()}
            allconds={};reps={}
            for n in CONDS:
                x={'E':arr['E'],'D':scale(raw['D'],n,stats['D']),'C':scale(raw['C'],n,stats['C'])}
                if intervene:
                    x.update(R2=scale(raw['G'],n,stats['G']),R5=scale(raw['F'],n,stats['F']))
                    rw=[scale(m,n,stats[f'RW{r}']) for r,m in enumerate(rws)];pm=[scale(m,n,stats['G']) for m in perms]
                    x.update(R3=np.mean(rw,axis=0,dtype=np.float32),R4=np.mean(pm,axis=0,dtype=np.float32))
                    if n=='N1':
                        for id,ms in dels.items():x[id]=np.mean(ms,axis=0,dtype=np.float32)
                        if k==-1:reps={'I1':rw,'I3':pm,**dels}
                e.require(all(m.shape==arr['E'].shape and np.isfinite(m).all() for m in x.values()),'Invalid score array');allconds[n]=x
            yield lo,hi,allconds,reps
        e.require(end==len(qs),'Missing chunks')
    return name,qs,cs,groups,pos,chunks,diagnostics,stats

def accumulate(tot,key,hits,nn):
    v=tot.setdefault(key,[0,0]);v[0]+=int(hits);v[1]+=nn

def base(x,a,b):return x['E']+a*x['D']+b*x['C']
def topgood(s,mask):return mask[np.arange(len(s)),s.argmax(1)].sum()
def chosen(rows):return min(rows,key=lambda r:(-r['inner_macro_success'],r['alpha']+r['beta']+r.get('gamma',0.),r['alpha'],r['beta'],r.get('gamma',0.)))
def payload_hash(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def cp_write(path,obj,signature):e.write_json(path,{'signature':signature,'payload':obj,'payload_sha256':payload_hash(obj)})
def cp_read(path,signature):
    if not path.exists():return None
    x=e.load_json(path);e.require(x['signature']==signature and x['payload_sha256']==payload_hash(x['payload']),'Checkpoint provenance/integrity mismatch');return x['payload']

def tune(a,f,splits,status,signature,out,baseline=None):
    phase='baseline' if baseline is None else 'residual';path=out/f'fold{f}_{phase}.json';prev=cp_read(path,signature)
    if prev is not None:return prev
    totals={};diagnostics=[];calibration=[];clock=time.perf_counter()
    shortlist={n:[(r['alpha'],r['beta']) for r in sorted([r for r in baseline['rows'] if r['condition']==n],key=lambda r:(-r['inner_macro_success'],r['alpha']+r['beta'],r['alpha'],r['beta']))[:SHORTLIST]] for n in CONDS} if baseline else {n:list(itertools.product(GRIDS[n],repeat=2)) for n in CONDS}
    for k,tr,ev in splits:
        e.check_split(tr,ev)
        for lang in sorted(ev.language.unique()):
            for d in e.DIRECTIONS:
                name,qs,cs,groups,pos,chunks,diag,stats=task_data(a,f,k,lang,d,tr[tr.language==lang],ev[ev.language==lang],status,baseline is not None);diagnostics.extend(diag)
                calibration.extend(dict(task=name,component=j,mean=v[0],std=v[1]) for j,v in stats.items())
                for lo,hi,conds,_ in chunks():
                    mask=np.zeros((hi-lo,len(cs)),bool)
                    for j,p in enumerate(pos[lo:hi]):mask[j,p]=True
                    for n,x in conds.items():
                        for aa,bb in shortlist[n]:
                            b=base(x,aa,bb)
                            if baseline is None:accumulate(totals,(n,'R1',aa,bb,0.,lang,d),topgood(b,mask),hi-lo)
                            else:
                                for model in CORE+(DELETE if n=='N1' else ()):
                                    for gg in GRIDS[n]:accumulate(totals,(n,model,aa,bb,gg,lang,d),topgood(b+gg*x[model],mask),hi-lo)
                print(f'{phase}: {name}',flush=True)
    rows=[];agg={}
    for (n,m,aa,bb,gg,l,d),(h,c) in totals.items():agg.setdefault((n,m,aa,bb,gg),[]).append(h/c)
    for (n,m,aa,bb,gg),v in agg.items():e.require(len(v)==10,'Missing inner task');rows.append(dict(outer_fold=f,condition=n,method=m,alpha=aa,beta=bb,gamma=gg,inner_macro_success=float(np.mean(v))))
    picks={}
    for n in CONDS:
        picks[n]={}
        if baseline is None:picks[n]['R1']=chosen([r for r in rows if r['condition']==n])
        else:
            r1=baseline['picks'][n]['R1'];pair=(r1['alpha'],r1['beta']);picks[n]['R1']=r1
            for m in CORE+(DELETE if n=='N1' else ()):
                rr=[r for r in rows if r['condition']==n and r['method']==m];picks[n]['OPT_'+m]=chosen(rr)
                if m=='R2':picks[n]['FIX_R2']=chosen([r for r in rr if (r['alpha'],r['beta'])==pair])
            for m in CORE[1:]+(DELETE if n=='N1' else ()):
                g=picks[n]['FIX_R2']['gamma'];picks[n]['FIX_'+m]=next(r for r in rows if r['condition']==n and r['method']==m and (r['alpha'],r['beta'],r['gamma'])==(*pair,g))
    result={'rows':rows,'picks':picks,'diagnostics':diagnostics,'calibration':calibration,'seconds':time.perf_counter()-clock,'shortlist':{n:[list(x) for x in v] for n,v in shortlist.items()}};cp_write(path,result,signature);return result

def evaluate(a,f,tr,ev,status,signature,out,baseline,residual,old):
    # Each outer task checkpoint is independently hashed; completed folds need no rerun.
    e.check_split(tr,ev);files=[];records=[];cal=[]
    for lang in sorted(ev.language.unique()):
        for d in e.DIRECTIONS:
            name=f'outer{f}_eval_{lang}_{d}';p=out/f'{name}.csv';receipt=out/f'{name}.json';saved=cp_read(receipt,signature)
            if saved is not None:
                e.require(e.digest(p)==saved['sha256'],'Outer task checksum mismatch');files.append(p);records.extend(saved['diagnostics']);cal.extend(saved['calibration']);continue
            clock=time.perf_counter();name,qs,cs,groups,pos,chunks,diag,stats=task_data(a,f,-1,lang,d,tr[tr.language==lang],ev[ev.language==lang],status,True);frames=[]
            for lo,hi,conds,reps in chunks():
                frame=dict(outer_fold=f,language=lang,direction=d,query_key=[e.stablehash(x) for x in qs[lo:hi]],group_key=groups[lo:hi],candidate_count=len(cs));pp=pos[lo:hi]
                def add(id,s,ref=None,graph=None,auth=None):
                    r=metrics(s,pp);frame[id+'_rank']=r;frame[id+'_top1']=s.argmax(1)
                    if ref is not None:
                        t=ref.argmax(1);v=s[np.arange(len(s)),t];frame[id+'_baseline_top_rank']=1+(s>v[:,None]).sum(1)+((s==v[:,None])&(np.arange(s.shape[1])[None,:]<t[:,None])).sum(1)
                    if graph is not None:
                        x=graph.astype(np.float64);y=auth.astype(np.float64);x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True);den=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1);frame[id+'_score_corr']=np.divide((x*y).sum(1),den,out=np.full(len(x),np.nan),where=den>0)
                for n,x in conds.items():
                    picks=residual['picks'][n];r1=picks['R1'];b=base(x,r1['alpha'],r1['beta']);add(n+'_R0',x['E']);add(n+'_R1',b)
                    # Replay old R1 at its previously chosen coefficients, not the newly tuned fine grid.
                    aa,bb=old['selected_weights'][str(f)][n]['EDC'];add(n+'_ANCHOR',base(x,aa,bb))
                    for id,pick in picks.items():
                        if id=='R1':continue
                        mode,m=id.split('_',1);g=x[m];s=base(x,pick['alpha'],pick['beta'])+pick['gamma']*g
                        add(n+'_'+id,s,b,g,x['R2'])
                        if mode=='FIX' and m=='R5':
                            other=b+pick['gamma']*x['R2'];err=np.abs(s-other);frame[n+'_flat_fused_max_error']=err.max(1);frame[n+'_flat_component_max_error']=np.abs(g-x['R2']).max(1)
                            e.require(np.max(err)<=max(1e-6, pick['gamma']*1e-3),'Flat fused score tolerance')
                    if n=='N1':
                        # Nonzero historical graph coefficient, diagnostic only, not tuned against outer outcomes.
                        for m in CORE+DELETE:add('N1_PROBE_'+m,b+PROBE*x[m],b,x[m],x['R2'])
                        gamma=picks['FIX_R2']['gamma']
                        for id,ms in reps.items():
                            for r,g in enumerate(ms):
                                add(f'N1_FIX_{id}_rep{r:02d}',b+gamma*g,b,g,x['R2'])
                                add(f'N1_PROBE_{id}_rep{r:02d}',b+PROBE*g)
                frames.append(pd.DataFrame(frame))
            df=pd.concat(frames,ignore_index=True);write_csv(p,df);c=[dict(task=name,component=j,mean=v[0],std=v[1]) for j,v in stats.items()];cp_write(receipt,{'sha256':e.digest(p),'diagnostics':diag,'calibration':c,'seconds':time.perf_counter()-clock},signature);files.append(p);records.extend(diag);cal.extend(c);print('outer:',name,flush=True)
    return files,records,cal

def report(pred,contrasts,reps):
    # Bootstrap global groups jointly across ten tasks. Pointwise percentile CI and centered-bootstrap p.
    groups=sorted(pred.group_key.unique());tasks=sorted(set(zip(pred.language,pred.direction)));gi={g:i for i,g in enumerate(groups)};ti={t:i for i,t in enumerate(tasks)};g=pred.group_key.map(gi).to_numpy();t=np.array([ti[x] for x in zip(pred.language,pred.direction)]);count=np.zeros((len(groups),len(tasks)));np.add.at(count,(g,t),1)
    allrows=[];taskrows=[]
    # chunk contrasts to bound RAM; restart same RNG for shared draws
    for start in range(0,len(contrasts),16):
        block=contrasts[start:start+16];ds=np.stack([(pred[a+'_rank'].to_numpy()==1).astype(float)-(pred[b+'_rank'].to_numpy()==1) for a,b in block],axis=1);num=np.zeros((len(groups),len(tasks),len(block)));np.add.at(num,(g,t),ds);rng=np.random.default_rng(SEED);samples=[]
        for i in range(0,reps,32):
            w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=min(32,reps-i));den=w@count;valid=(den>0).all(1);nn=(w@num.reshape(len(groups),-1)).reshape(len(w),len(tasks),len(block));samples.extend((nn[valid]/den[valid,:,None]).mean(axis=1)*100)
        samples=np.array(samples);e.require(len(samples)>=.95*reps,'Too few valid bootstrap draws')
        for j,(a,b) in enumerate(block):
            ar=pred[a+'_rank'].to_numpy();br=pred[b+'_rank'].to_numpy();x=ar==1;y=br==1;cor=x&~y;harm=~x&y;delta=100*np.mean([ds[t==k,j].mean() for k in range(len(tasks))]);s=samples[:,j];l,h=np.quantile(s,[.025,.975]);l90,h90=np.quantile(s,[.05,.95]);p=(1+np.count_nonzero(np.abs(s-delta)>=abs(delta)))/(len(s)+1)
            row=dict(contrast=a+'-'+b,delta_pp=delta,ci95_low_pp=l,ci95_high_pp=h,ci90_low_pp=l90,ci90_high_pp=h90,bootstrap_valid=len(s),p_centered=p,corrections=int(cor.sum()),regressions=int(harm.sum()),preserved_success=int((x&y).sum()),preserved_failure=int((~x&~y).sum()),macro_correction_pct=100*np.mean([cor[t==k].mean() for k in range(len(tasks))]),macro_regression_pct=100*np.mean([harm[t==k].mean() for k in range(len(tasks))]),top1_change_pct=100*np.mean(pred[a+'_top1']!=pred[b+'_top1']),mean_abs_relevant_rank_shift=float(np.mean(abs(ar-br))))
            for margin in (.1,.25,.5):row[f'equiv_{margin:g}pp_90CI']=bool(l90>-margin and h90<margin)
            allrows.append(row)
            for k,(lang,d) in enumerate(tasks):
                ix=t==k;taskrows.append(dict(contrast=a+'-'+b,language=lang,direction=d,queries=int(ix.sum()),corrections=int(cor[ix].sum()),regressions=int(harm[ix].sum()),preserved_success=int((x[ix]&y[ix]).sum()),preserved_failure=int((~x[ix]&~y[ix]).sum()),delta_pp=100*ds[ix,j].mean()))
    # Prespecified two-mode family of 6 principal N1 contrasts; Holm across both modes.
    primary={f'N1_{mode}_R2-N1_'+(f'{mode}_{r}' if r!='R1' else 'R1') for mode in ('FIX','OPT') for r in ('R1','R3','R4')}
    family=sorted([r for r in allrows if r['contrast'] in primary],key=lambda r:r['p_centered']);e.require(len(family)==6,'Primary family missing');running=0.
    for i,r in enumerate(family):running=max(running,min(1.,(len(family)-i)*r['p_centered']));r['holm_p']=running
    return pd.DataFrame(allrows),pd.DataFrame(taskrows)

def pack(out,artifacts):
    zipout=out.parent/(out.name+'_RESULTS.zip');tmp=zipout.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in artifacts+['BATCH_A_STATUS.json']:z.write(out/n,n)
    with zipfile.ZipFile(tmp) as z:e.require(z.testzip() is None,'Results ZIP CRC failure')
    os.replace(tmp,zipout);return zipout

def main():
    global e
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('cache',type=Path);p.add_argument('--normalization',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--allow-smoke',action='store_true');p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args();sys.path.insert(0,str(a.engine.resolve()));import score_engine as e
    cfg=e.load_json(a.cache/'CONFIG.json');status=e.load_json(a.cache/'RUN_STATUS.json');old=e.load_json(a.normalization);smoke=cfg['backend']=='hash-smoke';e.require((smoke and a.allow_smoke and old['scope']=='SMOKE_ONLY_NOT_RESEARCH') or (not smoke and cfg['backend']=='e5' and cfg['revision']=='d128750597153bb5987e10b1c3493a34e5a4502a' and old['scope']=='DEVELOPMENT_NORMALIZATION_NOT_CONFIRMATORY'),'Pinned cache and prior normalization required');e.require(a.bootstrap>=100 and (smoke or a.bootstrap>=2000),'Bootstrap count too small')
    e.require(status['status']=='SCORE_CACHE_COMPLETE' and e.digest(a.cache/'CONFIG.json')==status['config_sha256'] and e.digest(a.cache/'RUN_STATUS.json')==old['cache_status_sha256'] and cfg['engine_sha256']==e.digest(a.engine/'score_engine.py') and cfg['sources']==e.SOURCES and cfg['train_sha256']==e.TRAIN and cfg['archive_sha256']==e.ARCHIVE,'Provenance mismatch')
    e.require(all(cfg['versions'][n]==version(n) for n in ('numpy','pandas','scipy','scikit-learn')),'Scientific dependency versions changed from the verified cache; restore the frozen environment')
    priorq=a.normalization.parent/'query_metrics.csv'
    if not smoke:e.require(e.digest(priorq)==old['artifacts']['query_metrics.csv'],'Prior normalization query artifact mismatch')
    df=e.load_data(a.archive)
    if smoke:
        gs=set()
        for _,d in df.groupby('language'):gs.update(sorted(d.overlap_group_id.unique(),key=e.stablehash)[:cfg['smoke_groups_per_language']])
        df=df[df.overlap_group_id.isin(gs)].copy()
    e.require(len(df)==cfg['pairs'] and df.overlap_group_id.nunique()==cfg['groups'],'Population mismatch');out=a.output;out.mkdir(parents=True,exist_ok=True);sig={'cache_status_sha256':e.digest(a.cache/'RUN_STATUS.json'),'prior_sha256':e.digest(a.normalization),'script_sha256':e.digest(Path(__file__)),'grids':{n:list(v) for n,v in GRIDS.items()},'shortlist':SHORTLIST,'probe_gamma':PROBE,'nulls':NULLS,'deletions':DELETIONS,'bootstrap':a.bootstrap,'versions':{n:version(n) for n in ('numpy','pandas','scipy','scikit-learn')},'scope':'SMOKE_ONLY_NOT_RESEARCH' if smoke else 'DEVELOPMENT_BATCH_A_NOT_CONFIRMATORY'}
    conf=out/'BATCH_CONFIG.json'
    if conf.exists():e.require(e.load_json(conf)==sig,'Config changed; new output required')
    else:e.write_json(conf,sig)
    if (out/'BATCH_A_STATUS.json').exists():
        done=e.load_json(out/'BATCH_A_STATUS.json');e.require(done['config']==sig and all(e.digest(out/n)==h for n,h in done['artifacts'].items()),'Completed result integrity failed');print('Already completed; all artifact hashes verified.',pack(out,list(done['artifacts'])));return
    splits=list(e.split_iter(df));files=[];diag=[];cal=[];tuning=[];picks={};timings=[]
    for f in range(3):
        inner=[(k,tr,ev) for ff,k,tr,ev in splits if ff==f and k>=0];_,_,tr,ev=next(s for s in splits if s[0]==f and s[1]==-1)
        b=tune(a,f,inner,status,sig,out);r=tune(a,f,inner,status,sig,out,b);pp,dd,cc=evaluate(a,f,tr,ev,status,sig,out,b,r,old);files+=pp;diag+=r['diagnostics']+dd;cal+=r['calibration']+cc;tuning+=b['rows']+r['rows'];picks[str(f)]=r['picks'];timings.extend([dict(fold=f,stage='baseline',seconds=b['seconds']),dict(fold=f,stage='residual',seconds=r['seconds'])])
    pred=pd.concat([pd.read_csv(p) for p in files],ignore_index=True);e.require(not pred.duplicated(KEYS[:4]).any() and pred.group_key.nunique()==cfg['groups'] and len(files)==30 and (smoke or len(pred)==37080),'Outer inventory failure')
    mids=[c[:-5] for c in pred if c.endswith('_rank') and not c.endswith('_baseline_top_rank')];e.require(all(pred[m+'_rank'].between(1,pred.candidate_count).all() for m in mids),'Invalid ranks');met={m:pd.DataFrame({'language':pred.language,'direction':pred.direction,'success':pred[m+'_rank']==1,'mrr':1/pred[m+'_rank'],'hit10':pred[m+'_rank']<=10}).groupby(['language','direction']).mean() for m in mids};macro={m:{k:float(v) for k,v in t.mean().items()} for m,t in met.items()};anchor=max(abs(macro[n+'_ANCHOR'][k]-old['macro'][n+'_EDC_'+k]) for n in CONDS for k in ('success','mrr','hit10'));e.require(anchor<=1e-12,'Prior normalization anchor mismatch')
    prior_query_error=None
    if not smoke:
        prev=pd.read_csv(priorq);j=pred.merge(prev,on=KEYS,validate='one_to_one');e.require(len(j)==len(pred)==len(prev),'Prior query inventory mismatch');errors=[]
        for n in CONDS:
            rr=j[n+'_ANCHOR_rank'];errors.extend([float(np.max(abs((rr==1).astype(int)-j[n+'_EDC_success']))),float(np.max(abs(1/rr-j[n+'_EDC_mrr']))),float(np.max(abs((rr<=10).astype(int)-j[n+'_EDC_hit10'])))])
        prior_query_error=max(errors);e.require(prior_query_error<=1e-12,'Prior query metrics mismatch')
    flat={}
    for n in CONDS:
        flat[n]={'fixed_top1_disagreements':int((pred[n+'_FIX_R2_top1']!=pred[n+'_FIX_R5_top1']).sum()),'fixed_relevant_rank_disagreements':int((pred[n+'_FIX_R2_rank']!=pred[n+'_FIX_R5_rank']).sum()),'max_fused_error':float(pred[n+'_flat_fused_max_error'].max()),'max_scaled_graph_error':float(pred[n+'_flat_component_max_error'].max())}
    contrasts=[]
    for n in CONDS:
        for mode in ('FIX','OPT'):
            for m in CORE+(DELETE if n=='N1' else ()):
                contrasts.append((n+'_'+mode+'_'+m,n+'_R1'))
                if m!='R2':contrasts.append((n+'_'+mode+'_R2',n+'_'+mode+'_'+m))
    for n in CONDS:contrasts.append((n+'_R1',n+'_R0'))
    for m in CORE+DELETE:
        contrasts.append(('N1_PROBE_'+m,'N1_R1'))
        if m!='R2':contrasts.append(('N1_PROBE_R2','N1_PROBE_'+m))
    # Individual realization variability, at the selected coefficient and nonzero diagnostic.
    for m in mids:
        if '_rep' in m:contrasts.extend([(m,'N1_R1'),('N1_PROBE_R2' if '_PROBE_' in m else 'N1_FIX_R2',m)])
    contrasts=list(dict.fromkeys(contrasts));ct,taskct=report(pred,contrasts,a.bootstrap)
    taskmetrics=pd.concat([v.reset_index().assign(method=m) for m,v in met.items()],ignore_index=True)
    # Store only consolidated outputs in transfer ZIP; checkpoints remain local.
    write_csv(out/'query_ranks.csv',pred);write_csv(out/'task_metrics.csv',taskmetrics);write_csv(out/'contrasts.csv',ct);write_csv(out/'task_contrasts.csv',taskct);write_csv(out/'inner_weight_selection.csv',pd.DataFrame(tuning));write_csv(out/'intervention_diagnostics.csv',pd.DataFrame(diag));write_csv(out/'calibration_diagnostics.csv',pd.DataFrame(cal));write_csv(out/'timings.csv',pd.DataFrame(timings));
    boundary=[]
    for f,ns in picks.items():
        for n,ms in ns.items():
            for m,r in ms.items():
                for c in ('alpha','beta','gamma'):
                    if c=='gamma' and m=='R1':continue
                    v=r[c];boundary.append(dict(outer_fold=int(f),condition=n,method=m,coefficient=c,value=v,zero=v==0,smallest_positive=v==GRIDS[n][1],upper_boundary=v==GRIDS[n][-1]))
    write_csv(out/'boundary_audit.csv',pd.DataFrame(boundary))
    for p in files:
        q=e.load_json(p.with_suffix('.json'))['payload'];timings.append(dict(task=p.stem,stage='outer',seconds=q['seconds']))
    write_csv(out/'timings.csv',pd.DataFrame(timings))
    artifacts=['boundary_audit.csv','BATCH_CONFIG.json','query_ranks.csv','task_metrics.csv','contrasts.csv','task_contrasts.csv','inner_weight_selection.csv','intervention_diagnostics.csv','calibration_diagnostics.csv','timings.csv'];summary={'config':sig,'scope':sig['scope'],'outer_queries':len(pred),'groups':int(pred.group_key.nunique()),'outer_tasks':len(files),'prior_normalization_anchor_max_abs':anchor,'prior_normalization_query_error':prior_query_error,'flat_equivalence':flat,'selected_weights':picks,'macro':macro,'contrasts':len(ct),'primary_contrasts':ct[ct.holm_p.notna()].to_dict('records'),'artifacts':{n:e.digest(out/n) for n in artifacts},'limitations':['R-OPT is equal-budget restricted joint optimization over six best baseline coefficient pairs crossed with full gamma grid, not exhaustive 3D optimization. All pairs chosen on inner data only.','R3 and R4 average scaled scores across 20 realizations before ranking; individual realization variability separately reported for N1 FIX. Deletion is N1 only, 5 replicas per nested severity for computational economy.','I2 exact no-op: all translation edges unit weight. I5 same as I1: translation strengths equal degrees. Does not preserve all projected operator strengths. No claim of uniform null.','N1 primary prespecified historical scaling; N2-N4 sensitivity. N3 uses candidate pool; N4 in-sample deterministic fitting calibration. Fine lower grid for N3/N4.','Group bootstrap conditional on fitted pipelines; centered bootstrap approximate p with Holm across 6 N1 primary contrasts. Practical margin sensitivity (0.1, 0.25, 0.5 pp) not confirmatory equivalence thresholds.','Nonzero N1 probe gamma=0.01 is descriptive structural sensitivity, not a selected policy. I4 is R1; I2 is authentic and I5 is I1 for unit-weight edges.','Optional learned selector omitted; earlier negative result retained. No protected evaluation.']};e.write_json(out/'BATCH_A_STATUS.json',summary)
    print('BATCH_A_COMPLETE',pack(out,artifacts),flush=True)
if __name__=='__main__':main()

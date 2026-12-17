"""Group-nested supervision sensitivity on fixed evaluation pools. N1, R-FIX, descriptive probes."""
import itertools, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer

GRID=(0.,.003,.01,.03,.06,.1,.2,.4,.8)
SEEDS=(20261210,20261211,20261212)
FRACTIONS=(.10,.25,.50)
PROBE=.01
NULLS=20
KEYS=['outer_fold','language','direction','query_key','group_key','candidate_count']
METHODS=('R0','R1','R2','R3','R4','P2','P3','P4')

def seed(*a):return int(hashlib.sha256('|'.join(map(str,a)).encode()).hexdigest()[:15],16)
def subset(df,fraction,s):
    groups=sorted(df.overlap_group_id.unique(),key=lambda g:(seed('B-subset',s,g),g))
    keep=set(groups[:max(1,int(np.ceil(fraction*len(groups))))]);return df[df.overlap_group_id.isin(keep)]
def rank(s,pos):
    out=[]
    for row,p in zip(s,pos):
        v=max(row[i] for i in p);i=min(i for i in p if row[i]==v)
        out.append(1+np.count_nonzero(row>v)+np.count_nonzero(row[:i]==v))
    return np.array(out,dtype=np.int32)
def atomic_csv(d,p):
    # JSON checkpoints restore mappings with sorted keys. Canonicalize diagnostic CSV schemas.
    if p.name in ('inner_weight_selection.csv','subset_counts.csv','rewire_diagnostics.csv'):
        d=d.reindex(columns=sorted(d.columns))
    t=p.with_suffix('.tmp');d.to_csv(t,index=False);os.replace(t,p)
def inv(e,cache,status,f,k,lang,d,fit,ev):
    name=f'outer{f}_'+('eval' if k==-1 else f'inner{k}')+f'_{lang}_{d}';folder=cache/name
    rec=e.load_json(folder/'COMPLETE.json');inventory=e.load_json(folder/'inventory.json');qs,cs,groups,pos=e.inventory(ev,d)
    expected={'query_sha256':[e.stablehash(x) for x in qs],'candidate_sha256':[e.stablehash(x) for x in cs],'group_ids':groups,'positive_indices':pos,'fit_pair_ids_sha256':e.stablehash(json.dumps(sorted(fit.pair_id.tolist())))}
    e.require(inventory==expected and e.digest(folder/'inventory.json')==rec['inventory_sha256'] and e.digest(folder/'COMPLETE.json')==status['tasks_detail'][name]['receipt_sha256'],'Inventory mismatch '+name)
    return name,folder,rec,qs,cs,groups,pos

def chunks(e,cache,status,f,k,lang,d,fit,ev,reduced,condition,intervene):
    from alignment_core import build_alignment_graph,lexical_cosine
    name,folder,rec,qs,cs,groups,pos=inv(e,cache,status,f,k,lang,d,fit,ev)
    graph=None;direct=None;vec=None;cvec=None;diag=[];rw=[]
    if len(reduced):
        graph=e.build_graph(reduced);en,loc,W,_,a=build_alignment_graph(reduced,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=.025,top_k=6)
        qv,cv,w=(en,loc,W) if d=='en_to_local' else (loc,en,W.T.tocsr())
        if w.nnz:direct=normalize(w,norm='l1')
        # Only a genuinely empty character vocabulary is treated as a zero-evidence scorer.
        try:vec=e.fit_lexical(reduced,d);cvec=vec.transform(cs)
        except ValueError as ex:
            if 'empty vocabulary' not in str(ex):raise
            vec=None
        if intervene:
            for r in range(NULLS):
                g,log=e.rewire_translation(graph,seed('B-rewire',condition,name,r));t0=graph[-1];t=g[-1]
                ok=np.array_equal(np.asarray(t0.sum(0)),np.asarray(t.sum(0))) and np.array_equal(np.asarray(t0.sum(1)),np.asarray(t.sum(1)))
                e.require(ok,'Degree invariant');rw.append(g);diag.append(dict(task=name,rep=r,edges=t.nnz,changed=1-t0.multiply(t).nnz/t0.nnz,degree_preserved=bool(ok)))
    else:a={'retained_links':0,'english_vocab':0,'target_vocab':0}
    counts=dict(task=name,outer_fold=f,inner_fold=k,language=lang,direction=d,fit_pairs=len(fit),fit_groups=fit.overlap_group_id.nunique(),subset_pairs=len(reduced),subset_groups=reduced.overlap_group_id.nunique(),retained_links=a['retained_links'],english_vocab=a['english_vocab'],target_vocab=a['target_vocab'])
    def stream():
        end=0
        for fn,h in sorted(rec['chunks'].items()):
            lo,hi=map(int,fn.removesuffix('.npz').split('_')[1:]);e.require(lo==end and hi<=len(qs) and e.digest(folder/fn)==h,'Chunk integrity '+name);end=hi
            with np.load(folder/fn,allow_pickle=False) as z:E=z['E'];anchors={j:z[j] for j in ('D','C','G')} if len(fit)==len(reduced) else None
            zeros=np.zeros_like(E);q=qs[lo:hi]
            rawD=lexical_cosine(q,cs,qv,cv,direct,cap=12) if direct is not None else zeros
            rawC=(vec.transform(q)@cvec.T).toarray().astype(np.float32) if vec is not None else zeros
            rawG=e.graph_score_matrix(graph,q,cs,d) if graph is not None else zeros
            D,C,G=map(e.normalized_scores,(rawD,rawC,rawG))
            if anchors is not None:
                for j,m in zip(('D','C','G'),(D,C,G)):e.require(np.max(abs(m-anchors[j]))<=1e-5,'Full-fit anchor '+j)
            x={'E':E,'D':D,'C':C,'G':G,'D_available':np.any(rawD!=0,axis=1),'C_available':np.any(rawC!=0,axis=1),'G_available':np.any(rawG!=0,axis=1)}
            if intervene:
                x['RW']=np.mean([e.normalized_scores(e.graph_score_matrix(g,q,cs,d)) for g in rw],axis=0,dtype=np.float32) if rw else zeros
                pm=[]
                for r in range(NULLS):
                    mat=np.stack([row[np.random.default_rng(seed('B-perm',condition,name,r,qq)).permutation(len(cs))] for row,qq in zip(G,q)])
                    e.require(np.array_equal(np.sort(mat,axis=1),np.sort(G,axis=1)),'Permutation invariant');pm.append(mat)
                x['P']=np.mean(pm,axis=0,dtype=np.float32)
            e.require(all(np.isfinite(v).all() for v in x.values()),'Nonfinite scores');yield lo,hi,x
        e.require(end==len(qs),'Incomplete chunks')
    return name,qs,cs,groups,pos,counts,diag,stream

def winner(rows):return min(rows,key=lambda r:(-r['objective'],r['alpha']+r['beta']+r['gamma'],r['alpha'],r['beta'],r['gamma']))
def run_condition(e,cache,status,splits,out,fraction,s,condition,signature):
    out.mkdir(parents=True,exist_ok=True);frames=[];tuning=[];receipts=[];diagnostics=[]
    for f in range(3):
        inner=[(k,tr,ev) for ff,k,tr,ev in splits if ff==f and k>=0];_,_,tr,ev=next(x for x in splits if x[0]==f and x[1]==-1)
        for k,fit,val in inner+[(-1,tr,ev)]:e.check_split(fit,val)
        selected=None
        for phase in ('base','graph'):
            file=out/f'fold{f}_{phase}.json'
            if file.exists():
                obj=e.load_json(file);e.require(obj['signature']==signature and obj['payload_sha256']==hashlib.sha256(json.dumps(obj['payload'],sort_keys=True).encode()).hexdigest(),'Tuning checkpoint mismatch');payload=obj['payload']
            else:
                totals={};rs=[]
                for k,fit,val in inner:
                    sub=subset(fit,fraction,s)
                    for lang in sorted(val.language.unique()):
                        for d in e.DIRECTIONS:
                            _,qs,cs,groups,pos,rc,_,stream=chunks(e,cache,status,f,k,lang,d,fit[fit.language==lang],val[val.language==lang],sub[sub.language==lang],condition,False);rs.append(rc)
                            settings=[(aa,bb,0.) for aa,bb in itertools.product(GRID,repeat=2)] if phase=='base' else [(selected['alpha'],selected['beta'],gg) for gg in GRID]
                            for lo,hi,x in stream():
                                mask=np.zeros((hi-lo,len(cs)),bool)
                                for j,p in enumerate(pos[lo:hi]):mask[j,p]=True
                                for aa,bb,gg in settings:
                                    scores=x['E']+aa*x['D']+bb*x['C']+gg*x['G'];key=(aa,bb,gg,lang,d);v=totals.setdefault(key,[0,0]);v[0]+=int(mask[np.arange(hi-lo),scores.argmax(1)].sum());v[1]+=hi-lo
                agg={}
                for (aa,bb,gg,l,d),(h,n) in totals.items():agg.setdefault((aa,bb,gg),[]).append(h/n)
                rows=[dict(outer_fold=f,phase=phase,alpha=aa,beta=bb,gamma=gg,objective=float(np.mean(v))) for (aa,bb,gg),v in agg.items() if len(v)==10];e.require(len(rows)==len(settings),'Incomplete tuning grid');payload={'rows':rows,'winner':winner(rows),'receipts':rs};e.write_json(file,{'signature':signature,'payload':payload,'payload_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()})
            selected=payload['winner'];tuning.extend(payload['rows']);
            if phase=='base':receipts.extend(payload['receipts'])
        sub=subset(tr,fraction,s)
        for lang in sorted(ev.language.unique()):
            for d in e.DIRECTIONS:
                name=f'outer{f}_eval_{lang}_{d}';p=out/(name+'.csv');r=out/(name+'.json')
                if r.exists():
                    rec=e.load_json(r);e.require(rec['signature']==signature and e.digest(p)==rec['sha256'],'Prediction checkpoint mismatch')
                else:
                    _,qs,cs,groups,pos,rc,diag,stream=chunks(e,cache,status,f,-1,lang,d,tr[tr.language==lang],ev[ev.language==lang],sub[sub.language==lang],condition,True);pieces=[]
                    for lo,hi,x in stream():
                        b=x['E']+selected['alpha']*x['D']+selected['beta']*x['C'];g=selected['gamma'];mat={'R0':x['E'],'R1':b,'R2':b+g*x['G'],'R3':b+g*x['RW'],'R4':b+g*x['P'],'P2':b+PROBE*x['G'],'P3':b+PROBE*x['RW'],'P4':b+PROBE*x['P']};data=dict(outer_fold=f,language=lang,direction=d,query_key=[e.stablehash(q) for q in qs[lo:hi]],group_key=groups[lo:hi],candidate_count=len(cs))
                        for m,v in mat.items():data[m+'_rank']=rank(v,pos[lo:hi]);data[m+'_top1']=v.argmax(1)
                        for j in ('D','C','G'):data[j+'_available']=x[j+'_available']
                        pieces.append(pd.DataFrame(data))
                    atomic_csv(pd.concat(pieces,ignore_index=True),p);rec=dict(signature=signature,sha256=e.digest(p),counts=rc,diagnostics=diag);e.write_json(r,rec)
                frames.append(pd.read_csv(p));receipts.append(rec['counts']);diagnostics.extend(rec['diagnostics']);print(condition,name,flush=True)
    q=pd.concat(frames,ignore_index=True);q['condition']=condition;q['fraction']=fraction;q['seed']=s
    for rows in (tuning,receipts,diagnostics):
        for r in rows:r.update(condition=condition,fraction=fraction,subset_seed=s)
    return q,tuning,receipts,diagnostics

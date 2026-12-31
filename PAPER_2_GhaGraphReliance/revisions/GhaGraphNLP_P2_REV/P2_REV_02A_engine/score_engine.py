"""P2_REV_02A score cache builder. Smoke scores are NOT research evidence."""
import argparse, hashlib, io, json, os, platform, sys, zipfile
from pathlib import Path
from importlib.metadata import version
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from p2_04_reference import Encoder, build_graph, graph_score_matrix, fold_labels, stablehash
from p2_05_reference import rewire_translation, normalized_scores
from run_p2_matched import fit_lexical, rank_metrics, SEED, DIRECTIONS
from alignment_core import build_alignment_graph, lexical_cosine, diffusion

ARCHIVE='371fa44ac2bbadc5ab9a7c69f4fea995f02d52a7cf18ca21e9d4bad9d6571002'
TRAIN='e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5'
SOURCES={'alignment_core.py':'c30a77957974f319858ebc2060d3c99f6cbb0ce09ecad9047f21639930ce60eb','p2_04_reference.py':'c6649159832f2719fe0083461a3a5ce04fd12a778fc97a3ab526c44af2299942','p2_05_reference.py':'86302f15ea786b4e13b8fe1522d791df080f6b767444370eef06a88702bf6c22','run_p2_matched.py':'c04c3f251a53fa8a5dfd71834c90e8d5f0c8a66cfa1f0f07f88a69995495735b'}
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def require(condition, message):
    if not condition: raise RuntimeError(message)
def write_json(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8'); os.replace(tmp,p)
def load_json(p): return json.loads(p.read_text(encoding='utf-8'))
def load_data(archive):
    require(digest(archive)==ARCHIVE,'Archive hash mismatch')
    for name,h in SOURCES.items(): require(digest(Path(__file__).parent/name)==h,'Historical source mismatch: '+name)
    with zipfile.ZipFile(archive) as z:
        root=next(n.rsplit('/scripts/',1)[0] for n in z.namelist() if n.endswith('/run_p2_matched.py'))
        b=z.read(root+'/inputs/train.csv')
    require(hashlib.sha256(b).hexdigest()==TRAIN,'Training hash mismatch')
    df=pd.read_csv(io.BytesIO(b),keep_default_na=False,encoding='utf-8-sig',dtype=str)
    require(len(df)==18561 and df.overlap_group_id.nunique()==9893 and df.pair_id.is_unique and df.partition.eq('train').all(),'Training identity/schema failure')
    require(df[['english','target','overlap_group_id']].apply(lambda s:s.str.strip().ne('').all()).all(),'Blank data')
    return df

def split_iter(df):
    o=fold_labels(df,3,'outer')
    for f in range(3):
        tr,ev=df[o!=f],df[o==f]; i=fold_labels(tr,2,f'inner-{f}')
        for k in range(2): yield f,k,tr[i!=k],tr[i==k]
        yield f,-1,tr,ev

def check_split(tr,ev):
    for cols in [['overlap_group_id'],['pair_id'],['language','english','target'],['english'],['language','target']]:
        require(not (set(tr[cols].itertuples(index=False,name=None))&set(ev[cols].itertuples(index=False,name=None))), 'Partition overlap: '+str(cols))

def inventory(ev,direction):
    q,c=('english','target') if direction=='en_to_local' else ('target','english')
    qs=sorted(ev[q].unique()); cs=sorted(ev[c].unique()); ci={x:i for i,x in enumerate(cs)}
    grouped=ev.groupby(q,sort=False); groups=[]; pos=[]
    for x in qs:
        g=grouped.get_group(x); ids=sorted(g.overlap_group_id.unique()); require(len(ids)==1,'Ambiguous group')
        groups.append(ids[0]); pos.append(sorted({ci[y] for y in g[c]}))
    return qs,cs,groups,pos

def flat_operator(graph,direction):
    ve,vl,Be,Bl,T=graph
    vs,vt,Bs,Bt,t=(ve,vl,Be,Bl,T) if direction=='en_to_local' else (vl,ve,Bl,Be,T.T)
    M=normalize(Bs.T,norm='l1')@normalize(t,norm='l1')@normalize(Bt,norm='l1')
    return vs,vt,M

def flat_score(flat,qs,cs):
    vs,vt,M=flat
    return (normalize(normalize(vs.transform(qs),norm='l1')@M,norm='l2')@normalize(vt.transform(cs),norm='l2').T).toarray().astype(np.float32)

def build_task(tr,ev,enc,lang,direction,seed,a,folder):
    require(len(tr)>=3 and len(ev)>=3,'Insufficient task data')
    qs,cs,groups,pos=inventory(ev,direction)
    graph=build_graph(tr); flat=flat_operator(graph,direction)
    en,tgt,W,_,diag=build_alignment_graph(tr,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=.025,top_k=6)
    qv,cv,w=(en,tgt,W) if direction=='en_to_local' else (tgt,en,W.T.tocsr())
    direct=normalize(w,norm='l1',axis=1); diff=diffusion(w,k=12)
    rewired=[]; logs=[]
    for r in range(a.rewires):
        g,d=rewire_translation(graph,seed+1009*r); t0=graph[-1]; t1=g[-1]
        require(np.array_equal(np.asarray(t0.sum(0)),np.asarray(t1.sum(0))) and np.array_equal(np.asarray(t0.sum(1)),np.asarray(t1.sum(1))),'Rewire degree failure')
        d['edge_fraction_changed']=1-t0.multiply(t1).nnz/t0.nnz; d['seed']=seed+1009*r; logs.append(d); rewired.append(g)
    vec=fit_lexical(tr,direction); cvec=vec.transform(cs); ce=enc.encode(cs,'passage'); qe=enc.encode(qs,'query')
    report={'queries':len(qs),'candidates':len(cs),'fit_pairs':len(tr),'alignment':diag,'rewires':logs,'flat_nnz':int(flat[2].nnz),'flat_raw_max_abs':0.,'flat_normalized_max_abs':0.,'flat_raw_top1_disagreements':0,'flat_fused_top1_disagreements':0,'nonzero_graph_scores':0,'chunks':{}}
    write_json(folder/'inventory.json',{'query_sha256':[stablehash(x) for x in qs],'candidate_sha256':[stablehash(x) for x in cs],'group_ids':groups,'positive_indices':pos,'fit_pair_ids_sha256':stablehash(json.dumps(sorted(tr.pair_id.tolist())))})
    for start in range(0,len(qs),a.chunk_size):
        end=min(start+a.chunk_size,len(qs)); batch=qs[start:end]
        E=(qe[start:end]@ce.T).astype(np.float32); raw=graph_score_matrix(graph,batch,cs,direction); fr=flat_score(flat,batch,cs)
        G=normalized_scores(raw); F=normalized_scores(fr)
        C=normalized_scores((vec.transform(batch)@cvec.T).toarray().astype(np.float32))
        D=normalized_scores(lexical_cosine(batch,cs,qv,cv,direct,cap=12)); Wdiff=normalized_scores(lexical_cosine(batch,cs,qv,cv,diff,cap=12))
        RW=np.stack([normalized_scores(graph_score_matrix(g,batch,cs,direction)) for g in rewired]); P=np.empty_like(G)
        for j,q in enumerate(batch):
            s=int(stablehash(f'P2_06:perm:{seed}:{lang}:{direction}:{q}')[:15],16); P[j]=G[j,np.random.default_rng(s).permutation(len(cs))]
        arrays={'E':E,'G':G,'F':F,'C':C,'D':D,'Wdiff':Wdiff,'RW':RW,'P':P,'G_raw':raw,'F_raw':fr}
        require(all(np.isfinite(x).all() and x.shape[-2:]==E.shape for x in arrays.values()),'Invalid score arrays')
        require(np.array_equal(np.sort(P,axis=1),np.sort(G,axis=1)),'Permutation invariant failed')
        er=float(np.max(np.abs(raw-fr))); enor=float(np.max(np.abs(G-F)))
        require(er<=1e-7,'Raw flattening tolerance failed')
        report['flat_raw_max_abs']=max(report['flat_raw_max_abs'],er); report['flat_normalized_max_abs']=max(report['flat_normalized_max_abs'],enor)
        report['flat_raw_top1_disagreements']+=int(np.sum(raw.argmax(1)!=fr.argmax(1)))
        report['flat_fused_top1_disagreements']+=int(np.sum((E+.01*G).argmax(1)!=(E+.01*F).argmax(1)))
        report['nonzero_graph_scores']+=int(np.count_nonzero(raw))
        # Validate metric semantics independently on first row of every chunk.
        ix=np.argsort(-E[0],kind='stable'); rank=next(i+1 for i,k in enumerate(ix) if k in pos[start]); require(rank_metrics(E[0],pos[start])==(int(rank==1),1/rank,int(rank<=10)),'Ranking metric check failed')
        name=f'chunk_{start:06d}_{end:06d}.npz'; temp=folder/(name+'.tmp')
        with open(temp,'wb') as f: np.savez_compressed(f,**arrays)
        os.replace(temp,folder/name); report['chunks'][name]=digest(folder/name)
    report['inventory_sha256']=digest(folder/'inventory.json'); write_json(folder/'COMPLETE.json',report); return report

def cache_valid(folder):
    p=folder/'COMPLETE.json'
    if not p.exists():return False
    d=load_json(p); require(digest(folder/'inventory.json')==d['inventory_sha256'],'Inventory hash mismatch')
    for n,h in d['chunks'].items(): require(digest(folder/n)==h,'Cached chunk hash mismatch: '+n)
    return True

def main():
    p=argparse.ArgumentParser(); p.add_argument('archive',type=Path); p.add_argument('--output',type=Path,required=True); p.add_argument('--backend',choices=['hash-smoke','e5'],default='hash-smoke'); p.add_argument('--revision'); p.add_argument('--device',default='cpu'); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--chunk-size',type=int,default=48); p.add_argument('--rewires',type=int,default=2); p.add_argument('--smoke-groups-per-language',type=int,default=60); a=p.parse_args()
    require(a.chunk_size>0 and a.rewires>0 and a.smoke_groups_per_language>0,'Invalid options')
    df=load_data(a.archive)
    if a.backend=='hash-smoke':
        groups=set()
        for _,d in df.groupby('language'): groups.update(sorted(d.overlap_group_id.unique(),key=stablehash)[:a.smoke_groups_per_language])
        df=df[df.overlap_group_id.isin(groups)].copy()
    else:
        import re
        require(a.revision is not None and re.fullmatch('[0-9a-f]{40}',a.revision),'E5 requires exact 40-character checkpoint commit')
    versions={n:version(n) for n in ['numpy','pandas','scipy','scikit-learn']}
    if a.backend=='e5': versions.update({n:version(n) for n in ['torch','sentence-transformers','transformers','huggingface-hub']})
    config={'scope':'SMOKE_ONLY_NOT_RESEARCH' if a.backend=='hash-smoke' else 'DEVELOPMENT_ONLY_NOT_CONFIRMATORY','archive_sha256':ARCHIVE,'train_sha256':TRAIN,'sources':SOURCES,'engine_sha256':digest(Path(__file__)),'backend':a.backend,'model':'intfloat/multilingual-e5-base','revision':a.revision,'device':a.device,'batch_size':a.batch_size,'chunk_size':a.chunk_size,'rewires':a.rewires,'smoke_groups_per_language':a.smoke_groups_per_language,'pairs':len(df),'groups':int(df.overlap_group_id.nunique()),'python':sys.version,'platform':platform.platform(),'versions':versions}
    a.output.mkdir(parents=True,exist_ok=True); cf=a.output/'CONFIG.json'
    if cf.exists(): require(load_json(cf)==config,'Existing output configuration differs; use new output directory')
    else: write_json(cf,config)
    enc=Encoder(SimpleNamespace(backend='hash-smoke',model=config['model'],device=a.device,batch_size=a.batch_size),a.output)
    if a.backend=='e5':
        from sentence_transformers import SentenceTransformer
        enc.model=SentenceTransformer(config['model'],revision=a.revision,device=a.device,trust_remote_code=False); enc.dim=enc.model.get_sentence_embedding_dimension()
    reports={}; langs=sorted(df.language.unique())
    for f,k,tr,ev in split_iter(df):
        check_split(tr,ev)
        for lang in langs:
            for direction in DIRECTIONS:
                task=f'outer{f}_'+('eval' if k==-1 else f'inner{k}')+f'_{lang}_{direction}'; folder=a.output/task; folder.mkdir(exist_ok=True)
                if cache_valid(folder): report=load_json(folder/'COMPLETE.json')
                else:
                    seed=SEED+f*100000+(k*10000 if k>=0 else 0)+int(stablehash(lang+'|'+direction)[:6],16)
                    report=build_task(tr[tr.language==lang],ev[ev.language==lang],enc,lang,direction,seed,a,folder)
                reports[task]={'receipt_sha256':digest(folder/'COMPLETE.json'),'queries':report['queries'],'candidates':report['candidates'],'flat_raw_max_abs':report['flat_raw_max_abs'],'flat_normalized_max_abs':report['flat_normalized_max_abs'],'flat_fused_top1_disagreements':report['flat_fused_top1_disagreements'],'nonzero_graph_scores':report['nonzero_graph_scores']}
    require(len(reports)==90,'Missing task')
    summary={'scope':config['scope'],'status':'SCORE_CACHE_COMPLETE','tasks':len(reports),'chunks_verified_on_resume':True,'config_sha256':digest(cf),'max_flat_raw_error':max(r['flat_raw_max_abs'] for r in reports.values()),'max_flat_normalized_error':max(r['flat_normalized_max_abs'] for r in reports.values()),'flat_fused_top1_disagreements':sum(r['flat_fused_top1_disagreements'] for r in reports.values()),'tasks_detail':reports}
    write_json(a.output/'RUN_STATUS.json',summary); print(json.dumps({k:v for k,v in summary.items() if k!='tasks_detail'},indent=2))
if __name__=='__main__': main()

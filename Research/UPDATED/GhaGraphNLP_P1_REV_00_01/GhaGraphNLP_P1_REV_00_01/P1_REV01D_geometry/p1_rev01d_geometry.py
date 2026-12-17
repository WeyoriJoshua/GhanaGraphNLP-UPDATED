"""P1_REV01D: descriptive geometry and below-threshold review sampling.
Run in existing P1_REV00_01 root. No model fitting or retrieval scoring.
"""
import argparse, csv, hashlib, json, unicodedata as ud
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import numpy as np

PARTS=('train','validation','candidate_test')
SCOPES=('English','Ewe','Fante','Ga','Kusaal','Twi')
CUTS=np.array([.80,.90,.93,.95,.96,.97,.975,.98,.985,.99,.995,.999])
BANDS=['lt_080','080_090','090_093','093_095']
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def identity(s): return ' '.join(ud.normalize('NFC',ud.normalize('NFKC',s).replace('\u009d','')).split()).casefold()
def write(p,rows,fields):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',required=True);p.add_argument('--embeddings',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--block',type=int,default=256);p.add_argument('--sample-per-band',type=int,default=10);p.add_argument('--seed',type=int,default=20261207)
    a=p.parse_args(); out=Path(a.output)
    if a.block<1 or a.sample_per_band<1: raise ValueError('positive block and sample size required')
    m=json.loads(Path(a.manifest).read_text(encoding='utf-8-sig'))
    if sha(a.inventory)!=m['inventory_sha256'] or sha(a.embeddings)!=m['embedding_sha256']: raise ValueError('Manifest hash mismatch; do not proceed')
    with open(a.inventory,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    with np.load(a.embeddings,allow_pickle=False) as z:
        ids=z['text_ids'].astype(str).tolist(); E=z['embeddings'].astype(np.float32)
    rids=[r['text_id'] for r in rows]
    if len(set(ids))!=len(ids) or len(set(rids))!=len(rids) or set(ids)!=set(rids) or E.ndim!=2 or E.shape[0]!=len(ids) or not np.isfinite(E).all(): raise ValueError('Invalid or mismatched embedding inventory')
    if any(r['partitions'] not in PARTS or r['scope'] not in SCOPES for r in rows): raise ValueError('Expected single-partition text identities; resolve overlap first')
    idx={x:i for i,x in enumerate(ids)}; E=E[[idx[x] for x in rids]]; norm=np.linalg.norm(E,axis=1,keepdims=True)
    if np.any(norm<=0) or not np.isfinite(norm).all(): raise ValueError('Invalid vector norms')
    E/=norm
    eligible=np.array([len(identity(r['text']))>=20 for r in rows]); scope=np.array([r['scope'] for r in rows]); part=np.array([r['partitions'] for r in rows]); rng=np.random.default_rng(a.seed)
    out.mkdir(parents=True,exist_ok=False)
    geo=[]; rates=[]; nn=[]; samples=[]; design=[]
    for s in SCOPES:
        ix=np.flatnonzero((scope==s)&(part=='train'))
        if len(ix)<2: raise ValueError('Need at least 2 training identities per scope: '+s)
        x=E[ix].astype(np.float64); mu=x.mean(0); center=x-mu; cov=center.T@center; eig=np.maximum(np.linalg.eigvalsh(cov),0); mass=eig.sum(); prob=eig[eig>0]/mass if mass>0 else np.array([])
        geo.append(dict(scope=s,train_texts=len(ix),dimensions=x.shape[1],centroid_norm=float(np.linalg.norm(mu)),mean_distinct_pair_cosine=float((np.dot(x.sum(0),x.sum(0))-np.sum(x*x))/(len(x)*(len(x)-1))),centered_effective_rank=float(np.exp(-np.sum(prob*np.log(prob)))) if len(prob) else 0.,centered_top_eigen_fraction=float(eig[-1]/mass) if mass else 0.))
        pools={b:([],0) for b in BANDS+['short_excluded']}
        for pa,pb in combinations(PARTS,2):
            ia=np.flatnonzero((scope==s)&(part==pa)); ib=np.flatnonzero((scope==s)&(part==pb)); total=0; counts=np.zeros(len(CUTS),dtype=np.int64); hist=np.zeros(2000,dtype=np.int64); maxa=np.full(len(ia),-np.inf); maxb=np.full(len(ib),-np.inf); nshort=0
            for st in range(0,len(ia),a.block):
                aa=ia[st:st+a.block]; v=np.clip(E[aa]@E[ib].T,-1,1); good=eligible[aa,None]&eligible[ib][None,:]; flat=v[good]; total+=len(flat); nshort+=int((~good).sum()); counts+=np.array([(flat>=c).sum() for c in CUTS]); hist+=np.histogram(flat,bins=2000,range=(-1,1))[0]
                mask=np.where(good,v,-np.inf); maxa[st:st+len(aa)]=mask.max(1) if len(ib) else -np.inf
                if len(aa): maxb=np.maximum(maxb,mask.max(0))
                cond=[good&(v<.80),good&(v>=.80)&(v<.90),good&(v>=.90)&(v<.93),good&(v>=.93)&(v<.95),~good]
                for band,cm in zip(BANDS+['short_excluded'],cond):
                    fi=np.flatnonzero(cm); n=len(fi)
                    if not n: continue
                    old,seen=pools[band]; k=min(a.sample_per_band,seen+n); take=int(rng.hypergeometric(n,seen,k)); keep=k-take
                    chosen=[old[i] for i in rng.choice(len(old),size=keep,replace=False)] if keep else []
                    for j in rng.choice(fi,size=take,replace=False):
                        u,w=divmod(int(j),len(ib)); chosen.append((int(aa[u]),int(ib[w]),float(v[u,w])))
                    pools[band]=(chosen,seen+n)
            if total!=int(eligible[ia].sum()*eligible[ib].sum()) or total+nshort!=len(ia)*len(ib): raise AssertionError('Pair denominator mismatch')
            cdf=np.cumsum(hist)
            def hq(q):return float(-1+(np.searchsorted(cdf,q*total)+.5)*.001) if total else ''
            for c,n in zip(CUTS,counts): rates.append(dict(scope=s,partition_a=pa,partition_b=pb,eligible_pairs=total,excluded_short_pairs=nshort,threshold=float(c),flags=int(n),flag_rate=float(n/total) if total else '',approx_median=hq(.5),approx_q95=hq(.95),approx_q99=hq(.99)))
            for direction,v in [(pa+'->'+pb,maxa),(pb+'->'+pa,maxb)]:
                v=v[np.isfinite(v)]; nn.append(dict(scope=s,direction=direction,eligible_texts=len(v),median=float(np.median(v)) if len(v) else '',q95=float(np.quantile(v,.95)) if len(v) else '',q99=float(np.quantile(v,.99)) if len(v) else ''))
        for band,(pool,N) in pools.items():
            n=len(pool); design.append(dict(scope=s,band=band,population=N,sampled=n,inclusion_probability=n/N if N else ''))
            for i,j,score in pool:
                r,t=rows[i],rows[j]; rid=hashlib.sha256(('REV01D|'+r['text_id']+'|'+t['text_id']).encode()).hexdigest()[:24]; samples.append(dict(review_id=rid,scope=s,band=band,similarity=score,text_id_a=r['text_id'],text_id_b=t['text_id'],partition_a=r['partitions'],partition_b=t['partitions'],text_a=r['text'],text_b=t['text'],inclusion_probability=n/N))
        print('COMPLETED',s,flush=True)
    for file,data in [('training_geometry.csv',geo),('cross_partition_threshold_rates.csv',rates),('nearest_neighbor_quantiles.csv',nn),('COORDINATOR_sampling_design.csv',design)]: write(out/file,data,list(data[0]))
    write(out/'COORDINATOR_below_threshold_key.csv',samples,list(samples[0]) if samples else ['review_id'])
    for s in SCOPES:
        ss=[r for r in samples if r['scope']==s]
        for reviewer in ['A','B']:
            rr=[]
            for j in rng.permutation(len(ss)):
                r=ss[j]; ta,tb=r['text_a'],r['text_b'];
                if rng.integers(2):ta,tb=tb,ta
                rr.append(dict(review_id=r['review_id'],scope=s,text_a=ta,text_b=tb,decision='',confidence='',reason=''))
            write(out/f'{s}_reviewer_{reviewer}.csv',rr,['review_id','scope','text_a','text_b','decision','confidence','reason'])
    write(out/'COORDINATOR_final_adjudications.csv',[dict(review_id=r['review_id'],decision='',reviewer_id='',reason='') for r in samples],['review_id','decision','reviewer_id','reason'])
    status=dict(execution='COMPLETED',scope='descriptive geometry and stratified pilot only',inventory_sha256=sha(a.inventory),embedding_sha256=sha(a.embeddings),revision=m.get('model_revision'),seed=a.seed,sample_per_band=a.sample_per_band,rows=len(rows),eligible_texts=int(eligible.sum()),review_pairs=len(samples),threshold_validated=False,candidate_test_retrieval_scored=False,partition_changes=False,notes='Exact cross-partition cosine counts for eligible texts with float32 recomputation; histogram quantiles approximate to 0.001. Training-only geometry. Short-pair stratum samples all cosine values excluded by min_chars=20. No annotations supplied or assumed.',output_hashes={f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    (out/'STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8');print(json.dumps(status,indent=2))
if __name__=='__main__':main()

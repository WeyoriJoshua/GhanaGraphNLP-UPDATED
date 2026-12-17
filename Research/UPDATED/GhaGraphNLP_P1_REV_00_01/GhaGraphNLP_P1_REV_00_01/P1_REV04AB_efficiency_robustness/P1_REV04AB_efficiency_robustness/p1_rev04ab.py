"""Validation-only efficiency and stress diagnostics. No annotation or candidate-test scoring."""
import argparse, gc, json, os, platform, threading, time, unicodedata as ud
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import sparse as sp
import scipy, sklearn, psutil
from threadpoolctl import threadpool_limits, threadpool_info
from core import sha, sid, read_csv, write_csv, dump, load_pairs, metrics, LANGS
from p1_rev02a_reconstruct import counts, binary, norm, idf, weighted, em, csls
from p1_rev02c_benchmark import char_model, MODELS

SEED=20261208
PRIMARY=('binary_idf_graph','flattened_binary_idf','aggregate_table','lexical_em','char_tfidf','e5_reused_cosine','e5_csls','labse','minilm')
FIELDS=('success_at_1','success_at_5','success_at_10','recall_at_10','reciprocal_rank','ndcg_at_10','tie_adjusted_success_at_1')

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def verify(root,status,names):
    for name in names:
        key=name.replace('\\','/')
        hashes={k.replace('\\','/'):v for k,v in status['output_hashes'].items()}
        if key not in hashes or sha(root/key)!=hashes[key]: raise ValueError('Checksum mismatch: '+str(root/key))

def nbytes(*objects):
    return sum(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes if sp.issparse(x) else x.nbytes for x in objects)

def timed(fn):
    # Process-wide sampled RSS, not allocator-level or isolated peak memory.
    proc=psutil.Process(); before=proc.memory_info().rss; samples=[before]; stop=threading.Event()
    def monitor():
        while not stop.wait(.01): samples.append(proc.memory_info().rss)
    th=threading.Thread(target=monitor,daemon=True); th.start(); start=time.perf_counter()
    try: result=fn(); elapsed=time.perf_counter()-start
    finally:
        samples.append(proc.memory_info().rss); stop.set(); th.join()
    return result,dict(seconds=elapsed,rss_start_bytes=before,rss_sampled_peak_bytes=max(samples),rss_peak_increase_bytes=max(samples)-before)

def transform(text,kind,key):
    if kind=='clean': return text
    if kind=='casefold': return text.casefold()
    if kind=='punctuation_removed': return ' '.join(''.join(' ' if ud.category(c).startswith('P') else c for c in text).split())
    if kind=='digit_masked': return ''.join('0' if ud.category(c)=='Nd' else c for c in text)
    if kind=='token_dropout_10pct':
        tokens=text.split()
        if len(tokens)<2: return text
        rng=np.random.default_rng(int(sid(SEED,key)[:16],16)); n=min(len(tokens)-1,max(1,round(.10*len(tokens))))
        removed=set(rng.choice(len(tokens),n,replace=False).tolist()); return ' '.join(w for i,w in enumerate(tokens) if i not in removed)
    raise ValueError(kind)
STRESS=('casefold','punctuation_removed','digit_masked','token_dropout_10pct')

def task_seed(task): return int(sid(SEED,task)[:16],16)
def exact_rank(A): return np.argsort(-A,axis=1,kind='stable')[:,:min(10,A.shape[1])]
def compare(A,B):
    if A.shape!=B.shape or not np.isfinite(A).all(): raise ValueError('Invalid score shape/values')
    return dict(max_abs_error=float(np.max(np.abs(A-B))),top1_agreement=float(np.mean(exact_rank(A)[:,0]==exact_rank(B)[:,0])))

def eval_rows(A,qids,cids,rel,indices=None):
    return [metrics(dict(zip(cids,A[j])),rel[qids[j]]) for j in (range(len(qids)) if indices is None else indices)]

def stress_rows(task,method,condition,A,B,qids,cids,rel,changed=None):
    aa=eval_rows(A,qids,cids,rel); bb=eval_rows(B,qids,cids,rel)
    return [dict(task=task,method=method,condition=condition,query_id=q,changed=int(changed[i]) if changed is not None else '',clean_success_at_1=bb[i]['success_at_1'],stress_success_at_1=aa[i]['success_at_1'],clean_mrr=bb[i]['reciprocal_rank'],stress_mrr=aa[i]['reciprocal_rank'],top1_same=int(aa[i]['predicted_top1_id']==bb[i]['predicted_top1_id'])) for i,q in enumerate(qids)]

def candidate_stress(task,mats,qids,cids,rel):
    out=[]; rng=np.random.default_rng(task_seed(task)); cids=np.array(cids)
    for fraction in (.5,.75):
        for repeat in range(3):
            ix=np.sort(rng.choice(len(cids),max(1,round(len(cids)*fraction)),replace=False)); kept=cids[ix].tolist(); ks=set(kept)
            eligible=[i for i,q in enumerate(qids) if set(rel[q])<=ks]
            if not eligible: continue
            for method,B in sorted(mats.items()):
                # CSLS is a pool-dependent transductive operator: recompute using all queries.
                A=csls(mats['e5_reused_cosine'][:,ix]) if method=='e5_csls' else B[:,ix]
                aa=eval_rows(A,qids,kept,rel,eligible); bb=eval_rows(B,qids,cids.tolist(),rel,eligible)
                out.append(dict(task=task,method=method,fraction=fraction,repeat=repeat,candidates=len(kept),eligible_queries=len(eligible),total_queries=len(qids),**{f'subset_{k}':float(np.mean([r[k] for r in aa])) for k in FIELDS},**{f'full_matched_{k}':float(np.mean([r[k] for r in bb])) for k in FIELDS}))
    return out

def bench(task,method,mode,scorer,nq,nc,limit=24,repeats=3,batches=(1,8)):
    # scorer receives selected query/candidate indices, including preprocessing where indicated.
    rng=np.random.default_rng(task_seed(task)); qi=rng.permutation(nq)[:min(limit,nq)]; ci=rng.permutation(nc)
    rows=[]
    for fraction in (.25,.5,1.) if mode!='live_cuda_query_cpu_score' else (1.,):
        cj=np.sort(ci[:max(1,round(nc*fraction))]);
        for batch in batches:
            chunks=[qi[i:i+batch] for i in range(0,len(qi),batch)]
            exact_rank(scorer(chunks[0],cj))  # warmup
            for rep in range(repeats):
                for j,chunk in enumerate(chunks):
                    start=time.perf_counter(); A=scorer(chunk,cj); exact_rank(A); elapsed=time.perf_counter()-start
                    rows.append(dict(task=task,method=method,mode=mode,candidates=len(cj),fraction=fraction,batch_requested=batch,batch_actual=len(chunk),repeat=rep,chunk=j,seconds=elapsed))
    return rows

def summarise_latency(rows):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in ('task','method','mode','candidates','fraction','batch_requested','batch_actual'))].append(r)
    return [dict(zip(('task','method','mode','candidates','fraction','batch_requested','batch_actual'),key),observations=len(v),mean_batch_ms=1000*float(np.mean([r['seconds'] for r in v])),median_batch_ms=1000*float(np.median([r['seconds'] for r in v])),p95_batch_ms=1000*float(np.quantile([r['seconds'] for r in v],.95)),p99_batch_ms=1000*float(np.quantile([r['seconds'] for r in v],.99)),queries_per_second=sum(r['batch_actual'] for r in v)/sum(r['seconds'] for r in v)) for key,v in sorted(groups.items())]

def memory_probe(task,method,mode,fn):
    _,stats=timed(fn)
    return dict(task=task,method=method,mode=mode,**stats)

def sparse_base(pairs,qt,ct):
    src=sorted({s for s,t in pairs}); tgt=sorted({t for s,t in pairs}); si={s:i for i,s in enumerate(src)}; ti={t:i for i,t in enumerate(tgt)}
    Bs,sv=counts(src); Bt,tv=counts(tgt); bs,bt=binary(Bs),binary(Bt)
    T=binary(sp.csr_matrix((np.ones(len(pairs)),([si[s] for s,t in pairs],[ti[t] for s,t in pairs])),shape=(len(src),len(tgt))))
    sw,tw=idf(Bs),idf(Bt); Q,_=counts(qt,sv); C,_=counts(ct,tv)
    q0=norm(weighted(binary(Q),sw)); cn=norm(weighted(binary(C),tw),2)
    return Bs,Bt,bs,bt,T,sw,tw,sv,tv,q0,cn,si,ti

def sparse_project(pred,cn,tw): return (norm(weighted(pred,tw),2)@cn.T).toarray()

def self_test():
    from p1_rev02a_reconstruct import lexical
    pairs=[('a a b','x y'),('a c','z y'),('b c','x z')]; qt=['a b','c']; ct=['x','z','y']; Bs,Bt,bs,bt,T,sw,tw,sv,tv,q0,cn,si,ti=sparse_base(pairs,qt,ct)
    U,V,W=norm(bs.T.tocsr()),norm(T),norm(bt)
    A=sparse_project(q0@U@V@W,cn,tw); B=sparse_project(q0@(U@V@W),cn,tw)
    assert np.allclose(A,B,atol=1e-10)
    reference,_=lexical(pairs,qt,ct); assert np.allclose(A,reference['binary_idf_graph']); assert np.allclose(sparse_project(q0@norm(bs.T@T@bt),cn,tw),reference['aggregate_table'])
    assert transform('A Ɛ, 23','digit_masked','q')=='A Ɛ, 00'; assert transform('A Ɛ, 23','punctuation_removed','q')=='A Ɛ 23'; assert transform('A','token_dropout_10pct','q')=='A'
    ids=['a','b','c']; qs=['q','r']; rel={'q':{'a':1},'r':{'b':1}}; M={'e5_reused_cosine':A,'e5_csls':csls(A)}
    assert candidate_stress('T',M,qs,ids,rel); assert len(stress_rows('T','m','x',A,A,qs,ids,rel))==2
    r=bench('T','m','cached_cpu',lambda i,j:A[np.ix_(i,j)],2,3,limit=2,repeats=1,batches=(1,)); assert summarise_latency(r)
    _,m=timed(lambda:sum(range(20))); assert m['seconds']>=0
    print('SELF_TEST_PASSED')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--train',default='inputs/train.csv'); p.add_argument('--audit',default='outputs/p1_semantic_audit'); p.add_argument('--benchmark',default='outputs/p1_rev02c_benchmark'); p.add_argument('--embeddings',default='outputs/p1_semantic_embeddings/semantic_embeddings.npz'); p.add_argument('--manifest',default='outputs/p1_semantic_embeddings/semantic_manifest.json'); p.add_argument('--output',default='outputs/p1_rev04ab'); p.add_argument('--cpu-threads',type=int,default=1); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--allow-blocked-diagnostic',action='store_true'); p.add_argument('--skip-live-neural',action='store_true',help='Partial CPU-only diagnostic, not complete'); a=p.parse_args()
    if a.self_test: return self_test()
    if not a.allow_blocked_diagnostic: raise ValueError('Explicit diagnostic acknowledgement required')
    if min(a.cpu_threads,a.batch_size)<1: raise ValueError('Positive thread and batch counts required')
    base,prev,out=map(Path,[a.audit,a.benchmark,a.output]); s=readj(base/'PREFLIGHT_STATUS.json'); b=readj(prev/'STATUS.json'); emfest=readj(a.manifest)
    if s['execution']!='COMPLETED' or s['synthetic'] or s.get('candidate_test_scored',False) or b['execution']!='COMPLETED_DIAGNOSTIC_ONLY' or b['candidate_test_scored'] or b['audit_signature']!=s['signature'] or sha(a.train)!=b['training_sha256'] or sha(Path(__file__).parent/'core.py')!=b['core_sha256']: raise ValueError('Incompatible upstream run')
    verify(base,s,['validation_queries.csv','validation_candidates.csv','validation_qrels.csv','text_inventory.csv']); verify(prev,b,list(b['output_hashes']))
    if sha(a.embeddings)!=emfest['embedding_sha256'] or sha(base/'text_inventory.csv')!=emfest['inventory_sha256'] or (emfest['model_revision'],emfest['prefix'],emfest['max_seq_length'])!=('d128750597153bb5987e10b1c3493a34e5a4502a','query: ',512): raise ValueError('E5 embedding mismatch')
    train,err=load_pairs([{'path':a.train,'partition':'train'}],{'pair_id':'pair_id','language':'language','english':'english','local':'target','group_id':'overlap_group_id'}); Q=read_csv(base/'validation_queries.csv'); C=read_csv(base/'validation_candidates.csv'); rel=defaultdict(dict)
    for r in read_csv(base/'validation_qrels.csv'): rel[r['query_id']][r['candidate_id']]=int(r['relevance'])
    if err or len(train)!=18561 or len(Q)!=4155 or len(C)!=4155: raise ValueError('Unexpected corpus counts')
    encinfo=readj(prev/'encoder_manifest.json'); models={**MODELS,'e5_reused_cosine':('intfloat/multilingual-e5-base',emfest['model_revision'],512)}
    if not a.skip_live_neural:
        import torch
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required for live neural profile; no fallback')
        torch.set_num_threads(a.cpu_threads)
        snapshots={}
        for name,(repo,rev,maxlen) in models.items():
            path=Path(snapshot_download(repo_id=repo,revision=rev,local_files_only=True)); hashes=emfest['checkpoint_file_hashes'] if name=='e5_reused_cosine' else encinfo[name]['checkpoint_files']
            if path.name!=rev: raise ValueError('Unexpected snapshot revision')
            for key,h in hashes.items():
                if sha(path/key.replace('\\','/'))!=h: raise ValueError('Checkpoint checksum mismatch '+name+' '+key)
            snapshots[name]=path
    if out.exists(): raise FileExistsError('Use a fresh output directory')
    out.mkdir(parents=True)
    tables=defaultdict(list)
    # Keep the verified consolidated accuracy table beside efficiency measurements.
    if (prev/'macro_metrics.csv').is_file():
        tables['baseline_accuracy']=[r for r in read_csv(prev/'macro_metrics.csv') if r['method'] in PRIMARY]
    def save():
        for name,rows in tables.items():
            if rows: write_csv(out/(name+'.csv'),rows,list(rows[0]))
        if tables['latency_raw']:
            rows=summarise_latency(tables['latency_raw']); write_csv(out/'latency_summary.csv',rows,list(rows[0]))
    def build(task,method,phase,fn,size):
        obj,stats=timed(fn); tables['construction'].append(dict(task=task,method=method,phase=phase,**stats,array_payload_bytes=size(obj))); return obj
    def check(task,method,A,B,tol,policy='cached_reconstruction'):
        d=compare(A,B); tables['score_checks'].append(dict(task=task,method=method,policy=policy,tolerance=tol,**d,within_tolerance=int(d['max_abs_error']<=tol)))
        if policy=='cached_reconstruction' and d['max_abs_error']>tol: raise ValueError('Score reconstruction mismatch '+task+' '+method+' '+str(d))
    tasks={}
    for lang in LANGS:
        for direction in ('en_to_local','local_to_en'):
            task=lang+'_'+direction; qs=sorted([r for r in Q if r['task']==task],key=lambda r:r['query_id']); cs=sorted([r for r in C if r['task']==task],key=lambda r:r['candidate_id']); qids=[r['query_id'] for r in qs]; cids=[r['candidate_id'] for r in cs]; qt=[r['text'] for r in qs]; ct=[r['text'] for r in cs]; tasks[task]=(lang,direction,qids,cids,qt,ct)
    def saved(task):
        _,_,qids,cids,_,_=tasks[task]
        with np.load(prev/'scores'/f'{task}.npz',allow_pickle=False) as z:
            if z['query_ids'].tolist()!=qids or z['candidate_ids'].tolist()!=cids: raise ValueError('Score IDs mismatch')
            return {m:z[m] for m in z.files if m not in ('query_ids','candidate_ids')}
    with threadpool_limits(limits=a.cpu_threads):
        tf=build('all','char_tfidf','fit_train_only',lambda:char_model([r[k] for r in train for k in ('english','local')]),lambda x:x.idf_.nbytes)
        for task,(lang,direction,qids,cids,qt,ct) in tasks.items():
            print('SPARSE AND POOL STRESS',task,flush=True); mats=saved(task); tables['candidate_pool_stress']+=candidate_stress(task,mats,qids,cids,rel)
            source,target=('local','english') if direction=='local_to_en' else ('english','local'); pairs=[(r[source],r[target]) for r in train if r['language']==lang]
            Bs,Bt,bs,bt,T,sw,tw,sv,tv,q0,cn,si,ti=build(task,'shared_sparse','vocab_incidence_adjacency_and_validation_features',lambda:sparse_base(pairs,qt,ct),lambda x:nbytes(*x[:7],x[9],x[10]))
            U,V,W=build(task,'binary_idf_graph','normalize_factors',lambda:(norm(bs.T.tocsr()),norm(T),norm(bt)),lambda x:nbytes(*x))
            for method in ('binary_idf_graph','flattened_binary_idf','aggregate_table','lexical_em','char_tfidf'):
                print(' ',method,flush=True)
                if method=='binary_idf_graph':
                    project=lambda X:X@U@V@W; payload=nbytes(U,V,W)
                elif method=='flattened_binary_idf':
                    P=build(task,method,'materialize_flat',lambda:(U@V@W).tocsr(),lambda x:nbytes(x)); project=lambda X:X@P; payload=nbytes(P)
                elif method=='aggregate_table':
                    P=build(task,method,'fit_aggregate',lambda:norm(bs.T@T@bt),lambda x:nbytes(x)); project=lambda X:X@P; payload=nbytes(P)
                elif method=='lexical_em':
                    P=build(task,method,'fit_20_em_iterations',lambda:em(Bs[[si[x] for x,y in pairs]],Bt[[ti[y] for x,y in pairs]],iterations=20),lambda x:nbytes(x)); project=lambda X:X@P; payload=nbytes(P)
                else:
                    X,Y=build(task,method,'transform_validation',lambda:(tf.transform(qt),tf.transform(ct)),lambda x:nbytes(*x)); payload=tf.idf_.nbytes
                if method=='char_tfidf':
                    score=lambda X,Y:(X@Y.T).toarray(); query=lambda texts:tf.transform(texts); X0,Y0=X,Y
                else:
                    score=lambda X,Y:sparse_project(project(X),Y,tw); query=lambda texts:norm(weighted(binary(counts(texts,sv)[0]),sw)); X0,Y0=q0,cn
                clean=score(X0,Y0); check(task,method,clean,mats[method],1e-6 if method=='char_tfidf' else 1e-10)
                tables['storage'].append(dict(task=task,method=method,operator_array_bytes=payload,candidate_array_bytes=nbytes(Y0),query_array_bytes=nbytes(X0),note='Array payload only; excludes vocabularies, Python overhead and shared objects'))
                tables['retrieval_memory'].append(memory_probe(task,method,'full_validation_batch_cpu',lambda:exact_rank(score(X0,Y0))))
                tables['latency_raw']+=bench(task,method,'cached_cpu',lambda i,j:score(X0[i],Y0[j]),len(qt),len(ct))
                tables['latency_raw']+=bench(task,method,'raw_query_cpu',lambda i,j:score(query([qt[k] for k in i]),Y0[j]),len(qt),len(ct))
                for kind in STRESS:
                    texts=[transform(t,kind,q) for t,q in zip(qt,qids)]; A=score(query(texts),Y0); tables['query_stress']+=stress_rows(task,method,kind,A,clean,qids,cids,rel,[x!=y for x,y in zip(texts,qt)])
                del score,query,clean,X0,Y0
                if method in ('flattened_binary_idf','aggregate_table','lexical_em'): del project,P
                if method=='char_tfidf': del X,Y
                gc.collect()
            del Bs,Bt,bs,bt,T,sw,tw,sv,tv,q0,cn,si,ti,U,V,W,mats; gc.collect(); save()
        # Dense scoring on CPU, with the same saved float64 embeddings as P1_REV02C.
        for method in ('e5_reused_cosine','labse','minilm'):
            print('DENSE',method,flush=True)
            if method=='e5_reused_cosine':
                with np.load(a.embeddings,allow_pickle=False) as z: ix={v:i for i,v in enumerate(z['text_ids'].tolist())}; E=z['embeddings'].astype(np.float64)
            else:
                with np.load(prev/'embeddings'/f'{method}.npz',allow_pickle=False) as z: ix={v:i for i,v in enumerate(z['texts'].tolist())}; E=z['embeddings'].astype(np.float64)
            model=None
            if not a.skip_live_neural:
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
                model=SentenceTransformer(str(snapshots[method]),device='cuda',local_files_only=True,trust_remote_code=False); model.max_seq_length=models[method][2]; model.eval(); model.requires_grad_(False); torch.cuda.synchronize()
                tables['neural_profile'].append(dict(method=method,task='all',phase='cached_checkpoint_load',texts=0,seconds=time.perf_counter()-start,peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()),checkpoint_weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters())))
                def encode(texts):
                    with torch.inference_mode(): result=model.encode([('query: '+t if method=='e5_reused_cosine' else t) for t in texts],batch_size=a.batch_size,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
                    torch.cuda.synchronize(); return result.astype(np.float64)
            for task,(lang,direction,qids,cids,qt,ct) in tasks.items():
                print(' ',task,flush=True); mats=saved(task)
                ss,ts=(lang,'English') if direction=='local_to_en' else ('English',lang)
                qkey=[sid(ss,t) if method=='e5_reused_cosine' else t for t in qt]; ckey=[sid(ts,t) if method=='e5_reused_cosine' else t for t in ct]; X=E[[ix[t] for t in qkey]]; Y=E[[ix[t] for t in ckey]]; clean=X@Y.T
                check(task,method,clean,mats[method],1e-10); tables['storage'].append(dict(task=task,method=method,operator_array_bytes=0,candidate_array_bytes=Y.nbytes,query_array_bytes=X.nbytes,note='Float64 cached vectors; model weights reported separately'))
                tables['retrieval_memory'].append(memory_probe(task,method,'full_validation_batch_cpu',lambda:exact_rank(X@Y.T)))
                tables['latency_raw']+=bench(task,method,'cached_cpu',lambda i,j:X[i]@Y[j].T,len(qt),len(ct))
                if method=='e5_reused_cosine':
                    check(task,'e5_csls',csls(clean),mats['e5_csls'],1e-10)
                    tables['storage'].append(dict(task=task,method='e5_csls',operator_array_bytes=0,candidate_array_bytes=Y.nbytes,query_array_bytes=X.nbytes,note='Shares E5 vectors; temporary full score and density arrays excluded'))
                    tables['retrieval_memory'].append(memory_probe(task,'e5_csls','full_validation_batch_cpu',lambda:exact_rank(csls(X@Y.T))))
                    for frac in (.25,.5,1.):
                        jj=np.sort(np.random.default_rng(task_seed(task)).permutation(len(ct))[:max(1,round(len(ct)*frac))]); csls(X@Y[jj].T)
                        for rep in range(3):
                            start=time.perf_counter(); exact_rank(csls(X@Y[jj].T)); elapsed=time.perf_counter()-start
                            tables['latency_raw'].append(dict(task=task,method='e5_csls',mode='transductive_full_query_batch_cpu',candidates=len(jj),fraction=frac,batch_requested=len(qt),batch_actual=len(qt),repeat=rep,chunk=0,seconds=elapsed))
                if model is not None:
                    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); live=encode(qt); elapsed=time.perf_counter()-start
                    tables['neural_profile'].append(dict(method=method,task=task,phase='clean_query_encoding',texts=len(qt),seconds=elapsed,peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()),checkpoint_weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters())))
                    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); live_candidates=encode(ct); elapsed=time.perf_counter()-start
                    tables['neural_profile'].append(dict(method=method,task=task,phase='candidate_index_encoding',texts=len(ct),seconds=elapsed,peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()),checkpoint_weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters())))
                    del live_candidates
                    live_clean=live@Y.T; check(task,method,live_clean,clean,1e-4,'live_vs_cached_diagnostic')
                    tables['latency_raw']+=bench(task,method,'live_cuda_query_cpu_score',lambda i,j:encode([qt[k] for k in i])@Y[j].T,len(qt),len(ct),limit=16,repeats=2)
                    for kind in STRESS:
                        texts=[transform(t,kind,q) for t,q in zip(qt,qids)]; A=encode(texts)@Y.T; changed=[x!=y for x,y in zip(texts,qt)]; tables['query_stress']+=stress_rows(task,method,kind,A,live_clean,qids,cids,rel,changed)
                        if method=='e5_reused_cosine': tables['query_stress']+=stress_rows(task,'e5_csls',kind,csls(A),csls(live_clean),qids,cids,rel,changed)
                del X,Y,clean,mats; save()
            del E,ix,model; gc.collect()
            if not a.skip_live_neural: torch.cuda.empty_cache()
        # Macro stress results use equal task weights, not pooled query counts.
        bins=defaultdict(list)
        for r in tables['query_stress']: bins[r['method'],r['condition'],r['task']].append(r)
        taskrows=[dict(method=m,condition=c,task=t,queries=len(v),changed_queries=sum(r['changed'] for r in v),**{k:float(np.mean([r[k] for r in v])) for k in ('clean_success_at_1','stress_success_at_1','clean_mrr','stress_mrr','top1_same')}) for (m,c,t),v in sorted(bins.items())]; tables['query_stress_task']=taskrows
        groups=defaultdict(list)
        for r in taskrows: groups[r['method'],r['condition']].append(r)
        tables['query_stress_macro']=[dict(method=m,condition=c,tasks=len(v),**{k:float(np.mean([r[k] for r in v])) for k in ('clean_success_at_1','stress_success_at_1','clean_mrr','stress_mrr','top1_same')},delta_s1=float(np.mean([r['stress_success_at_1']-r['clean_success_at_1'] for r in v]))) for (m,c),v in sorted(groups.items())]
        poolgroups=defaultdict(list)
        for r in tables['candidate_pool_stress']: poolgroups[r['method'],r['fraction'],r['repeat']].append(r)
        tables['candidate_pool_macro']=[dict(method=m,fraction=f,repeat=rep,tasks=len(v),eligible_queries=sum(r['eligible_queries'] for r in v),**{k:float(np.mean([r[k] for r in v])) for k in ('subset_success_at_1','full_matched_success_at_1','subset_reciprocal_rank','full_matched_reciprocal_rank')}) for (m,f,rep),v in sorted(poolgroups.items())]
        save(); pools=threadpool_info()
    dump(out/'STATUS.json',dict(execution='COMPLETED_PARTIAL_CPU_DIAGNOSTIC' if a.skip_live_neural else 'COMPLETED_DIAGNOSTIC_ONLY',publication_ready=False,data_gate=s['data_gate'],candidate_test_scored=False,annotations_used=False,external_evaluation=False,seed=SEED,training_sha256=sha(a.train),benchmark_status_sha256=sha(prev/'STATUS.json'),audit_signature=s['signature'],embedding_sha256=sha(a.embeddings),script_sha256=sha(__file__),helper_hashes={name:sha(Path(__file__).parent/name) for name in ('core.py','p1_rev02a_reconstruct.py','p1_rev02c_benchmark.py')},cpu_threads=a.cpu_threads,threadpools=pools,platform=platform.platform(),processor=platform.processor(),logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),ram_bytes=psutil.virtual_memory().total,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,gpu=None if a.skip_live_neural else torch.cuda.get_device_name(0),torch=None if a.skip_live_neural else torch.__version__,cuda_batch_size=a.batch_size,live_neural=not a.skip_live_neural,output_hashes={f.name:sha(f) for f in sorted(out.glob('*.csv'))},limitations=['Validation only; unresolved semantic overlap.','Sampled process RSS; not isolated method peak or GPU total device use.','CPU cached scoring and CUDA query encoding plus CPU scoring reported separately.','Perturbations may change meaning; publisher labels held fixed.','Pool subsampling conditional on all observed positives retained; not external evaluation.','CSLS is transductive full-query batch; no online query latency.','Storage is array payload, not complete on-disk model or graph size.','Live encoding drift reported, not assumed exactly identical.']))
    print('COMPLETED_PARTIAL_CPU_DIAGNOSTIC' if a.skip_live_neural else 'COMPLETED_DIAGNOSTIC_ONLY',flush=True)
if __name__=='__main__': main()

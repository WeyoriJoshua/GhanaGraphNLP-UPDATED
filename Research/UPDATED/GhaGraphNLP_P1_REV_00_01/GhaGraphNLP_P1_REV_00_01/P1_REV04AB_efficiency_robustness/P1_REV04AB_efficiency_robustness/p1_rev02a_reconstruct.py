"""Validation-only reconstruction. Run from P1_REV_00_01 project root."""
import argparse, time, json, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import scipy
from scipy import sparse as sp
from core import sha, sid, read_csv, write_csv, dump, load_pairs, metrics, LANGS

def counts(texts, vocab=None):
    if vocab is None:
        vocab={t:i for i,t in enumerate(sorted({w for s in texts for w in s.split()}))}
    rr=[]; cc=[]; vv=[]
    for i,s in enumerate(texts):
        for w,n in Counter(s.split()).items():
            if w in vocab: rr.append(i); cc.append(vocab[w]); vv.append(n)
    return sp.csr_matrix((np.asarray(vv,dtype=np.float64),(rr,cc)),shape=(len(texts),len(vocab))),vocab

def binary(x):
    x=x.copy(); x.data[:]=1.; return x

def norm(x,p=1):
    n=np.asarray(x.sum(axis=1) if p==1 else x.multiply(x).sum(axis=1)).ravel()
    if p==2: n=np.sqrt(n)
    inv=np.divide(1.,n,out=np.zeros_like(n),where=n>0)
    return (sp.diags(inv)@x).tocsr()

def idf(x):
    return np.log((1+x.shape[0])/(1+np.asarray(binary(x).sum(axis=0)).ravel()))+1

def weighted(x,w): return x.multiply(w).tocsr()

def em(s,t,iterations=20,batch=64):
    # Full vocabulary uniform initialization; first update algebraically
    # cancels the common 1/|Vt| term. Thereafter use observed support.
    lens=np.asarray(s.sum(axis=1)).ravel()
    if np.any(lens==0): raise ValueError("Empty source training sentence")
    P=norm(s.T@sp.diags(1/lens)@t)
    for step in range(1,iterations):
        E=sp.csr_matrix(P.shape,dtype=np.float64)
        for i in range(0,s.shape[0],batch):
            S=s[i:i+batch]; T=t[i:i+batch].tocoo()
            D=(S@P).tocsr()
            v=np.asarray(D[T.row,T.col]).ravel()
            if np.any(v<=0): raise ValueError("Zero EM denominator")
            R=sp.csr_matrix((T.data/v,(T.row,T.col)),shape=T.shape)
            E=E+(S.T@R).multiply(P)
        P=norm(E.tocsr())
        print(f"  EM iteration {step+1}/{iterations}",flush=True)
    return P

def lexical(pairs,queries,candidates):
    src=sorted({s for s,t in pairs}); tgt=sorted({t for s,t in pairs})
    si={s:i for i,s in enumerate(src)}; ti={s:i for i,s in enumerate(tgt)}
    Bs,sv=counts(src); Bt,tv=counts(tgt)
    Q,_=counts(queries,sv); C,_=counts(candidates,tv)
    T=binary(sp.csr_matrix((np.ones(len(pairs)),([si[s] for s,t in pairs],[ti[t] for s,t in pairs])),shape=(len(src),len(tgt))))
    sw=idf(Bs); tw=idf(Bt)
    def score(pred,cand): return (norm(weighted(pred,tw),2)@norm(weighted(cand,tw),2).T).toarray()
    result={}
    bs,bt,q,c=map(binary,(Bs,Bt,Q,C))
    q0=norm(weighted(q,sw))
    # Use unique training sentence nodes and binary alignment adjacency.
    pred=((q0@norm(bs.T.tocsr()))@norm(T))@norm(bt)
    result['binary_idf_graph']=score(pred,c)
    flat=(norm(bs.T.tocsr())@norm(T)@norm(bt)).tocsr()
    result['flattened_binary_idf']=score(q0@flat,c)
    err=float(np.max(np.abs(result['binary_idf_graph']-result['flattened_binary_idf'])))
    if err>1e-10: raise ValueError(f"Graph equivalence failure: {err}")
    del flat
    aggregate=norm(bs.T@T@bt)
    result['aggregate_table']=score(q0@aggregate,c)
    del aggregate
    # Compare only shared strings, but normalize in complete separate vocabularies.
    shared=sorted(sv.keys() & tv.keys())
    qn=norm(weighted(q,sw),2); cn=norm(weighted(c,tw),2)
    result['direct_binary_idf']=(qn[:,[sv[w] for w in shared]]@cn[:,[tv[w] for w in shared]].T).toarray()
    result['count_path']=(norm(norm(Q)@norm(Bs.T.tocsr())@norm(T)@norm(Bt),2)@norm(C,2).T).toarray()
    result['count_idf_graph']=score(norm(weighted(Q,sw))@norm(Bs.T.tocsr())@norm(T)@norm(Bt),C)
    result['binary_path']=(norm(norm(q)@norm(bs.T.tocsr())@norm(T)@norm(bt),2)@norm(c,2).T).toarray()
    S=Bs[[si[s] for s,t in pairs]]; U=Bt[[ti[t] for s,t in pairs]]
    P=em(S,U)
    result['lexical_em']=score(q0@P,c)
    return result, {'source_nodes':len(src),'target_nodes':len(tgt),'source_vocab':len(sv),'target_vocab':len(tv),'translation_edges':T.nnz,'equivalence_max_abs_error':err,'em_iterations':20,'em_support':P.nnz}

def csls(A,k=10):
    kr=min(k,A.shape[1]); kc=min(k,A.shape[0])
    r=np.partition(A,-kr,axis=1)[:,-kr:].mean(axis=1)
    c=np.partition(A,-kc,axis=0)[-kc:,:].mean(axis=0)
    return 2*A-r[:,None]-c[None,:]

def self_test():
    S=sp.csr_matrix([[2.,1.],[0.,1.]])
    T=sp.csr_matrix([[1.,2.],[1.,0.]])
    P=em(S,T,iterations=4,batch=1).toarray()
    D=np.full((2,2),.5)
    for _ in range(4):
        N=np.zeros_like(D)
        for s,t in zip(S.toarray(),T.toarray()):
            for j in range(2):
                v=s*D[:,j]; N[:,j]+=t[j]*v/v.sum()
        D=N/N.sum(axis=1,keepdims=True)
    assert np.allclose(P,D)
    mats,diag=lexical([('a a b','x y y'),('b','x'),('a c','y z')],['a','none'],['x','y','z'])
    assert all(v.shape==(2,3) and np.isfinite(v).all() for v in mats.values())
    assert diag['equivalence_max_abs_error']<1e-10
    assert np.all(mats['lexical_em'][1]==0)
    A=np.array([[1.,2.],[3.,4.]])
    assert np.allclose(csls(A,1),2*A-A.max(axis=1)[:,None]-A.max(axis=0)[None,:])
    print('SELF_TEST_PASSED')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--train',default='inputs/train.csv')
    p.add_argument('--audit',default='outputs/p1_semantic_audit')
    p.add_argument('--embeddings',default='outputs/p1_semantic_embeddings/semantic_embeddings.npz')
    p.add_argument('--manifest',default='outputs/p1_semantic_embeddings/semantic_manifest.json')
    p.add_argument('--output',default='outputs/p1_rev02a_reconstruction')
    p.add_argument('--allow-blocked-diagnostic',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    if not a.allow_blocked_diagnostic: raise ValueError('Explicit diagnostic acknowledgement required; not a publication run')
    base=Path(a.audit); out=Path(a.output)
    if out.exists(): raise FileExistsError('Use a fresh output directory')
    status=json.loads((base/'PREFLIGHT_STATUS.json').read_text(encoding='utf-8-sig'))
    if status['execution']!='COMPLETED' or status['synthetic']: raise ValueError('Expected completed real-data audit')
    for f in ['input_hashes.json','text_inventory.csv','validation_queries.csv','validation_candidates.csv','validation_qrels.csv','validation_provenance.csv']:
        if sha(base/f)!=status['output_hashes'][f]: raise ValueError(f'Audit output hash mismatch: {f}')
    if sha(a.train)!='e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5': raise ValueError('Unexpected historical training fingerprint')
    manifest=json.loads(Path(a.manifest).read_text(encoding='utf-8-sig'))
    if manifest['embedding_sha256']!=sha(a.embeddings) or manifest['inventory_sha256']!=sha(base/'text_inventory.csv'): raise ValueError('Embedding or inventory mismatch')
    if (manifest['model_revision'],manifest['prefix'],manifest['max_seq_length'])!=('d128750597153bb5987e10b1c3493a34e5a4502a','query: ',512): raise ValueError('Unexpected E5 settings')
    with np.load(a.embeddings,allow_pickle=False) as z:
        ids=z['text_ids'].tolist(); E=z['embeddings'].astype(np.float64)
    inventory=read_csv(base/'text_inventory.csv')
    if E.shape!=(len(ids),768) or len(set(ids))!=len(ids) or set(ids)!={r['text_id'] for r in inventory} or not np.isfinite(E).all(): raise ValueError('Embedding shape or coverage mismatch')
    norms=np.linalg.norm(E,axis=1)
    if not np.allclose(norms,1,atol=1e-4): raise ValueError('Embeddings not L2-normalized')
    ix={v:i for i,v in enumerate(ids)}
    train,errors=load_pairs([{'path':a.train,'partition':'train'}],{'pair_id':'pair_id','language':'language','english':'english','local':'target','group_id':'overlap_group_id'})
    if errors or len(train)!=18561: raise ValueError('Training count or schema invalid')
    qs=read_csv(base/'validation_queries.csv'); cs=read_csv(base/'validation_candidates.csv')
    if len(qs)!=4155 or len(cs)!=4155: raise ValueError('Unexpected validation count')
    qrels=defaultdict(dict)
    for r in read_csv(base/'validation_qrels.csv'): qrels[r['query_id']][r['candidate_id']]=int(r['relevance'])
    out.mkdir(parents=True); (out/'scores').mkdir()
    allrows=[]; diagnostics=[]
    for lang in LANGS:
        for direction in ('en_to_local','local_to_en'):
            task=lang+'_'+direction; print('TASK',task,flush=True); start=time.perf_counter()
            reverse=direction=='local_to_en'
            source,target=('local','english') if reverse else ('english','local')
            ss,ts=(lang,'English') if reverse else ('English',lang)
            pairs=[(r[source],r[target]) for r in train if r['language']==lang]
            Q=sorted([r for r in qs if r['task']==task],key=lambda r:r['query_id'])
            C=sorted([r for r in cs if r['task']==task],key=lambda r:r['candidate_id'])
            qids=[r['query_id'] for r in Q]; cids=[r['candidate_id'] for r in C]
            qt=[r['text'] for r in Q]; ct=[r['text'] for r in C]
            mats,diag=lexical(pairs,qt,ct)
            e=E[[ix[sid(ss,t)] for t in qt]]@E[[ix[sid(ts,t)] for t in ct]].T
            mats['e5_reused_cosine']=e; mats['e5_csls']=csls(e)
            for m,A in mats.items():
                if A.shape!=(len(Q),len(C)) or not np.isfinite(A).all(): raise ValueError('Invalid score matrix')
                for j,q in enumerate(qids):
                    allrows.append(dict(method=m,task=task,query_id=q,**metrics(dict(zip(cids,A[j])),qrels[q])))
            np.savez_compressed(out/'scores'/f'{task}.npz',query_ids=np.asarray(qids),candidate_ids=np.asarray(cids),**mats)
            diagnostics.append(dict(task=task,seconds=time.perf_counter()-start,**diag))
            write_csv(out/'query_metrics.csv',allrows,list(allrows[0]))
            write_csv(out/'operator_diagnostics.csv',diagnostics,list(diagnostics[0]))
    fields=['success_at_1','success_at_5','success_at_10','recall_at_10','reciprocal_rank','ndcg_at_10','tie_adjusted_success_at_1']
    buckets=defaultdict(list)
    for r in allrows:buckets[r['method'],r['task']].append(r)
    taskrows=[dict(method=m,task=t,queries=len(v),**{k:float(np.mean([r[k] for r in v])) for k in fields}) for (m,t),v in sorted(buckets.items())]
    macro=[]
    for m in sorted({r['method'] for r in taskrows}):
        v=[r for r in taskrows if r['method']==m]
        if len(v)!=10: raise ValueError('Incomplete tasks')
        macro.append(dict(method=m,tasks=len(v),**{k:float(np.mean([r[k] for r in v])) for k in fields}))
    write_csv(out/'task_metrics.csv',taskrows,list(taskrows[0])); write_csv(out/'macro_metrics.csv',macro,list(macro[0]))
    dump(out/'STATUS.json',{'execution':'COMPLETED','publication_ready':False,'diagnostic_only':True,'data_gate':status['data_gate'],'candidate_test_scored':False,'training_sha256':sha(a.train),'audit_signature':status['signature'],'embedding_sha256':manifest['embedding_sha256'],'numpy':np.__version__,'scipy':scipy.__version__,'script_sha256':sha(__file__),'core_sha256':sha(Path(__file__).parent/'core.py'),'tokenization':'case and punctuation preserving whitespace split on audit-canonical text','em_initialization':'uniform full target vocabulary, first update simplified algebraically','output_hashes':{str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()}})
    print('COMPLETED_DIAGNOSTIC_ONLY',flush=True)
if __name__=='__main__':main()

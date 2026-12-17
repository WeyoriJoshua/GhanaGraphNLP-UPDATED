"""Diagnostic-only degree-preserving alignment rewiring of binary-IDF graph.
Run alongside core.py and p1_rev02a_reconstruct.py, from existing project root.
"""
import argparse, json, random, time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import sparse as sp
from core import sha, read_csv, write_csv, dump, load_pairs, metrics, LANGS
from p1_rev02a_reconstruct import counts, binary, norm, weighted, idf

FIELDS=['success_at_1','success_at_5','success_at_10','recall_at_10','reciprocal_rank','ndcg_at_10','tie_adjusted_success_at_1']
def rewire(T,seed,multiplier=10):
    # Simple bipartite edge swaps. Both node degree sequences preserved.
    a,b=T.nonzero(); edges=list(zip(a.tolist(),b.tolist())); original=set(edges); occupied=set(edges)
    n=len(edges); target=multiplier*n; rng=random.Random(seed); accepted=attempts=0
    if n<2: raise ValueError('Too few edges to rewire')
    while accepted<target and attempts<100*target:
        i,j=rng.sample(range(n),2); x,y=edges[i]; u,v=edges[j]; attempts+=1
        if x==u or y==v or (x,v) in occupied or (u,y) in occupied: continue
        occupied.remove((x,y)); occupied.remove((u,v)); occupied.add((x,v)); occupied.add((u,y)); edges[i]=(x,v); edges[j]=(u,y); accepted+=1
    if accepted!=target: raise ValueError('Swap target not reached')
    r,c=zip(*edges); W=sp.csr_matrix((np.ones(n),(r,c)),shape=T.shape)
    if W.nnz!=T.nnz or not np.array_equal(W.sum(axis=0),T.sum(axis=0)) or not np.array_equal(W.sum(axis=1),T.sum(axis=1)): raise ValueError('Degree invariant violation')
    return W,dict(seed=seed,accepted_swaps=accepted,requested_swaps=target,attempts=attempts,retained_original_edges=len(original&occupied),edge_count=n)

class Task:
    def __init__(self,source,target,Q,C,qrels):
        self.Q=Q; self.C=C; self.qrels=qrels; self.qids=[r['query_id'] for r in Q]; self.cids=[r['candidate_id'] for r in C]
        B,sv=counts(source); D,tv=counts(target); sw=idf(B); tw=idf(D)
        q,_=counts([r['text'] for r in Q],sv); c,_=counts([r['text'] for r in C],tv)
        self.left=norm(weighted(binary(q),sw))@norm(binary(B).T.tocsr())
        self.right=norm(binary(D)); self.tw=tw; self.c=norm(weighted(binary(c),tw),2)
        ci={v:i for i,v in enumerate(self.cids)}; self.rel=np.zeros((len(Q),len(C)),dtype=bool)
        for i,qid in enumerate(self.qids):
            if not qrels[qid] or any(v!=1 for v in qrels[qid].values()): raise ValueError('Expected nonempty binary qrels')
            self.rel[i,[ci[cid] for cid in qrels[qid]]]=True
    def score(self,T): return (norm(weighted((self.left@norm(T))@self.right,self.tw),2)@self.c.T).toarray()
    def evaluate(self,A):
        if A.shape!=self.rel.shape or not np.isfinite(A).all(): raise ValueError('Bad scores')
        # Candidate IDs sorted ascending, stable descending sort matches core.metrics ties.
        order=np.argsort(-A,axis=1,kind='stable'); ranked=np.take_along_axis(self.rel,order,axis=1)
        first=ranked.argmax(axis=1)+1; k=min(10,A.shape[1]); n=self.rel.sum(axis=1)
        discount=1/np.log2(np.arange(2,k+2)); dcg=ranked[:,:k]@discount
        ideal=np.array([discount[:min(k,v)].sum() for v in n]); ties=A==A.max(axis=1,keepdims=True)
        v=np.column_stack([first==1,first<=5,first<=10,ranked[:,:k].sum(axis=1)/n,1/first,dcg/ideal,(ties&self.rel).sum(axis=1)/ties.sum(axis=1)])
        return v,order[:,0]

def self_test():
    T=sp.eye(6,format='csr'); W,d=rewire(T,17,2); assert d['accepted_swaps']==12 and W.nnz==6
    Q=[dict(query_id='q1',text='a b'),dict(query_id='q2',text='z')]; C=[dict(candidate_id='c1',text='x'),dict(candidate_id='c2',text='y'),dict(candidate_id='c3',text='z')]; rel={'q1':{'c1':1,'c2':1},'q2':{'c3':1}}
    t=Task(['a b','a','b','c','d','e'],['x','y','z','w','u','v'],Q,C,rel); A=t.score(T); v,p=t.evaluate(A)
    for i,q in enumerate(Q):
        r=metrics(dict(zip(t.cids,A[i])),rel[q['query_id']]); assert np.allclose(v[i],[r[k] for k in FIELDS]); assert t.cids[p[i]]==r['predicted_top1_id']
    print('SELF_TEST_PASSED')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--train',default='inputs/train.csv'); p.add_argument('--audit',default='outputs/p1_semantic_audit'); p.add_argument('--reconstruction',default='outputs/p1_rev02a_reconstruction'); p.add_argument('--output',default='outputs/p1_rev02b_structure'); p.add_argument('--allow-blocked-diagnostic',action='store_true'); a=p.parse_args()
    if a.self_test: return self_test()
    if not a.allow_blocked_diagnostic: raise ValueError('Explicit diagnostic acknowledgement required')
    base,prev,out=map(Path,[a.audit,a.reconstruction,a.output]); s=json.loads((base/'PREFLIGHT_STATUS.json').read_text(encoding='utf-8-sig')); r=json.loads((prev/'STATUS.json').read_text(encoding='utf-8-sig'))
    if s['execution']!='COMPLETED' or s['synthetic'] or r['execution']!='COMPLETED' or r['candidate_test_scored'] or r['audit_signature']!=s['signature']: raise ValueError('Incompatible input run')
    if sha(Path(__file__).parent/'core.py')!=r['core_sha256'] or sha(Path(__file__).parent/'p1_rev02a_reconstruct.py')!=r['script_sha256']: raise ValueError('Existing implementation fingerprint mismatch')
    if sha(a.train)!=r['training_sha256'] or sha(a.train)!='e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5': raise ValueError('Unexpected training file')
    for f in ['validation_queries.csv','validation_candidates.csv','validation_qrels.csv']:
        if sha(base/f)!=s['output_hashes'][f]: raise ValueError('Audit checksum mismatch '+f)
    for k,h in r['output_hashes'].items():
        if sha(prev/k.replace('\\','/'))!=h: raise ValueError('Reconstruction checksum mismatch '+k)
    rows,err=load_pairs([{'path':a.train,'partition':'train'}],{'pair_id':'pair_id','language':'language','english':'english','local':'target','group_id':'overlap_group_id'})
    if err or len(rows)!=18561: raise ValueError('Invalid training')
    Q=read_csv(base/'validation_queries.csv'); C=read_csv(base/'validation_candidates.csv'); rel=defaultdict(dict)
    for x in read_csv(base/'validation_qrels.csv'): rel[x['query_id']][x['candidate_id']]=int(x['relevance'])
    if len(Q)!=4155 or len(C)!=4155: raise ValueError('Unexpected validation size')
    out.mkdir(parents=True,exist_ok=False); taskrows=[]; diag=[]; queryrows=[]; checks=[]
    for li,lang in enumerate(LANGS):
        pairs=[(x['english'],x['local']) for x in rows if x['language']==lang]; en=sorted({x for x,y in pairs}); lo=sorted({y for x,y in pairs}); ei={x:i for i,x in enumerate(en)}; ti={x:i for i,x in enumerate(lo)}
        T=binary(sp.csr_matrix((np.ones(len(pairs)),([ei[x] for x,y in pairs],[ti[y] for x,y in pairs])),shape=(len(en),len(lo))))
        tasks=[]; accum=[]; auth=[]
        for di,direction in enumerate(['en_to_local','local_to_en']):
            task=lang+'_'+direction; t=Task(*( (en,lo) if not di else (lo,en)),sorted([x for x in Q if x['task']==task],key=lambda x:x['query_id']),sorted([x for x in C if x['task']==task],key=lambda x:x['candidate_id']),rel); A=t.score(T if not di else T.T.tocsr())
            with np.load(prev/'scores'/f'{task}.npz',allow_pickle=False) as z:
                if z['query_ids'].tolist()!=t.qids or z['candidate_ids'].tolist()!=t.cids: raise ValueError('Candidate order mismatch')
                expected=z['binary_idf_graph']; error=float(np.max(np.abs(A-expected))); v,top=t.evaluate(A); old,oldtop=t.evaluate(expected)
                if error>1e-10 or not np.array_equal(top,oldtop) or not np.allclose(v,old,atol=1e-12,rtol=0): raise ValueError('Authentic graph mismatch '+task)
            checks.append(dict(task=task,max_abs_error=error,identical_top1=True)); tasks.append((task,t)); accum.append(np.zeros_like(v)); auth.append(v)
            taskrows.append(dict(task=task,seed='original',queries=len(v),**dict(zip(FIELDS,v.mean(axis=0)))))
            zero,_=t.evaluate(np.zeros_like(A)); taskrows.append(dict(task=task,seed='translation_removed',queries=len(v),**dict(zip(FIELDS,zero.mean(axis=0)))))
        for j in range(30):
            seed=2026120700+100*li+j; W,d=rewire(T,seed); diag.append(dict(language=lang,realisation=j+1,**d))
            for di,(task,t) in enumerate(tasks):
                v,_=t.evaluate(t.score(W if not di else W.T.tocsr())); accum[di]+=v
                taskrows.append(dict(task=task,seed=str(j+1),queries=len(v),**dict(zip(FIELDS,v.mean(axis=0)))))
            print(lang,'rewiring',j+1,'/30',flush=True)
        for di,(task,t) in enumerate(tasks):
            for i,qid in enumerate(t.qids): queryrows.append(dict(task=task,query_id=qid,authentic_success_at_1=float(auth[di][i,0]),mean_rewired_success_at_1=float(accum[di][i,0]/30),authentic_mrr=float(auth[di][i,4]),mean_rewired_mrr=float(accum[di][i,4]/30)))
        for name,records in [('task_metrics.csv',taskrows),('rewiring_diagnostics.csv',diag),('query_contrasts.csv',queryrows),('authentic_checks.csv',checks)]: write_csv(out/name,records,list(records[0]))
    macro=[]
    for seed in ['original','translation_removed']+[str(j+1) for j in range(30)]:
        vals=[x for x in taskrows if x['seed']==seed]; assert len(vals)==10
        macro.append(dict(realisation=seed,tasks=10,**{k:float(np.mean([x[k] for x in vals])) for k in FIELDS}))
    write_csv(out/'macro_metrics.csv',macro,list(macro[0])); dump(out/'STATUS.json',dict(execution='COMPLETED_DIAGNOSTIC_ONLY',publication_ready=False,data_gate=s['data_gate'],candidate_test_scored=False,realizations_per_language=30,training_sha256=sha(a.train),audit_signature=s['signature'],reconstruction_status_sha256=sha(prev/'STATUS.json'),script_sha256=sha(__file__),core_sha256=sha(Path(__file__).parent/'core.py'),reconstruction_script_sha256=sha(Path(__file__).parent/'p1_rev02a_reconstruct.py'),output_hashes={f.name:sha(f) for f in out.glob('*.csv')})); print('COMPLETED_DIAGNOSTIC_ONLY')
if __name__=='__main__': main()

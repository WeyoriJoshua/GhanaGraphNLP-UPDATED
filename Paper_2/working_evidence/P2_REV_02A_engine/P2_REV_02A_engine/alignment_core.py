"""P3_06: transparent training-only IBM1-style alignment and graph-feasibility operators.
Not a verified linguistic aligner and not a trainable GNN. All estimators are pilot-only.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize


def tokens(s, cap=12):
    return str(s).strip().split()[:cap]  # matches P3_05's tokenization convention


def vocab_from_sentences(sentences, cap=12, max_vocab=2000, min_freq=2):
    freq=Counter(w for s in sentences for w in tokens(s,cap))
    top=sorted(((-v,w) for w,v in freq.items() if v>=min_freq))[:max_vocab]
    return {w:i for i,(_,w) in enumerate(top)}


def fit_ibm1(sentences, src_vocab, tgt_vocab, iterations=5, cap=12):
    """No NULL token. Conditional p(t|s), estimated on training pairs only.
    Inputs are the same language pair in opposite order when fitting reverse model.
    """
    co=defaultdict(set);seq=[];supports=Counter()
    for src,tgt in sentences:
        a=list(dict.fromkeys(w for w in tokens(src,cap) if w in src_vocab))
        b=list(dict.fromkeys(w for w in tokens(tgt,cap) if w in tgt_vocab))
        if not a or not b:continue
        seq.append((a,b))
        for x in a:
            co[x].update(b)
            for y in b:supports[(x,y)]+=1
    probs={x:{y:1/len(ys) for y in sorted(ys)} for x,ys in co.items() if ys}
    for _ in range(iterations):
        counts=defaultdict(lambda:defaultdict(float))
        for a,b in seq:
            for y in b:
                z=sum(probs.get(x,{}).get(y,0) for x in a)
                if z<=0:continue
                for x in a:
                    p=probs.get(x,{}).get(y,0)
                    if p>0:counts[x][y]+=p/z
        probs={x:{y:v/t for y,v in ys.items()} for x,ys in counts.items()
               if (t:=sum(ys.values()))>0}
    return probs,supports,len(seq)


def build_alignment_graph(train_lang,cap=12,max_vocab=2000,iters=5,min_support=2,
                          min_score=.025,top_k=6):
    en=vocab_from_sentences(train_lang.english,max_vocab=max_vocab,cap=cap)
    tgt=vocab_from_sentences(train_lang.target,max_vocab=max_vocab,cap=cap)
    seq=list(zip(train_lang.english.astype(str),train_lang.target.astype(str)))
    fwd,supports,nfit=fit_ibm1(seq,en,tgt,iters,cap)
    rev,_,_=fit_ibm1([(b,a) for a,b in seq],tgt,en,iters,cap)
    # Mutual lexical evidence; all columns may be unknown for an OOV query.
    candidate=[]
    for s,ys in fwd.items():
        for t,p1 in ys.items():
            p2=rev.get(t,{}).get(s,0.)
            if p2<=0 or supports[(s,t)]<min_support:continue
            score=math.sqrt(p1*p2)
            if score>=min_score:
                candidate.append((s,t,score,supports[(s,t)],p1,p2))
    by_src=defaultdict(list);by_tgt=defaultdict(list)
    for c in candidate:by_src[c[0]].append(c);by_tgt[c[1]].append(c)
    allow_s=set();allow_t=set()
    for s,vs in by_src.items():allow_s.update((x[0],x[1]) for x in sorted(vs,key=lambda x:(-x[2],x[1]))[:top_k])
    for t,vs in by_tgt.items():allow_t.update((x[0],x[1]) for x in sorted(vs,key=lambda x:(-x[2],x[0]))[:top_k])
    kept=[c for c in candidate if (c[0],c[1]) in allow_s and (c[0],c[1]) in allow_t]
    rows=[en[x[0]] for x in kept];cols=[tgt[x[1]] for x in kept];vals=[x[2] for x in kept]
    W=sp.csr_matrix((np.asarray(vals,dtype=np.float32),(rows,cols)),shape=(len(en),len(tgt)),dtype=np.float32)
    edge_table=[{'english_word':s,'target_word':t,'weight':float(w),'cooccurrence_support':int(c),
                 'p_target_given_english':float(p1),'p_english_given_target':float(p2)} for s,t,w,c,p1,p2 in kept]
    stats={'fit_pairs_used':nfit,'english_vocab':len(en),'target_vocab':len(tgt),
           'candidate_links':len(candidate),'retained_links':len(kept),
           'english_covered_nodes':int((np.diff(W.indptr)>0).sum()),
           'target_covered_nodes':int((np.diff(W.tocsc().indptr)>0).sum()),
           'edge_score_is_calibrated_probability':False,
           'alignment_definition':'symmetric square-root IBM1 posteriors filtered by support and mutual top-k; provisional hypotheses, not gold alignment'}
    return en,tgt,W,edge_table,stats


def row_topk(M,k=12):
    """Sparse top-k pruning (deterministic ties) after graph multiplication."""
    M=M.tocsr();indptr=[0];indices=[];data=[]
    for i in range(M.shape[0]):
        s,e=M.indptr[i:i+2];vals=M.data[s:e];cols=M.indices[s:e]
        order=np.lexsort((cols,-vals))[:k]
        indices.extend(cols[order].tolist());data.extend(vals[order].tolist());indptr.append(len(indices))
    return sp.csr_matrix((np.asarray(data,dtype=np.float32),np.asarray(indices,dtype=np.int32),
                          np.asarray(indptr,dtype=np.int32)),shape=M.shape)


def diffusion(W,k=12):
    """Deterministic 3-cross-edge diffusion W W^T W, top-k sparse truncation.
    Same training-only alignments as direct lexical baseline, no new information.
    """
    if not W.nnz:return sp.csr_matrix(W.shape,dtype=np.float32)
    T=normalize(W,norm='l1',axis=1)
    left=row_topk(T@T.T,k)
    return normalize(row_topk(left@T,k),axis=1).tocsr()


def rewire_bipartite(W,seed,swap_fraction=1.,max_attempt_factor=25):
    """Exact binary row/column-degree preserving switches; global weight multiset preserved.
    Weighted row/column strength is NOT preserved, a declared intervention limitation.
    """
    rng=np.random.default_rng(seed);coo=W.tocoo()
    triples=sorted(zip(coo.row.tolist(),coo.col.tolist(),coo.data.tolist()))
    pairs=[(i,j) for i,j,_ in triples];weights=np.array([w for _,_,w in triples],dtype=np.float32)
    pool=list(pairs);occupied=set(pool);n=len(pool)
    succeeded=0;target=max(1,math.ceil(n*swap_fraction)) if n>=2 else 0
    for _ in range(max(100,target*max_attempt_factor)):
        if succeeded>=target:break
        i,j=rng.integers(0,n,size=2)
        if i==j:continue
        a,b=pool[i];c,d=pool[j]
        if a==c or b==d:continue
        new1=(a,d);new2=(c,b)
        if new1 in occupied or new2 in occupied:continue
        occupied.remove(pool[i]);occupied.remove(pool[j]);occupied.add(new1);occupied.add(new2)
        pool[i]=new1;pool[j]=new2;succeeded+=1
    # Explicit weights reassigned in sorted edge order; distribution unchanged.
    pool=sorted(pool)
    result=sp.csr_matrix((weights,([x[0] for x in pool],[x[1] for x in pool])),shape=W.shape)
    if not np.array_equal(np.diff(W.indptr),np.diff(result.indptr)):raise AssertionError('Row degrees changed')
    if not np.array_equal(np.diff(W.tocsc().indptr),np.diff(result.tocsc().indptr)):raise AssertionError('Column degrees changed')
    if not np.array_equal(np.sort(W.data),np.sort(result.data)):raise AssertionError('Weight multiset changed')
    altered=1-len(occupied&set(pairs))/max(1,len(pairs))
    return result,{'requested_swaps':target,'completed_swaps':succeeded,
                   'edge_fraction_changed':altered,'binary_degree_preserved':True,
                   'global_weight_multiset_preserved':True,'weighted_degree_preserved':False}


def bow(texts,vocab,cap=12):
    rows=[];cols=[];vals=[]
    for i,s in enumerate(texts):
        counts=Counter(w for w in tokens(s,cap) if w in vocab)
        for w,n in counts.items():rows.append(i);cols.append(vocab[w]);vals.append(n)
    return sp.csr_matrix((np.asarray(vals,dtype=np.float32),(rows,cols)),shape=(len(texts),len(vocab)),dtype=np.float32)


def lexical_cosine(qtexts,ctexts,qvocab,cvocab,W,cap=12):
    A=bow(qtexts,qvocab,cap);B=bow(ctexts,cvocab,cap)
    P=normalize(A@W,norm='l2',axis=1)
    S=P@normalize(B,norm='l2',axis=1).T
    return np.asarray(S.toarray(),dtype=np.float32)


def canonical_metrics(S):
    if not np.isfinite(S).all():raise FloatingPointError('Invalid score matrix')
    n=S.shape[0]
    if S.shape!=(n,n):raise ValueError('Paired square candidate matrix required')
    ix=np.arange(n);truth=S[ix,ix]
    rank=1+(S>truth[:,None]).sum(1)+((S==truth[:,None])&(ix[None,:]<ix[:,None])).sum(1)
    hit=(np.argmax(S,axis=1)==ix).astype(np.int8)
    if not np.array_equal(hit,(rank==1)):raise AssertionError('Tie-breaking inconsistent')
    return hit,(1/rank).astype(np.float32),(rank<=10).astype(np.int8)


def suggested_links(english,target,fwd,rev,cap=12):
    src=tokens(english,cap);tgt=tokens(target,cap);pairs=[]
    for i,s in enumerate(src):
        scores=[]
        for j,t in enumerate(tgt):
            z=math.sqrt(fwd.get(s,{}).get(t,0.)*rev.get(t,{}).get(s,0.))
            if z>0:scores.append((j,z))
        if scores:
            j,sc=max(scores,key=lambda a:(a[1],-a[0]));pairs.append((i,j,sc))
    return pairs

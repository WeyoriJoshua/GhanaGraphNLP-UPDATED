"""P3_05 controlled graph operators and trainable architectures.
Original P3_04 TokenGraph/Encoder functions are retained in p3_04_reference.py.
All P3_05 graph controls are built on outer-training pairs ONLY.
"""
from collections import Counter
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from p3_04_reference import TokenGraph

CONTROLS=('original','typed_rewired','cross_removed','no_edges')
MODELS=('capacity_mlp','sage','rgcn','gated_rgcn','fixedhalf_rgcn')


def _degrees(edges, relation):
    sub=edges[edges[:,2]==relation]
    return Counter(sub[:,0].tolist()),Counter(sub[:,1].tolist())


def _rewire_undirected_pairs(pairs, rng, swap_fraction, max_attempt_factor=16):
    """Degree-preserving swaps on simple undirected edges (used for rels 0,1).

    Each successful swap (a,b),(c,d) -> (a,d),(c,b) preserves all
    undirected node degrees, avoids self-loops, and avoids duplicates.
    """
    pairs=set(pairs);pool=list(sorted(pairs));n=len(pool)
    target=max(1,math.ceil(n*swap_fraction)) if n>=2 else 0
    successes=0
    for _ in range(max(100,max_attempt_factor*target)):
        if successes>=target:break
        i,j=rng.integers(0,n,size=2)
        if i==j:continue
        a,b=pool[i];c,d=pool[j]
        if len({a,b,c,d})!=4:continue
        # Try a random orientation, preserving node degree either way.
        if int(rng.integers(2)):
            a,b=b,a
        if int(rng.integers(2)):
            c,d=d,c
        x=tuple(sorted((a,d)));y=tuple(sorted((c,b)))
        if x==y or x in pairs or y in pairs:continue
        old1=pool[i];old2=pool[j]
        pairs.remove(old1);pairs.remove(old2)
        pairs.add(x);pairs.add(y)
        pool[i]=x;pool[j]=y
        successes+=1
    return pairs,successes,target


def _rewire_bipartite_pairs(pairs, rng, swap_fraction, max_attempt_factor=16):
    """Directed bipartite edge switches; exact source out-/target in-degrees."""
    pool=list(sorted(pairs));edge_set=set(pool);n=len(pool)
    target=max(1,math.ceil(n*swap_fraction)) if n>=2 else 0
    successes=0
    for _ in range(max(100,max_attempt_factor*target)):
        if successes>=target:break
        i,j=rng.integers(0,n,size=2)
        if i==j:continue
        a,b=pool[i];c,d=pool[j]
        if len({a,b,c,d})!=4:continue
        x=(a,d);y=(c,b)
        if x in edge_set or y in edge_set:continue
        edge_set.remove(pool[i]);edge_set.remove(pool[j]);edge_set.add(x);edge_set.add(y)
        pool[i]=x;pool[j]=y
        successes+=1
    return edge_set,successes,target


def apply_graph_control(graph, control, seed, fold, replicate=0, swap_fraction=1.0):
    """Modify an outer-train TokenGraph in place and verify topology invariants.

    Exact binary typed in/out degree is preserved for typed_rewired. The source
    construction creates directed reciprocals within relations 0/1 and between
    relations 2/3; these are preserved by paired swaps. Parallel/count weights
    are *not* preserved or used in the GNN scoring operator.
    """
    if control not in CONTROLS:raise ValueError('Unknown control '+control)
    orig=graph.edges.copy()
    before=[_degrees(orig,r) for r in range(4)]
    original_set=set(map(tuple,orig.tolist()))
    info={'control':control,'seed':seed,'fold':fold,'replicate':replicate,
          'original_edges':len(orig),'swap_fraction_requested':swap_fraction}
    if control=='no_edges':
        graph.edges=np.empty((0,3),dtype=np.int64)
    elif control=='cross_removed':
        graph.edges=orig[orig[:,2]<2].copy()
    elif control=='typed_rewired':
        rng=np.random.default_rng(seed+fold*100003+replicate*104729)
        edges=[];swaps={};requested={}
        for r in (0,1):
            sub={(int(u),int(v)) for u,v,t in orig if int(t)==r}
            undirected={tuple(sorted((u,v))) for u,v in sub}
            if any((v,u) not in sub for u,v in sub):
                raise AssertionError(f'Relation {r}: reciprocity was not present in source')
            result,s,target=_rewire_undirected_pairs(undirected,rng,swap_fraction)
            swaps[str(r)]=s;requested[str(r)]=target
            for u,v in result:
                edges.extend(((u,v,r),(v,u,r)))
        rel2={(int(u),int(v)) for u,v,t in orig if int(t)==2}
        rel3={(int(u),int(v)) for u,v,t in orig if int(t)==3}
        if {(v,u) for u,v in rel2}!=rel3:
            raise AssertionError('Cross-relation 2/3 reciprocal edge constraint failed before swap')
        result,s,target=_rewire_bipartite_pairs(rel2,rng,swap_fraction)
        swaps['2+3']=s;requested['2+3']=target
        for u,v in result:
            edges.extend(((u,v,2),(v,u,3)))
        new=np.asarray(sorted(edges),dtype=np.int64).reshape(-1,3)
        if len(new)!=len(orig) or len(set(map(tuple,new.tolist())))!=len(new):
            raise AssertionError('Rewire changed edge cardinality or created duplicates')
        for r in range(4):
            if _degrees(new,r)!=before[r]:
                raise AssertionError(f'Typed directed degree preservation failed for {r}')
        if np.any(new[:,0]==new[:,1]):raise AssertionError('Rewire introduced self loops')
        info['swaps_completed']=swaps;info['swaps_requested']=requested
        info['fraction_edges_changed']=1-len(set(map(tuple,new.tolist())) & original_set)/len(orig)
        if sum(swaps.values())==0:raise RuntimeError('Rewire failed to perform any swaps')
        graph.edges=new
    else:
        graph.edges=orig
    info['actual_edges']=len(graph.edges)
    info['edge_counts_after']={str(r):int(np.sum(graph.edges[:,2]==r)) for r in range(4)} if len(graph.edges) else {str(r):0 for r in range(4)}
    info['binary_typed_degree_preserved']=bool(control=='typed_rewired')
    info['crosslingual_edges_present']=bool(np.any(graph.edges[:,2]>=2)) if len(graph.edges) else False
    graph.stats.update(info)
    return info


class GraphEncoder05(nn.Module):
    """Matched outer-training encoders for the structural/capacity audit.

    capacity_mlp carries exactly the SAME trainable tensor shapes as rgcn,
    and applies all four relation-width matrices to token embeddings without
    any neighbor messages; this isolates the effect of message passing better
    than a disconnected R-GCN whose unused relation matrices never train.
    The gated and fixed-half branches share all common R-GCN tensor shapes;
    learned gating has an extra small trained gate_layer (reported explicitly).
    """
    def __init__(self,n_nodes,text_dim,width,kind):
        super().__init__()
        if kind not in MODELS:raise ValueError(kind)
        self.kind=kind;self.width=width
        self.node=nn.Embedding(n_nodes,width,padding_idx=0)
        self.qmap=nn.Linear(width,text_dim,bias=False)
        self.pmap=nn.Linear(width,text_dim,bias=False)
        self.alpha=nn.Parameter(torch.tensor(-2.5))
        self.selfproj=nn.Linear(width,width)
        if kind=='sage':self.neighbor=nn.Linear(width,width,bias=False)
        else:
            self.rel=nn.Parameter(torch.empty(4,width,width))
            nn.init.xavier_uniform_(self.rel);self.rel.data.mul_(0.2)
        self.gate_layer=nn.Linear(width+2,1) if kind=='gated_rgcn' else None

    def token_vectors(self,edges):
        h=F.normalize(self.node.weight,dim=-1)
        agg=torch.zeros_like(h)
        if self.kind=='capacity_mlp':
            # Every matrix parameter participates, but no messages traverse edges.
            agg=sum(h @ self.rel[r] for r in range(4))/4.
        elif len(edges):
            src=edges[:,0];dst=edges[:,1];types=edges[:,2]
            counts=torch.zeros((h.shape[0],1),device=h.device,dtype=h.dtype)
            counts.index_add_(0,dst,torch.ones((dst.shape[0],1),device=h.device,dtype=h.dtype))
            if self.kind=='sage':
                agg.index_add_(0,dst,self.neighbor(h[src]))
            else:
                for r in range(4):
                    mask=types==r
                    if torch.any(mask):
                        # O(V*width^2 + E*width), not O(E*width^2).
                        agg.index_add_(0,dst[mask],(h @ self.rel[r])[src[mask]])
            agg=agg/counts.clamp(min=1)
        z=F.normalize(F.relu(self.selfproj(h)+agg),dim=-1)
        return torch.cat((torch.zeros_like(z[:1]),z[1:]),0)

    def gate_values(self,ids,h,override=None):
        emb=F.embedding(ids,h,padding_idx=0)
        mask=(ids!=0).unsqueeze(-1)
        pooled=(emb*mask).sum(1)/mask.sum(1).clamp(min=1)
        if override is not None:
            g=torch.full((len(ids),1),float(override),device=ids.device,dtype=pooled.dtype)
        elif self.kind=='gated_rgcn':
            cov=mask.float().mean(1)
            norm=(pooled**2).sum(-1,keepdim=True).sqrt()
            g=torch.sigmoid(self.gate_layer(torch.cat((pooled,cov,norm),-1)))
        elif self.kind=='fixedhalf_rgcn':
            g=torch.full((len(ids),1),0.5,device=ids.device,dtype=pooled.dtype)
        else:
            g=torch.ones((len(ids),1),device=ids.device,dtype=pooled.dtype)
        return pooled,g

    def forward(self,base,ids,h,role,override=None,return_gates=False):
        pooled,g=self.gate_values(ids,h,override)
        proj=self.qmap(pooled) if role=='query' else self.pmap(pooled)
        ans=F.normalize(base+torch.sigmoid(self.alpha)*g*proj,dim=-1)
        return (ans,g) if return_gates else ans

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

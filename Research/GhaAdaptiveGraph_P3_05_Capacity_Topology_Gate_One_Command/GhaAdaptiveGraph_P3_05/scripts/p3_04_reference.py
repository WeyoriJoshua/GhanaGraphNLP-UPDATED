#!/usr/bin/env python3
"""GhaAdaptiveGraph P3_03: guarded group-held-out inductive token GNN experiment.
THIS IS A DEVELOPMENT PROTOCOL, NOT A PROTECTED TEST.
"""
import argparse, json, hashlib, os, platform, random, time, traceback, sys
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import contextmanager
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

LANGUAGES=('Ewe','Fante','Ga','Kusaal','Twi')

def dump_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,default=str),encoding='utf8');tmp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def groups(df):return df.overlap_group_id.astype(str).values

def toks(text, cap):return str(text).strip().split()[:cap]

def set_seed(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None

class Encoder:
 def __init__(self,backend,model,device,hash_dim=256,batch=32):
    self.backend=backend;self.device=device;self.batch=batch
    if backend=='hash':
      self.hashvec=HashingVectorizer(n_features=hash_dim,analyzer='char',ngram_range=(2,5),alternate_sign=False,norm='l2',lowercase=False)
      self.dim=hash_dim
    else:
      from sentence_transformers import SentenceTransformer
      self.model=SentenceTransformer(model,device=device)
      self.dim=int(self.model.get_sentence_embedding_dimension())
    self.cache={}
 def encode(self,texts,role):
    keys=[(role,str(t)) for t in texts]
    missing=list(dict.fromkeys(k for k in keys if k not in self.cache))
    if missing:
      if self.backend=='hash':
        arr=self.hashvec.transform([t for _,t in missing]).toarray().astype('float32')
      else:
        pre='query: ' if role=='query' else 'passage: '
        arr=self.model.encode([pre+t for _,t in missing],batch_size=self.batch,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False).astype('float32')
      arr=normalize(arr,axis=1)
      for k,v in zip(missing,arr):self.cache[k]=v
    return np.ascontiguousarray(np.stack([self.cache[k] for k in keys]),dtype=np.float32)

class TokenGraph:
 """Inductive bilingual token graph, constructed only from OUTER TRAIN pairs.
 Nodes are language-scoped surface words. Crosslingual edges are co-occurrence,
 NOT verified word alignments. Held-out sentence translation links are never inserted.
 """
 def __init__(self,df,max_vocab=8000,max_tokens=12,max_cross=4,min_freq=2):
    self.max_tokens=max_tokens
    c=Counter()
    for r in df.itertuples():
      c.update('en:'+x for x in set(toks(r.english,max_tokens)))
      c.update(str(r.language)+':'+x for x in set(toks(r.target,max_tokens)))
    self.vocab={key:i+1 for i,(key,v) in enumerate(c.most_common()) if i<max_vocab and v>=min_freq}
    self.num_nodes=len(self.vocab)+1; e=Counter()
    for r in df.itertuples():
      a=list(dict.fromkeys(self.lookup('en',r.english)));b=list(dict.fromkeys(self.lookup(str(r.language),r.target)))
      a=[i for i in a if i];b=[i for i in b if i]
      for seq,kind in ((a,0),(b,1)):
        for i in range(len(seq)):
          for j in range(i+1,min(i+3,len(seq))):
            if seq[i]!=seq[j]: e[(seq[i],seq[j],kind)]+=1;e[(seq[j],seq[i],kind)]+=1
      for u in a[:max_cross]:
        for v in b[:max_cross]:
          e[(u,v,2)]+=1;e[(v,u,3)]+=1
    self.edges=np.array(list(e),dtype=np.int64).reshape(-1,3)
    self.weights=np.asarray(list(e.values()),dtype=np.float32)
    self.stats={'nodes':self.num_nodes,'directed_typed_edges':len(self.edges),'relation_edges':dict(Counter(self.edges[:,2].tolist())) if len(self.edges) else {},'oov_policy':'zero; no evaluation vocabulary fitting','edge_semantics':'sentence-window token co-occurrence and paired-sentence crosslingual co-occurrence; NOT word alignment'}
 def lookup(self,lang,text):return [self.vocab.get(lang+':'+w,0) for w in toks(text,self.max_tokens)]
 def batch(self,langs,texts,device):
    ids=[self.lookup(lang,s) for lang,s in zip(langs,texts)]
    length=max([len(x) for x in ids]+[1]);z=np.zeros((len(ids),length),dtype=np.int64)
    for i,x in enumerate(ids):z[i,:len(x)]=x
    return torch.from_numpy(z).to(device)

class GraphEncoder(nn.Module):
 def __init__(self,num_nodes,text_dim,width=64,kind='sage',gate=False):
    super().__init__();self.kind=kind;self.gate=gate
    self.node=nn.Embedding(num_nodes,width,padding_idx=0)
    self.qmap=nn.Linear(width,text_dim,bias=False)
    self.pmap=nn.Linear(width,text_dim,bias=False)
    self.alpha=nn.Parameter(torch.tensor(-2.5))
    self.gate_layer=nn.Linear(width+2,1) if gate else None
    if kind=='sage':self.neighbor=nn.Linear(width,width,bias=False);self.selfproj=nn.Linear(width,width)
    if kind in ('rgcn','gated_rgcn'):
      self.rel=nn.Parameter(torch.empty(4,width,width));nn.init.xavier_uniform_(self.rel);self.rel.data.mul_(0.2);self.selfproj=nn.Linear(width,width)
 def token_vectors(self,src,dst,rel,n):
    h=F.normalize(self.node.weight,dim=-1)
    if self.kind=='text':return h
    agg=torch.zeros_like(h); count=torch.zeros((h.size(0),1),device=h.device)
    if len(src):
      if self.kind=='sage':
        # Same operation as before, without building a relation matrix per edge.
        agg.index_add_(0,dst,self.neighbor(h[src]))
      else:
        # EXACT same per-edge transformation: h[src_i] @ rel[rel_i].
        # Transform only N node vectors once per relation, then gather E_r edges.
        # Avoid allocating self.rel[rel] with shape [E, width, width].
        for relation_id in range(4):
          selected=torch.nonzero(rel==relation_id,as_tuple=True)[0]
          if selected.numel():
            transformed=h @ self.rel[relation_id]
            agg.index_add_(0,dst[selected],transformed[src[selected]])
      count.index_add_(0,dst,torch.ones((dst.shape[0],1),device=h.device))
    out=F.relu(self.selfproj(h)+agg/count.clamp(min=1))
    out=F.normalize(out,dim=-1)
    return torch.cat([torch.zeros_like(out[:1]),out[1:]],0)
 def forward(self,base,ids,h,role):
    emb=F.embedding(ids,h,padding_idx=0)
    mask=(ids!=0).unsqueeze(-1)
    pooled=(emb*mask).sum(1)/mask.sum(1).clamp(min=1)
    if self.gate:
      cov=mask.float().mean(dim=1)
      avg=(pooled**2).sum(-1,keepdim=True).sqrt()
      g=torch.sigmoid(self.gate_layer(torch.cat([pooled,cov,avg],-1)))
    else:g=1.
    proj=self.qmap(pooled) if role=='query' else self.pmap(pooled)
    return F.normalize(base + torch.sigmoid(self.alpha)*g*proj,dim=-1)

def score_metrics(a,b):
    # a = query embeddings; b = candidate embeddings, row-paired qrels
    sim=a@b.T
    n=len(sim); idx=np.argmax(sim,axis=1); hits=idx==np.arange(n)
    actual=sim[np.arange(n),np.arange(n)]
    rank=1+(sim>actual[:,None]).sum(axis=1)+((sim==actual[:,None]) & (np.arange(n)[None,:]<np.arange(n)[:,None])).sum(axis=1)
    return {'success':hits.astype(float),'mrr':1./rank,'recall10':(rank<=10).astype(float),'top':idx}

def char_lexical_scores(train,ev,indices,direction):
    # Inductive: TF-IDF vectorizer fit only on outer-train text; held-out text only transformed.
    corpus=train.english.astype(str).tolist()+train.target.astype(str).tolist()
    vec=TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=20000,lowercase=False,sublinear_tf=True)
    fit=vec.fit(corpus)
    src=ev.iloc[indices]
    a=src.english if direction=='en_to_target' else src.target
    b=src.target if direction=='en_to_target' else src.english
    return (fit.transform(a.astype(str))@fit.transform(b.astype(str)).T).toarray().astype('float32')

def fit_ibm1(pairs,lang,direction,iterations=20,max_tokens=12):
    # Training-only IBM Model 1-style token translation. No NULL token; no pretrained lexicon.
    # This is an independent comparable lexical estimator, not a claimed exact Paper 1 replication.
    tr=pairs[pairs.language==lang]
    seq=[];cooc=defaultdict(set)
    for r in tr.itertuples():
      a=list(dict.fromkeys(toks(r.english if direction=='en_to_target' else r.target,max_tokens)))
      b=list(dict.fromkeys(toks(r.target if direction=='en_to_target' else r.english,max_tokens)))
      if not a or not b:continue
      seq.append((a,b))
      for x in a:cooc[x].update(b)
    p={x:{y:1./len(ys) for y in ys} for x,ys in cooc.items() if ys}
    for _ in range(iterations):
      counts=defaultdict(lambda:defaultdict(float));total=defaultdict(float)
      for a,b in seq:
        for y in b:
          den=sum(p.get(x,{}).get(y,0.) for x in a)
          if den<=0:continue
          for x in a:
            q=p.get(x,{}).get(y,0.)/den
            if q:counts[x][y]+=q;total[x]+=q
      for x,ys in counts.items():
        if total[x]:p[x]={y:v/total[x] for y,v in ys.items()}
    return p

def ibm1_similarity(lexicon,ev,indices,direction,max_tokens=12):
    # Candidate-conditioned alignment score; higher = better. Query words translated to target candidates.
    src=ev.iloc[indices]
    qtexts=src.english.astype(str).tolist() if direction=='en_to_target' else src.target.astype(str).tolist()
    ctexts=src.target.astype(str).tolist() if direction=='en_to_target' else src.english.astype(str).tolist()
    rows=[];cols=[];vals=[];vocab={}
    for qi,txt in enumerate(qtexts):
      pr=defaultdict(float)
      for w in toks(txt,max_tokens):
        for y,score in lexicon.get(w,{}).items():pr[y]+=score
      for y,v in pr.items():
        if y not in vocab:vocab[y]=len(vocab)
        rows.append(qi);cols.append(vocab[y]);vals.append(v)
    if not vocab:return np.zeros((len(indices),len(indices)),dtype=np.float32)
    q=csr_matrix((vals,(rows,cols)),shape=(len(indices),len(vocab)),dtype=np.float32)
    cr=[];cc=[];cv=[]
    for ci,txt in enumerate(ctexts):
      f=Counter(toks(txt,max_tokens))
      for y,v in f.items():
        if y in vocab:cr.append(ci);cc.append(vocab[y]);cv.append(v)
    cand=csr_matrix((cv,(cr,cc)),shape=(len(indices),len(vocab)),dtype=np.float32)
    # cosine normalization prevents unbounded length preference
    from sklearn.preprocessing import normalize as norm_sparse
    return (norm_sparse(q)@norm_sparse(cand).T).toarray().astype(np.float32)

def metrics_from_similarity(sim):
    if not np.isfinite(sim).all():raise FloatingPointError('Non-finite retrieval similarities: refusing corrupted rankings')
    n=len(sim); idx=np.argmax(sim,axis=1);hits=idx==np.arange(n)
    actual=sim[np.arange(n),np.arange(n)]
    rank=1+(sim>actual[:,None]).sum(axis=1)+((sim==actual[:,None]) & (np.arange(n)[None,:]<np.arange(n)[:,None])).sum(axis=1)
    return {'success':hits.astype(float),'mrr':1./rank,'recall10':(rank<=10).astype(float),'top':idx}

def train_one(kind,df,graph,enc,device,epoch,lr,width,batch,seed,max_batches=24):
    set_seed(seed)
    model=GraphEncoder(graph.num_nodes,enc.dim,width,kind,kind=='gated_rgcn').to(device)
    # gated_rgcn uses relation-aware convolution
    if kind=='gated_rgcn':model.kind='rgcn'
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    edge=graph.edges
    src=torch.as_tensor(edge[:,0],device=device,dtype=torch.long);dst=torch.as_tensor(edge[:,1],device=device,dtype=torch.long);rel=torch.as_tensor(edge[:,2],device=device,dtype=torch.long)
    en=df.english.astype(str).tolist();tg=df.target.astype(str).tolist();lang=df.language.astype(str).tolist()
    eq=torch.tensor(enc.encode(en,'query'),device=device);ep=torch.tensor(enc.encode(en,'passage'),device=device)
    tq=torch.tensor(enc.encode(tg,'query'),device=device);tp=torch.tensor(enc.encode(tg,'passage'),device=device)
    ei=graph.batch(['en']*len(en),en,device);ti=graph.batch(lang,tg,device)
    log=[]
    for ep_i in range(epoch):
      model.train();order=np.random.permutation(len(df));total=0.;n=0
      for ib,start in enumerate(range(0,len(df),batch)):
        if max_batches and ib>=max_batches:break
        ix=torch.as_tensor(order[start:start+batch],device=device)
        if len(ix)<2:continue
        optimizer.zero_grad(set_to_none=True)
        hidden=model.token_vectors(src,dst,rel,len(graph.vocab))
        a=model(eq[ix],ei[ix],hidden,'query');b=model(tp[ix],ti[ix],hidden,'passage')
        c=model(tq[ix],ti[ix],hidden,'query');d=model(ep[ix],ei[ix],hidden,'passage')
        temp=0.07
        labels=torch.arange(len(ix),device=device)
        loss=(F.cross_entropy(a@b.T/temp,labels)+F.cross_entropy(c@d.T/temp,labels))/2
        if not torch.isfinite(loss).all():raise FloatingPointError(f'{kind}: non-finite loss at epoch {ep_i+1}, batch {ib}')
        loss.backward()
        for pname,parameter in model.named_parameters():
          if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f'{kind}: non-finite gradient in {pname}, epoch {ep_i+1}, batch {ib}')
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        for pname,parameter in model.named_parameters():
          if not torch.isfinite(parameter).all():
            raise FloatingPointError(f'{kind}: non-finite weight in {pname}, epoch {ep_i+1}, batch {ib}')
        total+=float(loss.detach())*len(ix);n+=len(ix)
      if n==0:raise RuntimeError('No training minibatches were processed')
      log.append({'epoch':ep_i+1,'train_loss':total/max(n,1)})
    return model,log

@torch.no_grad()
def infer(model,graph,enc,df,device):
    model.eval();e=graph.edges
    src=torch.tensor(e[:,0],device=device);dst=torch.tensor(e[:,1],device=device);rel=torch.tensor(e[:,2],device=device)
    h=model.token_vectors(src,dst,rel,len(graph.vocab))
    en=df.english.astype(str).tolist();tg=df.target.astype(str).tolist();lang=df.language.astype(str).tolist()
    out={}
    for role in ('query','passage'):
      for side,texts,langs in (('en',en,['en']*len(en)),('target',tg,lang)):
        chunks=[]
        for k in range(0,len(df),256):
          base=torch.tensor(enc.encode(texts[k:k+256],role),device=device)
          ids=graph.batch(langs[k:k+256],texts[k:k+256],device)
          chunks.append(model(base,ids,h,role).cpu().numpy())
        out[f'{side}_{role}']=np.vstack(chunks)
        if not np.isfinite(out[f'{side}_{role}']).all():raise FloatingPointError('Non-finite model inference embeddings')
    return out

def bootstrap_pairwise(qdf,out,replicates,seed):
    """Whole-overlap-group bootstrap; equal task-weight Success@1, development only."""
    if replicates<=0:return
    keys=['language','direction'];methods=sorted(qdf.method.unique());tasks=sorted(set(zip(qdf.language,qdf.direction)))
    grps=sorted(qdf.overlap_group_id.unique());gmap={g:i for i,g in enumerate(grps)}
    mindex={m:i for i,m in enumerate(methods)};tindex={t:i for i,t in enumerate(tasks)}
    n_m=len(methods);n_t=len(tasks);n_g=len(grps)
    numer=np.zeros((n_m*n_t,n_g),dtype=np.float64);denom=np.zeros_like(numer)
    grouped=qdf.groupby(['method','language','direction','overlap_group_id']).hit1.agg(['sum','count']).reset_index()
    for r in grouped.itertuples():
      ix=mindex[r.method]*n_t+tindex[(r.language,r.direction)];j=gmap[r.overlap_group_id]
      numer[ix,j]=r.sum;denom[ix,j]=r.count
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(n_g,[1/n_g]*n_g,size=replicates).astype(float)
    sample_sum=weights@numer.T; sample_n=weights@denom.T
    sample_macro=np.divide(sample_sum,sample_n,out=np.zeros_like(sample_sum),where=sample_n>0).reshape(replicates,n_m,n_t).mean(-1)
    empirical=np.divide(numer.sum(-1),denom.sum(-1),out=np.zeros(n_m*n_t),where=denom.sum(-1)>0).reshape(n_m,n_t).mean(-1)
    rows=[]
    if 'e5' in mindex:
      ref=mindex['e5']
      for method in methods:
        if method=='e5':continue
        i=mindex[method];delta=(sample_macro[:,i]-sample_macro[:,ref])*100
        rows.append({'comparison':method+' minus e5','difference_pp':float((empirical[i]-empirical[ref])*100),'ci95_low_pp':float(np.percentile(delta,2.5)),'ci95_high_pp':float(np.percentile(delta,97.5)),'bootstrap_group_count':n_g,'replicates':replicates})
    pd.DataFrame(rows).to_csv(out/'paired_bootstrap.csv',index=False)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--train',default='inputs/train.csv');ap.add_argument('--output',default='outputs/all_five')
 ap.add_argument('--backend',choices=['e5','hash'],default='e5');ap.add_argument('--model',default='intfloat/multilingual-e5-base')
 ap.add_argument('--device',choices=['cuda','cpu'],default='cuda');ap.add_argument('--languages',default='')
 ap.add_argument('--outer-folds',type=int,default=3);ap.add_argument('--inner-folds',type=int,default=2)
 ap.add_argument('--epochs',type=int,default=6);ap.add_argument('--batch-size',type=int,default=128)
 ap.add_argument('--encoder-batch',type=int,default=32);ap.add_argument('--max-vocab',type=int,default=6000)
 ap.add_argument('--max-tokens',type=int,default=12);ap.add_argument('--width',type=int,default=64)
 ap.add_argument('--lr',type=float,default=0.001);ap.add_argument('--seed',type=int,default=20261113)
 ap.add_argument('--max-pairs-per-language',type=int,default=0)
 ap.add_argument('--models',default='text,sage,rgcn,gated_rgcn')
 ap.add_argument('--em-iters',type=int,default=20,help='0 disables lexical IBM1; positive values fit per-fold lexical EM')
 ap.add_argument('--bootstrap',type=int,default=300)
 ap.add_argument('--train-max-batches',type=int,default=16,help='Maximum gradient steps per epoch per GNN (0 for all)')
 ap.add_argument('--graph-control',choices=['original','rewired','no_edges'],default='original',help='Train-fold-only structural intervention')
 ap.add_argument('--graph-control-seed',type=int,default=8118)
 a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);start=time.time()
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable. Install CUDA PyTorch or run --device cpu.')
 if a.outer_folds<2 or a.inner_folds<2:raise ValueError('Need >=2 outer and inner folds.')
 if a.lr<=0 or a.lr>0.01:raise ValueError('Expected learning rate in (0, 0.01]; use conservative 0.0003 initially.')
 df=pd.read_csv(a.train,dtype=str).fillna('');required={'pair_id','language','english','target','overlap_group_id','partition'}
 if not required.issubset(df.columns):raise ValueError('Missing required columns: '+str(required-set(df.columns)))
 if df[['pair_id','language','english','target','overlap_group_id']].eq('').any().any():raise ValueError('Missing nonempty required records')
 langs=[s.strip() for s in a.languages.split(',') if s.strip()] or list(LANGUAGES)
 df=df[df.language.isin(langs)].copy();df=df[df.partition=='train'].copy()
 if a.max_pairs_per_language:
    # deterministic GROUP-BASED subsampling; do not split a group during sampling
    small=[]
    for lg,sub in df.groupby('language'):
      for _,g in sub.groupby('overlap_group_id',sort=True):
       if sum(len(y) for y in small if isinstance(y,pd.DataFrame) and (y.language==lg).all())>=a.max_pairs_per_language:break
       small.append(g)
    df=pd.concat(small,ignore_index=True)
 df=df.reset_index(drop=True)
 if df.pair_id.duplicated().any():raise ValueError('Duplicate pair identifiers')
 group_ids=groups(df)
 if len(np.unique(group_ids))<a.outer_folds:raise ValueError('Insufficient overlap groups')
 input_sha=sha(a.train);models=[x.strip() for x in a.models.split(',') if x.strip()]
 for m in models:
    if m not in ('text','sage','rgcn','gated_rgcn'):raise ValueError('Unknown model '+m)
 config=vars(a);config['input_sha256']=input_sha;config['runner_sha256']=sha(__file__);config['python_version']=sys.version;config['torch_version']=torch.__version__;config['cuda_available']=torch.cuda.is_available();config['gpu_name']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
 dump_json(out/'CONFIG.json',config)
 enc=Encoder(a.backend,a.model,a.device,batch=a.encoder_batch)
 all_tasks=[];folds=[]
 try:
  for fold,(tr,te) in enumerate(GroupKFold(n_splits=a.outer_folds).split(df,groups=group_ids)):
    run=out/f'outer_{fold:02d}';run.mkdir(exist_ok=True)
    checkpoint=run/'COMPLETED.json';sub=df.iloc[tr].reset_index(drop=True);ev=df.iloc[te].reset_index(drop=True)
    shared=len(set(groups(sub)).intersection(groups(ev)))
    if shared:raise AssertionError('Group overlap: '+str(shared))
    fbase={'fold':fold,'train_pairs':len(sub),'eval_pairs':len(ev),'train_groups':sub.overlap_group_id.nunique(),'eval_groups':ev.overlap_group_id.nunique(),'shared_groups':shared}
    if checkpoint.exists():
      existing=json.loads(checkpoint.read_text())
      expected_config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
      if existing.get('input_sha256')!=input_sha:raise RuntimeError('Existing fold input differs: '+str(run))
      if existing.get('config_hash')!=expected_config_hash:
        # Strictly provenance-checked completed-fold import. Never rewrite source output.
        manifest_path=out/'IMPORTED_FOLDS.json'
        imports=json.loads(manifest_path.read_text()).get('imported',[]) if manifest_path.exists() else []
        proof=next((r for r in imports if int(r['fold'])==fold and r['source_config_hash']==existing.get('config_hash')),None)
        if proof is None:raise RuntimeError('Existing fold artifacts have incompatible configuration: '+str(run))
        for required in ('task_metrics.csv','query_metrics.csv','graph_stats.json','gated_rgcn.pt','rgcn.pt','sage.pt','text.pt'):
          if not (run/required).exists():raise RuntimeError('Imported fold missing '+required)
        existing['original_config_hash']=existing.get('config_hash')
        existing['config_hash']=expected_config_hash
        existing['provenance']='Imported completed fold after matching the legacy config and passing operator equivalence'
        dump_json(checkpoint,existing)
      print('RESUME SKIP',fold,flush=True)
      all_tasks.append(pd.read_csv(run/'task_metrics.csv'));folds.append(fbase);continue
    print(f'[outer {fold+1}/{a.outer_folds}] training={len(sub)} eval={len(ev)}',flush=True)
    tic=time.time()
    inner=GroupKFold(n_splits=a.inner_folds)
    inner_check=[]
    for i,(i_tr,i_val) in enumerate(inner.split(sub,groups=groups(sub))):
       overlap=len(set(groups(sub.iloc[i_tr])) & set(groups(sub.iloc[i_val])))
       if overlap:raise AssertionError('Inner overlap')
       inner_check.append({'outer_fold':fold,'inner_fold':i,'train_count':len(i_tr),'eval_count':len(i_val),'overlap':overlap})
    pd.DataFrame(inner_check).to_csv(run/'inner_integrity.csv',index=False)
    graph=TokenGraph(sub,max_vocab=a.max_vocab,max_tokens=a.max_tokens)
    if a.graph_control=='no_edges':
      graph.edges=np.empty((0,3),dtype=np.int64);graph.weights=np.array([],dtype=np.float32)
    elif a.graph_control=='rewired':
      # Permute source endpoints within each edge type: preserves per-relation source/target counts,
      # but can create previously absent edges or loops (explicitly not a simple-graph rewiring).
      rng=np.random.default_rng(a.graph_control_seed+fold)
      for typ in range(4):
        ix=np.where(graph.edges[:,2]==typ)[0]
        if len(ix):graph.edges[ix,0]=rng.permutation(graph.edges[ix,0])
    graph.stats['graph_control']=a.graph_control
    dump_json(run/'graph_stats.json',dict(graph.stats,fold=fold))
    # frozen E5 embeddings and TFIDF only used to define independent baselines
    taskrows=[];queryrows=[]
    model_out={'e5':{}}
    phase_rows=[]
    for role in ('query','passage'):
      for side,txt in (('en',ev.english.tolist()),('target',ev.target.tolist())):
        model_out['e5'][side+'_'+role]=enc.encode(txt,role)
    # frozen-baseline bilingual retrieval, independent of GNN learned weights
    for kind in models:
      print('  model',kind,flush=True)
      phase_start=time.time()
      if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
      mod,losses=train_one(kind,sub,graph,enc,a.device,a.epochs,a.lr,a.width,a.batch_size,a.seed+fold*97+models.index(kind),a.train_max_batches)
      if a.device=='cuda':torch.cuda.synchronize()
      phase_rows.append({'fold':fold,'phase':'fit_'+kind,'wall_seconds':time.time()-phase_start,'rss_bytes_at_end':psutil.Process().memory_info().rss,'torch_cuda_peak_allocator_bytes':torch.cuda.max_memory_allocated() if a.device=='cuda' else None})
      if any(not torch.isfinite(p).all() for p in mod.parameters()):raise FloatingPointError(f'Non-finite checkpoint: {kind}')
      torch.save({'state_dict':mod.state_dict(),'width':a.width,'model_kind':kind,'train_pair_count':len(sub),'seed':a.seed+fold*97+models.index(kind)},run/f'{kind}.pt')
      pd.DataFrame(losses).to_csv(run/f'{kind}_training.csv',index=False)
      model_out[kind]=infer(mod,graph,enc,ev,a.device)
      del mod
      if a.device=='cuda':torch.cuda.empty_cache()
    for lang,indices in ev.groupby('language').indices.items():
      indices=np.array(indices)
      for direction in ('en_to_target','target_to_en'):
        srcname='en' if direction=='en_to_target' else 'target'
        tgtname='target' if direction=='en_to_target' else 'en'
        # Matched-pool comparison: all methods see exactly the SAME outer-fold candidate IDs.
        # Fit lexical representations on the outer training fold; EM never uses heldout pairs.
        lex=char_lexical_scores(sub,ev,indices,direction)
        lexical_em=ibm1_similarity(fit_ibm1(sub,lang,direction,a.em_iters,a.max_tokens),ev,indices,direction,a.max_tokens) if a.em_iters>0 else None
        dense=model_out['e5'][srcname+'_query'][indices]@model_out['e5'][tgtname+'_passage'][indices].T
        extras={'char_tfidf':lex,'e5_char_fusion_fixed':dense+0.03*lex}
        if lexical_em is not None:extras['ibm1_em'+str(a.em_iters)]=lexical_em
        for name,vec in model_out.items():
          q=vec[srcname+'_query'][indices];p=vec[tgtname+'_passage'][indices]
          extras[name]=q@p.T
        for name,simmat in extras.items():
          result=metrics_from_similarity(simmat)
          taskrows.append({'fold':fold,'language':lang,'direction':direction,'method':name,'n_queries':len(indices),'success1':float(result['success'].mean()),'mrr':float(result['mrr'].mean()),'recall10':float(result['recall10'].mean())})
          for local_i,global_i in enumerate(indices):
            queryrows.append({'fold':fold,'pair_id':ev.iloc[global_i].pair_id,'overlap_group_id':ev.iloc[global_i].overlap_group_id,'language':lang,'direction':direction,'method':name,'hit1':int(result['success'][local_i]),'mrr':float(result['mrr'][local_i]),'recall10':int(result['recall10'][local_i]),'candidate_count':len(indices)})
    pd.DataFrame(taskrows).to_csv(run/'task_metrics.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(run/'resource_phases.csv',index=False)
    pd.DataFrame(queryrows).to_csv(run/'query_metrics.csv',index=False)
    all_tasks.append(pd.DataFrame(taskrows));folds.append(dict(fbase,elapsed_seconds=time.time()-tic))
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    dump_json(checkpoint,{'status':'COMPLETE','input_sha256':input_sha,'config_hash':config_hash,'fold':fold,'methods':list(model_out),'elapsed_seconds':time.time()-tic})
  pd.concat(all_tasks,ignore_index=True).to_csv(out/'all_task_metrics.csv',index=False)
  results=pd.concat([pd.read_csv(out/f'outer_{i:02d}'/'query_metrics.csv') for i in range(a.outer_folds)],ignore_index=True)
  results.to_csv(out/'all_query_metrics.csv',index=False)
  macro=results.groupby(['method','language','direction'])['hit1'].mean().groupby(level=0).mean().to_dict()
  bootstrap_pairwise(results,out,a.bootstrap,a.seed+777)
  dump_json(out/'RUN_STATUS.json',{'status':'COMPLETED_GUARDED_DEVELOPMENT','backend':a.backend,'is_pretrained_e5':a.backend=='e5','input_sha256':input_sha,'folds':folds,'macro_success1':macro,'n_query_method_records':len(results),'n_unique_eval_pairs':results.pair_id.nunique(),'elapsed_seconds':time.time()-start,'limitations':['Development partition only; no prospective protected test','Graph is bilingual token co-occurrence network, not a learned word alignment or full original sentence-token graph','Row-paired observed positive labels; other valid translations unverified','GNN model/hyperparameters prespecified, no nested model-selection or capacity-matched text-only proof','Grouped outer folds and inner split checks; inner folds NOT used to optimize GNN hyperparameters: not a nested tuned evaluation','Candidate pool sizes are fold- and language-specific','IBM1-style EM uses this scripts explicit token/truncation choices; not verified identical to Paper 1 lexical EM20','Fixed E5+char fusion coefficient 0.03 is an exploratory prior weight, not inner-fold tuned' ]})
  print(json.dumps({'status':'COMPLETED_GUARDED_DEVELOPMENT','macro_success1':macro},indent=2),flush=True)
 except Exception as exc:
  dump_json(out/'RUN_STATUS.json',{'status':'FAILED_NUMERICAL_OR_RUNTIME','error':str(exc),'traceback':traceback.format_exc()})
  raise

if __name__=='__main__':main()

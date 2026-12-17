#!/usr/bin/env python3
"""P4_06D training-fitted validation-only retrieval evidence; NO test access.
Preserves P4_02 scorer and unique-query semantics, with frozen model revision.
"""
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'reference_source'))
from p2_04_reference import build_graph,graph_score_matrix,stablehash
from p2_05_reference import rewire_translation,normalized_scores
from alignment_core import build_alignment_graph,lexical_cosine
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sparse_normalize

METHODS=('text','graph','rewired_mean','permuted','lexical','graph_lexical','aligned_direct','aligned_direct_char')
DIRECTIONS=('en_to_local','local_to_en')
PIN='d128750597153bb5987e10b1c3493a34e5a4502a'
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Encoder:
 def __init__(self,args):
  self.args=args;self.cache={};self.model=None
  if args.backend=='e5':
   from sentence_transformers import SentenceTransformer
   # Pinned snapshot and local-only ensure no moving reference / silent downloads.
   # SentenceTransformer encode semantics match historical p2_04_reference Encoder.
   model_dir=Path.home()/'.cache'/'huggingface'/'hub'/'models--intfloat--multilingual-e5-base'/'snapshots'/PIN
   if not model_dir.is_dir():
    raise FileNotFoundError(f'Pinned E5 snapshot absent: {model_dir}. Set HF_HOME only with explicit code review.')
   self.model=SentenceTransformer(str(model_dir),device=args.device,trust_remote_code=False,local_files_only=True)
  else:
   self.hv=HashingVectorizer(analyzer='char',ngram_range=(3,5),n_features=512,alternate_sign=False,norm='l2',lowercase=False)
 def encode(self,texts,role):
  keys=[(role,str(x)) for x in texts]
  missing=list(dict.fromkeys(k for k in keys if k not in self.cache))
  if missing:
   values=[f'{role}: {t}' for _,t in missing]
   if self.model is not None:
    arr=self.model.encode(values,batch_size=self.args.batch_size,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype(np.float32)
   else:
    arr=self.hv.transform(values).toarray().astype(np.float32)
   arr=normalize(arr,norm='l2',axis=1)
   for k,v in zip(missing,arr):self.cache[k]=v
  return np.stack([self.cache[k] for k in keys]).astype(np.float32)

def lexical_vectorizer(tr, direction):
 src=tr.english.astype(str).tolist() if direction=='en_to_local' else tr.target.astype(str).tolist()
 tgt=tr.target.astype(str).tolist() if direction=='en_to_local' else tr.english.astype(str).tolist()
 v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False,dtype=np.float32)
 v.fit(src+tgt);return v

def evaluate_task(tr,ev,enc,lang,direction,weights,rewires,seed,chunk):
 if len(tr)<3 or len(ev)<3:raise ValueError(f'Insufficient samples {lang}/{direction}')
 graph=build_graph(tr)
 en_vocab,tgt_vocab,W,links,diag=build_alignment_graph(tr,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=0.025,top_k=6)
 if direction=='en_to_local':q_vocab,c_vocab=en_vocab,tgt_vocab; lexical_W=sparse_normalize(W,norm='l1',axis=1)
 else:q_vocab,c_vocab=tgt_vocab,en_vocab;lexical_W=sparse_normalize(W.T.tocsr(),norm='l1',axis=1)
 s=seed+int(stablehash(lang+'|'+direction)[:6],16)
 rewired=[rewire_translation(graph,s+1009*r)[0] for r in range(rewires)]
 vec=lexical_vectorizer(tr,direction)
 qs=ev.english if direction=='en_to_local' else ev.target
 cs=ev.target if direction=='en_to_local' else ev.english
 queries=sorted(set(qs.astype(str)));candidates=sorted(set(cs.astype(str)))
 if len(candidates)<2:raise ValueError('Candidate count <2')
 ci={v:i for i,v in enumerate(candidates)}; positives={};groups={}
 for row in ev.itertuples(index=False):
  q=str(row.english if direction=='en_to_local' else row.target)
  c=str(row.target if direction=='en_to_local' else row.english)
  positives.setdefault(q,set()).add(ci[c]);groups.setdefault(q,set()).add(str(row.overlap_group_id))
 ce=enc.encode(candidates,'passage');qe=enc.encode(queries,'query')
 c_lex=vec.transform(candidates)
 for start in range(0,len(queries),chunk):
  batch=queries[start:start+chunk]
  E=qe[start:start+chunk]@ce.T
  G=normalized_scores(graph_score_matrix(graph,batch,candidates,direction))
  RW=np.stack([normalized_scores(graph_score_matrix(g,batch,candidates,direction)) for g in rewired],axis=0)
  Lex=normalized_scores((vec.transform(batch)@c_lex.T).toarray().astype(np.float32))
  Direct=normalized_scores(lexical_cosine(batch,candidates,q_vocab,c_vocab,lexical_W,cap=12))
  Perm=np.zeros_like(G)
  for j,q in enumerate(batch):
   rs=int(stablehash(f'P2_06:perm:{s}:{lang}:{direction}:{q}')[:15],16)
   Perm[j]=G[j,np.random.default_rng(rs).permutation(len(candidates))]
  for j,q in enumerate(batch):
   A={'text':E[j],'graph':G[j],'rewired_mean':RW[:,j,:].mean(axis=0),
      'permuted':Perm[j],'lexical':Lex[j],'aligned_direct':Direct[j]}
   pos=positives[q]
   for method in METHODS:
    alpha=float(weights[method]['graph_alpha']); beta=float(weights[method]['lexical_beta'])
    if method=='text':scr=E[j]
    elif method=='graph_lexical':scr=E[j]+alpha*G[j]+beta*Lex[j]
    elif method=='aligned_direct_char':scr=E[j]+alpha*Direct[j]+beta*Lex[j]
    elif method=='aligned_direct':scr=E[j]+alpha*Direct[j]
    elif method=='lexical':scr=E[j]+beta*Lex[j]
    else:scr=E[j]+alpha*A[method]
    if not np.isfinite(scr).all():raise FloatingPointError('Nonfinite score')
    order=np.argsort(-scr,kind='stable');top=int(order[0]);second=int(order[1]);ranks=np.flatnonzero(np.isin(order,list(pos)))
    if len(ranks)==0:raise ValueError('No valid positive candidate')
    yield {'partition':'validation','method':method,'language':lang,'direction':direction,
     'group_key':'|'.join(sorted(groups[q])),'query_key':stablehash(q),'candidate_count':len(candidates),
     'success_at_1':int(top in pos),'mrr':float(1/(ranks[0]+1)),
     'top1_score':float(scr[top]),'top2_score':float(scr[second]),'margin':float(scr[top]-scr[second]),
     'top1_tied':int(scr[top]==scr[second]),'predicted_candidate_key':stablehash(candidates[top]),
     'graph_alpha':alpha,'lexical_beta':beta}

def run(args):
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 status=out/'RUN_STATUS.json'
 def record(**d):status.write_text(json.dumps(d,indent=2),encoding='utf-8')
 record(status='STARTED',test_evaluation_authorized=False,backend=args.backend)
 try:
  lock=json.loads(Path(args.lock).read_text())
  if lock['status']!='DEVELOPMENT_CONFIGURATION_LOCKED_TEST_BLOCKED' or lock['test_evaluation_authorized'] is not False:raise ValueError('Invalid freeze status')
  if lock['encoder_revision']!=PIN:raise ValueError('Pinned revision mismatch')
  if set(lock['methods'])!=set(METHODS):raise ValueError('Method mismatch')
  for fn,key in [('train.csv','train_sha256'),('validation.csv','validation_sha256')]:
   p=Path(args.inputs)/fn
   if SHA(p)!=lock['source_data'][key]:raise ValueError(f'Input SHA mismatch: {fn}')
  for fn,digest in lock['source_sha256'].items():
   p=Path(__file__).resolve().parent.parent/'reference_source'/fn
   if SHA(p)!=digest:raise ValueError('Reference source altered: '+fn)
  tr=pd.read_csv(Path(args.inputs)/'train.csv',keep_default_na=False,dtype={'overlap_group_id':str})
  va=pd.read_csv(Path(args.inputs)/'validation.csv',keep_default_na=False,dtype={'overlap_group_id':str})
  required={'pair_id','language','english','target','overlap_group_id','partition'}
  if not required.issubset(tr) or not required.issubset(va):raise ValueError('Required columns missing')
  if not (tr.partition=='train').all() or not (va.partition=='validation').all():raise ValueError('Partition mismatch')
  if set(tr.overlap_group_id)&set(va.overlap_group_id):raise ValueError('Group leak')
  if len(tr)!=18561 or len(va)!=2078:raise ValueError('Input pair count mismatch')
  languages=sorted(va.language.unique())
  if languages!=['Ewe','Fante','Ga','Kusaal','Twi']:raise ValueError('Unexpected language list')
  # The smoke mode is for control-flow validation only and must be clearly separated from real evidence.
  if args.backend=='hash-smoke':
   tr=tr.groupby('language',group_keys=False).head(args.smoke_train).copy()
   va=va.groupby('language',group_keys=False).head(args.smoke_validation).copy()
  enc=Encoder(args);rows=[];summary=[]
  for lang in languages:
   for direction in DIRECTIONS:
    task=list(evaluate_task(tr[tr.language==lang],va[va.language==lang],enc,lang,direction,
                lock['methods'],args.rewires,20261111,args.chunk_size))
    rows.extend(task)
    summary.append({'language':lang,'direction':direction,'queries':len(task)//len(METHODS),
                    'candidates':task[0]['candidate_count']})
    print(f'{lang} {direction}: {len(task)//len(METHODS)} queries; {task[0]["candidate_count"]} candidates',flush=True)
  df=pd.DataFrame(rows)
  if df.duplicated(['method','language','direction','query_key']).any():raise ValueError('Duplicate query-method evidence key')
  if df[['margin','top1_score','top2_score']].isna().any().any():raise ValueError('Missing scores')
  if (df.margin<-1e-6).any():raise ValueError('Negative margin')
  if not np.allclose(df.top1_score-df.top2_score,df.margin,atol=1e-5):raise ValueError('Margin arithmetic mismatch')
  if args.backend=='e5':
   expected=2*len(va)-sum(va.duplicated(['language','english']))-sum(va.duplicated(['language','target']))
   if len(df)!=expected*len(METHODS):raise ValueError(f'Unexpected evidence count {len(df)} vs {expected*len(METHODS)}')
  path=out/('validation_confidence_evidence.csv' if args.backend=='e5' else 'SMOKE_NOT_FOR_CALIBRATION.csv')
  df.to_csv(path,index=False)
  pd.DataFrame(summary).to_csv(out/'TASK_COUNTS.csv',index=False)
  result={'status':'COMPLETED_VALIDATION_E5_UNCALIBRATED' if args.backend=='e5' else 'SMOKE_ONLY_NOT_SCIENTIFIC',
    'backend':args.backend,'rows':len(df),'queries':len(df)//8,'tasks':len(summary),'methods':8,
    'test_evaluation_authorized':False,'input_train_sha256':lock['source_data']['train_sha256'],
    'input_validation_sha256':lock['source_data']['validation_sha256'], 'encoder_revision':PIN if args.backend=='e5' else 'HASH_SMOKE',
    'historical_revision_equivalence':'UNVERIFIED','evidence_file':str(path)}
  record(**result);print(json.dumps(result,indent=2))
 except Exception as e:
  record(status='FAILED',error=str(e),traceback=traceback.format_exc(),test_evaluation_authorized=False)
  raise

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--inputs',default='inputs');p.add_argument('--lock',default='inputs/P4_06D_FROZEN_LOCK.json')
 p.add_argument('--output',default='outputs/p4_06d_full')
 p.add_argument('--backend',choices=['e5','hash-smoke'],default='e5')
 p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=32)
 p.add_argument('--chunk-size',type=int,default=48);p.add_argument('--rewires',type=int,default=5)
 p.add_argument('--smoke-train',type=int,default=50);p.add_argument('--smoke-validation',type=int,default=12)
 a=p.parse_args();run(a)

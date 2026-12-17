"""Validation-only graph path retrieval; all graph relations originate in training text."""
from pathlib import Path
import json,hashlib,datetime,uuid,collections,itertools,io
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from resource_monitor import Recorder
KEY=['language','direction','query_id'];MET=['success@1','success@5','success@10','recall@10','mrr','ndcg@10']
LABSE='sentence-transformers/LaBSE';TFIDF='character_tfidf'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return pd.read_csv(p,encoding='utf-8-sig',keep_default_na=False)
def vectorizer():return CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,dtype=np.float64)
def scores(Q,Bs,T,Bt,C):
 # Probabilistic four-edge path through training data; candidate matching is cosine-like.
 a=normalize(Q,norm='l1')@normalize(Bs.T,norm='l1')
 a=a@normalize(T,norm='l1')@normalize(Bt,norm='l1')
 a=normalize(a,norm='l2')
 return (a@normalize(C,norm='l2').T).toarray()
def rewire(T,seed,swaps_per_edge=10):
 T=T.tocoo();edges=list(zip(T.row.tolist(),T.col.tolist()));seen=set(edges);rng=np.random.default_rng(seed);done=0;attempts=0;target=swaps_per_edge*len(edges)
 while done<target and attempts<max(100,50*target):
  attempts+=1;i,j=rng.integers(0,len(edges),size=2);a,b=edges[i];c,d=edges[j]
  if a==c or b==d or (a,d) in seen or (c,b) in seen:continue
  seen.remove((a,b));seen.remove((c,d));seen.update([(a,d),(c,b)]);edges[i]=(a,d);edges[j]=(c,b);done+=1
 rows,cols=zip(*edges);R=sp.csr_matrix((np.ones(len(edges)),(rows,cols)),shape=T.shape)
 assert np.array_equal(np.asarray(R.sum(0)),np.asarray(T.tocsr().sum(0))) and np.array_equal(np.asarray(R.sum(1)),np.asarray(T.tocsr().sum(1)))
 return R,{'seed':seed,'accepted_swaps':done,'requested_swaps':target,'attempts':attempts,'retained_original_edges':len(seen.intersection(zip(T.row.tolist(),T.col.tolist()))),'edge_count':len(edges)}
def save_matrix(path,S,qids,cids):
 buffer=io.BytesIO();np.savez_compressed(buffer,scores=S,query_ids=qids,candidate_ids=cids)
 payload=buffer.getvalue();Path(path).write_bytes(payload)
 if Path(path).stat().st_size!=len(payload):raise ValueError('Incomplete score export')
 with np.load(path,allow_pickle=False) as check:
  if check['scores'].shape!=S.shape or not np.array_equal(check['scores'],S):raise ValueError('Score export read-back mismatch')

def evaluate(S,positives):
 if not np.isfinite(S).all():raise ValueError('Nonfinite score')
 rows=[];orders=np.argsort(-S,axis=1,kind='stable')
 for order,pos in zip(orders,positives):
  if not pos:raise ValueError('Missing observed positive')
  hit=np.isin(order,list(pos));ranks=np.flatnonzero(hit)+1;k=min(10,len(order));discount=1/np.log2(np.arange(2,k+2));ideal=discount[:min(k,len(pos))].sum()
  rows.append({**{f'success@{k}':float(ranks[0]<=k) for k in [1,5,10]},'recall@10':float((ranks<=10).sum()/len(pos)),'mrr':1/float(ranks[0]),'ndcg@10':float((hit[:k]*discount).sum()/ideal),'first_relevant_rank':int(ranks[0]),'all_zero_scores':bool(np.all(S[len(rows)]==0))})
 return rows,orders

def graph_arrays(train,models):
 ids={};kind=[];ar=[];ac=[];tr=[];tc=[]
 def node(k,l,t):
  key=(k,l,t)
  if key not in ids:ids[key]=len(ids);kind.append(k)
  return ids[key]
 seen=set()
 for row in train.itertuples():
  a=node('sentence','en',row.english);b=node('sentence',row.language,row.target);tr.append(a);tc.append(b)
  for n,l,t in [(a,'en',row.english),(b,row.language,row.target)]:
   if n in seen:continue
   seen.add(n);ar.append(n);ac.append(node('language',l,l))
   for token in set(t.split()):ar.append(n);ac.append(node('surface_token',l,token))
 return ids,np.array(kind),np.array(ar),np.array(ac),np.array(tr),np.array(tc)
def topology(ids,kinds,ar,ac,tr,tc,condition):
 mask=kinds!='language' if 'without_hubs' in condition else np.ones(len(kinds),dtype=bool)
 rows=np.r_[ar,tr];cols=np.r_[ac,tc];keep=mask[rows]&mask[cols];A=sp.csr_matrix((np.ones(keep.sum()),(rows[keep],cols[keep])),shape=(len(ids),len(ids)));A=A[mask][:,mask];U=((A+A.T)>0).astype(np.int8);n,lab=connected_components(U,directed=False);sizes=np.bincount(lab)
 return {'condition':condition,'nodes':A.shape[0],'directed_edges':int(A.nnz),'weak_components':n,'largest_component_nodes':int(sizes.max()),'largest_component_fraction':float(sizes.max()/A.shape[0]),'isolated_nodes':int((np.asarray(U.sum(1)).ravel()==0).sum()),'mean_undirected_degree':float(U.sum()/U.shape[0])}

def paired_analysis(df,seed,B=2000,P=4999):
 # Whole global source groups shared across ten tasks; not independent query resampling.
 from paired_analysis import holm
 primary=df[df.model=='graph_paths'].set_index(KEY).sort_index();taskkeys=pd.MultiIndex.from_arrays([primary.index.get_level_values(0),primary.index.get_level_values(1)]);tid,_=pd.factorize(taskkeys,sort=True);gid,_=pd.factorize(primary.group_id,sort=True);g=gid.max()+1;t=tid.max()+1;counts=np.bincount(tid);cg=np.zeros((g,t));np.add.at(cg,(gid,tid),1)
 controls=[TFIDF,LABSE,'shared_word_cosine','rewired_mean'];metric=['success@1','mrr'];delta=[]
 for c in controls:
  alt=df[df.model==c].set_index(KEY).sort_index()
  if not alt.index.equals(primary.index):raise ValueError('Paired query mismatch')
  delta.append(primary[metric].to_numpy(float)-alt[metric].to_numpy(float))
 delta=np.stack(delta,axis=1);sums=np.zeros((g,t,4,2));np.add.at(sums,(gid,tid),delta);obs=(sums.sum(0)/counts[:,None,None]).mean(0);rng=np.random.default_rng(seed);bs=[]
 while len(bs)<B:
  w=rng.multinomial(g,np.ones(g)/g);den=w@cg
  if np.any(den==0):continue
  bs.append((np.einsum('g,gtpm->tpm',w,sums)/den[:,None,None]).mean(0))
 lo,hi=np.quantile(bs,[.025,.975],axis=0);contrib=(sums/counts[None,:,None,None]).mean(1);ext=np.zeros((4,2))
 for start in range(0,P,128):
  ss=rng.choice([-1,1],size=(min(128,P-start),g));v=np.einsum('bg,gpm->bpm',ss,contrib);ext+=(np.abs(v)>=np.abs(obs)-1e-14).sum(0)
 pv=(ext+1)/(P+1);adj=holm(pv.ravel()).reshape(4,2)
 return pd.DataFrame([dict(model_a='graph_paths',model_b=c,metric=m,difference=obs[i,j],ci95_low=lo[i,j],ci95_high=hi[i,j],p_randomization=pv[i,j],p_holm_8=adj[i,j],bootstrap=B,randomizations=P) for i,c in enumerate(controls) for j,m in enumerate(metric)])

def run(root,bootstrap=2000,permutations=4999,save_scores=True):
 root=Path(root);inp=root/'inputs';out=root/'outputs'/('P1_07_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True);rec=Recorder(out);seeds=[20261102,20261103,20261104]
 try:
  def load():
   gate=json.loads((inp/'gate.json').read_text());basegate=json.loads((inp/'baseline_gate.json').read_text());b=json.loads((inp/'baseline_baseline_report.json').read_text())
   assert sha((inp/'gate.json').read_bytes())==b['input_split_gate_sha256']
   for f in ['train.csv','queries.csv','candidates.csv','observed_qrels.csv']:assert sha((inp/f).read_bytes())==gate['artifact_sha256'][f],f
   for f in ['query_metrics.csv','baseline_report.json']:assert sha((inp/('baseline_'+f)).read_bytes())==basegate['artifact_sha256'][f],f
   assert b['partition']=='validation' and b['candidate_test_evaluated'] is False and b['neural_training_performed'] is False
   tr=read(inp/'train.csv');q=read(inp/'queries.csv');c=read(inp/'candidates.csv');rel=read(inp/'observed_qrels.csv');base=read(inp/'baseline_query_metrics.csv')
   assert set(tr.partition)=={'train'} and len(tr)==18561
   return tr,q[q.partition=='validation'],c[c.partition=='validation'],rel[rel.partition=='validation'],base
  train,queries,candidates,qrels,base=rec.call('verify_inputs_and_select_validation',load)
  modeldata={};rewire_reports=[]
  for lang,g in train.groupby('language'):
   def fit():
    en=sorted(set(g.english));loc=sorted(set(g.target));ei={s:i for i,s in enumerate(en)};li={s:i for i,s in enumerate(loc)};ve=vectorizer();vl=vectorizer();Be=ve.fit_transform(en);Bl=vl.fit_transform(loc);T=sp.csr_matrix((np.ones(len(g)),([ei[x] for x in g.english],[li[x] for x in g.target])),shape=(len(en),len(loc)))
    assert T.nnz==len(g)
    shared=vectorizer();shared.fit(en+loc)
    return en,loc,ve,vl,Be,Bl,T,shared
   data=rec.call('construct_training_relation_matrices',fit,language=lang);en,loc,ve,vl,Be,Bl,T,shared=data;rs=[]
   for seed in seeds:
    R,info=rec.call('degree_preserving_translation_rewiring',lambda:rewire(T,seed),language=lang,seed=seed);rs.append(R);rewire_reports.append(dict(language=lang,**info))
   modeldata[lang]=(data,rs)
  pd.DataFrame(rewire_reports).to_csv(out/'rewiring_diagnostics.csv',index=False)
  ids,kinds,ar,ac,tr,tc=rec.call('reconstruct_original_training_graph',lambda:graph_arrays(train,modeldata))
  assert len(ids)==97764 and len(ar)+len(tr)==500650
  topos=[]
  for condition in ['original_with_hubs','original_without_hubs']:
   topos.append(rec.call('graph_connectivity',lambda:topology(ids,kinds,ar,ac,tr,tc,condition),condition=condition))
  for ri,seed in enumerate(seeds):
   rr=[];cc=[]
   for lang,(data,rs) in modeldata.items():
    en,loc,*_=data;R=rs[ri].tocoo();rr.extend(ids[('sentence','en',en[i])] for i in R.row);cc.extend(ids[('sentence',lang,loc[j])] for j in R.col)
   # All non-translation relations are held fixed. Translation in/out degree is preserved.
   topos.append(rec.call('rewired_graph_connectivity',lambda:topology(ids,kinds,ar,ac,np.array(rr),np.array(cc),'rewired_without_hubs_'+str(seed)),seed=seed))
  pd.DataFrame(topos).to_csv(out/'topology_comparisons.csv',index=False)
  allrows=[];tops=[];align=base[base.model==LABSE].set_index(KEY)
  for lang,(data,rs) in modeldata.items():
   en,loc,ve,vl,Be,Bl,T,shared=data
   for direction in ['en_to_local','local_to_en']:
    q=queries[(queries.language==lang)&(queries.direction==direction)].sort_values('query_id');c=candidates[(candidates.language==lang)&(candidates.direction==direction)].sort_values('candidate_id');cid={s:i for i,s in enumerate(c.candidate_id)};rel=qrels[(qrels.language==lang)&(qrels.direction==direction)];posmap=rel.groupby('query_id').candidate_id.apply(set).to_dict();pos=[{cid[p] for p in posmap[x]} for x in q.query_id]
    if direction=='en_to_local':vs,vt,Bs,Bt,trans,randoms=ve,vl,Be,Bl,T,rs
    else:vs,vt,Bs,Bt,trans,randoms=vl,ve,Bl,Be,T.T,[r.T for r in rs]
    Q=vs.transform(q.text);C=vt.transform(c.text);conditions=['graph_paths','shared_word_cosine','no_translation','no_containment']+['rewired_'+str(s) for s in seeds]
    def score(method):
     if method=='shared_word_cosine':return (normalize(shared.transform(q.text))@normalize(shared.transform(c.text)).T).toarray()
     if method in ['no_translation','no_containment']:return np.zeros((len(q),len(c)))
     tx=randoms[seeds.index(int(method.split('_')[1]))] if method.startswith('rewired_') else trans
     return scores(Q,Bs,tx,Bt,C)
    for method in conditions:
     S=rec.call('graph_or_control_scoring',lambda:score(method),model=method,language=lang,direction=direction,count=len(q),unit='queries')
     rows,order=rec.call('evaluate_observed_relevance',lambda:evaluate(S,pos),model=method,language=lang,direction=direction)
     for qid,r in zip(q.query_id,rows):allrows.append(dict(model=method,language=lang,direction=direction,query_id=qid,group_id=align.loc[(lang,direction,qid),'group_id'],candidate_count=len(c),observed_positives=len(posmap[qid]),**r))
     if save_scores:rec.call('serialize_score_matrix',lambda:save_matrix(out/(lang+'_'+direction+'_'+method+'_scores.npz'),S,q.query_id.to_numpy(str),c.candidate_id.to_numpy(str)),model=method,language=lang,direction=direction)
     if method in ['graph_paths','shared_word_cosine']:
      for i,qid in enumerate(q.query_id):
       for rank,j in enumerate(order[i,:10],1):tops.append(dict(model=method,language=lang,direction=direction,query_id=qid,rank=rank,candidate_id=c.candidate_id.iloc[j],score=float(S[i,j]),observed_relevant=int(j in pos[i])))
    rec.repeat('warm_graph_scoring_workload',lambda:score('graph_paths'),count=len(q),unit='queries',warmups=1,repeats=3,language=lang,direction=direction,model='graph_paths')
  new=pd.DataFrame(allrows);mean=new[new.model.str.startswith('rewired_')].groupby(KEY)[MET].mean().reset_index();mean=mean.merge(new[new.model=='graph_paths'][KEY+['group_id','candidate_count','observed_positives']],on=KEY,validate='one_to_one');mean['model']='rewired_mean';combined=pd.concat([base,new,mean],ignore_index=True)
  contrasts=rec.call('paired_global_group_statistics',lambda:paired_analysis(combined,seeds[0],bootstrap,permutations))
  def export():
   combined.to_csv(out/'query_metrics.csv',index=False);pd.DataFrame(tops).to_csv(out/'top10_predictions.csv',index=False);task=combined.groupby(['model','language','direction'])[MET].mean().reset_index();task.to_csv(out/'task_metrics.csv',index=False);task.groupby('model')[MET].mean().to_csv(out/'macro_metrics.csv');contrasts.to_csv(out/'paired_comparisons.csv',index=False)
   zero=new.groupby(['model','language','direction']).all_zero_scores.mean().reset_index();zero.to_csv(out/'zero_score_rates.csv',index=False)
   report=dict(protocol='P1_07_v1.0',partition='validation',input_split_gate_sha256=sha((inp/'gate.json').read_bytes()),input_baseline_gate_sha256=sha((inp/'baseline_gate.json').read_bytes()),code_sha256=sha(Path(__file__).read_bytes()),queries_per_method=4155,training_pairs=18561,graph_nodes=len(ids),graph_edges=len(ar)+len(tr),translation_control_seeds=seeds,bootstrap_replicates=bootstrap,randomizations=permutations,neural_training_performed=False,candidate_test_evaluated=False,independent_linguistic_review='NOT_PERFORMED',graph_information='Training sentence/token/translation relations only. Held-out queries and candidates attach through their own observed text only; relevance is passed only to evaluation.',method='row-normalized query token counts -> column-normalized training source incidence transpose -> row-normalized training translation adjacency -> row-normalized target incidence -> L2-normalized predicted vector dot L2-normalized candidate counts.',tokens='Original whitespace tokens; case and punctuation retained. Language-scoped source/target spaces; training vocabularies only.',primary_topology='Language hubs excluded from graph retrieval to prevent generic language-membership shortcuts. Report with/without hub connectivity separately.',controls='No-translation and no-containment have no permitted cross-language path and yield all-zero scores; these are diagnostic ablations, not competitive baselines. Shared-word cosine is an orthographic control. Rewiring preserves binary translation in/out degrees and all other graph relations.',rewired_mean='Query-wise mean metric across three rewired graphs, not averaged scores; fixed-control expectation estimate, not training-seed uncertainty.',statistical_scope='Four exploratory contrasts x Success@1/MRR; shared-group bootstrap pointwise intervals and whole-group sign randomization; Holm across eight tests.',limitations=['Validation-only development evidence; previously inspected corpus; not a confirmatory test.','Observed publisher relevance may omit valid alternative translations.','A useful graph task does not require beating LaBSE; report negative findings.','No co-occurrence or PPMI relation exists in this graph version.','Rewired controls perturb translation edges only; this is not a randomization of all relation types or a complete community analysis.','Degenerate-ablation ties are ranked by sorted candidate ID, not interpreted as random expected performance.','Whitespace and case choices can leave queries without known-token paths; zero-score rates are exported.','Pure-text query attachment and candidate matching reuse token identity; query/candidate text is allowed at inference but held-out alignment is never used for scoring.','Resource warm repeats cover a whole task scoring workload, not encoder inference or individual-query serving latency. Energy and FLOPs unavailable.'])
   (out/'graph_utility_report.json').write_text(json.dumps(report,indent=2))
  rec.call('export_results_and_protocol',export)
 finally:rec.finish()
 hashes={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()};(out/'gate.json').write_text(json.dumps(dict(stage_status='EXPLORATORY_GRAPH_UTILITY_COMPLETED',candidate_test_evaluated=False,neural_training_performed=False,artifact_sha256=hashes),indent=2));return out
if __name__=='__main__':print(run(Path(__file__).resolve().parents[1]))

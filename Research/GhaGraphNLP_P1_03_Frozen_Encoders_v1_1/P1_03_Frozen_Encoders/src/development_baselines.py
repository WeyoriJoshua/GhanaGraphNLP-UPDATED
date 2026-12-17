"""Validation-only retrieval and graph analysis. No neural weight fitting."""
from pathlib import Path
import json,csv,hashlib,collections,datetime,uuid,platform,sys,math,time,gzip
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import sklearn,scipy
METRICS=['success@1','success@5','success@10','recall@10','mrr','ndcg@10']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def uid(*a):return hashlib.sha256(json.dumps(a,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def readcsv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows,fields):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def verify(d):
 g=json.loads((d/'gate.json').read_text())
 for n,h in g['artifact_sha256'].items():
  p=(d/n).resolve()
  if p.parent!=d.resolve() or not p.is_file() or sha(p)!=h:raise ValueError('Input checksum failed: '+n)
 return g

def metrics(scores,positive):
 if not positive:raise ValueError('No observed positive')
 if not np.all(np.isfinite(scores)):raise ValueError('Nonfinite similarity')
 # Candidate input is sorted by candidate ID. Stable sorting implements declared tie rule.
 order=np.argsort(-scores,kind='stable');mask=np.isin(order,list(positive));ranks=np.flatnonzero(mask)+1
 n=min(10,len(scores));discount=1/np.log2(np.arange(2,n+2));ideal=discount[:min(len(positive),n)].sum()
 return {**{f'success@{k}':float(ranks[0]<=k) for k in [1,5,10]},'recall@10':float(sum(ranks<=10)/len(positive)),'mrr':1/float(ranks[0]),'ndcg@10':float((mask[:n]*discount).sum()/ideal)},order,int(ranks[0])
def random_expectation(n,m):
 if not 0<m<=n:raise ValueError('Invalid positive count')
 def hit(k):
  k=min(k,n)
  if k>n-m:return 1.
  return 1.-math.prod((n-m-j)/(n-j) for j in range(k))
 prob=m/n;rr=0.
 for r in range(1,n-m+2):
  rr+=prob/r
  if r<=n-m:prob*=(n-r-m+1)/(n-r)
 disc=1/np.log2(np.arange(2,min(10,n)+2));ideal=disc[:min(m,len(disc))].sum()
 return {**{f'success@{k}':hit(k) for k in [1,5,10]},'recall@10':min(10,n)/n,'mrr':rr,'ndcg@10':float(m/n*disc.sum()/ideal)}
def bootstrap(rows,B,seed):
 groups=collections.defaultdict(list)
 for r in rows:groups[r['group_id']].append([r[m] for m in METRICS])
 a=[np.asarray(groups[k],float) for k in sorted(groups)];sums=np.array([v.sum(axis=0) for v in a]);counts=np.array([len(v) for v in a]);rng=np.random.default_rng(seed);res=[]
 for _ in range(B):
  idx=rng.integers(0,len(a),len(a));res.append(sums[idx].sum(axis=0)/counts[idx].sum())
 res=np.asarray(res);return {m:(float(np.quantile(res[:,j],.025)),float(np.quantile(res[:,j],.975))) for j,m in enumerate(METRICS)}

def graph_stats(root,out):
 d=root/'inputs/graph';g=verify(d);report=json.loads((d/'graph_report.json').read_text());split_gate=root/'inputs/split/gate.json'
 if report['input_split_gate_sha256']!=sha(split_gate):raise ValueError('Graph does not reference supplied split gate')
 ns=readcsv(d/'train_nodes.csv');es=readcsv(d/'train_edges.csv');ids={r['node_id'] for r in ns}
 if len(ids)!=len(ns) or len(ns)!=report['nodes'] or len(es)!=report['edges']:raise ValueError('Graph counts differ')
 indeg=collections.Counter();outdeg=collections.Counter();neighbors={n:set() for n in ids};parent={n:n for n in ids}
 def find(x):
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 for e in es:
  a,b=e['source'],e['target']
  if a not in ids or b not in ids:raise ValueError('Dangling edge')
  indeg[b]+=1;outdeg[a]+=1;neighbors[a].add(b);neighbors[b].add(a);x,y=find(a),find(b)
  if x!=y:parent[max(x,y)]=min(x,y)
 sizes=collections.Counter(find(n) for n in ids)
 by_type=collections.Counter(r['type'] for r in ns);relations=collections.Counter(r['relation'] for r in es)
 result={'nodes':len(ns),'directed_typed_edges':len(es),'node_types':dict(by_type),'relations':dict(relations),'weak_components':len(sizes),'largest_weak_component':max(sizes.values()),'isolated_nodes':sum(not neighbors[n] for n in ids),'mean_undirected_neighbor_degree':float(np.mean([len(neighbors[n]) for n in ids])),'self_loop_edges':sum(e['source']==e['target'] for e in es),'scope':'Training graph; language hubs affect connectivity. No efficiency or semantic-quality claim.'}
 (out/'graph_statistics.json').write_text(json.dumps(result,indent=2));writecsv(out/'node_degrees.csv',[{'node_id':r['node_id'],'type':r['type'],'language':r['language'],'in_degree':indeg[r['node_id']],'out_degree':outdeg[r['node_id']],'undirected_neighbors':len(neighbors[r['node_id']])} for r in ns],['node_id','type','language','in_degree','out_degree','undirected_neighbors'])
 return result

def load_encoders(config,out):
 models=[];statuses=[]
 for spec in config['encoders']:
  name=spec['model_id']
  if not spec['enabled']:statuses.append({'model':name,'status':'NOT_RUN_DISABLED'});continue
  # Fail explicitly if enabled dependencies/checkpoint are unavailable. Never silently substitute models.
  from sentence_transformers import SentenceTransformer
  import torch
  device='cuda' if torch.cuda.is_available() else 'cpu'
  print('Loading frozen encoder:',name,'; inference device:',device,flush=True)
  local=spec.get('local_path');rev=spec.get('revision')
  if local:
   path=Path(local).resolve()
   if not path.is_dir():raise ValueError('Local checkpoint missing')
   hashes={str(p.relative_to(path)):sha(p) for p in sorted(path.rglob('*')) if p.is_file()}
   (out/(name.split('/')[-1]+'_checkpoint_hashes.json')).write_text(json.dumps(hashes,indent=2));model=SentenceTransformer(str(path),local_files_only=True,trust_remote_code=False,device="cpu")
   identity={'local_checkpoint_manifest_sha256':sha(out/(name.split('/')[-1]+'_checkpoint_hashes.json'))}
  else:
   if not spec['allow_download']:raise ValueError('Set a local checkpoint or explicitly allow download')
   from huggingface_hub import HfApi
   rev=HfApi().model_info(name,revision=rev or 'main').sha
   model=SentenceTransformer(name,revision=rev,trust_remote_code=False,device="cpu");identity={'resolved_revision':rev}
  model.max_seq_length=spec['max_seq_length'];model.eval()
  for p in model.parameters():p.requires_grad_(False)
  statuses.append({'model':name,'status':'LOADED_FROZEN','max_seq_length':model.max_seq_length,'torch':torch.__version__,'device':device,'storage_device':'cpu_between_encoding_tasks',**identity})
  models.append((name,model,spec))
 return models,statuses

def run(root):
 root=Path(root).resolve();cp=root/'configs/p1_03.json';c=json.loads(cp.read_text())
 if c['partition']!='validation':raise ValueError('P1_03 permits validation only; candidate-test evaluation needs a separate protocol')
 if c['bootstrap_iterations']<100:raise ValueError('Use at least 100 bootstrap replicates')
 d=root/'inputs/split';g=verify(d)
 if g.get('split_structure_status')!='PASS':raise ValueError('Split structure failure')
 out=root/'artifacts/p1_03'/('P1_03_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True,exist_ok=False)
 graph=graph_stats(root,out);manifest=readcsv(d/'split_manifest.csv');train=[r for r in manifest if r['partition']=='train'];val=[r for r in manifest if r['partition']=='validation']
 params=dict(c['tfidf']);params['ngram_range']=tuple(params['ngram_range']);vec=TfidfVectorizer(norm='l2',dtype=np.float32,**params)
 fit_text=sorted({r['english'] for r in train}|{r['target'] for r in train});t=time.perf_counter();vec.fit(fit_text);fit_seconds=time.perf_counter()-t
 writecsv(out/'tfidf_vocabulary_idf.csv',[{'feature':k,'index':i,'idf':float(vec.idf_[i])} for k,i in sorted(vec.vocabulary_.items(),key=lambda x:x[1])],['feature','index','idf'])
 models,statuses=load_encoders(c,out);allqueries=[];tops=[];summary=[];embedding_cache={}
 (out/'resolved_encoder_identities.json').write_text(json.dumps(statuses,indent=2))
 for lang in sorted({r['language'] for r in val}):
  sub=[r for r in val if r['language']==lang]
  for direction,qf,cf in [('en_to_local','english','target'),('local_to_en','target','english')]:
   qtext=sorted({r[qf] for r in sub},key=lambda s:uid(lang,direction,'q',s));ctext=sorted({r[cf] for r in sub},key=lambda s:uid(lang,direction,'c',s));ci={s:i for i,s in enumerate(ctext)};positive=collections.defaultdict(set);qgroup={}
   for r in sub:positive[r[qf]].add(ci[r[cf]]);qgroup[r[qf]]=r['overlap_group_id']
   methods=[('random_exact_expectation',None,None),('character_tfidf',vec.transform(qtext),vec.transform(ctext))]
   truncation=[]
   for name,model,spec in models:
    # encode is inference only; no optimizer/backpropagation is used.
    texts=sorted(set(qtext+ctext));cache_key=(name,lang,tuple(texts))
    if cache_key not in embedding_cache:
     import torch
     device='cuda' if torch.cuda.is_available() else 'cpu'
     print('Encoding',name,lang,len(texts),'unique validation texts on',device,flush=True)
     model.to(device)
     with torch.inference_mode():
      enc=model.encode(texts,batch_size=spec['batch_size'],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True)
     model.to('cpu')
     if torch.cuda.is_available():torch.cuda.empty_cache()
     if not np.all(np.isfinite(enc)):raise ValueError('Encoder returned nonfinite values')
     embedding_cache[cache_key]=enc
    enc=embedding_cache[cache_key];lookup={t:enc[i] for i,t in enumerate(texts)}
    counts=[len(model.tokenizer(t,truncation=False,add_special_tokens=True)['input_ids']) for t in texts]
    truncation.append({'model':name,'unique_texts':len(texts),'over_max_seq_length':sum(n>spec['max_seq_length'] for n in counts),'max_tokens_observed':max(counts)})
    np.savez_compressed(out/(lang+'_'+direction+'_'+name.split('/')[-1]+'_embeddings.npz'),texts=np.asarray(texts),embeddings=enc)
    methods.append((name,np.asarray([lookup[t] for t in qtext]),np.asarray([lookup[t] for t in ctext])))
   for name,Q,C in methods:
    records=[];started=time.perf_counter();full=np.zeros((len(qtext),len(ctext)),np.float32) if Q is not None else None
    for i,q in enumerate(qtext):
     base={'model':name,'language':lang,'direction':direction,'query_id':uid(lang,direction,'q',q),'group_id':qgroup[q],'candidate_count':len(ctext),'observed_positives':len(positive[q])}
     if Q is None:m=random_expectation(len(ctext),len(positive[q]));rank=''
     else:
      if i%c['batch_size']==0:
       block=Q[i:i+c['batch_size']]@C.T;block=block.toarray() if hasattr(block,'toarray') else np.asarray(block);full[i:i+len(block)]=block
      m,order,rank=metrics(full[i],positive[q])
      for j,idx in enumerate(order[:10],1):tops.append({'model':name,'language':lang,'direction':direction,'query_id':base['query_id'],'rank':j,'candidate_id':uid(lang,direction,'c',ctext[idx]),'score':float(full[i,idx]),'observed_relevant':int(idx in positive[q])})
     records.append(dict(base,first_relevant_rank=rank,**m))
    if full is not None:np.savez_compressed(out/(lang+'_'+direction+'_'+name.split('/')[-1]+'_scores.npz'),scores=full,query_ids=np.asarray([uid(lang,direction,'q',q) for q in qtext]),candidate_ids=np.asarray([uid(lang,direction,'c',ct) for ct in ctext]))
    elapsed=time.perf_counter()-started;intervals=bootstrap(records,c['bootstrap_iterations'],c['seed']);row={'model':name,'language':lang,'direction':direction,'queries':len(records),'candidates':len(ctext),'scoring_seconds':elapsed,'truncation_json':json.dumps(truncation if name not in ['character_tfidf','random_exact_expectation'] else [])}
    for metric in METRICS:row[metric]=float(np.mean([r[metric] for r in records]));row[metric+'_ci_low'],row[metric+'_ci_high']=intervals[metric]
    summary.append(row);allqueries.extend(records)
 macro=[]
 for name in sorted({r['model'] for r in summary}):
  rr=[r for r in summary if r['model']==name];macro.append({'model':name,'aggregation':'equal_weight_5_languages_x_2_directions','tasks':len(rr),**{m:float(np.mean([r[m] for r in rr])) for m in METRICS}})
 writecsv(out/'task_metrics.csv',summary,list(summary[0]));writecsv(out/'macro_metrics.csv',macro,list(macro[0]));writecsv(out/'query_metrics.csv',allqueries,list(allqueries[0]));writecsv(out/'top10_predictions.csv',tops,list(tops[0]))
 report={'protocol':c['protocol'],'partition':'validation','input_split_gate_sha256':sha(d/'gate.json'),'input_graph_gate_sha256':sha(root/'inputs/graph/gate.json'),'config_sha256':sha(cp),'code_sha256':sha(Path(__file__)),'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'tfidf_fit_unique_training_texts':len(fit_text),'tfidf_features':len(vec.vocabulary_),'tfidf_fit_seconds':fit_seconds,'graph_statistics':graph,'encoder_statuses':statuses,'macro_validation_results':macro,'query_metric_rows':len(allqueries),'neural_training_performed':False,'candidate_test_evaluated':False,'status':'DEVELOPMENT_BASELINES_COMPLETED','limitations':['Validation-only exploratory results, not definitive test claims.','Character TF-IDF measures orthographic overlap and cannot establish cross-lingual semantic quality.','Bootstrap intervals are query-group uncertainty conditional on observed relevance and fixed encoder; not training-seed uncertainty.','success@k means at least one observed positive; recall@10 is fraction of all observed positives retrieved.','Random is an analytic expectation, not a sampled ranking or neural result.','Disabled encoders are not evaluated; no scores are fabricated.','Graph statistics reflect language hubs and surface-token segmentation.','Original licence and review limitations remain.']}
 (out/'baseline_report.json').write_text(json.dumps(report,indent=2));(out/'gate.json').write_text(json.dumps({'stage_status':'DEVELOPMENT_BASELINES_COMPLETED','candidate_test_evaluated':False,'neural_training_performed':False,'definitive_test_authorized':False,'artifact_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()}},indent=2))
 return out,report
if __name__=='__main__':
 out,r=run(Path(__file__).resolve().parents[1]);print(json.dumps(r,indent=2));print(out)

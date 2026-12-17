"""Frozen retrieval baseline extension and controlled surface perturbations."""
from pathlib import Path
import json,re,sys,datetime,uuid,io,gc,hashlib,importlib.util
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from graph_utility import read,sha,evaluate,save_matrix,KEY,MET,LABSE
from resource_monitor import Recorder
REGIMES=['original','numerals_removed','capitalization_proxy_removed']
NUM=re.compile(r'\d+(?:[.,:/-]\d+)*',flags=re.UNICODE)
WORDS=re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)*\b",flags=re.UNICODE)
def perturb(text,regime):
 if regime=='original':return text
 if regime=='numerals_removed':s=NUM.sub(' ',text)
 elif regime=='capitalization_proxy_removed':
  matches=list(WORDS.finditer(text));s=text
  for i,m in reversed(list(enumerate(matches))):
   word=m.group()
   if i>0 and len(word)>1 and word[0].isupper():s=s[:m.start()]+' '+s[m.end():]
 else:raise ValueError('Unknown regime')
 return re.sub(r'\s+',' ',s).strip()
def csvwrite(df,path,index=False):
 payload=df.to_csv(index=index).encode('utf-8');tmp=Path(str(path)+'.tmp');tmp.write_bytes(payload);tmp.replace(path)
 if Path(path).read_bytes()!=payload:raise ValueError('Incomplete CSV export: '+str(path))
def format_texts(texts,spec):return [spec.get('prefix','')+s for s in texts]
def tokenizer_rows(tokenizer,texts,maxlen):
 result=[]
 for start in range(0,len(texts),64):
  tt=texts[start:start+64];encoded=tokenizer(tt,add_special_tokens=True,truncation=False,padding=False)['input_ids']
  for text,ids in zip(tt,encoded):
   content=tokenizer(text,add_special_tokens=False,truncation=False)['input_ids']
   result.append({'text_sha256':sha(text.encode()),'characters':len(text),'whitespace_tokens':len(text.split()),'subwords':len(content),'subwords_per_whitespace_token':len(content)/max(1,len(text.split())),'input_tokens_with_specials':len(ids),'truncated':len(ids)>maxlen,'unknown_tokens':sum(i==tokenizer.unk_token_id for i in content) if tokenizer.unk_token_id is not None else None})
 return result

def run(root,config=None):
 root=Path(root);cfg=config or json.loads((root/'config.json').read_text());out=root/'outputs'/('P1_08_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True);rec=Recorder(out);identities=[]
 try:
  def load():
   i=root/'inputs';gate=json.loads((i/'gate.json').read_text());bg=json.loads((i/'baseline_gate.json').read_text());br=json.loads((i/'baseline_baseline_report.json').read_text())
   assert sha((i/'gate.json').read_bytes())==br['input_split_gate_sha256']
   for n in ['train.csv','queries.csv','candidates.csv','observed_qrels.csv']:assert sha((i/n).read_bytes())==gate['artifact_sha256'][n],n
   for n in ['query_metrics.csv','baseline_report.json']:assert sha((i/('baseline_'+n)).read_bytes())==bg['artifact_sha256'][n],n
   assert br['partition']=='validation' and br['candidate_test_evaluated'] is False
   train=read(i/'train.csv');q=read(i/'queries.csv');c=read(i/'candidates.csv');rel=read(i/'observed_qrels.csv');base=read(i/'baseline_query_metrics.csv')
   assert set(train.partition)=={'train'}
   return train,q[q.partition=='validation'].copy(),c[c.partition=='validation'].copy(),rel[rel.partition=='validation'].copy(),base,br
  train,q,c,rel,base,br=rec.call('verify_inputs_and_read_validation',load)
  if cfg['run_neural']:
   missing=[p for p in ['torch','sentence_transformers','huggingface_hub'] if importlib.util.find_spec(p) is None]
   if missing:raise RuntimeError('Missing packages: '+', '.join(missing)+'. Install requirements.txt in your selected environment; no packages were changed.')
  configbytes=json.dumps(cfg,sort_keys=True).encode();(out/'config.json').write_text(json.dumps(cfg,indent=2))
  groupmap=base[base.model==LABSE].set_index(KEY).group_id.to_dict();frames=[];tasks={};maskstats=[]
  for language in sorted(q.language.unique()):
   for direction in ['en_to_local','local_to_en']:
    qq=q[(q.language==language)&(q.direction==direction)].sort_values('query_id');cc=c[(c.language==language)&(c.direction==direction)].sort_values('candidate_id');rr=rel[(rel.language==language)&(rel.direction==direction)];pm=rr.groupby('query_id').candidate_id.apply(set).to_dict();ci={v:i for i,v in enumerate(cc.candidate_id)};positives=[{ci[v] for v in pm[qid]} for qid in qq.query_id];tasks[(language,direction)]=(qq,cc,positives)
    for regime in REGIMES:
     qnew=[perturb(t,regime) for t in qq.text];cnew=[perturb(t,regime) for t in cc.text]
     maskstats.append(dict(language=language,direction=direction,regime=regime,query_count=len(qq),candidate_count=len(cc),changed_queries=sum(a!=b for a,b in zip(qq.text,qnew)),changed_candidates=sum(a!=b for a,b in zip(cc.text,cnew)),empty_queries=sum(not t for t in qnew),empty_candidates=sum(not t for t in cnew),duplicate_candidate_text_excess=len(cnew)-len(set(cnew))))
  pd.DataFrame(maskstats).to_csv(out/'perturbation_audit.csv',index=False)
  legacy=base[base.model.isin([s['model'] for s in cfg['encoders'] if s['reuse_original']])].copy();legacy['regime']='original';legacy['execution_basis']='reused_verified_P1_03';frames.append(legacy)
  tops=[]
  def record(model,regime,qq,cc,positives,S):
   rows,order=evaluate(S,positives);rows=[dict(model=model,regime=regime,language=l,direction=d,query_id=qid,group_id=groupmap[(l,d,qid)],candidate_count=len(cc),observed_positives=len(pos),execution_basis='measured_this_run',**r) for (l,d,qid),pos,r in zip(qq[KEY].itertuples(index=False,name=None),positives,rows)];frames.append(pd.DataFrame(rows))
   label=model.replace('/','__');task=qq.language.iloc[0]+'_'+qq.direction.iloc[0]
   if cfg['save_scores']:rec.call('serialize_and_verify_scores',lambda:save_matrix(out/(label+'_'+regime+'_'+task+'_scores.npz'),S,qq.query_id.to_numpy(str),cc.candidate_id.to_numpy(str)),model=model,regime=regime)
   for i,qid in enumerate(qq.query_id):
    for rank,j in enumerate(order[i,:10],1):tops.append(dict(model=model,regime=regime,language=qq.language.iloc[0],direction=qq.direction.iloc[0],query_id=qid,rank=rank,candidate_id=cc.candidate_id.iloc[j],score=float(S[i,j]),observed_relevant=int(j in positives[i])))
  def fit():
   vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=200000,lowercase=False,sublinear_tf=True,norm='l2',dtype=np.float32);vec.fit(sorted(set(train.english)|set(train.target)));return vec
  vec=rec.call('fit_fixed_training_only_character_tfidf',fit)
  for (l,d),(qq,cc,positive) in tasks.items():
   for regime in REGIMES:
    Q=rec.call('tfidf_transform_queries',lambda:vec.transform([perturb(t,regime) for t in qq.text]),language=l,direction=d,regime=regime);C=rec.call('tfidf_transform_candidates',lambda:vec.transform([perturb(t,regime) for t in cc.text]),language=l,direction=d,regime=regime);S=rec.call('tfidf_similarity_search',lambda:(Q@C.T).toarray(),language=l,direction=d,regime=regime,count=len(qq),unit='queries');record('character_tfidf',regime,qq,cc,positive,S)
  tokens=[]
  if cfg['run_neural']:
   import torch
   from sentence_transformers import SentenceTransformer
   from huggingface_hub import HfApi,snapshot_download
   device='cuda' if torch.cuda.is_available() else 'cpu'
   # Verify reused checkpoints/max lengths against the actual original baseline records.
   old={s['model']:s for s in br['encoder_statuses']}
   for spec in cfg['encoders']:
    name=spec['model']
    if spec['reuse_original']:
     assert spec['revision']==old[name]['resolved_revision'] and spec['max_seq_length']==old[name]['max_seq_length']
    revision=spec['revision'] or rec.call('resolve_checkpoint_revision',lambda:HfApi().model_info(name).sha,model=name)
    snapshot=rec.call('checkpoint_download_or_cache_access',lambda:snapshot_download(name,revision=revision,allow_patterns=['*.json','*.safetensors','*.bin','*.txt','*.model','*.vocab','*.merges'],ignore_patterns=['onnx/*','openvino/*']),model=name)
    model=rec.call('load_frozen_encoder_on_cpu',lambda:SentenceTransformer(snapshot,device='cpu',trust_remote_code=False),model=name);model.eval();model.max_seq_length=spec['max_seq_length']
    for param in model.parameters():param.requires_grad_(False)
    rec.call('place_encoder_on_device',lambda:model.to(device),model=name,cuda_peak=True)
    identities.append(dict(**spec,resolved_revision=revision,device=device,status='LOADED_FROZEN',parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),checkpoint_logical_bytes=sum(p.stat().st_size for p in Path(snapshot).rglob('*') if p.is_file())))
    (out/'resolved_encoder_identities.json').write_text(json.dumps(identities,indent=2))
    cache={}
    for regime in REGIMES:
     # Diagnostic tokenization is on actual formatted input, including prefixes and original texts.
     for language in ['English','Ewe','Fante','Ga','Kusaal','Twi']:
      if language=='English':texts=sorted(set(q[q.direction=='en_to_local'].text)|set(c[c.direction=='local_to_en'].text))
      else:texts=sorted(set(q[(q.language==language)&(q.direction=='local_to_en')].text)|set(c[(c.language==language)&(c.direction=='en_to_local')].text))
      formatted=format_texts([perturb(t,regime) for t in texts],spec)
      rows=rec.call('tokenization_diagnostics',lambda:tokenizer_rows(model.tokenizer,formatted,spec['max_seq_length']),model=name,language=language,regime=regime)
      tokens.extend(dict(model=name,language=language,regime=regime,**r) for r in rows)
     if regime=='original' and spec['reuse_original']:continue
     for (l,d),(qq,cc,positive) in tasks.items():
      def encode(texts):
       formatted=format_texts([perturb(t,regime) for t in texts],spec);new=sorted(set(formatted)-set(cache))
       if new:
        with torch.inference_mode():a=rec.call('encode_including_tokenization_transfer',lambda:model.encode(new,batch_size=spec['batch_size'],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True),model=name,regime=regime,language=l,count=len(new),unit='unique_sentences',cuda_peak=True)
        for t,v in zip(new,a):cache[t]=v
       return np.stack([cache[t] for t in formatted])
      Q=encode(qq.text);C=encode(cc.text);S=rec.call('cpu_embedding_similarity_search',lambda:Q@C.T,model=name,regime=regime,language=l,direction=d,count=len(qq),unit='queries');record(name,regime,qq,cc,positive,S)
     cache.clear()
    sample=format_texts(sorted(set(q.text))[:64],spec)
    rec.repeat('warm_encoder_workload',lambda:model.encode(sample,batch_size=spec['batch_size'],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False),model=name,count=len(sample),unit='sentences',warmups=1,repeats=3)
    rec.call('release_encoder_device_memory',lambda:model.to('cpu'),model=name);del model;cache.clear();gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
  def export():
   df=pd.concat(frames,ignore_index=True);assert not df.duplicated(['model','regime']+KEY).any();df.to_csv(out/'query_metrics.csv',index=False);csvwrite(pd.DataFrame(tops),out/'top10_predictions.csv');task=df.groupby(['model','regime','language','direction'])[MET].mean().reset_index();task.to_csv(out/'task_metrics.csv',index=False);macro=task.groupby(['model','regime'])[MET].mean().reset_index();macro.to_csv(out/'macro_metrics.csv',index=False)
   gaps=[]
   for name,group in macro.groupby('model'):
    orig=group[group.regime=='original'].iloc[0]
    for row in group[group.regime!='original'].to_dict('records'):
     gaps.append(dict(model=name,regime=row['regime'],**{m+'_difference_from_original':row[m]-orig[m] for m in MET}))
   pd.DataFrame(gaps).to_csv(out/'sensitivity_differences.csv',index=False)
   # Evaluate perturbed input on queries whose own text changed; candidate changes are still present.
   affected=[];text_lookup=q.set_index(KEY).text.to_dict()
   for row in df[df.regime!='original'].to_dict('records'):
    text=text_lookup[(row['language'],row['direction'],row['query_id'])]
    if perturb(text,row['regime'])!=text:affected.append(row)
   if affected:
    ad=pd.DataFrame(affected);at=ad.groupby(['model','regime','language','direction']).agg(queries=('query_id','size'),**{m:(m,'mean') for m in MET}).reset_index();at.to_csv(out/'changed_query_subset_metrics.csv',index=False)
   if tokens:
    td=pd.DataFrame(tokens);td.to_csv(out/'tokenization_records.csv',index=False);td.groupby(['model','regime','language']).agg(unique_texts=('text_sha256','size'),mean_subword_ratio=('subwords_per_whitespace_token','mean'),truncation_rate=('truncated','mean'),unknown_tokens=('unknown_tokens',lambda x:x.sum(min_count=1)),subwords=('subwords','sum')).reset_index().to_csv(out/'tokenization_summary.csv',index=False)
   (out/'resolved_encoder_identities.json').write_text(json.dumps(identities,indent=2))
   report=dict(protocol=cfg['protocol'],partition='validation',neural_training_performed=False,candidate_test_evaluated=False,config_sha256=sha(configbytes),code_sha256=sha(Path(__file__).read_bytes()),input_split_gate_sha256=sha((root/'inputs/gate.json').read_bytes()),input_baseline_gate_sha256=sha((root/'inputs/baseline_gate.json').read_bytes()),encoder_status='COMPLETED' if cfg['run_neural'] else 'NOT_RUN_CPU_REFERENCE_ONLY',new_encoder='intfloat/multilingual-e5-base',new_encoder_prefix='query: on queries AND candidates for symmetric bitext retrieval',regimes=REGIMES,tfidf_fit_policy='One original training-only vocabulary fixed for all perturbations; no vocabulary refit on held-out or perturbed validation text.',statistical_status='Descriptive paired metric differences; no new significance claim. Formal cluster tests can follow after checking the completed neural outputs.',limitations=['Capitalization deletion is an unvalidated orthographic proxy, not named-entity recognition. First detected word is retained; later uppercase-initial words across all languages are removed.','Deleting text can remove essential meaning and collapse candidate strings. IDs, candidate counts and original qrels remain fixed; collisions and empty strings are reported. This is a counterfactual diagnostic, not a new adjudicated bilingual corpus.','Numeral removal deletes Unicode decimal sequences and common numeric separators; other number words or forms may remain.','Tokenizer subword ratio, unknown counts and truncation are not proof of language competence or training exposure.','Old LaBSE/MiniLM original metrics are reused only with the exact recorded revisions and max lengths. Their original resource costs are not remeasured here.','E5 advertised multilingual support does not verify exposure to every Ghanaian study language; coverage evidence is recorded separately.','Model-specific sequence limits remain unequal; do not attribute gaps solely to model architecture.','Warm measurements are whole-workload latency with one warmup and three measured repeats; sampled RAM may miss transient peaks.','Energy and FLOPs are unmeasured; independent linguistic review and final test evaluation remain pending.'])
   (out/'baseline_sensitivity_report.json').write_text(json.dumps(report,indent=2))
  rec.call('export_metrics_diagnostics_and_protocol',export)
 finally:rec.finish()
 (out/'gate.json').write_text(json.dumps(dict(stage_status='VALIDATION_ENCODER_AND_SENSITIVITY_COMPLETED' if cfg['run_neural'] else 'CPU_SENSITIVITY_ONLY_ENCODERS_NOT_RUN',neural_training_performed=False,candidate_test_evaluated=False,artifact_sha256={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}),indent=2));return out
if __name__=='__main__':print(run(Path(__file__).resolve().parents[1]))

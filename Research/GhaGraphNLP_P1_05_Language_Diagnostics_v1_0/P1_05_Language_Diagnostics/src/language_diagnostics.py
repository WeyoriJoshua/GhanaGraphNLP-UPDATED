"""Descriptive validation diagnostics; observed relevance is not exhaustive linguistic truth."""
import datetime,hashlib,io,json,re,uuid,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from paired_analysis import load_verified,resolve_source,prepare,MODELS,KEY,sha
from resource_monitor import Recorder

def tokens(text):
 return re.findall(r'\w+',str(text).casefold(),flags=re.UNICODE)

def length_band(n):
 return '00_no_word_tokens' if n==0 else '01_1_to_5' if n<=5 else '02_6_to_15' if n<=15 else '03_16_to_30' if n<=30 else '04_31_plus'

def disagreement(a,b):
 return np.select([(a==1)&(b==1),(a==1)&(b==0),(a==0)&(b==1)],['both_success','labse_only','tfidf_only'],default='both_fail')

def verified_inputs(source,split):
 selected=resolve_source(source)
 df,prov=load_verified(selected)
 tables,*_=prepare(df)
 if isinstance(selected,tuple):
  archive,prefix=selected
  with zipfile.ZipFile(archive) as z:
   predbytes=z.read(prefix+'top10_predictions.csv');report=json.loads(z.read(prefix+'baseline_report.json'))
 else:
  predbytes=(selected/'top10_predictions.csv').read_bytes();report=json.loads((selected/'baseline_report.json').read_text(encoding='utf-8-sig'))
 split=Path(split);gb=(split/'gate.json').read_bytes();gate=json.loads(gb)
 if sha(gb)!=report['input_split_gate_sha256']:raise ValueError('Split gate does not match baseline source')
 frames={}
 for name in ['queries.csv','candidates.csv','observed_qrels.csv','train.csv']:
  b=(split/name).read_bytes()
  if sha(b)!=gate['artifact_sha256'][name]:raise ValueError('Split checksum mismatch: '+name)
  frames[name]=pd.read_csv(io.BytesIO(b),encoding='utf-8-sig',keep_default_na=False)
 for name in ['queries.csv','candidates.csv','observed_qrels.csv']:
  frames[name]=frames[name][frames[name].partition=='validation'].copy()
 prov.update(split_gate_sha256=sha(gb),verified_split_artifacts=list(frames),split_validation_scope='Four consumed split files verified; candidate-test files are not consumed or evaluated.')
 return df,pd.read_csv(io.BytesIO(predbytes),encoding='utf-8-sig'),frames,prov

def build_diagnostics(df,pred,frames):
 tables,*_=prepare(df)
 q=frames['queries.csv'];c=frames['candidates.csv'];rel=frames['observed_qrels.csv'];train=frames['train.csv']
 if q.duplicated(KEY).any() or c.duplicated(['language','direction','candidate_id']).any():raise ValueError('Duplicate text lookup key')
 features=tables[0].reset_index()[KEY+['group_id','candidate_count','observed_positives']].merge(q[KEY+['text']],on=KEY,how='left',validate='one_to_one')
 if features.text.isna().any():raise ValueError('Missing query text')
 vocab={}
 for lang,g in train.groupby('language'):
  for direction,col in [('en_to_local','english'),('local_to_en','target')]:
   vocab[(lang,direction)]={w for text in g[col] for w in tokens(text)}
 features['token_count']=features.text.map(lambda x:len(tokens(x)))
 features['character_count']=features.text.str.len()
 features['length_band']=features.token_count.map(length_band)
 features['training_token_coverage']=[sum(w in vocab[(l,d)] for w in tokens(t))/len(tokens(t)) if tokens(t) else np.nan for l,d,t in features[['language','direction','text']].itertuples(index=False,name=None)]
 features['coverage_band']=pd.cut(features.training_token_coverage,[-.001,.5,.8,1.0],labels=['low_0_to_0.5','medium_above_0.5_to_0.8','high_above_0.8_to_1']).astype(str)
 lookup=c.set_index(['language','direction','candidate_id']).text.to_dict()
 positives={}
 for row in rel.itertuples(index=False):
  if float(row.relevance)>0:
   positives.setdefault((row.language,row.direction,row.query_id),set()).add(row.candidate_id)
 for key,n in zip(features[KEY].itertuples(index=False,name=None),features.observed_positives):
  if len(positives.get(key,set()))!=n:raise ValueError('Observed-positive count does not match qrels')
 features['observed_positive_texts_json']=[json.dumps([lookup[(l,d,k)] for k in sorted(positives[(l,d,qid)])],ensure_ascii=False) for l,d,qid in features[KEY].itertuples(index=False,name=None)]
 aliases=['labse','tfidf','minilm']
 for model,alias,table in zip(MODELS,aliases,tables):
  metrics=table.reset_index()[KEY+['success@1','first_relevant_rank','mrr']].rename(columns={m:alias+'_'+m for m in ['success@1','first_relevant_rank','mrr']})
  top=pred[(pred.model==model)&(pred['rank']==1)].copy()
  if top.duplicated(KEY).any():raise ValueError('Duplicate rank-one prediction')
  top['top1_text']=[lookup.get((l,d,k)) for l,d,k in top[['language','direction','candidate_id']].itertuples(index=False,name=None)]
  if not np.isfinite(top.score.to_numpy(float)).all():raise ValueError('Invalid prediction score')
  if top.top1_text.isna().any():raise ValueError('Missing candidate text')
  expected=np.array([int(cid in positives[(l,d,qid)]) for l,d,qid,cid in top[KEY+['candidate_id']].itertuples(index=False,name=None)])
  if not np.array_equal(expected,top.observed_relevant.to_numpy()):raise ValueError('Prediction relevance mismatch')
  top=top[KEY+['top1_text','score','observed_relevant']].rename(columns={k:alias+'_'+k for k in ['top1_text','score','observed_relevant']})
  features=features.merge(metrics,on=KEY,validate='one_to_one').merge(top,on=KEY,how='left',validate='one_to_one')
  if features[alias+'_top1_text'].isna().any():raise ValueError('Missing model prediction')
  if not np.array_equal(features[alias+'_success@1'],features[alias+'_observed_relevant']):raise ValueError('Top-one metrics mismatch')
 features['comparison_stratum']=disagreement(features['labse_success@1'],features['tfidf_success@1'])
 return features

def sample_review(features,seed=20261102,per_stratum=5):
 if per_stratum<1:raise ValueError('per_stratum must be positive')
 # Hash order is stable across pandas versions; sample is purposive/stratified, not prevalence representative.
 x=features.copy();x['_sample_order']=[sha((str(seed)+'|'+str(l)+'|'+str(d)+'|'+str(q)).encode()) for l,d,q in x[KEY].itertuples(index=False,name=None)]
 x=x.sort_values('_sample_order').groupby(['language','direction','comparison_stratum'],sort=True).head(per_stratum).drop(columns='_sample_order')
 for col in ['reviewer','review_date','query_language_correct','publisher_alignment_assessment','top1_alternative_validity','error_category','notes']:
  x[col]=''
 x['review_status']='NOT_REVIEWED'
 return x

def summaries(features):
 cols=['labse_success@1','tfidf_success@1','minilm_success@1']
 result={}
 for band in ['length_band','coverage_band']:
  result[band]=features.groupby(['language','direction',band],observed=True).agg(queries=('query_id','size'),**{m:(m,'mean') for m in cols}).reset_index()
 result['disagreement']=features.groupby(['language','direction','comparison_stratum']).size().rename('queries').reset_index()
 return result

def run(source,split,output_root,seed=20261102,per_stratum=5):
 out=Path(output_root)/('P1_05_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True)
 rec=Recorder(out)
 try:
  df,pred,frames,prov=rec.call('verify_inputs_and_read_validation',lambda:verified_inputs(source,split))
  features=rec.call('validation_text_and_prediction_diagnostics',lambda:build_diagnostics(df,pred,frames),count=int((df.model==MODELS[0]).sum()),unit='queries')
  review=rec.call('deterministic_stratified_review_selection',lambda:sample_review(features,seed,per_stratum))
  summary=rec.call('descriptive_language_summaries',lambda:summaries(features))
  def export():
   features.to_csv(out/'query_diagnostics.csv',index=False,encoding='utf-8-sig');review.to_csv(out/'linguistic_review_queue.csv',index=False,encoding='utf-8-sig')
   for name,data in summary.items():data.to_csv(out/(name+'_summary.csv'),index=False)
   report=dict(protocol='P1_05_v1.0',partition='validation',code_sha256={p.name:sha(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')},**prov,queries=len(features),review_records=len(review),seed=seed,requested_per_task_stratum=per_stratum,neural_training_performed=False,candidate_test_evaluated=False,independent_linguistic_review='NOT_PERFORMED',text_policy='Original publisher text retained unchanged; casefold and Unicode word tokens used only for descriptive coverage features.',sampling_policy='Up to five cases per language/direction/LaBSE-TFIDF success stratum, deterministic hash order. Descriptive targeted review; not an unbiased quality estimate.',limitations=['Non-relevant predictions may be valid unannotated translations: observed relevance is incomplete.','Token coverage is an orthographic heuristic, not morphological segmentation or semantic coverage.','Coverage vocabularies use training text only, separately by language and direction.','Length/coverage summaries are descriptive; no causal explanation or new significance test is claimed.','Review cells are blank; no expert validation is fabricated.','Model scores are not calibrated probabilities and are not comparable across models.','Analysis resources measure this execution, not original encoder inference. Energy and FLOPs are not measured.'])
   (out/'diagnostic_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
  rec.call('export_diagnostics_and_review_queue',export)
 finally:rec.finish()
 (out/'gate.json').write_text(json.dumps(dict(stage_status='VALIDATION_DIAGNOSTICS_COMPLETED_REVIEW_PENDING',candidate_test_evaluated=False,neural_training_performed=False,artifact_sha256={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}),indent=2),encoding='utf-8')
 return out

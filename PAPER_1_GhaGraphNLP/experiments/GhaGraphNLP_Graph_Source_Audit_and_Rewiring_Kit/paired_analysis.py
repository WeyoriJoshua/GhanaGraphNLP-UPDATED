"""Validation-only paired analysis; shared group resampling preserves cross-task dependence."""
import io,json,hashlib,zipfile,itertools,datetime,uuid
from pathlib import Path
import numpy as np
import pandas as pd
from resource_monitor import Recorder
MODELS=['sentence-transformers/LaBSE','character_tfidf','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2']
METRICS=['success@1','success@10','mrr','ndcg@10']
KEY=['language','direction','query_id']
def sha(b): return hashlib.sha256(b).hexdigest()
def holm(p):
 p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))));return out

def discover_runs(source):
 """Inspect metadata only; return eligible three-model validation runs and rejection reasons."""
 source=Path(source).expanduser()
 if not source.exists(): raise FileNotFoundError(f'SOURCE does not exist: {source}')
 found=[]; rejected=[]
 def inspect(label, report, gate):
  try:
   if report.get('partition')!='validation' or gate.get('candidate_test_evaluated') is not False or gate.get('neural_training_performed') is not False:
    raise ValueError('not a frozen validation run')
   present={x['model'] for x in report.get('macro_validation_results',[])}
   missing=set(MODELS)-present
   if missing: raise ValueError('missing completed results: '+', '.join(sorted(missing)))
   required={'baseline_report.json','query_metrics.csv'}
   if not required.issubset(gate.get('artifact_sha256',{})): raise ValueError('required files absent from checksum manifest')
   found.append(label)
  except (ValueError,KeyError,TypeError) as e: rejected.append((label,str(e)))
 if source.is_file():
  with zipfile.ZipFile(source) as z:
   for name in sorted(z.namelist()):
    if name=='gate.json' or name.endswith('/gate.json'):
     prefix=name[:-9]
     try: inspect(prefix,json.loads(z.read(prefix+'baseline_report.json')),json.loads(z.read(name)))
     except (KeyError,ValueError) as e: rejected.append((prefix,'not a readable baseline run: '+str(e)))
 else:
  # A graph profiling path resolves to the neighboring baseline tree, never the whole disk.
  search=source
  for parent in [source,*source.parents]:
   if parent.name=='artifacts':
    search=parent/'p1_03';break
  if not search.exists(): raise FileNotFoundError(f'Baseline results directory is missing: {search}')
  for gatepath in sorted(search.rglob('gate.json')):
   folder=gatepath.parent
   try: inspect(str(folder),json.loads((folder/'baseline_report.json').read_text(encoding='utf-8-sig')),json.loads(gatepath.read_text(encoding='utf-8-sig')))
   except (OSError,ValueError) as e: rejected.append((str(folder),'not a readable baseline run: '+str(e)))
 return found,rejected

def resolve_source(source, run_index=None):
 found,rejected=discover_runs(source)
 for i,label in enumerate(found): print(f'Eligible run [{i}]: {label}')
 for label,reason in rejected: print(f'Skipped: {label} — {reason}')
 if not found: raise ValueError('No completed three-model validation run found. Select the P1_03 v1.2 package or its completed outputs; do not rerun baselines just to fix a path.')
 if run_index is None:
  if len(found)!=1: raise ValueError('Several eligible runs found. Set RUN_INDEX to the printed index you want, then rerun.')
  run_index=0
 if not isinstance(run_index,int) or not 0<=run_index<len(found): raise ValueError('RUN_INDEX is outside the printed eligible run list.')
 source=Path(source)
 return (source,found[run_index]) if source.is_file() else Path(found[run_index])

def load_verified(source):
 selected_prefix=None
 if isinstance(source,tuple): source,selected_prefix=source
 source=Path(source)
 if source.is_file():
  with zipfile.ZipFile(source) as z:
   gates=[n for n in z.namelist() if n.endswith('/gate.json') or n=='gate.json']
   if selected_prefix is not None: gates=[selected_prefix+'gate.json']
   if len(gates)!=1: raise ValueError('Select exactly one P1_03 run')
   prefix=gates[0][:-len('gate.json')];gatebytes=z.read(gates[0]);gate=json.loads(gatebytes)
   blobs={k:z.read(prefix+k) for k in gate['artifact_sha256']}
 else:
  gatebytes=(source/'gate.json').read_bytes();gate=json.loads(gatebytes)
  root=source.resolve();blobs={}
  for k in gate['artifact_sha256']:
   path=(root/k).resolve()
   if root not in path.parents: raise ValueError('Unsafe manifest path')
   blobs[k]=path.read_bytes()
 for k,h in gate['artifact_sha256'].items():
  if sha(blobs[k])!=h:raise ValueError('Checksum mismatch: '+k)
 report=json.loads(blobs['baseline_report.json'])
 if report.get('partition')!='validation' or gate.get('candidate_test_evaluated') is not False or gate.get('neural_training_performed') is not False:raise ValueError('Requires validation-only frozen baseline run')
 return pd.read_csv(io.BytesIO(blobs['query_metrics.csv']),encoding='utf-8-sig'),{'source_gate_sha256':sha(gatebytes),'verified_artifacts':len(blobs),'baseline_report_sha256':sha(blobs['baseline_report.json'])}

def prepare(df):
 if df[KEY+['model','group_id']].isna().any().any():raise ValueError('Missing identifiers')
 if df.duplicated(['model']+KEY).any():raise ValueError('Duplicate query key')
 tables=[]
 for m in MODELS:
  t=df[df.model==m].set_index(KEY).sort_index()
  if t.empty:raise ValueError('Missing model '+m)
  tables.append(t)
 base=tables[0]
 if len(base.groupby(level=['language','direction']))!=10:raise ValueError('Expected ten tasks')
 for t in tables:
  if not t.index.equals(base.index):raise ValueError('Unmatched query sets')
  for c in ['group_id','candidate_count','observed_positives']:
   if not np.array_equal(base[c].values,t[c].values):raise ValueError('Unmatched '+c)
  a=t[METRICS].to_numpy(float)
  if not np.isfinite(a).all() or ((a<0)|(a>1)).any():raise ValueError('Invalid metric')
 tasks=pd.MultiIndex.from_arrays([base.index.get_level_values(0),base.index.get_level_values(1)])
 tid,tnames=pd.factorize(tasks,sort=True);gid,gnames=pd.factorize(base.group_id,sort=True)
 return tables,tid,gid,tnames,gnames

def infer(tables,tid,gid,seed=20261102,bootstrap=5000,permutations=9999):
 """Global cluster bootstrap; paired whole-cluster sign randomization, fixed task macro weights."""
 rng=np.random.default_rng(seed);g=int(gid.max()+1);t=int(tid.max()+1)
 counts=np.bincount(tid,minlength=t);cg=np.zeros((g,t));np.add.at(cg,(gid,tid),1)
 values=np.stack([x[METRICS].to_numpy(float) for x in tables],axis=1)
 pairs=list(itertools.combinations(range(3),2));delta=np.stack([values[:,a,:]-values[:,b,:] for a,b in pairs],axis=1)
 sums=np.zeros((g,t,3,4));np.add.at(sums,(gid,tid),delta)
 observed=(sums.sum(axis=0)/counts[:,None,None]).mean(axis=0)
 boot=[];attempts=0
 while len(boot)<bootstrap:
  weights=rng.multinomial(g,np.full(g,1/g));den=weights@cg;attempts+=1
  if (den==0).any():continue
  boot.append((np.einsum('g,gtpm->tpm',weights,sums)/den[:,None,None]).mean(axis=0))
 boot=np.asarray(boot);lo,hi=np.quantile(boot,[.025,.975],axis=0)
 # The same sign applies to every occurrence of a source group, including other languages/directions.
 contributions=(sums/counts[None,:,None,None]).mean(axis=1);extreme=np.zeros((3,4),dtype=int)
 for start in range(0,permutations,128):
  signs=rng.choice([-1,1],size=(min(128,permutations-start),g))
  perm=np.einsum('bg,gpm->bpm',signs,contributions)
  extreme+=(np.abs(perm)>=np.abs(observed)-1e-14).sum(axis=0)
 p=(extreme+1)/(permutations+1);adjusted=holm(p.ravel()).reshape(3,4)
 rows=[]
 for pi,(a,b) in enumerate(pairs):
  for mi,m in enumerate(METRICS):rows.append(dict(model_a=MODELS[a],model_b=MODELS[b],metric=m,macro_difference=float(observed[pi,mi]),ci95_low=float(lo[pi,mi]),ci95_high=float(hi[pi,mi]),p_cluster_randomization=float(p[pi,mi]),p_holm_12=float(adjusted[pi,mi])))
 return pd.DataFrame(rows),attempts

def run(source,output_root,seed=20261102,bootstrap=5000,permutations=9999,run_index=None):
 if bootstrap<100 or permutations<100:raise ValueError('Use at least 100 replicates; default is 5000/9999')
 out=Path(output_root)/('P1_04_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True)
 rec=Recorder(out)
 try:
  source=rec.call('discover_and_select_baseline_run',lambda:resolve_source(source,run_index))
  df,provenance=rec.call('verify_input_and_read_validation',lambda:load_verified(source))
  tables,tid,gid,tnames,gnames=rec.call('validate_paired_query_alignment',lambda:prepare(df))
  comparisons,attempts=rec.call('paired_cluster_inference',lambda:infer(tables,tid,gid,seed,bootstrap,permutations),count=bootstrap+permutations,unit='resamples')
  def export():
   comparisons.to_csv(out/'paired_comparisons.csv',index=False)
   task=df[df.model.isin(MODELS)].groupby(['model','language','direction'])[METRICS].mean().reset_index()
   task.to_csv(out/'task_metrics.csv',index=False)
   task.groupby(['model','language'])[METRICS].mean().to_csv(out/'language_metrics.csv')
   task.groupby('model')[METRICS].mean().to_csv(out/'macro_metrics.csv')
   counts=df[df.model==MODELS[0]].groupby(['language','direction']).agg(queries=('query_id','size'),groups=('group_id','nunique'),candidates=('candidate_count','first'),mean_observed_positives=('observed_positives','mean'))
   counts.to_csv(out/'task_sizes.csv')
   report=dict(protocol='P1_04_v1.1',partition='validation',neural_training_performed=False,candidate_test_evaluated=False,**provenance,seed=seed,bootstrap_replicates=bootstrap,bootstrap_attempts=attempts,permutations=permutations,queries_per_model=len(tables[0]),global_groups=len(gnames),tasks=len(tnames),estimand='Equal-weight mean of ten task means; paired model A minus B.',resampling='Global source group sampled with replacement, same multiplicity across languages/directions. Recompute each task denominator.',testing='Two-sided whole-group model-label sign randomization; Monte Carlo plus-one p. Holm family includes all 3 model pairs x 4 metrics.',limitations=['Exploratory analysis chosen after viewing validation results; not confirmatory test evidence.','Confidence intervals are pointwise 95% percentile intervals, not simultaneous intervals.','Randomization assumes whole-group exchangeability under the sharp null; candidate pools remain fixed.','Intervals reflect validation source-group variability conditional on these five languages, checkpoints and candidate pools; not new-language or training-seed uncertainty.','Language summaries are descriptive; no linguistic error attribution without text review.','This machine measures analysis cost only. Historical Windows encoder costs are not replaced.','Energy, FLOPs and GPU utilization are unavailable.'])
   (out/'analysis_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
   (out/'README.md').write_text('Validation analysis only. Read analysis_report.json for estimand and limitations. Differences use metric units (multiply Success differences by 100 for percentage points). No models loaded or trained. Resource files measure this analysis execution.\n',encoding='utf-8')
  rec.call('export_analysis',export)
 finally:rec.finish()
 hashes={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}
 (out/'gate.json').write_text(json.dumps(dict(stage_status='VALIDATION_PAIRED_ANALYSIS_COMPLETED',candidate_test_evaluated=False,neural_training_performed=False,artifact_sha256=hashes),indent=2))
 return out
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--output',default='outputs/p1_04');a=p.parse_args();print(run(a.source,a.output))

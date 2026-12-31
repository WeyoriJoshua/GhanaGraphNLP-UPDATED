"""P1_01 reproducible provisional splits. No training or evaluation."""
from pathlib import Path
import json,csv,hashlib,collections,unicodedata,datetime,uuid,itertools,platform
LANGS={'Ewe','Fante','Ga','Kusaal','Twi'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def uid(*args):return hashlib.sha256(json.dumps(args,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def key(t):return ' '.join(unicodedata.normalize('NFC',t).casefold().split())
def punct(t):return ' '.join(''.join(' ' if unicodedata.category(c)[0] in 'PS' else c for c in key(t)).split())
def readcsv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows,fields):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def verify(run_dir):
 d=Path(run_dir).resolve();g=json.loads((d/'gate.json').read_text());a=json.loads((d/'audit_report.json').read_text())
 if g.get('technical_status')!='PASS_WITH_DOCUMENTED_EXCLUSIONS':raise ValueError('P1_00 technical gate has not passed.')
 required={'prepared_pairs.csv','overlap_groups.csv','duplicate_membership.csv','raw_records.csv','quarantine.csv','cleaning_ledger.csv','extra_fields_review.csv','ambiguity_review.csv','source_manifest.json','audit_report.json'}
 if not required<=set(g['artifact_sha256']):raise ValueError('Required P1_00 artifacts missing from gate.')
 for name,h in g['artifact_sha256'].items():
  p=(d/name).resolve()
  if p.parent!=d or not p.is_file() or sha(p)!=h:raise ValueError('P1_00 checksum failure: '+name)
 if a['config_sha256']!=g['config_sha256']:raise ValueError('Configuration identity mismatch')
 m=readcsv(d/'prepared_pairs.csv');ids=[r['pair_id'] for r in m]
 if len(ids)!=len(set(ids)) or len(ids)!=a['derived_unique_pairs']:raise ValueError('Pair identity/count mismatch')
 if {r['language'] for r in m}!=LANGS:raise ValueError('Language set mismatch')
 if any(not r['english'].strip() or not r['target'].strip() for r in m):raise ValueError('Incomplete derived pair')
 if any(r['pair_id']!=uid(r['language'],r['english'],r['target']) for r in m):raise ValueError('Pair content ID mismatch')
 return m,g,a

def components(rows, group_punctuation=False):
 parent={}
 def find(x):
  parent.setdefault(x,x)
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 for r in rows:
  a,b=find(('en',key(r['english']))),find((r['language'],key(r['target'])))
  if a!=b:parent[max(a,b)]=min(a,b)
 if group_punctuation:
  fingerprints={}
  for r in rows:
   for scope,text,node in [('en',r['english'],('en',key(r['english']))),(r['language'],r['target'],(r['language'],key(r['target'])))]:
    fingerprint=punct(text)
    if not fingerprint:continue
    token=(scope,fingerprint)
    if token in fingerprints:
     a,b=find(node),find(fingerprints[token])
     if a!=b:parent[max(a,b)]=min(a,b)
    else:fingerprints[token]=node
 groups=collections.defaultdict(list)
 for r in rows:groups[find(('en',key(r['english'])))].append(r['pair_id'])
 return {p:uid(sorted(ids)) for ids in groups.values() for p in ids}
def assign(groups,seed,ratios):
 if set(ratios)!={'train','validation','test_candidate'} or abs(sum(ratios.values())-1)>1e-10 or any(x<=0 for x in ratios.values()):raise ValueError('Invalid split ratios')
 split={}
 for gid in set(groups.values()):
  u=int(uid(seed,gid),16)/2**256
  split[gid]='train' if u<ratios['train'] else ('validation' if u<ratios['train']+ratios['validation'] else 'test_candidate')
 return {pid:split[gid] for pid,gid in groups.items()}
def validate(rows,groups,assignment):
 if set(assignment)!=set(r['pair_id'] for r in rows):raise ValueError('Assignment coverage mismatch')
 if not set(assignment.values())<={'train','validation','test_candidate'}:raise ValueError('Invalid partition')
 checks=[]
 for label,fn in [('overlap_group',lambda r:groups[r['pair_id']]),('english_global',lambda r:key(r['english'])),('target_language_scoped',lambda r:(r['language'],key(r['target']))),('pair_id',lambda r:r['pair_id'])]:
  sets=collections.defaultdict(set)
  for r in rows:sets[assignment[r['pair_id']]].add(fn(r))
  for a,b in itertools.combinations(['train','validation','test_candidate'],2):
   overlap=len(sets[a]&sets[b]);checks.append({'check':label,'split_a':a,'split_b':b,'overlap_count':overlap})
 if any(x['overlap_count'] for x in checks):raise ValueError('Partition leakage detected')
 return checks

def run(root):
 root=Path(root).resolve();c=json.loads((root/'configs/p1_01.json').read_text());d=(root/c['input_run']).resolve()
 rows,g,a=verify(d);groups=components(rows)
 provided=readcsv(d/'overlap_groups.csv')
 if len(provided)!=len(rows) or {x['pair_id']:x['overlap_group_id'] for x in provided}!=groups:raise ValueError('Supplied overlap components differ from independent recomputation')
 original_groups=groups
 groups=components(rows,group_punctuation=True)
 assignment=assign(groups,c['seed'],c['ratios']);checks=validate(rows,groups,assignment)
 for scope,field in [('english_punctuation_global','english'),('target_punctuation_language','target')]:
  seen=collections.defaultdict(set)
  for r in rows:
   k=punct(r[field])
   if k:seen[(r['language'] if field=='target' else 'en',k)].add(assignment[r['pair_id']])
  overlap=sum(len(v)>1 for v in seen.values())
  checks.append({'check':scope,'split_a':'all','split_b':'all','overlap_count':overlap})
  if overlap:raise ValueError('Punctuation fingerprint crosses partitions')
 out=root/'artifacts/splits'/('P1_01_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
 if out.is_relative_to(d):raise ValueError('Output may not overwrite input run')
 out.mkdir(parents=True,exist_ok=False)
 stats=[];balance=[]
 for lang in sorted(LANGS):
  total=sum(r['language']==lang for r in rows)
  for split,ratio in c['ratios'].items():
   subset=[r for r in rows if r['language']==lang and assignment[r['pair_id']]==split]
   rate=len(subset)/total
   stats.append({'language':lang,'partition':split,'pairs':len(subset),'fraction':rate,'english_queries':len(set(r['english'] for r in subset)),'local_queries':len(set(r['target'] for r in subset))})
   if not subset:raise ValueError('Empty language partition')
   if abs(rate-ratio)>c['ratio_tolerance']:balance.append({'language':lang,'partition':split,'fraction':rate,'target':ratio})
 manifest=[dict(r,overlap_group_id=groups[r['pair_id']],partition=assignment[r['pair_id']]) for r in sorted(rows,key=lambda x:x['pair_id'])]
 fields=['pair_id','language','english','target','overlap_group_id','partition']
 writecsv(out/'split_manifest.csv',manifest,fields)
 for split in c['ratios']:writecsv(out/(split+'.csv'),[r for r in manifest if r['partition']==split],fields)
 writecsv(out/'partition_statistics.csv',stats,list(stats[0]));writecsv(out/'leakage_checks.csv',checks,list(checks[0]))
 # Exact punctuation-fold collisions are a bounded diagnostic, not a semantic near-duplicate guarantee.
 screen=collections.defaultdict(list)
 for r in rows:
  screen[('en',punct(r['english']))].append((r['pair_id'],key(r['english'])))
  screen[(r['language'],punct(r['target']))].append((r['pair_id'],key(r['target'])))
 risks=[]
 for (lang,k),values in screen.items():
  splits=sorted(set(assignment[p] for p,_ in values));variants=sorted(set(t for _,t in values))
  if k and len(splits)>1 and len(variants)>1:risks.append({'language':lang,'fingerprint':k,'partitions':';'.join(splits),'variants_json':json.dumps(variants,ensure_ascii=False),'pair_ids_json':json.dumps(sorted(set(p for p,_ in values)))})
 writecsv(out/'near_duplicate_review.csv',risks,['language','fingerprint','partitions','variants_json','pair_ids_json'])
 # Relevance is observed bilingual links, not a new translation judgement. Deduplicate queries/candidates.
 queries=[];candidates=[];qrels=[]
 for split in c['ratios']:
  for lang in sorted(LANGS):
   subset=[r for r in manifest if r['partition']==split and r['language']==lang]
   for direction,qfield,cfield in [('en_to_local','english','target'),('local_to_en','target','english')]:
    qs={r[qfield] for r in subset};cs={r[cfield] for r in subset}
    for t in sorted(qs):queries.append({'partition':split,'language':lang,'direction':direction,'query_id':uid(lang,direction,'q',t),'text':t})
    for t in sorted(cs):candidates.append({'partition':split,'language':lang,'direction':direction,'candidate_id':uid(lang,direction,'c',t),'text':t})
    links=sorted(set((r[qfield],r[cfield]) for r in subset))
    for q,ct in links:qrels.append({'partition':split,'language':lang,'direction':direction,'query_id':uid(lang,direction,'q',q),'candidate_id':uid(lang,direction,'c',ct),'relevance':1,'basis':'publisher_observed_pair_not_independently_adjudicated'})
 writecsv(out/'queries.csv',queries,['partition','language','direction','query_id','text']);writecsv(out/'candidates.csv',candidates,['partition','language','direction','candidate_id','text']);writecsv(out/'observed_qrels.csv',qrels,['partition','language','direction','query_id','candidate_id','relevance','basis'])
 report={'protocol':'P1_01_v1.1','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'platform':platform.platform(),'input_gate_sha256':sha(d/'gate.json'),'input_artifacts_verified':len(g['artifact_sha256']),'config_sha256':sha(root/'configs/p1_01.json'),'code_sha256':sha(Path(__file__)),'pairs':len(rows),'groups':len(set(groups.values())),'seed':c['seed'],'ratios':c['ratios'],'partition_pairs':dict(collections.Counter(assignment.values())),'leakage_checks':checks,'balance_warnings':balance,'punctuation_collision_review_groups':len(risks),'grouping_policy':'exact plus punctuation fingerprints; text unchanged','pre_grouping_components':len(set(original_groups.values())),'split_structure_status':'PASS','freeze_status':'BLOCKED','training_authorized':False,'benchmark_release_status':'BLOCKED','limitations':['Exact normalized overlap is zero only for the implemented global-English/language-target scope.','Punctuation variants are grouped together, not errors or accepted semantic equivalents. Semantic, document, author and domain leakage remain unverified.','Previously used corpus: new random seed does not create an untouched test set.','Test_candidate must not be described as protected or prospective until exposure inventory and freeze decision.','Publisher links supply observed relevance; absent links do not establish translation nonrelevance.','Licence, linguistic review and extra-field adjudication remain outstanding.','Full within-language split candidate pool is specified; do not substitute easier sampled pools without a separate protocol.']}
 (out/'split_audit_report.json').write_text(json.dumps(report,indent=2))
 hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()}
 (out/'gate.json').write_text(json.dumps({'split_structure_status':'PASS','freeze_status':'BLOCKED','training_authorized':False,'artifact_sha256':hashes,'input_gate_sha256':report['input_gate_sha256'],'config_sha256':report['config_sha256']},indent=2))
 return out,report
if __name__=='__main__':
 out,report=run(Path(__file__).resolve().parents[1]);print(json.dumps(report,indent=2));print(out)

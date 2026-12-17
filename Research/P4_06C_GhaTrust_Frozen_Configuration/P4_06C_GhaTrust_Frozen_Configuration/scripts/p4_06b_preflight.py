#!/usr/bin/env python3
"""P4_06B read-only preparation: NEVER opens candidate test data."""
import argparse,csv,hashlib,json,re,unicodedata
from pathlib import Path
from collections import Counter

EXPECTED={'train':{'rows':18561,'groups':9893,'sha256':'e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5'},'validation':{'rows':2078,'groups':1133,'sha256':'92486c2296becffd973ea9f9caec4f9921410c449b4aad074c4e837335bfae96'}}
LANGS={'Ewe','Fante','Ga','Kusaal','Twi'}
FIELDS=('pair_id','language','english','target','overlap_group_id','partition')
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def norm(s): return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def canon(s):return ' '.join(''.join(ch if unicodedata.category(ch)[0] not in 'PS' else ' ' for ch in norm(s)).split())
def load(path,part):
 if not path.is_file():raise ValueError(f'Missing {part} file: {path}')
 ids=set();groups=set();eng=set();targets=set();eng_punct=set();targets_punct=set();counts=Counter();rows=0
 with path.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f)
  if not set(FIELDS).issubset(reader.fieldnames or []): raise ValueError(f'{part}: required columns absent')
  for r in reader:
   rows+=1
   if any(not (r.get(k) or '').strip() for k in FIELDS):raise ValueError(f'{part}: empty field at row {rows}')
   if r['partition']!=part:raise ValueError(f'{part}: wrong partition at row {rows}')
   if r['language'] not in LANGS:raise ValueError(f'{part}: unknown language {r["language"]}')
   if r['pair_id'] in ids:raise ValueError(f'{part}: duplicate pair_id')
   ids.add(r['pair_id']);groups.add(r['overlap_group_id']);counts[r['language']]+=1
   eng.add(norm(r['english']));targets.add((r['language'],norm(r['target'])))
   eng_punct.add(canon(r['english']));targets_punct.add((r['language'],canon(r['target'])))
 return {'pairs':rows,'groups':len(groups),'languages':dict(sorted(counts.items()))},(ids,groups,eng,targets,eng_punct,targets_punct)
def run(base,out):
 out.mkdir(parents=True,exist_ok=True)
 result={'stage':'P4_06B','scope':'TRAIN_AND_VALIDATION_ONLY','candidate_test_opened':False,'historical_freeze_authorization':'BLOCKED','test_evaluation_authorized':False,'checks':{},'files':{}}
 errors=[];sets={}
 for p in ('train','validation'):
  path=base/(p+'.csv')
  try:
   digest=sha(path);summary,s=load(path,p); sets[p]=s
   expected=EXPECTED[p]
   valid=digest==expected['sha256'] and summary['pairs']==expected['rows'] and summary['groups']==expected['groups']
   result['files'][p]={'sha256':digest,**summary,'matches_expected':valid}
   if not valid:errors.append(p+' differs from original audited split')
  except Exception as exc:errors.append(f'{p}: {exc}')
 if len(sets)==2:
  labels=['pair_ids','overlap_groups','normalized_english','language_scoped_targets','punctuation_english','punctuation_target']
  overlap={label:len(a&b) for label,a,b in zip(labels,sets['train'],sets['validation'])}
  result['checks']['train_validation_intersection']=overlap
  if any(overlap.values()): errors.append('Train/validation overlap found')
 try:
  audit=json.loads((base/'historical_split_audit.json').read_text(encoding='utf-8'))
  result['checks']['historical_audit']={k:audit.get(k) for k in ('split_structure_status','freeze_status','training_authorized','benchmark_release_status')}
  if audit.get('freeze_status')!='BLOCKED':errors.append('Historical gate unexpectedly differs: review required')
 except Exception as exc:errors.append(f'historical split audit: {exc}')
 result['errors']=errors
 result['status']='PREPARED_BLOCKED' if not errors else 'FAILED_PREFLIGHT'
 (out/'P4_06B_PREFLIGHT.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps({'status':result['status'],'train_pairs':result['files'].get('train',{}).get('pairs'),'validation_pairs':result['files'].get('validation',{}).get('pairs'),'test_evaluation_authorized':False,'errors':errors},indent=2))
 return 1 if errors else 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('inputs'));p.add_argument('--output',type=Path,default=Path('outputs/p4_06b_preflight'));a=p.parse_args();raise SystemExit(run(a.inputs,a.output))

"""Batch C stage 1: verify development evidence and screen final-evaluation intake. No retrieval or protected-label evaluation."""
import argparse,csv,hashlib,io,json,os,unicodedata,zipfile
from pathlib import Path

HASHES={'New folder.zip':'371fa44ac2bbadc5ab9a7c69f4fea995f02d52a7cf18ca21e9d4bad9d6571002','outputs/P2_REV_BATCH_A_RESULTS.zip':'88ecb04a02101396131a32a59e845c8e9296556d704ffa67bd9bbd4d1f0eaa57','outputs/P2_REV_BATCH_B_RESULTS.zip':'270b1d864347f7ec08c391464cfc410c9f3b0ef053e9811e87612f726719f5bd','outputs/P2_REV_04B_normalization/NORMALIZATION_STATUS.json':'edcf8239440890527e5a3b4c7b7231faee3a8173f75349fbd5a14681acd62acb','outputs/P2_REV_02B_full/CONFIG.json':'597119e7d1b2ae4d0f8b8b82cc2c5659e6ef1c8fb4292f30d12d4893c4125e19','outputs/P2_REV_02B_full/RUN_STATUS.json':'6c2eedecdd39473a3566a5a55205c24364af903f7f44436a59b2017ee98a1df1'}
TRAIN='e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5'
LANGS={'Ewe','Fante','Ga','Kusaal','Twi'}
FIELDS={'pair_id','language','english','target','overlap_group_id','partition'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def require(x,msg):
 if not x:raise RuntimeError(msg)
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def rows(b):
 r=csv.DictReader(io.StringIO(b.decode('utf-8-sig')));require(FIELDS<=set(r.fieldnames or []),'Missing required columns');a=list(r);require(a and all(all(isinstance(x.get(k),str) and x[k].strip() for k in FIELDS) for x in a),'Empty rows or required fields');require(len({x['pair_id'] for x in a})==len(a),'Duplicate pair identifiers');require(all(x['language'] in LANGS for x in a),'Unexpected language');return a
def keys(a):
 return {'pair_ids':{r['pair_id'] for r in a},'groups':{r['overlap_group_id'] for r in a},'english_exact_normalized':{norm(r['english']) for r in a},'target_exact_normalized':{(r['language'],norm(r['target'])) for r in a},'pairs_exact_normalized':{(r['language'],norm(r['english']),norm(r['target'])) for r in a}}
def overlaps(a,b):
 x,y=keys(a),keys(b);return {k:len(x[k]&y[k]) for k in x}
def grouping_conflicts(a):
 # Global English identity; target identity is language-specific.
 by={}
 for r in a:
  for key in [('en',norm(r['english'])),('local',r['language'],norm(r['target']))]:by.setdefault(key,set()).add(r['overlap_group_id'])
 return sum(len(g)>1 for g in by.values())
def archive(p,status):
 with zipfile.ZipFile(p) as z:
  require(z.testzip() is None,'Archive CRC: '+p.name);d=json.loads(z.read(status));require(all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in d['artifacts'].items()),'Artifact mismatch: '+p.name);return d

def screen(folder,role,dev):
 p=folder/(role+'.csv');m=folder/(role+'_provenance.json')
 if not p.exists() or not m.exists():return {'status':'NOT_SUPPLIED','required':[p.name,m.name]},None
 try:
  a=rows(p.read_bytes());info=json.loads(m.read_text(encoding='utf-8-sig'));fields=['dataset_name','source_description','collection_or_release_date','custodian','selection_rule','license_or_permission','label_access_history','domain_description','group_id_namespace','candidate_pool_rule'];missing=[k for k in fields if not isinstance(info.get(k),str) or not info[k].strip() or info[k].strip().lower() in ('todo','unknown','replace me')];require(not missing,'Missing provenance fields: '+', '.join(missing));require(info.get('sha256')==sha(p),'Dataset SHA256 mismatch');require(all(r['partition']==role for r in a),'Partition must be '+role);oc=overlaps(dev,a);gc=grouping_conflicts(a);counts={l:sum(r['language']==l for r in a) for l in sorted(LANGS)};state='EXACT_SCREEN_FAILED' if any(oc.values()) or gc else 'EXACT_SCREEN_PASSED_REVIEW_REQUIRED';return {'status':state,'sha256':sha(p),'provenance_sha256':sha(m),'pairs':len(a),'groups':len({r['overlap_group_id'] for r in a}),'language_counts':counts,'all_five_languages':all(counts.values()),'development_overlap_counts':oc,'internal_grouping_conflicts':gc,'note':'Exact lexical screening only; no proof of semantic independence, label blindness or lawful reuse.'},a
 except (ValueError,RuntimeError,OSError) as ex:return {'status':'INTAKE_INVALID','reason':str(ex)},None

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--intake',type=Path,default=Path('P2_REV_BATCH_C/intake'));ap.add_argument('--output',type=Path,default=Path('outputs/P2_REV_BATCH_C'));a=ap.parse_args();root=a.root;out=a.output;out.mkdir(parents=True,exist_ok=True)
 for n,h in HASHES.items():require((root/n).is_file() and sha(root/n)==h,'Missing or changed locked input: '+n)
 A=archive(root/'outputs/P2_REV_BATCH_A_RESULTS.zip','BATCH_A_STATUS.json');B=archive(root/'outputs/P2_REV_BATCH_B_RESULTS.zip','BATCH_B_STATUS.json');require(A['scope']=='DEVELOPMENT_BATCH_A_NOT_CONFIRMATORY' and B['scope']=='DEVELOPMENT_BATCH_B_NOT_CONFIRMATORY','Scope mismatch');require(B['config']['batch_a_sha256']==HASHES['outputs/P2_REV_BATCH_A_RESULTS.zip'] and A['config']['prior_sha256']==HASHES['outputs/P2_REV_04B_normalization/NORMALIZATION_STATUS.json'] and A['config']['cache_status_sha256']==B['config']['cache_status_sha256']==HASHES['outputs/P2_REV_02B_full/RUN_STATUS.json'],'Provenance mismatch')
 with zipfile.ZipFile(root/'New folder.zip') as z:
  n=next(n for n in z.namelist() if n.endswith('/inputs/train.csv'));raw=z.read(n);require(hashlib.sha256(raw).hexdigest()==TRAIN,'Training hash');dev=rows(raw)
 require(len(dev)==18561 and len(keys(dev)['groups'])==9893 and all(r['partition']=='train' for r in dev),'Development population')
 weights=[]
 for f in ('0','1','2'):
  w=A['selected_weights'][f]['N1']['FIX_R2'];weights.append([w['alpha'],w['beta'],w['gamma']])
 require(weights==[[.06,.03,0.]]*3,'Unexpected primary weights')
 p,pr=screen(a.intake,'protected',dev);x,xr=screen(a.intake,'external',dev);cross=overlaps(pr,xr) if pr is not None and xr is not None else None
 report={'scope':'BATCH_C_INTAKE_ONLY_NO_EVALUATION','development_evidence':'HASH_VERIFIED','locked_input_sha256':HASHES,'training_pairs':len(dev),'training_groups':9893,'proposed_primary_protocol':{'encoder':'intfloat/multilingual-e5-base','revision':'d128750597153bb5987e10b1c3493a34e5a4502a','normalization':'N1','alpha':.06,'beta':.03,'gamma':0.,'probe_gamma':.01,'weight_basis':'Unanimous three inner-selected N1 R-FIX configurations; proposal for prospective approval, not full-fit optimization.','metric':'equal-task macro Success@1; MRR, Hit@10 secondary','requires_nonzero_probe':True},'protected':p,'external':x,'protected_external_overlap_counts':cross,'outstanding':['Near-duplicate and semantic overlap review','Paper 1/Paper 3 final partition and contribution manifests','Prospective protocol approval and practical-margin justification','Independent external scoring','Protected scoring','Human linguistic assessment','Manuscript and novelty review'],'protected_evaluation':'NOT_RUN','external_evaluation':'NOT_RUN','publication_ready':False}
 tmp=out/'C_INTAKE_STATUS.tmp';tmp.write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf-8');tmp.replace(out/'C_INTAKE_STATUS.json');print('BATCH_C_INTAKE_REPORT:',out/'C_INTAKE_STATUS.json');print('Protected:',p['status'],'External:',x['status']);print('NO EVALUATION PERFORMED')
if __name__=='__main__':main()

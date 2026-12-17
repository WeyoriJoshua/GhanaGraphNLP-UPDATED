"""Verify local retained bytes against the transferred original manifests; no copying data."""
import argparse,csv,hashlib,json
from pathlib import Path
from collections import Counter
D=dict(initial='p1_initial_v3',audit='p1_semantic_audit',geometry='p1_rev01d_geometry',reconstruction='p1_rev02a_reconstruction',structure='p1_rev02b_structure',benchmark='p1_rev02c_benchmark',resources='p1_rev04ab',external_acquisition='p1_rev04c_flores_source',external_audit='p1_rev04c_flores_audit',external='p1_rev04c_flores_eval')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--snapshot',type=Path,default=Path(__file__).resolve().parent/'verified_snapshot');p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.project_root.resolve();s=a.snapshot;status=json.loads((s/'STATUS.json').read_text(encoding='utf-8'));out=a.output;out.mkdir(parents=True,exist_ok=False);rows=[]
 for n,h in status['output_hashes'].items():
  path=s/n
  if not path.is_file() or sha(path)!=h:raise ValueError('Snapshot integrity failure: '+n)
 def check(stage,rel,h):
  p=root/rel;actual=sha(p) if p.is_file() else '';rows.append(dict(stage=stage,path=rel,expected=h,actual=actual,status='MATCH' if h==actual else 'MISSING_LOCAL' if not actual else 'MISMATCH'))
 manifests={k:json.loads((s/'manifests'/f'{k}.json').read_text(encoding='utf-8')) for k in D}
 for k,d in D.items():
  m=manifests[k];name='PREFLIGHT_STATUS.json' if k in ['initial','audit'] else 'STATUS.json';prefix='outputs/'+d+'/'
  check(k,prefix+name,sha(s/'manifests'/f'{k}.json'))
  for n,h in m['output_hashes'].items():check(k,prefix+n.replace('\\','/'),h)
 check('upstream','inputs/train.csv',manifests['benchmark']['training_sha256']);check('upstream','outputs/p1_semantic_embeddings/semantic_embeddings.npz',manifests['reconstruction']['embedding_sha256']);check('upstream','outputs/p1_semantic_embeddings/semantic_manifest.json',manifests['external_audit']['embedding_manifest_sha256'])
 with (out/'local_artifact_verification.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=['stage','path','expected','actual','status']);w.writeheader();w.writerows(rows)
 counts=dict(Counter(x['status'] for x in rows));result=dict(stage='LOCAL_HASH_MISMATCH' if counts.get('MISMATCH') else 'LOCAL_INCOMPLETE' if counts.get('MISSING_LOCAL') else 'LOCAL_HASH_CHECKS_PASSED',publication_ready=False,counts=counts,scope='Byte integrity only, not score regeneration or semantic clearance',snapshot_status_sha256=sha(s/'STATUS.json'),output_sha256=sha(out/'local_artifact_verification.csv'));(out/'STATUS.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));return 2 if counts.get('MISMATCH') else 1 if counts.get('MISSING_LOCAL') else 0
if __name__=='__main__':raise SystemExit(main())

"""Metadata-preserving evidence collection; never reads candidate test or corpora."""
import argparse,csv,json,hashlib,zipfile,datetime
from pathlib import Path

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--targets',default='inputs/PRE_SPLIT_EVIDENCE_TARGETS.csv');ap.add_argument('--output',default='outputs');args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 with open(args.targets,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 audit=[];found=[]
 output_zip=out/'P4_06G3_PRE_SPLIT_RECORDS.zip'
 with zipfile.ZipFile(output_zip,'w',zipfile.ZIP_DEFLATED) as z:
  for i,r in enumerate(rows,1):
   path=Path(r['path']); entry={'id':i,'original_path':str(path),'category':r['category'],'expected_sha256':r['sha256'],'status':'MISSING','archive_name':''}
   # Strict allowlist from prefiltered manifest: only text/json/py/md, maximum 2MB, never split contents or datasets
   valid_ext=path.suffix.lower() in ('.json','.py','.md','.txt')
   forbidden=any(x in path.name.lower() for x in ['test_candidate.csv','train.csv','validation.csv','split_manifest.csv'])
   if not valid_ext or forbidden:entry['status']='EXCLUDED_BY_POLICY'
   elif not path.is_file():pass
   elif path.stat().st_size>2_000_000:entry['status']='TOO_LARGE'
   else:
    try:
     actual=sha256(path);entry['actual_sha256']=actual
     if actual!=r['sha256']:entry['status']='HASH_MISMATCH'
     else:
      arc=f'{i:03d}_{path.name}';z.write(path,arc);entry['archive_name']=arc;entry['status']='VERIFIED_COLLECTED';found.append(arc)
    except OSError as e:entry['status']='UNREADABLE';entry['detail']=str(e)
   audit.append(entry)
  z.writestr('COLLECTION_REPORT.json',json.dumps({'status':'PRE_SPLIT_COLLECTION_NOT_TEST_AUTHORIZATION','collected':len(found),'total':len(rows),'test_candidate_opened':False,'records':audit},indent=2))
 with (out/'P4_06G3_COLLECTION_REPORT.json').open('w',encoding='utf-8') as f:json.dump({'status':'PRE_SPLIT_COLLECTION_NOT_TEST_AUTHORIZATION','collected':len(found),'total':len(rows),'test_candidate_opened':False,'records':audit},f,indent=2)
 print(json.dumps({'status':'PRE_SPLIT_COLLECTION_NOT_TEST_AUTHORIZATION','targets':len(rows),'collected':len(found),'not_collected':len(rows)-len(found),'test_candidate_opened':False,'output_zip':str(output_zip)},indent=2))
if __name__=='__main__':main()

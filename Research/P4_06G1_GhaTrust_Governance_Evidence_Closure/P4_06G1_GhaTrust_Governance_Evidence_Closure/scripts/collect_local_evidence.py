import argparse,csv,hashlib,os
from pathlib import Path
EXCLUDED_DIRS={'.venv','venv','site-packages','.git','node_modules','__pycache__'}
INCLUDE_EXT={'.json','.md','.txt','.log','.yaml','.yml','.ps1','.py','.csv'}
TOKENS=('audit','manifest','source','license','licence','provenance','run_status','exposure','split','gate','readme','metadata','consent','agreement','permission')
EXCLUDED_NAMES=('test_candidate.csv','test.csv','validation.csv','train.csv','split_manifest.csv','prepared_pairs.csv')
def hashfile(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--phd-root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 root=Path(a.phd_root);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 if not root.is_dir():raise SystemExit('Root folder does not exist: '+str(root))
 found=[];skipped=0
 for folder,dirs,files in os.walk(root):
  dirs[:]=[d for d in dirs if d.lower() not in EXCLUDED_DIRS]
  for filename in files:
   path=Path(folder)/filename; name=filename.lower()
   if name in EXCLUDED_NAMES or 'test_candidate' in name or path.suffix.lower() not in INCLUDE_EXT: continue
   if not any(t in name for t in TOKENS):continue
   try:
    stat=path.stat()
    if stat.st_size>5*1024*1024:skipped+=1;continue
    found.append([str(path),stat.st_size,stat.st_mtime_ns,hashfile(path)])
   except (OSError,PermissionError):skipped+=1
 with out.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['path','bytes','mtime_ns','sha256']);w.writerows(found)
 print(f'Metadata inventory rows: {len(found)}; skipped unreadable/large: {skipped}; saved: {out}')
 print('No dataset content was read. File names and metadata alone do not establish historical runtime access.')
if __name__=='__main__':main()

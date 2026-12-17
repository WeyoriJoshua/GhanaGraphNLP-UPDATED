"""P2_REV_02B local readiness. No network access or retrieval scoring."""
import argparse, hashlib, json, os, platform, shutil, sys, zipfile, math, re
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--output',type=Path,required=True);p.add_argument('--cache-output',type=Path,default=Path('outputs/P2_REV_02B_full'));p.add_argument('--revision');a=p.parse_args()
    sys.path.insert(0,str(a.engine.resolve()));import score_engine as e
    df=e.load_data(a.archive); tasks=[]; cells=0; queries=0; outer=0; chunks=0
    for f,k,tr,ev in e.split_iter(df):
        e.check_split(tr,ev)
        for lang in sorted(df.language.unique()):
            for d in e.DIRECTIONS:
                qs,cs,_,_=e.inventory(ev[ev.language==lang],d);n,m=len(qs),len(cs);cells+=n*m;queries+=n;outer+=n if k==-1 else 0;chunks+=math.ceil(n/48)
                tasks.append({'outer_fold':f,'inner_fold':k,'language':lang,'direction':d,'queries':n,'candidates':m,'cells':n*m})
    # Nine single float32 arrays + five independent rewire arrays.
    raw_bytes=cells*14*4; parent=a.cache_output.resolve()
    while not parent.exists():parent=parent.parent
    free=shutil.disk_usage(parent).free; recommended=math.ceil(raw_bytes*1.25)+2*1024**3
    pkgs={}
    for n in ['numpy','pandas','scipy','scikit-learn','torch','sentence-transformers','transformers','huggingface-hub','tokenizers','safetensors']:
        try:pkgs[n]=version(n)
        except PackageNotFoundError:pkgs[n]=None
    errors=[];gpu={};snapshots=[];ref_main=None;selected=None
    try:
        import torch
        gpu={'torch_cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'devices':[{'name':torch.cuda.get_device_name(i),'memory_bytes':torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]}
    except Exception as ex: errors.append('torch: '+str(ex))
    try:
        from huggingface_hub import scan_cache_dir
        from sentence_transformers import SentenceTransformer
        cache=scan_cache_dir()
        for repo in cache.repos:
            if repo.repo_id=='intfloat/multilingual-e5-base' and repo.repo_type=='model':
                for r in sorted(repo.revisions,key=lambda x:x.commit_hash):
                    files={str(x.file_name) for x in r.files};snapshots.append({'revision':r.commit_hash,'refs':sorted(r.refs),'snapshot_path':str(r.snapshot_path),'size_bytes':r.size_on_disk,'file_count':len(files)})
                    if 'main' in r.refs:ref_main=r.commit_hash
        candidates=[s for s in snapshots if s['revision']==a.revision] if a.revision else snapshots
        if len(candidates)==1:
            selected=dict(candidates[0]);path=Path(selected['snapshot_path']);manifest={str(f.relative_to(path)).replace('\\','/'):sha(f) for f in sorted(path.rglob('*')) if f.is_file()};selected['file_sha256']=manifest
            # Load from the local snapshot, never fetch a missing file.
            model=SentenceTransformer(str(path),device='cpu',trust_remote_code=False,local_files_only=True)
            import numpy as np
            emb=model.encode(['query: verification','passage: verification'],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
            selected['cpu_probe']={'shape':list(emb.shape),'finite':bool(np.isfinite(emb).all()),'unit_norm':bool(np.allclose(np.linalg.norm(emb,axis=1),1,atol=1e-5))}
    except Exception as ex:errors.append('model/cache: '+str(ex))
    checks={'archive_and_training_identity':True,'all_nine_partition_checks':True,'full_task_inventory':len(tasks)==90 and outer==37080,'disk_budget':free>=recommended,'dependencies_present':all(v is not None for v in pkgs.values()),'cuda_available':gpu.get('cuda_available',False),'single_selected_snapshot':selected is not None,'local_model_probe':bool(selected and selected.get('cpu_probe',{}).get('finite') and selected.get('cpu_probe',{}).get('unit_norm'))}
    report={'scope':'READINESS_ONLY_NO_RETRIEVAL_EXPERIMENT','archive_sha256':e.ARCHIVE,'train_sha256':e.TRAIN,'engine_sha256':sha(a.engine/'score_engine.py'),'python':sys.version,'platform':platform.platform(),'packages':pkgs,'gpu':gpu,'snapshots':snapshots,'cache_main_ref':ref_main,'selected_snapshot':selected,'historical_checkpoint_revision':'UNKNOWN; current cached commit does not prove historical identity','storage':{'candidate_cells':cells,'all_query_rows':queries,'outer_query_rows':outer,'chunks':chunks,'raw_float32_bytes':raw_bytes,'recommended_free_bytes':recommended,'free_bytes':free,'disk_path':str(parent),'note':'Uncompressed score-array payload plus 25% and 2 GiB headroom; excludes model download; actual compressed size and peak RAM may differ.'},'tasks':tasks,'checks':checks,'errors':errors,'ready_for_review':all(checks.values())}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({k:report[k] for k in ['checks','storage','snapshots','errors','ready_for_review']},indent=2))
if __name__=='__main__':main()

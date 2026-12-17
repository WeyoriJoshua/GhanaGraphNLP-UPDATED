"""Read-only cache integrity and shape/semantic QA; does not reproduce scores."""
import argparse,json,re,hashlib
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def main():
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.cache
    c=read(root/'CONFIG.json');s=read(root/'RUN_STATUS.json');check(s['config_sha256']==sha(root/'CONFIG.json'),'Config hash mismatch')
    expected={f'outer{f}_{role}_{lang}_{d}' for f in range(3) for role in ['inner0','inner1','eval'] for lang in ['Ewe','Fante','Ga','Kusaal','Twi'] for d in ['en_to_local','local_to_en']}
    check(set(s['tasks_detail'])==expected,'Missing or extra task');checks={'config_hash':True,'task_inventory':True}; n=0; queries=0; outer=0; raw_err=0.; norm_err=0.; top1=0; nonzero=0; rawtop=0; nrew=0
    for task,r in s['tasks_detail'].items():
        folder=root/task;receipt=folder/'COMPLETE.json';check(sha(receipt)==r['receipt_sha256'],'Receipt hash: '+task);d=read(receipt)
        inv=folder/'inventory.json';check(sha(inv)==d['inventory_sha256'],'Inventory hash: '+task);i=read(inv);q=len(i['query_sha256']);m=len(i['candidate_sha256'])
        check(q==d['queries']==r['queries'] and m==d['candidates']==r['candidates'],'Inventory sizes');check(len(set(i['query_sha256']))==q and len(set(i['candidate_sha256']))==m,'Duplicate identifiers');check(len(i['positive_indices'])==len(i['group_ids'])==q,'Relevance length');check(all(x and sorted(set(x))==x and all(0<=k<m for k in x) for x in i['positive_indices']),'Invalid positives')
        check(set(x.name for x in folder.glob('*.npz'))==set(d['chunks']),'Chunk inventory mismatch');end=0
        for name,h in sorted(d['chunks'].items()):
            match=re.fullmatch(r'chunk_(\d+)_(\d+)\.npz',name);check(match is not None,'Invalid chunk name');lo,hi=map(int,match.groups());check(lo==end and lo<hi<=q,'Chunk coverage');end=hi;path=folder/name;check(sha(path)==h,'Chunk hash: '+str(path));n+=1
            with np.load(path,allow_pickle=False) as z:
                check(set(z.files)=={'E','G','F','C','D','Wdiff','RW','P','G_raw','F_raw'},'Score keys');arr={k:z[k] for k in z.files}
                for k,v in arr.items():
                    shape=(c['rewires'],hi-lo,m) if k=='RW' else (hi-lo,m);check(v.shape==shape and v.dtype==np.float32 and np.isfinite(v).all(),'Invalid score '+k)
                    if k not in ('E','G_raw','F_raw'):check(v.min()>=-1e-6 and v.max()<=1+1e-6,'Normalized range')
                check(np.array_equal(np.sort(arr['P'],axis=1),np.sort(arr['G'],axis=1)),'Permutation invariant');e=float(np.max(np.abs(arr['G_raw']-arr['F_raw'])));check(e<=1e-7,'Flattening raw tolerance');raw_err=max(raw_err,e);norm_err=max(norm_err,float(np.max(np.abs(arr['G']-arr['F']))));top1+=int(np.sum((arr['E']+.01*arr['G']).argmax(1)!=(arr['E']+.01*arr['F']).argmax(1)));rawtop+=int(np.sum(arr['G_raw'].argmax(1)!=arr['F_raw'].argmax(1)));nonzero+=int(np.count_nonzero(arr['G_raw']))
        check(end==q,'Incomplete query coverage');queries+=q;outer+=q if '_eval_' in task else 0;check(len(d['rewires'])==c['rewires'] and all(x['degrees_preserved'] and 0<=x['edge_fraction_changed']<=1 for x in d['rewires']),'Rewire receipts');nrew+=len(d['rewires'])
    check(raw_err==s['max_flat_raw_error'] and norm_err==s['max_flat_normalized_error'] and top1==s['flat_fused_top1_disagreements'],'Summary mismatch')
    checks.update({'receipt_and_inventory_hashes':True,'candidate_and_relevance_schema':True,'chunk_hashes_and_coverage':True,'score_shapes_dtype_finiteness':True,'normalized_score_ranges':True,'permutation_invariant':True,'raw_flattening_tolerance':True,'rewire_receipts':True,'summary_reconciliation':True})
    out={'scope':c['scope'],'checks':checks,'passed':sum(checks.values()),'total':len(checks),'tasks':len(expected),'chunks':n,'all_query_rows':queries,'outer_query_rows':outer,'raw_max_abs_error':raw_err,'normalized_max_abs_error':norm_err,'raw_top1_disagreements':rawtop,'fixed_example_fused_top1_disagreements':top1,'nonzero_graph_scores':nonzero,'rewire_receipts':nrew,'run_status_sha256':sha(root/'RUN_STATUS.json'),'note':'Independent saved-score integrity and numerical QA; not full E5 reproduction or validation of all graph null properties.'};a.output.write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

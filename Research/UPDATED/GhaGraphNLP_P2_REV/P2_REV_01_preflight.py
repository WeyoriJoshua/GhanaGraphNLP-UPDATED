"""Read-only provenance/partition preflight for the Paper 2 master protocol.
No pretrained-model execution, protected data access or graph utility estimation.
Usage: python P2_REV_01_preflight.py 'New folder.zip' --output P2_REV_01_preflight.json
"""
import argparse, csv, hashlib, io, json, unicodedata, zipfile
from collections import defaultdict, Counter
from pathlib import Path

def sha(data): return hashlib.sha256(data).hexdigest()
def fold(g,n,salt): return int(sha(f'GhaGraphP2E5:{salt}:{g}'.encode())[:12],16)%n
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def main():
    p=argparse.ArgumentParser(); p.add_argument('archive'); p.add_argument('--output',default='P2_REV_01_preflight.json'); a=p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        names=z.namelist(); root=next(n.rsplit('/scripts/',1)[0] for n in names if n.endswith('/run_p2_matched.py'))
        source_names=[n for n in names if n.endswith('.py') and ('/scripts/' in n or n.endswith('p2_02_reranking.py'))]
        sources={n:sha(z.read(n)) for n in source_names}
        train=z.read(root+'/inputs/train.csv'); rows=list(csv.DictReader(io.StringIO(train.decode('utf-8-sig'))))
        expected='e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5'
        splits=[]
        for i in range(3):
            tr=[r for r in rows if fold(r['overlap_group_id'],3,'outer')!=i]; ev=[r for r in rows if fold(r['overlap_group_id'],3,'outer')==i]
            for role,k,fit,val in [('outer',None,tr,ev)]+[('inner',k,[r for r in tr if fold(r['overlap_group_id'],2,f'inner-{i}')!=k],[r for r in tr if fold(r['overlap_group_id'],2,f'inner-{i}')==k]) for k in range(2)]:
                g=lambda rr:{r['overlap_group_id'] for r in rr}
                key=lambda r:(r['language'],r['english'],r['target'])
                en=lambda rr:{r['english'] for r in rr}
                target=lambda rr:{(r['language'],r['target']) for r in rr}
                splits.append({'outer_fold':i,'role':role,'inner_fold':k,'fit_pairs':len(fit),'eval_pairs':len(val),'fit_groups':len(g(fit)),'eval_groups':len(g(val)),'group_overlap':len(g(fit)&g(val)),'exact_edge_overlap':len({key(r) for r in fit}&{key(r) for r in val}),'exact_english_overlap':len(en(fit)&en(val)),'exact_target_within_language_overlap':len(target(fit)&target(val)),'fit_languages':dict(Counter(r['language'] for r in fit)),'eval_languages':dict(Counter(r['language'] for r in val))})
        collisions={}
        for side in ['english','target']:
            m=defaultdict(set)
            for r in rows:
                k=norm(r[side]) if side=='english' else (r['language'],norm(r[side]))
                m[k].add(r['overlap_group_id'])
            multi=[g for g in m.values() if len(g)>1]
            collisions[side]={'normalized_keys_crossing_groups':len(multi),'distinct_groups_involved':len(set().union(*multi)) if multi else 0,'outer_cross_fold_keys':sum(len({fold(x,3,'outer') for x in g})>1 for g in multi)}
        data=root+'/outputs/p2_matched_full_e5/'
        header=next(csv.reader(io.StringIO(z.read(data+'query_metrics.csv').decode('utf-8-sig'))))
        status=json.loads(z.read(data+'RUN_STATUS.json'))
        checks={'input_hash_matches':sha(train)==expected,'all_train_partition':all(r['partition']=='train' for r in rows),'pair_ids_unique':len({r['pair_id'] for r in rows})==len(rows),'all_nine_group_disjoint':len(splits)==9 and all(s['group_overlap']==0 for s in splits),'all_nine_exact_edge_disjoint':all(s['exact_edge_overlap']==0 for s in splits),'all_nine_exact_surface_disjoint':all(s['exact_english_overlap']==0 and s['exact_target_within_language_overlap']==0 for s in splits)}
        result={'scope':'Read-only archival provenance and split preflight; normalized collision counts are diagnostics, not evidence of semantic equivalence. No new performance experiment.','archive_sha256':sha(Path(a.archive).read_bytes()),'train_sha256':sha(train),'source_sha256':sources,'checks':checks,'splits':splits,'normalization_diagnostics':collisions,'normalization_rule':'NFC, Unicode casefold, whitespace collapse; no accent stripping','query_metrics_columns':header,'archived_run_config':status.get('config',{}),'pending':['Paper 1 final manifests and Paper 3 definitive scope','Protected independent data and human relevance','Encoder exact revision and environment lock','Semantic duplicate audit','Candidate-level score materialization and fresh scoring']}
    result['passed']=sum(checks.values());result['total']=len(checks)
    Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({'passed':result['passed'],'total':result['total'],'normalized_overlap':collisions,'query_metrics_columns':len(header)},indent=2))
    if not all(checks.values()): raise SystemExit(1)
if __name__=='__main__':main()

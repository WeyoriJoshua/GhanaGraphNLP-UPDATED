"""Evaluate complete validation score CSV against generated candidate/qrel manifests."""
import argparse, collections, sys
from pathlib import Path
from core import *
def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifests',required=True); p.add_argument('--scores',required=True); p.add_argument('--output',required=True); p.add_argument('--allow-blocked-diagnostic',action='store_true'); a=p.parse_args(); base=Path(a.manifests); out=Path(a.output)
    status=json.loads((base/'PREFLIGHT_STATUS.json').read_text());
    if status['execution']!='COMPLETED' or (status['data_gate']!='PASS_BOUNDED' and not a.allow_blocked_diagnostic): raise ValueError('Audit not passed; use explicit diagnostic override only for non-publication exploration')
    for name in ('validation_queries.csv','validation_candidates.csv','validation_qrels.csv','validation_provenance.csv'):
        if sha(base/name)!=status['output_hashes'][name]: raise ValueError('Manifest hash mismatch')
    qs={r['query_id']:r['task'] for r in read_csv(base/'validation_queries.csv')}; cs=collections.defaultdict(set); rel=collections.defaultdict(dict)
    for r in read_csv(base/'validation_candidates.csv'): cs[r['task']].add(r['candidate_id'])
    for r in read_csv(base/'validation_qrels.csv'): rel[r['query_id']][r['candidate_id']]=int(r['relevance'])
    # stream by contiguous method/query blocks; repeated keys rejected
    result=[]; seen=set(); current=None; scores={}; methods=set()
    def flush():
        if current is None:return
        m,q=current
        if current in seen or q not in qs or set(scores)!=cs[qs[q]]: raise ValueError('Duplicate block, unknown query or incomplete/extra candidates')
        seen.add(current);methods.add(m);result.append(dict(method=m,task=qs[q],query_id=q,**metrics(scores,rel[q])))
    with open(a.scores,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['method'],r['query_id']); c=r['candidate_id']; value=float(r['score'])
            if key!=current: flush();current=key;scores={}
            if not key[0] or c in scores: raise ValueError('Missing method or duplicate candidate score')
            scores[c]=value
    flush()
    if not methods or seen!={(m,q) for m in methods for q in qs}:raise ValueError('Missing method/query blocks')
    out.mkdir(parents=True,exist_ok=True);write_csv(out/'query_metrics.csv',result,list(result[0])); fields=['success_at_1','success_at_5','success_at_10','recall_at_10','reciprocal_rank','ndcg_at_10','tie_adjusted_success_at_1']; buckets=collections.defaultdict(list)
    for r in result:buckets[r['method'],r['task']].append(r)
    task=[dict(method=m,task=t,queries=len(v),**{k:sum(r[k] for r in v)/len(v) for k in fields}) for (m,t),v in sorted(buckets.items())];write_csv(out/'task_metrics.csv',task,list(task[0]));macro=[]
    for m in sorted(methods):
        v=[r for r in task if r['method']==m];macro.append(dict(method=m,tasks=len(v),**{k:sum(r[k] for r in v)/len(v) for k in fields}))
    write_csv(out/'macro_metrics.csv',macro,list(macro[0]));dump(out/'evaluation_status.json',{'synthetic':status['synthetic'],'diagnostic_override':a.allow_blocked_diagnostic,'publication_ready':False,'score_sha256':sha(a.scores),'manifest_signature':status['signature'],'metrics_scale':'fraction','note':'Score provenance and training-only fitting not verified by evaluator.'})
if __name__=='__main__':main()

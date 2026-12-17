"""Common validation-only evaluator; reuse P1_REV02A matrices and add frozen comparators."""
import argparse, gc, json, time, platform
from pathlib import Path
from collections import defaultdict
import numpy as np
from core import sha, read_csv, write_csv, dump, load_pairs, metrics, LANGS

FIELDS = ['success_at_1','success_at_5','success_at_10','recall_at_10','reciprocal_rank','ndcg_at_10','tie_adjusted_success_at_1']
MODELS = {'labse': ('sentence-transformers/LaBSE','836121a0533e5664b21c7aacc5d22951f2b8b25b',256), 'minilm': ('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','e8f8c211226b894fcb81acc59f3b34ba3efd5f42',128)}
OLD = {'count_path','binary_path','count_idf_graph','binary_idf_graph','flattened_binary_idf','aggregate_table','direct_binary_idf','lexical_em','e5_reused_cosine','e5_csls'}

def verify_files(root, manifest, required=None):
    expected=manifest['output_hashes']
    for name in (required if required is not None else expected):
        if name not in expected or sha(root/name.replace('\\','/'))!=expected[name]: raise ValueError('Checksum mismatch '+name)

def char_model(train_texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    # Prespecified reconstruction, not asserted to be an exact historical implementation.
    return TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False,max_features=200000,dtype=np.float32,norm='l2',use_idf=True,smooth_idf=True,sublinear_tf=False).fit(sorted(set(train_texts)))

def token_score(q,c):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    # No fitted corpus statistics: full union of query and candidate whitespace tokens.
    v=CountVectorizer(analyzer=str.split,lowercase=False,dtype=np.float64)
    try: x=v.fit_transform(q+c)
    except ValueError as e:
        if 'empty vocabulary' in str(e): return np.zeros((len(q),len(c)))
        raise
    x=normalize(x,norm='l2'); return (x[:len(q)]@x[len(q):].T).toarray()

def evaluate(mats,qids,cids,rel,task):
    rows=[]
    for name,A in sorted(mats.items()):
        if A.shape!=(len(qids),len(cids)) or not np.isfinite(A).all(): raise ValueError('Invalid scores '+task+' '+name)
        for i,q in enumerate(qids): rows.append(dict(method=name,task=task,query_id=q,**metrics(dict(zip(cids,A[i])),rel[q])))
    return rows

def aggregate(rows):
    bins=defaultdict(list)
    for r in rows: bins[r['method'],r['task']].append(r)
    tasks=[dict(method=m,task=t,queries=len(v),**{k:float(np.mean([r[k] for r in v])) for k in FIELDS}) for (m,t),v in sorted(bins.items())]
    macro=[]
    for m in sorted({r['method'] for r in tasks}):
        v=[r for r in tasks if r['method']==m]
        macro.append(dict(method=m,tasks=len(v),**{k:float(np.mean([r[k] for r in v])) for k in FIELDS}))
    return tasks,macro

def self_test():
    model=char_model(['abc cat','abc dog','xyz cat']); A=(model.transform(['abc cat'])@model.transform(['abc cat','xyz cat']).T).toarray(); assert A[0,0]>A[0,1]
    B=token_score(['a b','unseen'],['a b','c']); assert np.allclose(B,[[1,0],[0,0]])
    rows=evaluate({'x':np.array([[1.,1.,0.]])},['q'],['a','b','c'],{'q':{'b':1}},'task'); assert rows[0]['success_at_1']==0 and rows[0]['tie_adjusted_success_at_1']==.5
    t,m=aggregate(rows); assert m[0]['reciprocal_rank']==.5
    print('SELF_TEST_PASSED')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--train',default='inputs/train.csv'); p.add_argument('--audit',default='outputs/p1_semantic_audit'); p.add_argument('--reconstruction',default='outputs/p1_rev02a_reconstruction'); p.add_argument('--structure',default='outputs/p1_rev02b_structure'); p.add_argument('--output',default='outputs/p1_rev02c_benchmark'); p.add_argument('--device',choices=['cuda','cpu'],default='cuda'); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--offline',action='store_true'); p.add_argument('--allow-blocked-diagnostic',action='store_true'); a=p.parse_args()
    if a.self_test: return self_test()
    if not a.allow_blocked_diagnostic: raise ValueError('Explicit diagnostic acknowledgement required')
    base,prev,struct,out=map(Path,[a.audit,a.reconstruction,a.structure,a.output]); s=json.loads((base/'PREFLIGHT_STATUS.json').read_text(encoding='utf-8-sig')); r=json.loads((prev/'STATUS.json').read_text(encoding='utf-8-sig')); b=json.loads((struct/'STATUS.json').read_text(encoding='utf-8-sig'))
    if s['execution']!='COMPLETED' or s['synthetic'] or r['execution']!='COMPLETED' or b['execution']!='COMPLETED_DIAGNOSTIC_ONLY' or r['candidate_test_scored'] or b['candidate_test_scored'] or r['audit_signature']!=s['signature'] or b['audit_signature']!=s['signature'] or b['reconstruction_status_sha256']!=sha(prev/'STATUS.json'): raise ValueError('Incompatible upstream runs')
    if sha(a.train)!=r['training_sha256'] or sha(a.train)!=b['training_sha256'] or sha(Path(__file__).parent/'core.py')!=r['core_sha256']: raise ValueError('Training or evaluator mismatch')
    if out.exists(): raise FileExistsError('Use a fresh output directory')
    verify_files(base,s,['validation_queries.csv','validation_candidates.csv','validation_qrels.csv','validation_provenance.csv','proposed_groups.csv']); verify_files(prev,r); verify_files(struct,b)
    train,err=load_pairs([{'path':a.train,'partition':'train'}],{'pair_id':'pair_id','language':'language','english':'english','local':'target','group_id':'overlap_group_id'})
    if err or len(train)!=18561: raise ValueError('Invalid training')
    Q=read_csv(base/'validation_queries.csv'); C=read_csv(base/'validation_candidates.csv'); rel=defaultdict(dict)
    for x in read_csv(base/'validation_qrels.csv'): rel[x['query_id']][x['candidate_id']]=int(x['relevance'])
    if len(Q)!=4155 or len(C)!=4155: raise ValueError('Unexpected validation size')
    # Group mapping for later paired inference. Do not split shared global groups by task.
    groups={x['pair_id']:x for x in read_csv(base/'proposed_groups.csv')}; byq=defaultdict(set)
    for x in read_csv(base/'validation_provenance.csv'):
        g=groups[x['pair_id']]
        if g['partition']!='validation': raise ValueError('Non-validation provenance')
        byq[x['task'],x['query_id']].add(g['proposed_group_id'])
    if set(byq)!={(x['task'],x['query_id']) for x in Q} or any(len(v)!=1 for v in byq.values()): raise ValueError('Ambiguous query grouping')
    # Pinned frozen models; no candidate-test text passed to any encoder here.
    import torch, sklearn, scipy, sentence_transformers
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    out.mkdir(parents=True); (out/'scores').mkdir(); (out/'embeddings').mkdir()
    texts=sorted({x['text'] for x in Q+C}); ix={t:i for i,t in enumerate(texts)}; enc={}; info={}
    for name,(repo,rev,maxlen) in MODELS.items():
        start=time.perf_counter(); snapshot=Path(snapshot_download(repo_id=repo,revision=rev,local_files_only=a.offline))
        if snapshot.name!=rev: raise ValueError('Unexpected checkpoint revision path '+str(snapshot))
        model=SentenceTransformer(str(snapshot),device=a.device,local_files_only=True,trust_remote_code=False); model.max_seq_length=maxlen; model.eval(); model.requires_grad_(False)
        if a.device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        encode_start=time.perf_counter()
        with torch.inference_mode(): E=model.encode(texts,batch_size=a.batch_size,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True)
        if a.device=='cuda': torch.cuda.synchronize()
        seconds=time.perf_counter()-encode_start; peak=int(torch.cuda.max_memory_allocated()) if a.device=='cuda' else None
        if E.shape[0]!=len(texts) or not np.isfinite(E).all() or not np.allclose(np.linalg.norm(E,axis=1),1,atol=1e-4): raise ValueError('Invalid embeddings '+name)
        enc[name]=E.astype(np.float64); np.savez_compressed(out/'embeddings'/f'{name}.npz',texts=np.asarray(texts),embeddings=E)
        info[name]=dict(repo=repo,revision=rev,max_seq_length=maxlen,prefix='',dimension=E.shape[1],texts=len(texts),batch_size=a.batch_size,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),encoding_seconds=seconds,peak_cuda_allocated_bytes=peak,total_load_encode_seconds=time.perf_counter()-start,checkpoint_files={str(f.relative_to(snapshot)):sha(f) for f in sorted(snapshot.rglob('*')) if f.is_file()})
        del model,E; gc.collect()
        if a.device=='cuda': torch.cuda.empty_cache()
        dump(out/'encoder_manifest.json',info)
    start=time.perf_counter(); trtexts=sorted({x[k] for x in train for k in ['english','local']}); tfidf=char_model(trtexts); tfidf_seconds=time.perf_counter()-start
    # Verify every old exported query metric under the shared evaluator, not just macro scores.
    oldrows=read_csv(prev/'query_metrics.csv'); oldmap={(x['method'],x['task'],x['query_id']):x for x in oldrows}
    if len(oldmap)!=41550 or len(oldrows)!=41550: raise ValueError('Invalid previous query keys')
    rows=[]; checks=[]; observed=set()
    for lang in LANGS:
        for direction in ['en_to_local','local_to_en']:
            task=lang+'_'+direction; start=time.perf_counter(); print('TASK',task,flush=True)
            qs=sorted([x for x in Q if x['task']==task],key=lambda x:x['query_id']); cs=sorted([x for x in C if x['task']==task],key=lambda x:x['candidate_id']); qids=[x['query_id'] for x in qs]; cids=[x['candidate_id'] for x in cs]; qt=[x['text'] for x in qs]; ct=[x['text'] for x in cs]
            with np.load(prev/'scores'/f'{task}.npz',allow_pickle=False) as z:
                if z['query_ids'].tolist()!=qids or z['candidate_ids'].tolist()!=cids or set(z.files)-{'query_ids','candidate_ids'}!=OLD: raise ValueError('Prior score schema/order mismatch '+task)
                mats={m:z[m] for m in OLD}
            for m,E in enc.items(): mats[m]=E[[ix[x] for x in qt]]@E[[ix[x] for x in ct]].T
            mats['char_tfidf']=(tfidf.transform(qt)@tfidf.transform(ct).T).toarray(); mats['shared_token_cosine']=token_score(qt,ct)
            rr=evaluate(mats,qids,cids,rel,task); maxerr=0.; n=0
            for x in rr:
                if x['method'] in OLD:
                    key=(x['method'],task,x['query_id']); prior=oldmap[key]; observed.add(key); n+=1
                    maxerr=max(maxerr,max(abs(float(x[k])-float(prior[k])) for k in FIELDS))
                    if any(str(x[k])!=prior[k] for k in ['predicted_top1_id','first_relevant_rank','candidate_count','tie_count']): raise ValueError('Prior ranking mismatch '+str(key))
                x['group_id']=next(iter(byq[task,x['query_id']]))
            if maxerr>1e-12: raise ValueError('Prior metric mismatch '+task)
            rows.extend(rr); checks.append(dict(task=task,verified_prior_queries=n,max_metric_error=maxerr,seconds=time.perf_counter()-start)); np.savez_compressed(out/'scores'/f'{task}.npz',query_ids=np.asarray(qids),candidate_ids=np.asarray(cids),**mats)
            write_csv(out/'query_metrics.csv',rows,list(rows[0])); write_csv(out/'reuse_checks.csv',checks,list(checks[0]))
    if observed!=set(oldmap) or len(rows)!=58170: raise ValueError('Incomplete evaluation coverage')
    tasks,macro=aggregate(rows); write_csv(out/'task_metrics.csv',tasks,list(tasks[0])); write_csv(out/'macro_metrics.csv',macro,list(macro[0]))
    dump(out/'STATUS.json',dict(execution='COMPLETED_DIAGNOSTIC_ONLY',publication_ready=False,data_gate=s['data_gate'],candidate_test_scored=False,audit_signature=s['signature'],training_sha256=sha(a.train),reconstruction_status_sha256=sha(prev/'STATUS.json'),structure_status_sha256=sha(struct/'STATUS.json'),script_sha256=sha(__file__),core_sha256=sha(Path(__file__).parent/'core.py'),device=a.device,gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,sentence_transformers=sentence_transformers.__version__,methods=len(macro),queries=len(Q),query_groups=len({next(iter(v)) for v in byq.values()}),char_tfidf=dict(analyzer='char',ngram_range=[3,5],lowercase=False,max_features=200000,dtype='float32',norm='l2',smooth_idf=True,sublinear_tf=False,training_unique_texts=len(trtexts),features=len(tfidf.vocabulary_),fit_seconds=tfidf_seconds),output_hashes={str(f.relative_to(out)).replace('\\','/'):sha(f) for f in sorted(out.rglob('*')) if f.is_file()})); print('COMPLETED_DIAGNOSTIC_ONLY',flush=True)
if __name__=='__main__': main()

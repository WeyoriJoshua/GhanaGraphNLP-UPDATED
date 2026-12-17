"""Paired global-pivot cluster inference on P1_08 validation outputs. No model training."""
import argparse, hashlib, io, json, os, platform, threading, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

def run(source, output, bootstrap=5000, permutations=9999, seed=20261102):
    start=time.perf_counter(); cpu=time.process_time()
    try:
        if platform.system()!='Windows': raise OSError('Use OS high-water RSS on Unix; avoid container PID namespace ambiguity.')
        proc=psutil.Process(); proc.memory_info()
        rss=lambda:proc.memory_info().rss
        memory_method='psutil sampled current process RSS'
    except (psutil.Error, OSError):
        import resource
        rss=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024)
        memory_method='OS process lifetime RSS high-water mark; includes interpreter startup and earlier work in this process'
    samples=[rss()]; stop=threading.Event()
    def observe():
        while not stop.wait(.1): samples.append(rss())
    observer=threading.Thread(target=observe,daemon=True); observer.start()
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(source) as z:
            gates=[n for n in z.namelist() if n.endswith('/gate.json')]
            if len(gates)!=1: raise ValueError('Expected exactly one P1_08 gate.')
            root=gates[0].rsplit('/',1)[0]+'/'
            gate=json.loads(z.read(gates[0]))
            if gate['stage_status']!='VALIDATION_ENCODER_AND_SENSITIVITY_COMPLETED': raise ValueError('Incomplete P1_08 run')
            for name,digest in gate['artifact_sha256'].items():
                if hashlib.sha256(z.read(root+name)).hexdigest()!=digest: raise ValueError('Checksum mismatch: '+name)
            q=pd.read_csv(io.BytesIO(z.read(root+'query_metrics.csv')),low_memory=False)
            gate_hash=hashlib.sha256(z.read(gates[0])).hexdigest()
        keys=['language','direction','query_id']; metrics=['success@1','mrr']
        if q.duplicated(['model','regime']+keys).any(): raise ValueError('Duplicate query records')
        models=sorted(q.model.unique()); e5='intfloat/multilingual-e5-base'
        base=q[(q.model==e5)&(q.regime=='original')].sort_values(keys).reset_index(drop=True)
        tables={}
        for (m,r),v in q.groupby(['model','regime']):
            v=v.sort_values(keys).reset_index(drop=True)
            if not v[keys+['group_id','candidate_count','observed_positives']].equals(base[keys+['group_id','candidate_count','observed_positives']]): raise ValueError('Unpaired records')
            tables[m,r]=v
        groups,gi=np.unique(base.group_id,return_inverse=True)
        tasks,ti=np.unique(base.language+' / '+base.direction,return_inverse=True)
        G,T=len(groups),len(tasks)
        counts=np.zeros((G,T)); np.add.at(counts,(gi,ti),1)
        task_n=counts.sum(axis=0)
        comparisons=[(e5,'original',m,'original','encoder') for m in models if m!=e5]
        comparisons += [(m,r,m,'original','perturbation') for m in models for r in ['numerals_removed','capitalization_proxy_removed']]
        arrays=[]; rows=[]
        for a,ar,b,br,kind in comparisons:
            for metric in metrics:
                d=(tables[a,ar][metric]-tables[b,br][metric]).to_numpy()
                sums=np.zeros((G,T)); np.add.at(sums,(gi,ti),d); arrays.append(sums)
                rows.append(dict(kind=kind,model_a=a,regime_a=ar,model_b=b,regime_b=br,metric=metric,n_queries=len(base),n_tasks=T,n_global_groups=G,effect=float((sums.sum(axis=0)/task_n).mean())))
        sums=np.stack(arrays); K=len(rows); boots=np.empty((bootstrap,K)); rng=np.random.default_rng(seed)
        # Resample the same global groups across every language, direction and comparison.
        for first in range(0,bootstrap,100):
            n=min(100,bootstrap-first); w=rng.multinomial(G,np.full(G,1/G),size=n)
            den=w@counts
            if (den==0).any(): raise ValueError('Bootstrap replicate has an empty task')
            for k in range(K): boots[first:first+n,k]=((w@sums[k])/den).mean(axis=1)
        # One paired sign swap per global group, shared across its task observations.
        contribution=(sums/task_n[None,None,:]).mean(axis=2)
        observed=np.array([r['effect'] for r in rows]); extreme=np.zeros(K,dtype=int)
        for first in range(0,permutations,200):
            n=min(200,permutations-first); signs=rng.integers(0,2,size=(n,G))*2-1
            null=signs@contribution.T
            extreme+=(np.abs(null)>=np.abs(observed)[None,:]-1e-14).sum(axis=0)
        p=(extreme+1)/(permutations+1); order=np.argsort(p); adj=np.empty(K)
        adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*(K-np.arange(K))))
        for k,row in enumerate(rows):
            row.update(ci95_low=float(np.quantile(boots[:,k],.025)),ci95_high=float(np.quantile(boots[:,k],.975)),p_randomization=float(p[k]),p_holm=float(adj[k]),bootstrap_replicates=bootstrap,randomizations=permutations)
        result=pd.DataFrame(rows);result.to_csv(out/'paired_comparisons.csv',index=False)
        base.groupby(['language','direction']).agg(n_queries=('query_id','size'),n_groups=('group_id','nunique')).to_csv(out/'task_sample_sizes.csv')
        report={'stage':'P1_09','partition':'validation','input_gate_sha256':gate_hash,'seed':seed,'bootstrap':bootstrap,'permutations':permutations,'family_size':K,'estimand':'Equal-weight macro average across ten language-direction task means; A minus B.','bootstrap_method':'Global group resampling with replacement; task denominators recomputed per replicate; percentile 95% intervals are marginal, not simultaneous.','test_method':'Two-sided paired group sign randomization, fixed task denominators, plus-one Monte Carlo p; Holm correction across all 22 tests.','limitations':['Exploratory validation analysis; final candidate-test partition not evaluated.','Intervals and tests condition on this corpus, candidate pools, model checkpoints and fixed training run; no training-seed uncertainty.','Capitalization deletion is an unvalidated orthographic proxy, not proper-name masking.','Statistical significance does not establish linguistic quality or graph utility.','Inference uses the stored global English-pivot groups, not independently validated semantic-equivalence clusters.'],'neural_training_performed':False,'candidate_test_evaluated':False}
        report['analysis_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report['input_zip_sha256']=hashlib.sha256(Path(source).read_bytes()).hexdigest()
        (out/'analysis_report.json').write_text(json.dumps(report,indent=2))
    finally:
        stop.set();observer.join();samples.append(rss())
        resource={'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'peak_process_ram_bytes':max(samples),'memory_method':memory_method,'rss_sampling_seconds':.1,'python':platform.python_version(),'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'gpu_used':False,'energy_joules':None,'flops':None,'notes':'CPU analysis only. Sampled RSS may miss brief peaks; fallback OS high-water mark is process lifetime. No encoder inference.'}
        resource['thread_environment']={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}
        (out/'resource_environment.json').write_text(json.dumps(resource,indent=2))
    artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='gate.json'}
    (out/'gate.json').write_text(json.dumps({'stage_status':'PAIRED_VALIDATION_STATISTICS_COMPLETED','artifact_sha256':artifacts},indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--output',default='artifacts/p1_09');p.add_argument('--bootstrap',type=int,default=5000);p.add_argument('--permutations',type=int,default=9999);p.add_argument('--seed',type=int,default=20261102)
    a=p.parse_args();print(run(a.source,a.output,a.bootstrap,a.permutations,a.seed).to_string(index=False))

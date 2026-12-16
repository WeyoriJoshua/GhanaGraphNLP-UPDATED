"""One-command Batch B: reduced-supervision and known-mechanism validation.
Run from project root. Protected/external evaluation is not included without supplied data.
"""
import argparse, hashlib, json, os, sys, zipfile, time
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd
from importlib.metadata import version
import empirical as emp
import synthetic as syn


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def write_json(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8');os.replace(t,p)
def package(out,files):
    dst=out.parent/(out.name+'_RESULTS.zip');tmp=dst.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in sorted(files):z.write(out/n,n)
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None,'Archive CRC failed')
    tmp.replace(dst);return dst

def summarize(q,bootstrap):
    keys=emp.KEYS;conds=sorted(q.condition.unique(),key=lambda x:(x!='full',x));ref=q[q.condition=='full'].sort_values(keys).reset_index(drop=True);tasks=sorted(set(zip(ref.language,ref.direction)));ti={v:i for i,v in enumerate(tasks)};t=np.array([ti[x] for x in zip(ref.language,ref.direction)]);groups=sorted(ref.group_key.unique());g=ref.group_key.map({v:i for i,v in enumerate(groups)}).to_numpy();n=len(ref);counts=np.zeros((len(groups),10));np.add.at(counts,(g,t),1);taskrows=[];effects=[];vectors=[];percondition={};coverage=[]
    def add(id,delta,kind,condition,a,b):
        d=np.asarray(delta,dtype=float);macro=np.mean([d[t==i].mean() for i in range(10)])*100
        effects.append(dict(contrast=id,kind=kind,condition=condition,method_a=a,method_b=b,delta_pp=float(macro),positive=int((d>0).sum()),negative=int((d<0).sum()),zero=int((d==0).sum())));vectors.append(d)
    for c in conds:
        d=q[q.condition==c].sort_values(keys).reset_index(drop=True);check(d[keys].equals(ref[keys]),'Evaluation inventories changed across fractions');check(np.array_equal(d.R0_rank,ref.R0_rank),'Dense anchor changed');f=float(d.fraction.iloc[0]);s=int(d.seed.iloc[0]);percondition[c]=d
        for m in emp.METHODS:
            r=d[m+'_rank'].to_numpy();check(np.all((r>=1)&(r<=d.candidate_count.to_numpy())),'Rank bounds')
            for i,(l,dr) in enumerate(tasks):
                a=r[t==i];taskrows.append(dict(condition=c,fraction=f,seed=s,language=l,direction=dr,method=m,queries=len(a),success=float(np.mean(a==1)),mrr=float(np.mean(1/a)),hit10=float(np.mean(a<=10))))
        for component in ('D','C','G'):
            for i,(l,dr) in enumerate(tasks):coverage.append(dict(condition=c,fraction=f,seed=s,language=l,direction=dr,component=component,nonzero_query_fraction=float(d.loc[t==i,component+'_available'].mean())))
        for a,b in [('R2','R1'),('R2','R3'),('R2','R4'),('P2','R1'),('P2','P3'),('P2','P4'),('R1','R0')]:
            add(c+':'+a+'-'+b,(d[a+'_rank'].to_numpy()==1).astype(int)-(d[b+'_rank'].to_numpy()==1),'paired',c,a,b)
    full=(ref.R2_rank.to_numpy()==1).astype(int)-(ref.R1_rank.to_numpy()==1)
    for f in emp.FRACTIONS:
        cs=[c for c,d in percondition.items() if float(d.fraction.iloc[0])==f];check(len(cs)==3,'Subset replicate count')
        residual=np.stack([(percondition[c].R2_rank.to_numpy()==1).astype(int)-(percondition[c].R1_rank.to_numpy()==1) for c in cs]).mean(0)
        probe=np.stack([(percondition[c].P2_rank.to_numpy()==1).astype(int)-(percondition[c].R1_rank.to_numpy()==1) for c in cs]).mean(0);fullprobe=(ref.P2_rank.to_numpy()==1).astype(int)-(ref.R1_rank.to_numpy()==1)
        add(f'{f:.2f}:mean_R2-R1',residual,'seed_mean',str(f),'R2','R1');add(f'{f:.2f}:residual_minus_full',residual-full,'interaction',str(f),'residual','full_residual');add(f'{f:.2f}:mean_probe_minus_full',probe-fullprobe,'interaction',str(f),'probe','full_probe')
    num=np.zeros((len(groups),10,len(vectors)))
    for j,v in enumerate(vectors):np.add.at(num[:,:,j],(g,t),v)
    rng=np.random.default_rng(20261212);samples=[]
    for i in range(0,bootstrap,32):
        w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=min(32,bootstrap-i));den=w@counts;valid=(den>0).all(1);a=(w@num.reshape(len(groups),-1)).reshape(len(w),10,len(vectors));samples.extend((a[valid]/den[valid,:,None]).mean(1)*100)
    lo,hi=np.quantile(np.array(samples),[.025,.975],axis=0)
    for j,r in enumerate(effects):r.update(ci95_low_pp=float(lo[j]),ci95_high_pp=float(hi[j]),bootstrap_valid=len(samples))
    return pd.DataFrame(taskrows),pd.DataFrame(effects),pd.DataFrame(coverage)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,default=Path('New folder.zip'));p.add_argument('--cache',type=Path,default=Path('outputs/P2_REV_02B_full'));p.add_argument('--batch-a',type=Path,default=Path('outputs/P2_REV_BATCH_A_RESULTS.zip'));p.add_argument('--engine',type=Path,default=Path('P2_REV_02A_engine'));p.add_argument('--output',type=Path,default=Path('outputs/P2_REV_BATCH_B'));p.add_argument('--allow-smoke',action='store_true');args=p.parse_args();here=Path(__file__).resolve().parent
    for line in (here/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():h,n=line.split('  ',1);check(sha(here/n)==h,'Package hash mismatch '+n)
    sys.path.insert(0,str(args.engine.resolve()));import score_engine as e
    cfg=e.load_json(args.cache/'CONFIG.json');status=e.load_json(args.cache/'RUN_STATUS.json');smoke=cfg['backend']=='hash-smoke';check((smoke and args.allow_smoke) or (not smoke and cfg['backend']=='e5' and cfg['revision']=='d128750597153bb5987e10b1c3493a34e5a4502a'),'Pinned E5 required');check(status['status']=='SCORE_CACHE_COMPLETE' and e.digest(args.cache/'CONFIG.json')==status['config_sha256'] and cfg['engine_sha256']==e.digest(args.engine/'score_engine.py'),'Cache provenance');check(all(cfg['versions'][n]==version(n) for n in ('numpy','pandas','scipy','scikit-learn')),'Restore frozen scientific dependencies')
    a_hash=None;a_status=None
    if not smoke:
        with zipfile.ZipFile(args.batch_a) as z:
            check(z.testzip() is None,'Batch A archive CRC');a_status=json.loads(z.read('BATCH_A_STATUS.json'));audit=json.loads(z.read('RESULTS_AUDIT.json'));check(a_status['scope']=='DEVELOPMENT_BATCH_A_NOT_CONFIRMATORY' and a_status['config']['cache_status_sha256']==e.digest(args.cache/'RUN_STATUS.json') and audit['passed']==20 and all(audit['checks'].values()),'Batch A gate');check(all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in a_status['artifacts'].items()),'Batch A hashes');a_hash=e.digest(args.batch_a)
    df=e.load_data(args.archive)
    if smoke:
        gs=set()
        for _,d in df.groupby('language'):gs.update(sorted(d.overlap_group_id.unique(),key=e.stablehash)[:cfg['smoke_groups_per_language']])
        df=df[df.overlap_group_id.isin(gs)].copy()
    check(len(df)==cfg['pairs'] and df.overlap_group_id.nunique()==cfg['groups'],'Population mismatch');out=args.output;out.mkdir(parents=True,exist_ok=True);splits=list(e.split_iter(df));bootstrap=200 if smoke else 2000;sreps=3 if smoke else 200;sb=200 if smoke else 1000;sig={'scope':'SMOKE_ONLY_NOT_RESEARCH' if smoke else 'DEVELOPMENT_BATCH_B_NOT_CONFIRMATORY','cache_status_sha256':e.digest(args.cache/'RUN_STATUS.json'),'batch_a_sha256':a_hash,'sources':{n:sha(here/n) for n in ('run_batch.py','empirical.py','synthetic.py')},'fractions':list(emp.FRACTIONS)+[1.],'seeds':list(emp.SEEDS),'grid':list(emp.GRID),'nulls':emp.NULLS,'probe':emp.PROBE,'bootstrap':bootstrap,'synthetic_reps':sreps,'synthetic_bootstrap':sb,'versions':{n:version(n) for n in ('numpy','pandas','scipy','scikit-learn')}}
    config=out/'BATCH_CONFIG.json'
    if config.exists():check(e.load_json(config)==sig,'Config changed: use new output directory')
    else:write_json(config,sig)
    final=out/'BATCH_B_STATUS.json'
    if final.exists():
        old=e.load_json(final);check(old['config']==sig and all(e.digest(out/n)==h for n,h in old['artifacts'].items()),'Completed artifact changed');print('BATCH_B_RESULTS:',package(out,list(old['artifacts'])+[final.name]));return
    # Verify exact nested group subsets on every fitting split and every seed.
    nesting=[]
    for f,k,tr,ev in splits:
        for s in emp.SEEDS:
            prior=set()
            for frac in (*emp.FRACTIONS,1.):
                ss=emp.subset(tr,frac,s);g=set(ss.overlap_group_id);check(prior<=g and not g&set(ev.overlap_group_id),'Group nesting/leakage');prior=g;nesting.append(dict(outer_fold=f,inner_fold=k,seed=s,fraction=frac,groups=len(g),pairs=len(ss),fit_groups=tr.overlap_group_id.nunique(),fit_pairs=len(tr),group_digest=e.stablehash(json.dumps(sorted(g)))))
    allq=[];allt=[];allr=[];alld=[];conditions=[('full',1.,0)]+[(f'f{int(f*100):02d}_s{s}',f,s) for f in emp.FRACTIONS for s in emp.SEEDS]
    for c,f,s in conditions:
        print('Condition:',c,flush=True);q,t,r,d=emp.run_condition(e,args.cache,status,splits,out/'checkpoints'/c,f,s,c,sig);allq.append(q);allt.extend(t);allr.extend(r);alld.extend(d)
    q=pd.concat(allq,ignore_index=True);check(len(q)==10*sum(v['queries'] for n,v in status['tasks_detail'].items() if '_eval_' in n),'Population count');task,contrasts,coverage=summarize(q,bootstrap)
    anchor={}
    if not smoke:
        with zipfile.ZipFile(args.batch_a) as z:prev=pd.read_csv(z.open('query_ranks.csv'),usecols=emp.KEYS+['N1_R0_rank','N1_R1_rank','N1_FIX_R2_rank','N1_PROBE_R2_rank'])
        full=q[q.condition=='full'].sort_values(emp.KEYS).reset_index(drop=True);prev=prev.sort_values(emp.KEYS).reset_index(drop=True);check(full[emp.KEYS].equals(prev[emp.KEYS]),'Batch A inventory anchor')
        for m,n in [('R0','N1_R0'),('R1','N1_R1'),('R2','N1_FIX_R2'),('P2','N1_PROBE_R2')]:anchor[m]=int((full[m+'_rank']!=prev[n+'_rank']).sum())
        check(not any(anchor.values()),'Full-fit Batch A rank anchor mismatch')
    sd,ss=syn.run(sreps,sb)
    for name,data in [('query_ranks.csv',q),('task_metrics.csv',task),('contrasts.csv',contrasts),('coverage.csv',coverage),('inner_weight_selection.csv',pd.DataFrame(allt)),('subset_counts.csv',pd.DataFrame(allr)),('subset_nesting.csv',pd.DataFrame(nesting)),('rewire_diagnostics.csv',pd.DataFrame(alld)),('synthetic_replications.csv',sd),('synthetic_summary.csv',ss)]:emp.atomic_csv(data,out/name)
    # Independently reconstruct selected weights from saved tuning values, verify saved output summaries and invariants.
    tune=pd.read_csv(out/'inner_weight_selection.csv',float_precision='round_trip');check(len(tune)==10*3*(len(emp.GRID)**2+len(emp.GRID)),'Tuning count');check(not tune.duplicated(['condition','outer_fold','phase','alpha','beta','gamma']).any(),'Duplicate tuning settings')
    for (c,f),t in tune.groupby(['condition','outer_fold']):
        a=emp.winner(t[t.phase=='base'].to_dict('records'));b=t[t.phase=='graph'];check(b.alpha.eq(a['alpha']).all() and b.beta.eq(a['beta']).all() and set(b.gamma)==set(emp.GRID),'Fixed baseline tuning rule');w=emp.winner(b.to_dict('records'));rec=e.load_json(out/'checkpoints'/c/f'fold{f}_graph.json')['payload']['winner'];check(all(w[k]==rec[k] for k in ('alpha','beta','gamma','objective')),'Selection replay')
    t2,c2,cv2=summarize(pd.read_csv(out/'query_ranks.csv'),bootstrap);check(np.max(abs(c2.delta_pp-contrasts.delta_pp))<=1e-12 and np.max(abs(c2.ci95_low_pp-contrasts.ci95_low_pp))<=1e-12 and np.max(abs(c2.ci95_high_pp-contrasts.ci95_high_pp))<=1e-12,'Contrast replay');check(np.max(abs(t2.success-task.success))<=1e-12,'Macro replay');check(len(sd)==8*sreps and len(ss)==8 and sd.flat_equal.all(),'Synthetic inventory');check(len(allr)==900 and all(r['degree_preserved'] for r in alld),'Subset/rewire receipts');check(len(nesting)==108,'Nesting receipt count')
    names=['BATCH_CONFIG.json','query_ranks.csv','task_metrics.csv','contrasts.csv','coverage.csv','inner_weight_selection.csv','subset_counts.csv','subset_nesting.csv','rewire_diagnostics.csv','synthetic_replications.csv','synthetic_summary.csv'];summary={'config':sig,'scope':sig['scope'],'outer_queries_per_condition':len(q)//10,'groups':int(q.group_key.nunique()),'conditions':len(conditions),'tuning_rows':len(tune),'paired_and_interaction_contrasts':len(contrasts),'synthetic_replications':len(sd),'synthetic_scenario_domains':len(ss),'full_fit_rank_anchor_disagreements':anchor,'external_population':'NOT_AVAILABLE_NOT_RUN','protected_evaluation':'NOT_RUN','verification':'PASS: inventory, nesting, hash provenance, rank bounds, tuning replay, grouped contrast replay, synthetic inventory, degree receipts','artifacts':{n:e.digest(out/n) for n in names},'limitations':['Primary N1 historical minmax only; R-FIX only, not joint reoptimization or alternate scaling. Reduced-supervision experiment is not independent domain shift.','All fractions use identical fixed query/candidate pools; nested groups are selected within each fitting partition by common SHA256 order. R3/R4 average 20 null scores before ranking, fixed authentic-selected coefficient; probe is descriptive. Empty reduced tasks use zero supplemental scores.','Seed means conditional on three fixed subsets; group bootstrap holds fitted estimators fixed; intervals pointwise, exploratory.','Synthetic scenarios use explicit two-hop weighted graph and matched lexical evidence. Claim rule tests positive residual and specificity against both nulls, not graph computational necessity. Oracle coverage is conditional on sampled evaluation features; synthetic task simplicity limits external validity.','External data and protected evaluation absent. No human validation.']};write_json(final,summary);print('BATCH_B_VERIFIED_RESULTS:',package(out,names+[final.name]),flush=True)
if __name__=='__main__':main()

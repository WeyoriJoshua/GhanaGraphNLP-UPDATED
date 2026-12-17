"""Independent result-level audit. Does not rerun candidate-score generation."""
import argparse, hashlib, io, json, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

KEYS=['outer_fold','language','direction','query_key','group_key','candidate_count']

def audit(path):
    checks={}
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok:raise RuntimeError('Audit failed: '+name)
    with zipfile.ZipFile(path) as z:
        check('zip_crc_and_unique_names',z.testzip() is None and len(z.namelist())==len(set(z.namelist())))
        s=json.loads(z.read('BATCH_A_STATUS.json'));cfg=s['config'];check('artifact_hashes',all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in s['artifacts'].items()));check('config_agreement',json.loads(z.read('BATCH_CONFIG.json'))==cfg)
        def df(n):return pd.read_csv(io.BytesIO(z.read(n+'.csv')),float_precision='round_trip')
        q=df('query_ranks');c=df('contrasts');tune=df('inner_weight_selection');d=df('intervention_diagnostics');task=df('task_metrics');b=df('boundary_audit');tc=df('task_contrasts')
    smoke=s['scope']=='SMOKE_ONLY_NOT_RESEARCH';check('scope',smoke or s['scope']=='DEVELOPMENT_BATCH_A_NOT_CONFIRMATORY');check('population',len(q)==s['outer_queries'] and q.group_key.nunique()==s['groups'] and (smoke or (len(q)==37080 and s['groups']==9893)) and not q.duplicated(KEYS[:4]).any() and q.groupby('group_key').outer_fold.nunique().max()==1 and q.groupby(['outer_fold','language','direction']).ngroups==30)
    rankcols=[k for k in q if k.endswith('_rank') and not k.endswith('_baseline_top_rank')];methods=[k[:-5] for k in rankcols];check('rank_bounds',all(q[k].between(1,q.candidate_count).all() and (q[k]%1==0).all() for k in rankcols));check('top1_bounds',all(q[m+'_top1'].between(0,q.candidate_count-1).all() for m in methods))
    tasks=sorted(set(zip(q.language,q.direction)));groups=sorted(q.group_key.unique());ti={v:i for i,v in enumerate(tasks)};gi={v:i for i,v in enumerate(groups)};t=np.array([ti[x] for x in zip(q.language,q.direction)]);g=q.group_key.map(gi).to_numpy();check('tasks',len(tasks)==10)
    macerr=0.;taskerr=0.
    for m in methods:
        r=q[m+'_rank'].to_numpy();a=np.stack([r==1,1/r,r<=10],axis=1);v=np.stack([a[t==i].mean(0) for i in range(10)]);saved=task[task.method==m].set_index(['language','direction']).loc[tasks,['success','mrr','hit10']].to_numpy();taskerr=max(taskerr,float(np.max(abs(v-saved))));macerr=max(macerr,float(np.max(abs(v.mean(0)-[s['macro'][m][k] for k in ('success','mrr','hit10')]))))
    check('macro_and_task_metrics',max(taskerr,macerr)<=1e-12 and len(task)==len(methods)*10)
    check('contrast_inventory',len(c)==s['contrasts'] and c.contrast.is_unique and len(tc)==len(c)*10 and not tc.duplicated(['contrast','language','direction']).any())
    maxerr=0.;maxtaskerr=0.
    for row in c.itertuples(index=False):
        a,bm=row.contrast.split('-');ar=q[a+'_rank'].to_numpy();br=q[bm+'_rank'].to_numpy();x=ar==1;y=br==1;co=x&~y;ha=~x&y;ps=x&y;pf=~x&~y
        if (int(co.sum()),int(ha.sum()),int(ps.sum()),int(pf.sum()))!=(row.corrections,row.regressions,row.preserved_success,row.preserved_failure):raise RuntimeError('Count mismatch '+row.contrast)
        actual=np.array([[co[t==i].mean()*100,ha[t==i].mean()*100] for i in range(10)]);delta=(actual[:,0]-actual[:,1]);maxerr=max(maxerr,abs(delta.mean()-row.delta_pp),abs(actual[:,0].mean()-row.macro_correction_pct),abs(actual[:,1].mean()-row.macro_regression_pct),abs(np.mean(q[a+'_top1']!=q[bm+'_top1'])*100-row.top1_change_pct),abs(np.mean(abs(ar-br))-row.mean_abs_relevant_rank_shift));tr=tc[tc.contrast==row.contrast].set_index(['language','direction']).loc[tasks];maxtaskerr=max(maxtaskerr,float(np.max(abs(delta-tr.delta_pp.to_numpy()))))
        for k,v in [('corrections',co),('regressions',ha),('preserved_success',ps),('preserved_failure',pf)]:
            if not np.array_equal(tr[k].to_numpy(),[v[t==i].sum() for i in range(10)]):raise RuntimeError('Task count mismatch '+row.contrast)
    check('all_paired_counts_and_effects',max(maxerr,maxtaskerr)<=1e-10)
    check('tuning_inventory',len(tune)==4860 and not tune.duplicated(['outer_fold','condition','method','alpha','beta','gamma']).any() and tune.inner_macro_success.between(0,1).all())
    def winner(z):return min(z.to_dict('records'),key=lambda r:(-r['inner_macro_success'],r['alpha']+r['beta']+r['gamma'],r['alpha'],r['beta'],r['gamma']))
    def equal(a,b):return all(abs(a[k]-b[k])<=1e-12 for k in ['alpha','beta','gamma','inner_macro_success'])
    ok=True;expected_boundary=0
    for fs,ns in s['selected_weights'].items():
        for n,ms in ns.items():
            z=tune[(tune.outer_fold==int(fs))&(tune.condition==n)];grid=cfg['grids'][n];r1=z[z.method=='R1'];ok &= len(r1)==len(grid)**2 and equal(winner(r1),ms['R1']);shortlist=sorted(r1.to_dict('records'),key=lambda r:(-r['inner_macro_success'],r['alpha']+r['beta'],r['alpha'],r['beta']))[:cfg['shortlist']];pairs={(r['alpha'],r['beta']) for r in shortlist};ref=ms['R1'];gamma=ms['FIX_R2']['gamma']
            for m,p in ms.items():
                expected_boundary+=2 if m=='R1' else 3
                if m=='R1':continue
                mode,name=m.split('_',1);zz=z[z.method==name];ok &= len(zz)==len(pairs)*len(grid) and set(zip(zz.alpha,zz.beta))==pairs and set(zz.gamma)==set(grid)
                if mode=='OPT':ok &= equal(winner(zz),p)
                else:
                    zz=zz[(zz.alpha==ref['alpha'])&(zz.beta==ref['beta'])];ok &= equal(winner(zz) if name=='R2' else zz[zz.gamma==gamma].iloc[0],p)
    check('nested_selection_reconstruction',ok);check('boundary_records',len(b)==expected_boundary and all(bool(r.zero)==(r.value==0) and bool(r.smallest_positive)==(r.value==cfg['grids'][r.condition][1]) and bool(r.upper_boundary)==(r.value==cfg['grids'][r.condition][-1]) for r in b.itertuples()))
    rw=d[d.intervention=='I1_I5'];check('rewire_receipts',len(rw)==90*cfg['nulls'] and rw.groupby('task').size().eq(cfg['nulls']).all() and rw.degree_preserved.eq(True).all() and rw.strength_preserved.eq(True).all() and rw.edge_fraction_changed.between(0,1).all() and (rw.accepted_swaps<=rw.attempted_swaps).all())
    check('deletion_and_weight_receipts',len(d[d.intervention=='I2_UNIT_WEIGHT_IDENTITY'])==90 and all(len(d[d.intervention==m])==90*cfg['deletions'] for m in ['I6_25','I6_50','I6_75']))
    check('prior_anchor',s['prior_normalization_anchor_max_abs']<=1e-12 and (smoke or s['prior_normalization_query_error']<=1e-12))
    check('flat_rank_receipts',all(int((q[n+'_FIX_R2_rank']!=q[n+'_FIX_R5_rank']).sum())==v['fixed_relevant_rank_disagreements'] and int((q[n+'_FIX_R2_top1']!=q[n+'_FIX_R5_top1']).sum())==v['fixed_top1_disagreements'] and abs(q[n+'_flat_fused_max_error'].max()-v['max_fused_error'])<=1e-12 for n,v in s['flat_equivalence'].items()))
    # Recompute the six primary grouped bootstrap distributions and Holm adjustment independently from ranks.
    primary=c[c.holm_p.notna()].copy();check('primary_family',len(primary)==6);count=np.zeros((len(groups),10));np.add.at(count,(g,t),1);num=np.zeros((len(groups),10,6));delta=[]
    for j,row in enumerate(primary.itertuples()):
        a,bm=row.contrast.split('-');diff=(q[a+'_rank'].to_numpy()==1).astype(float)-(q[bm+'_rank'].to_numpy()==1);np.add.at(num[:,:,j],(g,t),diff);delta.append(row.delta_pp)
    rng=np.random.default_rng(20261209);samples=[];reps=cfg['bootstrap']
    for i in range(0,reps,32):
        w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=min(32,reps-i));den=w@count;valid=(den>0).all(1);a=(w@num.reshape(len(groups),-1)).reshape(len(w),10,6);samples.extend((a[valid]/den[valid,:,None]).mean(1)*100)
    samples=np.asarray(samples);endpoints=np.quantile(samples,[.025,.975,.05,.95],axis=0).T;intervalerr=float(np.max(abs(endpoints-primary[['ci95_low_pp','ci95_high_pp','ci90_low_pp','ci90_high_pp']].to_numpy())));pvals=(1+(abs(samples-np.array(delta))>=abs(np.array(delta))).sum(0))/(len(samples)+1);order=np.argsort(pvals,kind='stable');holm=np.empty(6);holm[order]=np.minimum(1,np.maximum.accumulate((6-np.arange(6))*pvals[order]));check('primary_bootstrap_and_holm',intervalerr<=1e-10 and np.max(abs(pvals-primary.p_centered.to_numpy()))<=1e-12 and np.max(abs(holm-primary.holm_p.to_numpy()))<=1e-12)
    return {'scope':s['scope'],'checks':checks,'passed':len(checks),'outer_queries':len(q),'groups':len(groups),'contrasts_recomputed':len(c),'primary_bootstrap_contrasts_recomputed':6,'primary_bootstrap_valid':len(samples),'max_macro_error':macerr,'max_task_error':taskerr,'max_contrast_error_pp':maxerr,'max_primary_interval_error_pp':intervalerr,'artifact_hashes':s['artifacts'],'limitations':'Result-level checks only. No independent candidate score generation or full secondary bootstrap recomputation.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('zip',type=Path);p.add_argument('--attach',action='store_true');a=p.parse_args();r=audit(a.zip);data=json.dumps(r,indent=2,sort_keys=True,allow_nan=False).encode();print(data.decode());
    if a.attach:
        with zipfile.ZipFile(a.zip) as z:exists='RESULTS_AUDIT.json' in z.namelist();old=z.read('RESULTS_AUDIT.json') if exists else None
        if exists:
            if old!=data:raise RuntimeError('Existing audit differs; repackage with batch runner')
        else:
            tmp=a.zip.with_suffix('.audit.tmp');shutil.copyfile(a.zip,tmp)
            with zipfile.ZipFile(tmp,'a',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('RESULTS_AUDIT.json',data)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None:raise RuntimeError('Audit attachment CRC failed')
            tmp.replace(a.zip)
if __name__=='__main__':main()

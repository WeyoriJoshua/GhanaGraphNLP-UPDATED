#!/usr/bin/env python3
"""P4_05: retrospective reliability audit. No formal deployment guarantees."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd

REQ={'method','outer_fold','language','direction','query_key','group_key','margin','success_at_1'}
FOLD={'method','language','direction','evaluation_fold','target_group_risk','threshold','evaluation_coverage','evaluation_accepted','evaluation_n','evaluation_selective_group_any_error_risk'}
def check(condition,msg):
    if not condition: raise ValueError(msg)

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(args.confidence,usecols=lambda c:c in REQ)
    f=pd.read_csv(args.policies)
    check(REQ<=set(q.columns),'confidence evidence missing '+str(REQ-set(q.columns)))
    check(FOLD<=set(f.columns),'policy file missing '+str(FOLD-set(f.columns)))
    check(not q[list(REQ)].isna().any().any(),'null confidence fields')
    check(np.isfinite(q.margin.to_numpy()).all(),'nonfinite margin')
    check(q.success_at_1.isin([0,1]).all(),'nonbinary correctness')
    check(not q.duplicated(['method','outer_fold','language','direction','query_key']).any(),'duplicate query keys')
    check(q.groupby('group_key').outer_fold.nunique().max()==1,'outer fold leakage')
    check(not f.duplicated(['method','language','direction','evaluation_fold','target_group_risk']).any(),'duplicate policy')
    if args.methods:
        methods=args.methods.split(',');q=q[q.method.isin(methods)].copy();f=f[f.method.isin(methods)].copy()
    if args.max_tasks:
        tasks=sorted(set(zip(q.language,q.direction)))[:args.max_tasks]
        ix=pd.MultiIndex.from_frame(q[['language','direction']]).isin(tasks)
        q=q[ix].copy();f=f[pd.MultiIndex.from_frame(f[['language','direction']]).isin(tasks)].copy()
    check(len(q)>0 and len(f)>0,'no data')
    # Join only original policies; never refit on evaluation outcomes
    rows=[];sizes=[];curve=[];noise=[]
    rng=np.random.default_rng(args.seed)
    for (method,language,direction,fold),part in q.groupby(['method','language','direction','outer_fold'],sort=True):
        pol=f[(f.method==method)&(f.language==language)&(f.direction==direction)&(f.evaluation_fold==fold)]
        check(len(pol)>0,f'policy missing {method} {language} {direction} {fold}')
        m=part.margin.to_numpy();y=part.success_at_1.to_numpy(dtype=int);g=part.group_key.to_numpy()
        group_codes,unique_groups=pd.factorize(g,sort=False)
        group_sizes=np.bincount(group_codes)
        for p in pol.itertuples(index=False):
            target=float(p.target_group_risk);cutoff=float(p.threshold)
            accept=m>cutoff
            ac=int(accept.sum());errors=int(np.sum(accept&(y==0)))
            grp_n=np.bincount(group_codes,weights=accept,minlength=len(unique_groups))
            grp_bad=np.bincount(group_codes,weights=accept&(y==0),minlength=len(unique_groups))
            ng=int(np.sum(grp_n>0));bad=int(np.sum(grp_bad>0));grisk=bad/ng if ng else np.nan
            check(ac==int(p.evaluation_accepted),f'accept count mismatch {method} {language} {fold}')
            check(abs(ac/len(part)-float(p.evaluation_coverage))<1e-8,'coverage mismatch')
            if pd.notna(p.evaluation_selective_group_any_error_risk):
                check(abs(grisk-float(p.evaluation_selective_group_any_error_risk))<1e-8,'group-risk mismatch')
            rows.append(dict(method=method,language=language,direction=direction,fold=int(fold),target=target,
                             n_queries=len(part),accepted=ac,coverage=ac/len(part),query_risk=errors/ac if ac else np.nan,
                             accepted_groups=ng,any_error_groups=bad,group_risk=grisk,violation=int(grisk>target) if ng else np.nan,
                             threshold=cutoff))
            # sensitivity to treating a group as one unit vs a query-weighted event
            distinct=group_sizes[grp_n>0]
            sizes.append(dict(method=method,language=language,direction=direction,fold=int(fold),target=target,
                              accepted_group_mean_size=float(distinct.mean()) if len(distinct) else np.nan,
                              accepted_group_max_size=int(distinct.max()) if len(distinct) else 0,
                              share_accepted_groups_multiquery=float((distinct>1).mean()) if len(distinct) else np.nan,
                              group_minus_query_risk=(grisk-errors/ac) if ac else np.nan))
            # paired cluster bootstrap: uncertainty for coverage and query risk; policies remain fixed
            if args.bootstrap>0:
                ga=np.bincount(group_codes,weights=accept,minlength=len(unique_groups))
                ge=np.bincount(group_codes,weights=accept&(y==0),minlength=len(unique_groups))
                gn=np.bincount(group_codes,minlength=len(unique_groups))
                accrates=[];risks=[]
                for _ in range(args.bootstrap):
                    idx=rng.integers(0,len(unique_groups),size=len(unique_groups))
                    aa=ga[idx].sum();nn=gn[idx].sum();ee=ge[idx].sum()
                    accrates.append(aa/nn);risks.append(ee/aa if aa else np.nan)
                curve.append(dict(method=method,language=language,direction=direction,fold=int(fold),target=target,
                                  coverage_ci_low=float(np.quantile(accrates,.025)),coverage_ci_high=float(np.quantile(accrates,.975)),
                                  query_risk_ci_low=float(np.nanquantile(risks,.025)) if np.isfinite(risks).any() else np.nan,
                                  query_risk_ci_high=float(np.nanquantile(risks,.975)) if np.isfinite(risks).any() else np.nan))
            # diagnostic of margin-score perturbation, NOT true distribution shift
            if args.noise_reps>0:
                for rel in args.noise_levels:
                    scale=max(float(np.std(m)),1e-12)*rel
                    cr=[];rr=[];vg=[]
                    for _ in range(args.noise_reps):
                        a=(m+rng.normal(0,scale,size=len(m)))>cutoff
                        na=int(a.sum());cr.append(na/len(m));rr.append(np.sum(a&(y==0))/na if na else np.nan)
                        ngrp=np.bincount(group_codes,weights=a,minlength=len(unique_groups))
                        bgrp=np.bincount(group_codes,weights=a&(y==0),minlength=len(unique_groups))
                        nacc=np.sum(ngrp>0);vg.append(np.sum(bgrp>0)/nacc if nacc else np.nan)
                    noise.append(dict(method=method,language=language,direction=direction,fold=int(fold),target=target,
                                      relative_noise_sd=rel,mean_coverage=float(np.mean(cr)),
                                      mean_query_risk=float(np.nanmean(rr)) if np.isfinite(rr).any() else np.nan,
                                      mean_group_risk=float(np.nanmean(vg)) if np.isfinite(vg).any() else np.nan,
                                      reps=args.noise_reps))
    fold=pd.DataFrame(rows);fold.to_csv(out/'verified_fold_policy.csv',index=False)
    pd.DataFrame(sizes).to_csv(out/'group_size_sensitivity.csv',index=False)
    if curve: pd.DataFrame(curve).to_csv(out/'cluster_uncertainty.csv',index=False)
    if noise: pd.DataFrame(noise).to_csv(out/'margin_perturbation_diagnostic.csv',index=False)
    task=fold.groupby(['method','language','direction','target']).agg(mean_coverage=('coverage','mean'),
        mean_query_risk=('query_risk','mean'),mean_group_risk=('group_risk','mean'),violations=('violation','sum'),
        no_accept=('accepted',lambda x:int((x==0).sum())),folds=('fold','nunique')).reset_index()
    task.to_csv(out/'task_reliability.csv',index=False)
    lang=task.groupby(['method','language','target']).agg(macro_coverage=('mean_coverage','mean'),
        macro_query_risk=('mean_query_risk','mean'),violations=('violations','sum'),no_accept=('no_accept','sum')).reset_index()
    lang.to_csv(out/'language_disparity.csv',index=False)
    disparity=lang.groupby(['method','target']).agg(min_language_coverage=('macro_coverage','min'),
        max_language_coverage=('macro_coverage','max')).reset_index()
    disparity['coverage_gap']=disparity.max_language_coverage-disparity.min_language_coverage
    disparity.to_csv(out/'language_coverage_gaps.csv',index=False)
    # descriptive fold-to-fold threshold stability, cutoff scales are only comparable within the SAME task/method
    threshold=fold.groupby(['method','language','direction','target']).agg(min_threshold=('threshold','min'),
       max_threshold=('threshold','max'),sd_threshold=('threshold','std'),mean_coverage=('coverage','mean'),
       sd_coverage=('coverage','std'),total_violations=('violation','sum')).reset_index()
    threshold.replace([np.inf,-np.inf],np.nan).to_csv(out/'threshold_transfer_stability.csv',index=False)
    status=dict(status='COMPLETED_EXPLORATORY_P4_05',source='P4_03 query evidence + P4_04 fixed thresholds',
                input_rows=len(q),policy_rows=len(fold),unique_groups=int(q.group_key.nunique()),
                folds=sorted(map(int,q.outer_fold.unique())),methods=sorted(q.method.unique().tolist()),
                violations=int(fold.violation.sum()),no_accept=int((fold.accepted==0).sum()),
                margin_noise_is_distribution_shift=False,bootstrap_reps=args.bootstrap,noise_reps=args.noise_reps,
                guarantees='NONE: retrospective exploratory development; no independent deployment calibration')
    (out/'RUN_STATUS.json').write_text(json.dumps(status,indent=2))
    (out/'P4_05_REPORT.md').write_text('# GhaTrust P4_05 — Retrospective reliability stress audit\n\n'
      f"Validated **{len(fold)}** fixed-policy fold evaluations over **{len(q):,}** query-method records and **{q.group_key.nunique():,}** groups.\n\n"
      f"Observed policy-fold target violations: **{status['violations']}**; no-accept evaluations: **{status['no_accept']}**.\n\n"
      'The margin-noise experiment is a *score perturbation diagnostic*, NOT a linguistic or real-world distribution shift experiment. '
      'Bootstrap intervals are descriptive and do not establish formal selective-risk guarantees. '
      'These data are development OOF observations previously used in methodological design; new independent test data are required for confirmatory claims.\n')
    print(json.dumps(status,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--confidence',default='inputs/crossfit_query_confidence.csv')
    p.add_argument('--policies',default='inputs/fold_risk_control.csv')
    p.add_argument('--output',default='outputs/p4_05_full')
    p.add_argument('--methods',default='')
    p.add_argument('--max-tasks',type=int,default=0)
    p.add_argument('--bootstrap',type=int,default=100)
    p.add_argument('--noise-reps',type=int,default=20)
    p.add_argument('--noise-levels',type=float,nargs='+',default=[0,0.05,0.1,0.2])
    p.add_argument('--seed',type=int,default=20261124)
    run(p.parse_args())
if __name__=='__main__':main()

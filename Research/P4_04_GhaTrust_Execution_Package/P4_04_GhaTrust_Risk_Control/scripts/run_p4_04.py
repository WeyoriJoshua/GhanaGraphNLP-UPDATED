#!/usr/bin/env python3
"""P4_04: cross-outer-fold, group-aware selective retrieval evaluation.

Exploratory research tool, not a formal risk guarantee on deployment data.
"""
import argparse, json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

REQUIRED={'method','outer_fold','language','direction','query_key','group_key','margin','success_at_1'}
RISKS=[0.05,0.10,0.15,0.20]

def load(path):
    df=pd.read_csv(path, usecols=lambda c:c in REQUIRED.union({'p_correct_crossfit'}))
    missing=REQUIRED-set(df.columns)
    if missing: raise ValueError('Missing required fields: '+str(sorted(missing)))
    if df[list(REQUIRED)].isnull().any().any(): raise ValueError('Null input field')
    if not np.isfinite(df.margin.to_numpy()).all():raise ValueError('Nonfinite margins')
    if not df.success_at_1.isin([0,1]).all():raise ValueError('Invalid outcome')
    if df.duplicated(['method','outer_fold','language','direction','query_key']).any():raise ValueError('Duplicate method-fold-task-query rows')
    if df.groupby('group_key').outer_fold.nunique().max()!=1:raise ValueError('Global group leakage between outer folds')
    return df

def upper_cp(k,n,alpha):
    if n==0:return 1.0
    if k==n:return 1.0
    return float(beta.ppf(1-alpha,k+1,n-k))

def summarize_at_threshold(df, threshold):
    accepted=df.margin.to_numpy()>threshold
    n=len(df); count=int(accepted.sum())
    failures=int(((df.success_at_1.to_numpy()==0)&accepted).sum())
    if count:
        grp=df.loc[accepted,['group_key','success_at_1']].groupby('group_key',sort=False).success_at_1.min()
        ng=len(grp); bad=int((grp==0).sum())
    else: ng=0;bad=0
    return {'accepted':count,'n':n,'coverage':count/n,'query_errors':failures,
            'selective_query_risk':failures/count if count else None,
            'accepted_groups':ng,'bad_accepted_groups':bad,
            'selective_group_any_error_risk':bad/ng if ng else None}

def choose_threshold(train, risk, alpha, n_thresholds, min_groups):
    # Vectorized scan of group-level failure events for every candidate cutoff.
    margins=train.margin.to_numpy()
    quantiles=np.quantile(margins,np.linspace(0,1,n_thresholds))
    candidates=np.unique(np.r_[-np.inf,quantiles,np.inf])
    per_alpha=alpha/len(candidates)
    ix=np.argsort(-margins,kind='stable')
    sorted_margin=margins[ix]
    groups=pd.factorize(train.group_key.to_numpy()[ix])[0]
    failures=train.success_at_1.to_numpy()[ix]==0
    ngroup=int(groups.max())+1
    first=np.full(ngroup,len(train),dtype=int)
    first_bad=np.full(ngroup,len(train),dtype=int)
    indices=np.arange(len(train))
    np.minimum.at(first,groups,indices)
    np.minimum.at(first_bad,groups[failures],indices[failures])
    first.sort();first_bad.sort()
    # count strictly greater than threshold, retaining no exact ties
    accepted=np.searchsorted(-sorted_margin,-candidates,side='left')
    group_n=np.searchsorted(first,accepted,side='left')
    bad_n=np.searchsorted(first_bad,accepted,side='left')
    best=None
    for cutoff,n,gn,bn in zip(candidates,accepted,group_n,bad_n):
        if gn<min_groups:continue
        ub=upper_cp(int(bn),int(gn),per_alpha)
        if ub<=risk:
            coverage=n/len(train)
            if best is None or (coverage,cutoff)>(best[0],best[1]):
                best=(coverage,float(cutoff),ub,int(gn))
    if best is None:return float('inf'),None,None,len(candidates)
    coverage,cutoff,ub,gn=best
    return cutoff,ub,{'accepted_groups':gn,'coverage':coverage},len(candidates)

def bootstrap_cluster(df,threshold,reps,seed,level):
    if reps<=0:return (None,None)
    sel=df.margin.to_numpy()>threshold
    tmp=pd.DataFrame({'group':df.group_key.to_numpy(), 'acc':sel.astype(np.int16),
                      'fail':(sel&(df.success_at_1.to_numpy()==0)).astype(np.int16)})
    a=tmp.groupby('group',sort=False)[['acc','fail']].sum().to_numpy(dtype=float)
    if len(a)==0:return (None,None)
    rng=np.random.default_rng(seed)
    # bootstrap groups as clusters, maintaining every query within a sampled group
    values=[]
    for _ in range(reps):
        ix=rng.integers(0,len(a),len(a));s=a[ix].sum(axis=0)
        if s[0]:values.append(s[1]/s[0])
    if not values:return (None,None)
    return tuple(map(float,np.quantile(values,[(1-level)/2,1-(1-level)/2])))

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    try:
        d=load(a.evidence)
        methods=sorted(d.method.unique())
        if a.methods:methods=[m for m in methods if m in a.methods.split(',')]
        if not methods:raise ValueError('No matching methods')
        folds=sorted(d.outer_fold.unique());
        if len(folds)<3:raise ValueError('Need >=3 distinct outer folds for cross-fold train/test analysis')
        selected=d[d.method.isin(methods)].copy()
        records=[];integrity=[]
        for (method,lang,direction),task_df in selected.groupby(['method','language','direction'],sort=True):
            if sorted(task_df.outer_fold.unique())!=folds:
                raise ValueError(f'Missing outer fold: {method},{lang},{direction}')
            for fold in folds:
                train=task_df[task_df.outer_fold!=fold]
                test=task_df[task_df.outer_fold==fold]
                overlap=len(set(train.group_key)&set(test.group_key))
                if overlap:raise ValueError('Calibration/evaluation overlap')
                integrity.append({'method':method,'language':lang,'direction':direction,'evaluation_fold':int(fold),
                                  'calibration_queries':len(train),'evaluation_queries':len(test),
                                  'calibration_groups':train.group_key.nunique(),'evaluation_groups':test.group_key.nunique(),
                                  'shared_groups':overlap})
                for i,risk in enumerate(RISKS):
                    cutoff,ub,training,n_cuts=choose_threshold(train,risk,a.alpha,a.thresholds,a.min_groups)
                    ev=summarize_at_threshold(test,cutoff)
                    lower,upper=bootstrap_cluster(test,cutoff,a.bootstrap,a.seed+int(fold)*1000+i*100+len(method)*17+len(lang),a.confidence)
                    records.append({'method':method,'language':lang,'direction':direction,'task':lang+'|'+direction,
                                    'evaluation_fold':int(fold),'target_group_risk':risk,
                                    'threshold':cutoff,'calibration_upper_cp':ub,
                                    'calibration_accepted_groups':training['accepted_groups'] if training else 0,
                                    'calibration_coverage':training['coverage'] if training else 0,
                                    'searched_thresholds':n_cuts,'confidence_level':1-a.alpha,
                                    'evaluation_group_risk_target_met':(ev['selective_group_any_error_risk']<=risk) if ev['accepted_groups'] else None,
                                    'cluster_bootstrap_query_risk_low':lower,'cluster_bootstrap_query_risk_high':upper,
                                    **{'evaluation_'+k:v for k,v in ev.items()}})
        r=pd.DataFrame(records);v=pd.DataFrame(integrity)
        r.to_csv(out/'fold_risk_control.csv',index=False);v.to_csv(out/'split_integrity.csv',index=False)
        def agg(g):
            accepted=g.evaluation_accepted.sum();n=g.evaluation_n.sum();err=g.evaluation_query_errors.sum()
            return pd.Series({'folds':len(g),'queries':int(n),'accepted':int(accepted),
                              'coverage':accepted/n if n else np.nan,'query_risk':err/accepted if accepted else np.nan,
                              'mean_group_risk':g.evaluation_selective_group_any_error_risk.mean(),
                              'folds_no_accept':int((g.evaluation_accepted==0).sum()),
                              'folds_meeting_group_target':int(sum(x is True or x == True for x in g.evaluation_group_risk_target_met if pd.notna(x)))})
        task=r.groupby(['method','task','target_group_risk'],sort=True).apply(agg,include_groups=False).reset_index()
        task.to_csv(out/'task_policy_summary.csv',index=False)
        # macro: each language-direction task contributes equally
        macro=task.groupby(['method','target_group_risk'],sort=True).agg(macro_coverage=('coverage','mean'),
                     macro_query_risk=('query_risk','mean'),macro_group_risk=('mean_group_risk','mean'),
                     tasks=('task','nunique'),total_accepted=('accepted','sum'),total_queries=('queries','sum'),
                     tasks_no_accept=('folds_no_accept',lambda x:int((x>0).sum()))).reset_index()
        macro.to_csv(out/'macro_policy_summary.csv',index=False)
        status={'status':'COMPLETED_EXPLORATORY_P4_04','scope':'GROUPED DEVELOPMENT, NOT EXTERNAL TEST',
                'input':str(a.evidence),'evidence_rows':int(len(d)),'analyzed_rows':int(len(selected)),
                'methods':methods,'tasks':int(selected.groupby(['language','direction']).ngroups),
                'folds':list(map(int,folds)),'global_groups':int(selected.group_key.nunique()),
                'risk_targets':RISKS,'risk_unit':'Any accepted query error within an accepted group',
                'threshold':'Strictly greater than calibration-learned raw margin',
                'bound':'One-sided Clopper-Pearson with Bonferroni over searched cutoffs; depends on independent exchangeable accepted groups and transfer across folds; NOT a validated deployment guarantee',
                'notes':['Historical model selection uses these development folds; results remain exploratory',
                         'Group-level any-error risk differs from query-level conditional error risk',
                         'Thresholds are specific to language and retrieval direction; candidate pools can shift',
                         'Missing accepted cases means undefined conditional risk, not zero',
                         'No evidence of exchangeability under real-world distribution shift']}
        (out/'RUN_STATUS.json').write_text(json.dumps(status,indent=2))
        report=['# P4_04 — Exploratory Group-Aware Risk-Controlled Abstention','',
                f"Status: {status['status']}; {len(d):,} input rows, {len(selected):,} analyzed rows.",'',
                '## Method','',
                'For each method × language × direction, train a strict score-margin acceptance threshold on two outer folds and evaluate on the third. No evaluation labels are used in threshold selection. Search a finite margin grid; apply Bonferroni-adjusted one-sided Clopper–Pearson upper bounds to the share of accepted groups containing any accepted-query error. Maximize calibration coverage subject to the bound, or abstain on all queries if none pass. Report actual held-out group error and query error separately.','',
                '## Macro summary','',macro.round(5).to_markdown(index=False),'',
                '## Limitations','',*['- '+s for s in status['notes']],
                '- Clopper–Pearson nominal coverage assumes suitable independent group-level observations; this development evaluation alone does not establish that assumption.',
                '- The group-any-error criterion may be much stricter than the conditional per-query error target.',
                '- Multiple methods, tasks, and target risks are exploratory comparisons, not a single simultaneous family-wise claim.',
                '- Bootstrap confidence intervals describe evaluation uncertainty and do not validate the calibration selection guarantee.']
        (out/'P4_04_REPORT.md').write_text('\n'.join(report)+'\n')
        print(json.dumps({k:status[k] for k in ['status','evidence_rows','analyzed_rows','tasks','global_groups']},indent=2))
    except Exception as exc:
        (out/'RUN_STATUS.json').write_text(json.dumps({'status':'FAILED','error':str(exc)},indent=2))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--evidence',default='inputs/crossfit_query_confidence.csv')
    p.add_argument('--output',default='outputs/p4_04_full')
    p.add_argument('--methods',default='')
    p.add_argument('--alpha',type=float,default=0.05)
    p.add_argument('--thresholds',type=int,default=40)
    p.add_argument('--min-groups',type=int,default=30)
    p.add_argument('--bootstrap',type=int,default=100)
    p.add_argument('--confidence',type=float,default=0.95)
    p.add_argument('--seed',type=int,default=20261124)
    args=p.parse_args()
    if not 0<args.alpha<1 or args.thresholds<3 or args.min_groups<1 or args.bootstrap<0: p.error('Invalid arguments')
    run(args)

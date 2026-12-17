#!/usr/bin/env python3
"""P4_03: exploratory, group-aware selective prediction on P4_02 out-of-fold evidence.
Requirements: numpy, pandas, scipy, scikit-learn. No retraining or raw-data dependency.
"""
import argparse, json, math, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

METHODS=['text','graph','rewired_mean','permuted','lexical','graph_lexical','aligned_direct','aligned_direct_char']
PRIMARY=['text','graph','graph_lexical','aligned_direct_char']
COVERAGES=[.10,.25,.50,.75,1.0]

def cleanfloat(x):
    return float(x) if np.isfinite(x) else None

def aurc(y, s):
    """Empirical AURC: mean cumulative error of the highest-confidence k decisions, k=1..n."""
    order=np.argsort(-s,kind='stable')
    err=1.0-np.asarray(y,dtype=float)[order]
    return float(np.mean(np.cumsum(err)/np.arange(1,len(err)+1)))

def at_coverage(y,s,coverage):
    k=max(1,int(math.ceil(len(y)*coverage)))
    top=np.argsort(-s,kind='stable')[:k]
    return {'coverage':float(k/len(y)),'accepted':int(k),'accuracy':float(np.mean(y[top])),
            'risk':float(1-np.mean(y[top]))}

def ece(y,p,bins=10):
    index=np.minimum((np.asarray(p)*bins).astype(int),bins-1)
    return float(sum(np.sum(index==i)/len(y)*abs(np.mean(np.asarray(y)[index==i])-np.mean(np.asarray(p)[index==i]))
        for i in range(bins) if np.any(index==i)))

def load_validate(path, sha_expected=None):
    if sha_expected:
        sha=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if sha!=sha_expected: raise ValueError('Evidence-file SHA256 differs from expected value')
    cols=['method','outer_fold','language','direction','query_key','group_key','top1_score','top2_score','margin','success_at_1']
    df=pd.read_csv(path)
    absent=set(cols)-set(df)
    if absent:raise ValueError('Missing required columns: '+','.join(sorted(absent)))
    if df[cols].isna().any().any():raise ValueError('Missing required evidence values')
    if not np.isfinite(df[['top1_score','top2_score','margin']].to_numpy(dtype=float)).all(): raise ValueError('Nonfinite scores/margins')
    if not np.isclose(df.margin,df.top1_score-df.top2_score,atol=1e-5).all():raise ValueError('Score/margin mismatch')
    if not df.success_at_1.isin([0,1]).all():raise ValueError('Incorrect correctness labels')
    key=['method','outer_fold','language','direction','query_key']
    if df.duplicated(key).any(): raise ValueError('Duplicate query-method keys')
    baseline=df[df.method==df.method.iloc[0]]
    if baseline.groupby('group_key').outer_fold.nunique().max()>1:raise ValueError('Group leaks between outer folds')
    per_method=df.groupby('method').size()
    if len(per_method)!=8 or per_method.nunique()!=1 or set(per_method.index)!=set(METHODS): raise ValueError('Missing or uneven methods')
    # Enforce same queries across methods, not just counts.
    qkey=['outer_fold','language','direction','query_key']
    c=df.groupby(qkey,sort=False).method.nunique()
    if not (c==len(METHODS)).all():raise ValueError('Not every query has all methods')
    key_groups=df.groupby(qkey,sort=False).group_key.nunique()
    if not (key_groups==1).all():raise ValueError('Query group varies between methods')
    df['task']=df.language.astype(str)+'|'+df.direction.astype(str)
    return df

def crossfit(df):
    """Fit monotonic isotonic confidence mappings on other outer folds within method and task.
    Even with group-disjoint folds, this is exploratory cross-fitting, not a held-out test.
    """
    out=[]
    for (method,task),sub in df.groupby(['method','task'],sort=True):
        for fold in sorted(sub.outer_fold.unique()):
            training=sub[sub.outer_fold!=fold]
            test=sub[sub.outer_fold==fold].copy()
            if len(training)<30 or len(test)<5:raise ValueError('Insufficient train/eval folds for calibration')
            y=training.success_at_1.to_numpy()
            # stable fallback if calibration training is one-class
            if len(np.unique(y))<2:
                pred=np.full(len(test),np.mean(y),dtype=float)
            else:
                iso=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip')
                iso.fit(training.margin.to_numpy(),y)
                pred=iso.predict(test.margin.to_numpy())
            test['p_correct_crossfit']=pred
            test['calibration_training_rows']=len(training)
            out.append(test)
    return pd.concat(out,ignore_index=True)

def bootstrap_group_aurc(sub,rep,seed):
    """Cluster bootstrap resamples global group_key, respecting within-group dependency."""
    rng=np.random.default_rng(seed)
    grp=sub.groupby('group_key',sort=False).indices
    keys=list(grp)
    if len(keys)<3:return (None,None)
    idx=[np.asarray(grp[k],dtype=np.int64) for k in keys]
    y=sub.success_at_1.to_numpy()
    s=sub.margin.to_numpy()
    draws=[]
    for _ in range(rep):
        selection=rng.integers(0,len(keys),size=len(keys))
        indices=np.concatenate([idx[j] for j in selection])
        draws.append(aurc(y[indices],s[indices]))
    return [float(z) for z in np.quantile(draws,[.025,.975])]

def run(args):
    od=Path(args.output);od.mkdir(parents=True,exist_ok=True)
    if args.bootstrap<0:raise ValueError('bootstrap must be nonnegative')
    df=load_validate(args.evidence)
    if args.max_queries>0:
        # Deterministic smoke sample: maintain every method for selected complete queries.
        base=df[df.method=='text'].copy().sort_values(['task','outer_fold','query_key'])
        take=base.groupby(['task','outer_fold'],sort=False).head(args.max_queries)
        selected=pd.MultiIndex.from_frame(take[['outer_fold','language','direction','query_key']])
        mask=pd.MultiIndex.from_frame(df[['outer_fold','language','direction','query_key']]).isin(selected)
        df=df.loc[mask].copy()
    if df.outer_fold.nunique()<3:raise ValueError('Need at least 3 outer folds for cross-fit calibration')
    calibrated=crossfit(df)
    calibrated['selective_score']=calibrated.margin
    calibrated['error']=1-calibrated.success_at_1
    # Crossfit calibrated labels are a diagnostic, not a probability guarantee.
    coverage=[]; fold_perf=[]; fold_cal=[]
    # Rankings must be restricted to one candidate pool (fold × direction × language).
    for (method,task,fold),sub in calibrated.groupby(['method','task','outer_fold'],sort=True):
        y=sub.success_at_1.to_numpy(dtype=int); score=sub.margin.to_numpy(); prob=sub.p_correct_crossfit.to_numpy()
        fold_perf.append({'method':method,'task':task,'outer_fold':int(fold),'language':sub.language.iloc[0],
            'direction':sub.direction.iloc[0],'n':len(sub),'n_groups':sub.group_key.nunique(),
            'accuracy':float(y.mean()),'risk':float(1-y.mean()),
            'aurc_margin':aurc(y,score),'aurc_crossfit_probability':aurc(y,prob),
            'random_order_aurc_reference':float(1-y.mean())})
        fold_cal.append({'method':method,'task':task,'outer_fold':int(fold),'n':len(sub),
            'brier_crossfit':float(brier_score_loss(y,prob)),'ece10_crossfit':ece(y,prob),
            'mean_predicted':float(prob.mean()),'observed_accuracy':float(y.mean()),
            'auc_margin_correctness':cleanfloat(roc_auc_score(y,score)) if len(set(y))==2 else None})
        for value in COVERAGES:
            r=at_coverage(y,score,value)
            coverage.append({'method':method,'task':task,'outer_fold':int(fold),
                'language':sub.language.iloc[0], 'direction':sub.direction.iloc[0],
                'selection':'margin_ranked_within_fold_task',**r})
    folds=pd.DataFrame(fold_perf); foldscal=pd.DataFrame(fold_cal); cv=pd.DataFrame(coverage)
    folds.to_csv(od/'fold_risk_coverage.csv',index=False)
    foldscal.to_csv(od/'fold_calibration.csv',index=False)
    cv.to_csv(od/'coverage_points.csv',index=False)
    def aggregate(g,metrics):
        return pd.Series({k:float(np.average(g[k],weights=g.n)) for k in metrics} | {'n':int(g.n.sum()),'n_groups':int(g.n_groups.sum())})
    pm=['accuracy','risk','aurc_margin','aurc_crossfit_probability','random_order_aurc_reference']
    perf=folds.groupby(['method','task','language','direction'],sort=True).apply(lambda x: aggregate(x,pm),include_groups=False).reset_index()
    perf.to_csv(od/'task_risk_coverage.csv',index=False)
    cm=['brier_crossfit','ece10_crossfit','mean_predicted','observed_accuracy']
    cal=foldscal.groupby(['method','task'],sort=True).apply(lambda x: pd.Series({k:float(np.average(x[k],weights=x.n)) for k in cm}|{'n':int(x.n.sum())}),include_groups=False).reset_index()
    cal.to_csv(od/'task_calibration.csv',index=False)
    macro=perf.groupby('method',sort=False)[pm].mean().reset_index()
    brier=cal.groupby('method')[['brier_crossfit','ece10_crossfit']].mean().reset_index()
    macro=macro.merge(brier,on='method');macro.to_csv(od/'macro_summary.csv',index=False)
    # Policy: set threshold using OTHER folds to target a known acceptance rate; evaluate on held-out fold.
    # This controls coverage approximately, not error risk; no selective-risk guarantee is claimed.
    policy=[]
    for (method,task),sub in calibrated.groupby(['method','task'],sort=True):
        for fold in sorted(sub.outer_fold.unique()):
            train=sub[sub.outer_fold!=fold]; test=sub[sub.outer_fold==fold]
            for desired in [.25,.5,.75]:
                threshold=float(np.quantile(train.margin,1-desired))
                accept=test.margin.to_numpy()>threshold
                # ties at threshold may lower coverage; fixed independent deterministic threshold.
                n=int(accept.sum())
                policy.append({'method':method,'task':task,'evaluation_fold':int(fold),
                    'target_coverage':desired,'score_type':'raw_margin','trained_threshold':threshold,'n_eval':len(test),
                    'accepted':n,'achieved_coverage':n/len(test),
                    'selective_risk':float(1-test.success_at_1.to_numpy()[accept].mean()) if n else None})
    pd.DataFrame(policy).to_csv(od/'crossfold_threshold_policies.csv',index=False)
    # Group cluster bootstrap: sample groups independently within each fold/task.
    boot=[]
    for (method,task),sub in calibrated.groupby(['method','task'],sort=True):
        if method not in PRIMARY:continue
        per_fold=[group.copy() for _,group in sub.groupby('outer_fold',sort=True)]
        w=np.asarray([len(g) for g in per_fold],dtype=float);w=w/w.sum()
        measured=float(np.sum([w[i]*aurc(g.success_at_1.to_numpy(),g.margin.to_numpy()) for i,g in enumerate(per_fold)]))
        rng=np.random.default_rng(args.seed+int(hashlib.sha256((method+'|'+task).encode()).hexdigest()[:8],16))
        groups_by_fold=[]
        for g in per_fold:
            gi=g.groupby('group_key',sort=False).indices
            groups_by_fold.append((g.success_at_1.to_numpy(),g.margin.to_numpy(),[np.asarray(v,dtype=int) for v in gi.values()]))
        draws=[]
        for rep in range(args.bootstrap):
            vals=[]
            for y,score,clusters in groups_by_fold:
                chosen=rng.integers(0,len(clusters),size=len(clusters))
                idx=np.concatenate([clusters[i] for i in chosen])
                vals.append(aurc(y[idx],score[idx]))
            draws.append(float(np.dot(w,vals)))
        lo,hi=(map(float,np.quantile(draws,[.025,.975])) if draws else (None,None))
        boot.append({'method':method,'task':task,'n_groups':sub.group_key.nunique(),
            'aurc_fold_weighted':measured,'group_bootstrap_95ci_low':lo,
            'group_bootstrap_95ci_high':hi,'bootstrap_reps':args.bootstrap})
    pd.DataFrame(boot).to_csv(od/'group_bootstrap_aurc.csv',index=False)
    if args.export_query:
        calibrated[['method','outer_fold','language','direction','query_key','group_key','margin','success_at_1','p_correct_crossfit']].to_csv(od/'crossfit_query_confidence.csv',index=False)
    report={'status':'COMPLETED_EXPLORATORY_P4_03','scope':'GROUPED DEVELOPMENT OOF, NOT INDEPENDENT TEST',
        'input_evidence':str(args.evidence),'evidence_rows':int(len(df)),'queries':int(len(df)//8),
        'tasks':int(df.task.nunique()),'outer_folds':int(df.outer_fold.nunique()),
        'groups':int(df.group_key.nunique()),'methods':METHODS,
        'bootstrap_reps':args.bootstrap,'confidence':'margin; isotonic cross-fold diagnostic (not formal guarantee)',
        'averaging':'fold-specific rankings, weighted across folds within each task, equal-macro over 10 tasks',
        'limitations':['Query-level correctness is retrieval Success@1, not externally annotated confidence.',
        'Development-only: models and methods were refined using earlier exploration.',
        'Crossfold calibration is descriptive; folds already inform the development study.',
        'Candidate pools vary by fold/task; raw margins are ranked only within fold/task.',
        'Bootstrap respects group clustering within task but does not constitute an independent test.',
        'Fixed crossfold margin threshold targets acceptance only; no risk guarantee.',
        'Isotonic model can produce ties; threshold ties are rejected.']}
    (od/'RUN_STATUS.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# P4_03 development results','',f"Status: {report['status']}; {report['queries']:,} queries; {report['groups']:,} groups.",
        '## Macro task-weighted results','',macro.round(5).to_markdown(index=False),'',
        '## Scientific limitations',''] + ['- '+x for x in report['limitations']]
    (od/'P4_03_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['status','evidence_rows','queries','tasks','outer_folds','groups']},indent=2))
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evidence',default='inputs/P4_02_confidence_evidence.csv')
    p.add_argument('--output',default='outputs/p4_03_full')
    p.add_argument('--bootstrap',type=int,default=200)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--max-queries',type=int,default=0,help='per task/fold smoke cap; 0 means all')
    p.add_argument('--export-query',action='store_true')
    args=p.parse_args();run(args)
if __name__=='__main__':main()

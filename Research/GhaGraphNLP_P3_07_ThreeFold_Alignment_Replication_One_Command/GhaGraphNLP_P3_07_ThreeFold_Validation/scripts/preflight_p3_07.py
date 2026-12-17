#!/usr/bin/env python3
"""Zero-GPU partition and provenance preflight for P3_07."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from run_p3_07 import (load_corpus,validate_review,partition,ensure_no_overlap,
    sha256,verify_history,EXPECTED_DATA_SHA,write_json,LANGS)


def main():
    root=Path(__file__).resolve().parents[1]
    df=load_corpus(root/'inputs/train.csv')
    review=pd.read_csv(root/'review/P3_06_150_BLIND_review.csv',encoding='utf-8-sig',dtype=str,keep_default_na=False)
    h=sha256(root/'inputs/train.csv')
    if h!=EXPECTED_DATA_SHA:raise AssertionError('Dataset identity mismatch')
    hist=verify_history(root/'baseline_P3_05',root/'baseline_P3_06',h)
    groups=validate_review(df,review)
    pool,review_all=partition(df,groups)
    if len(df)!=18561 or len(pool)!=18109 or len(review_all)!=452:
        raise AssertionError('Unexpected pool size or review exclusion')
    out=root/'outputs'/'p3_07_preflight'
    out.mkdir(parents=True,exist_ok=True)
    rows=[];summary=[];seen=set()
    for fold,(i,j) in enumerate(GroupKFold(3).split(pool,groups=pool.overlap_group_id)):
        train=pool.iloc[i];ev=pool.iloc[j]
        ensure_no_overlap(train,ev,'outer')
        fi,vi=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=9307+fold).split(train,groups=train.overlap_group_id))
        fit=train.iloc[fi];tune=train.iloc[vi]
        ensure_no_overlap(fit,tune,'inner')
        for s in [train,fit,tune,ev]:
            if set(s.overlap_group_id)&set(groups):raise AssertionError('Human review group leakage')
        if seen&set(ev.pair_id):raise AssertionError('Repeated evaluation pair')
        seen.update(ev.pair_id)
        for subset,role in ((fit,'inner_alignment_fit'),(tune,'inner_tuning_only'),(ev,'outer_retrieval_eval')):
            rows.extend({'fold':fold,'pair_id':r.pair_id,'overlap_group_id':r.overlap_group_id,
                'language':r.language,'role':role} for r in subset.itertuples())
        summary.append({'fold':fold,'outer_train_pairs':len(train),'inner_fit_pairs':len(fit),
            'inner_tune_pairs':len(tune),'outer_eval_pairs':len(ev),
            'outer_eval_groups':ev.overlap_group_id.nunique(),
            **{f'eval_{x}':int((ev.language==x).sum()) for x in LANGS}})
    if seen!=set(pool.pair_id):raise AssertionError('Incomplete three-fold evaluation coverage')
    pd.DataFrame(summary).to_csv(out/'fold_counts.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'partition_manifest.csv.gz',index=False,compression='gzip')
    write_json(out/'PREFLIGHT_STATUS.json',{'status':'PASSED','original_pairs':len(df),
        'review_pairs':len(review),'review_groups':len(groups),'excluded_review_group_members':len(review_all),
        'computational_pairs':len(pool),'unique_eval_pairs':len(seen),'folds':summary,
        'dataset_sha256':h,'historical_baseline_sha256':hist,
        'info':'No E5, no alignment training, no retrieval evaluation performed.'})
    print(json.dumps({'status':'PREFLIGHT_PASSED','review_pairs':len(review),'excluded_group_members':len(review_all),
        'outer_pairs':len(pool),'folds':summary},indent=2))

if __name__=='__main__':main()

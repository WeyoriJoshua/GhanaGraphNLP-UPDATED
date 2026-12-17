#!/usr/bin/env python3
"""Human alignment validation: blind labels versus independent predictions.
Requires at least two nonempty reviewer labels per example for inter-annotator checks.
Reviewers never see model predictions until after their first-pass annotation is frozen.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from alignment_core import tokens

def pairs(s,ns,nt):
    result=set()
    for item in str(s).strip().split():
        try:a,b=map(int,item.split('-'))
        except Exception as err:raise ValueError(f'Invalid link {item!r}; expected zero-based i-j') from err
        if not (0<=a<ns and 0<=b<nt):raise ValueError(f'Out-of-range link {item!r} for ({ns},{nt})')
        result.add((a,b))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--review',required=True,help='CSV with pair_id reviewer_id sure_links possible_links')
    p.add_argument('--blind-template',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--output',required=True);p.add_argument('--max-tokens',type=int,default=12)
    args=p.parse_args()
    labels=pd.read_csv(args.review,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    template=pd.read_csv(args.blind_template,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    preds=pd.read_csv(args.predictions,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    required={'pair_id','reviewer_id','sure_links','possible_links'}
    if not required.issubset(labels):raise ValueError('Missing annotation fields')
    labels=labels[labels.reviewer_id.str.strip().ne('')][['pair_id','reviewer_id','sure_links','possible_links']].copy()
    if labels.empty:raise ValueError('No completed reviewer labels; do NOT score blank templates')
    if labels.duplicated(['pair_id','reviewer_id']).any():raise ValueError('Duplicate annotations')
    if not set(labels.pair_id).issubset(template.pair_id):raise ValueError('Review labels not in held-out sample')
    if not set(preds.pair_id).issuperset(set(labels.pair_id)):raise ValueError('Missing predictions')
    # Use independent reviewer annotations, not consensus, for observer-specific scores.
    joined=labels.merge(template[['pair_id','language','english','target']],on='pair_id',validate='many_to_one')
    joined=joined.merge(preds[['pair_id','suggested_links']],on='pair_id',validate='many_to_one')
    out=[];for_agreement={}
    for r in joined.itertuples():
        ns=len(tokens(r.english,args.max_tokens));nt=len(tokens(r.target,args.max_tokens))
        S=pairs(r.sure_links,ns,nt);P=pairs(r.possible_links,ns,nt)|S
        A=pairs(r.suggested_links,ns,nt)
        if not S and not P:raise ValueError('No sure or possible links for '+str(r.pair_id))
        tp=len(A&P);precision=tp/len(A) if A else 0.
        recall=len(A&S)/len(S) if S else float('nan')
        aer=1-(len(A&S)+len(A&P))/(len(A)+len(S)) if len(A)+len(S) else float('nan')
        out.append({'pair_id':r.pair_id,'language':r.language,'reviewer_id':r.reviewer_id,
            'sure_n':len(S),'possible_n':len(P),'predicted_n':len(A),
            'precision_possible':precision,'recall_sure':recall,'aer':aer,
            'pred_sure_correct':len(A&S),'pred_possible_correct':len(A&P)})
        for_agreement.setdefault(r.pair_id,[]).append((r.reviewer_id,S,P))
    import itertools
    agreements=[]
    for pid,ann in for_agreement.items():
        for (r1,s1,p1),(r2,s2,p2) in itertools.combinations(ann,2):
            j=len(s1&s2)/len(s1|s2) if s1|s2 else 1.
            agreements.append({'pair_id':pid,'reviewer_1':r1,'reviewer_2':r2,'sure_jaccard':j})
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    detail=pd.DataFrame(out);detail.to_csv(dest/'annotation_scoring_by_reviewer.csv',index=False)
    pd.DataFrame(agreements,columns=['pair_id','reviewer_1','reviewer_2','sure_jaccard']).to_csv(dest/'interannotator_agreement.csv',index=False)
    summaries=detail.groupby(['language','reviewer_id'],as_index=False).agg(
        n_pairs=('pair_id','count'),mean_precision_possible=('precision_possible','mean'),
        mean_recall_sure=('recall_sure','mean'),mean_aer=('aer','mean'))
    summaries.to_csv(dest/'alignment_validation_summary.csv',index=False)
    n_reviewers=detail.groupby('pair_id').reviewer_id.nunique()
    full=bool(set(template.pair_id).issubset(set(n_reviewers[n_reviewers>=2].index)))
    result={'status':('FULL_REVIEW_SCORING_COMPLETE_PENDING_ADJUDICATION' if full else 'PARTIAL_REVIEW_ANALYSIS'),
         'annotation_pairs':int(n_reviewers.size),
         'pairs_with_two_reviewers':int((n_reviewers>=2).sum()),
         'total_sampled_pairs':int(len(template)),
         'all_pairs_reviewed':bool(set(template.pair_id).issubset(set(labels.pair_id))),
         'two_reviewers_for_every_pair':bool(set(template.pair_id).issubset(set(n_reviewers[n_reviewers>=2].index))),
         'mean_sure_link_jaccard':float(np.mean([x['sure_jaccard'] for x in agreements])) if agreements else None,
         'limitations':'Mean sentence-level AER is descriptive. Consider micro-aggregated AER and adjudicated sure/possible sets before publication.'}
    (dest/'REVIEW_STATUS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

#!/usr/bin/env python3
"""GhaAdaptiveGraph Paper 3: read-only corpus & group-fold preflight. No training."""
import argparse, hashlib, json, csv, sys, platform, datetime
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupKFold

REQ={'pair_id','language','english','target','overlap_group_id'}
LANGS=['Ewe','Fante','Ga','Kusaal','Twi']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def run():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--train',default='inputs/train.csv')
 ap.add_argument('--output',default='outputs/p3_00')
 ap.add_argument('--outer-folds',type=int,default=3)
 ap.add_argument('--inner-folds',type=int,default=2)
 a=ap.parse_args(); out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 inp=Path(a.train); assert inp.is_file(),f'Missing input {inp}'
 assert a.outer_folds>=2 and a.inner_folds>=2
 df=pd.read_csv(inp,encoding='utf-8-sig',dtype=str,keep_default_na=False)
 absent=REQ-set(df.columns); assert not absent,f'Missing required fields: {absent}'
 for c in REQ: assert df[c].str.strip().ne('').all(),f'Missing values in {c}'
 assert not df.pair_id.duplicated().any(),'Duplicate pair_id'
 assert set(df.language)==set(LANGS),f'Unexpected language scope: {set(df.language)}'
 assert df.overlap_group_id.nunique()>=a.outer_folds, 'Insufficient groups'
 # Frozen input validation only; no source editing.
 df['outer_fold']=-1
 gkf=GroupKFold(n_splits=a.outer_folds)
 rows=[]; inner_rows=[]
 for k,(tr,ev) in enumerate(gkf.split(df,groups=df.overlap_group_id)):
  x=df.iloc[tr]; y=df.iloc[ev]
  assert not set(x.overlap_group_id).intersection(set(y.overlap_group_id))
  df.loc[df.index[ev],'outer_fold']=k
  obj={'outer_fold':k,'training_pairs':len(tr),'eval_pairs':len(ev),
       'train_groups':x.overlap_group_id.nunique(),'eval_groups':y.overlap_group_id.nunique(),
       'shared_groups':0}
  obj.update({f'eval_{lang}':int((y.language==lang).sum()) for lang in LANGS})
  rows.append(obj)
  assert x.overlap_group_id.nunique()>=a.inner_folds
  ikf=GroupKFold(n_splits=a.inner_folds)
  for j,(itr,iv) in enumerate(ikf.split(x,groups=x.overlap_group_id)):
   xi=x.iloc[itr];xv=x.iloc[iv]
   assert not set(xi.overlap_group_id).intersection(set(xv.overlap_group_id))
   inner_rows.append({'outer_fold':k,'inner_fold':j,'inner_train_pairs':len(xi),
    'inner_eval_pairs':len(xv),'shared_groups':0})
 assert (df.outer_fold>=0).all()
 df[['pair_id','overlap_group_id','language','outer_fold']].to_csv(out/'outer_fold_assignments.csv',index=False)
 pd.DataFrame(rows).to_csv(out/'outer_fold_integrity.csv',index=False)
 pd.DataFrame(inner_rows).to_csv(out/'inner_fold_integrity.csv',index=False)
 summary={'protocol':'P3_00_READ_ONLY_PREFLIGHT','status':'PASSED','run_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'input_path':str(inp.absolute()),'input_sha256':sha(inp),'pairs':len(df),
  'groups':int(df.overlap_group_id.nunique()),'languages':{l:int((df.language==l).sum()) for l in LANGS},
  'outer_folds':a.outer_folds,'inner_folds':a.inner_folds,
  'outer_checks':rows,'python':sys.version.split()[0],'platform':platform.platform(),
  'training_executed':False,'model_performance_measured':False,
  'warning':'Existing Paper 1 and 2 data were used in research development; these splits are not a prospective protected test.'}
 (out/'P3_00_STATUS.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps({k:summary[k] for k in ['status','input_sha256','pairs','groups','languages','outer_folds','inner_folds','training_executed']},indent=2))
if __name__=='__main__':run()

"""Independent grouped bootstrap of P3_06 paired differences (task macro)."""
import zipfile,io,pandas as pd,numpy as np
from pathlib import Path
import sys
SRC=str(Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs(1).zip'))
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path('P3_06_Independent_Audit')
OUT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(SRC) as z:
 q=pd.read_csv(io.BytesIO(z.read('outputs/p3_06_feasibility_e5/outer_00/query_metrics.csv.gz')),compression='gzip',usecols=['pair_id','overlap_group_id','language','direction','method','success1'])
 q['task']=q.language+'|'+q.direction
 index=['pair_id','overlap_group_id','task']
 mat=q.pivot_table(index=index,columns='method',values='success1',aggfunc='first').reset_index()
 ng=mat.overlap_group_id.nunique();group_codes,gid=np.unique(mat.overlap_group_id.to_numpy(),return_inverse=True)
 task_codes,tidx=np.unique(mat.task.to_numpy(),return_inverse=True);nt=len(task_codes)
 counts=np.zeros((ng,nt),dtype=np.float64)
 np.add.at(counts,(gid,tidx),1)
 comps=[('e5_plus_direct','frozen_e5'),('e5_plus_graph3','e5_plus_direct'),('e5_plus_graph3','frozen_e5'),('e5_plus_graph3','e5_plus_rewired_0'),('e5_plus_graph3','e5_plus_rewired_1'),('lexical_direct','lexical_graph3')]
 rng=np.random.default_rng(246810)
 draw=rng.integers(0,ng,size=(2500,ng),dtype=np.int32)
 sampled_counts=counts[draw].sum(axis=1)
 out=[]
 for a,b in comps:
  d=(mat[a]-mat[b]).to_numpy(dtype=np.float64)
  sums=np.zeros((ng,nt),dtype=np.float64)
  np.add.at(sums,(gid,tidx),d)
  point=100*np.mean(sums.sum(axis=0)/counts.sum(axis=0))
  reps=100*np.mean(sums[draw].sum(axis=1)/sampled_counts,axis=1)
  lo,hi=np.percentile(reps,[2.5,97.5])
  out.append({'method_a':a,'method_b':b,'difference_pp':point,'ci95_low_pp':lo,'ci95_high_pp':hi,'bootstrap_reps':len(reps),'n_groups':ng,'n_queries':len(mat),'ci_scope':'Exploratory, conditional on P3_06 one-fold evaluation and fixed hyperparameters'})
 print(pd.DataFrame(out).to_string(index=False))
 pd.DataFrame(out).to_csv(OUT/'independent_grouped_bootstrap_2500.csv',index=False)

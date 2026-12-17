"""Synthetic fixture validates the verifier's ranking, multi-positive and grouped-stat paths.
DO NOT interpret the fixture as paper evidence.
"""
import importlib.util, subprocess,sys,tempfile
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    t=Path(tmp)
    pairs=pd.DataFrame([
      ['p1','Ewe','hello','woe','train','g1'],
      ['p2','Ewe','goodbye','hede','validation','g2'],
      ['p3','Ewe','thanks','akpe','validation','g3'],
    ],columns=['pair_id','language','english','local','split','group_id'])
    pairs.to_csv(t/'pairs.csv',index=False)
    cmd=lambda script,*args:subprocess.run([sys.executable,str(root/'scripts'/script),*map(str,args)],capture_output=True,text=True,check=True)
    cmd('01_audit_data.py','--pairs',t/'pairs.csv','--out',t/'audit.json')
    rec=[]
    for model in ['E5','LaBSE']:
      for direction in ['en_to_local','local_to_en']:
       for q in ['p2','p3']:
        for c in ['p2','p3']:
         # Different scores for different model; synthetic ranking only.
         s=(.8 if q==c else .2) if model=='E5' else (.3 if q==c else .9)
         rec.append([model,'Ewe',direction,q,c,s,int(q==c),'g2' if q=='p2' else 'g3','validation'])
    pd.DataFrame(rec,columns=['method','language','direction','query_id','candidate_id','score','is_positive','group_id','split']).to_csv(t/'scores.csv',index=False)
    cmd('02_verify_retrieval.py','--scores',t/'scores.csv','--outdir',t/'retrieval')
    m=pd.read_csv(t/'retrieval'/'macro_metrics.csv').set_index('method')
    assert m.loc['E5','s1']==1.0 and m.loc['LaBSE','s1']==0.0
    cmd('03_grouped_statistics.py','--queries',t/'retrieval'/'query_metrics.csv','--method-a','E5','--method-b','LaBSE','--bootstrap','100','--permutations','99','--out',t/'stats.json')
    print('PASS: synthetic test of data audit, multi-candidate retrieval, macro averaging and grouped statistics')

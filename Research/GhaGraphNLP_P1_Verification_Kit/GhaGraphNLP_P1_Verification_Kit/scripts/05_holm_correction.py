"""Holm step-down adjustment. Input CSV: comparison,p_value,family.
Family must reproduce *all* planned tests, not only significant comparisons.
"""
import argparse
import numpy as np
import pandas as pd

def holm(p):
    p=np.asarray(p,dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):raise ValueError('Invalid p-values')
    order=np.argsort(p);m=len(p);a=np.empty(m);a[order]=np.maximum.accumulate(np.minimum(1,p[order]*(m-np.arange(m))))
    return a

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tests',required=True);ap.add_argument('--out',default='outputs/holm_adjusted.csv');a=ap.parse_args()
    df=pd.read_csv(a.tests)
    if not {'comparison','p_value','family'}.issubset(df):raise ValueError('Need comparison,p_value,family')
    df['p_holm']=df.groupby('family')['p_value'].transform(holm)
    df.to_csv(a.out,index=False);print(df.to_string(index=False))
if __name__=='__main__':main()

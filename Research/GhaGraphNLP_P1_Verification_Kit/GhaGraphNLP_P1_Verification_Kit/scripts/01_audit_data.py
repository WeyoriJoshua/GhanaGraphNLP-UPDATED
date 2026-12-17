"""Audits *provided* prepared pairs/splits. Does not regenerate original manuscript splits.
CSV columns: pair_id,language,english,local,split. Optional group_id.
"""
import argparse, json, re, unicodedata
from pathlib import Path
from collections import defaultdict
import pandas as pd

LANGS={'Ewe','Fante','Ga','Kusaal','Twi'}

def norm(s):
    return ' '.join(unicodedata.normalize('NFC',str(s)).split()).casefold()

def punctuation_fingerprint(s):
    # Audit approximation; MUST be compared to the original grouping implementation.
    return ''.join(ch for ch in norm(s) if not unicodedata.category(ch).startswith('P'))

class DSU:
    def __init__(self,n): self.p=list(range(n))
    def find(self,x):
        while self.p[x]!=x:
            self.p[x]=self.p[self.p[x]]; x=self.p[x]
        return x
    def union(self,a,b): self.p[self.find(a)]=self.find(b)

def main():
    p=argparse.ArgumentParser();p.add_argument('--pairs',required=True);p.add_argument('--out',default='outputs/data_audit.json');a=p.parse_args()
    df=pd.read_csv(a.pairs,keep_default_na=False)
    need={'pair_id','language','english','local','split'}
    if not need.issubset(df.columns): raise ValueError(f'Missing {sorted(need-set(df.columns))}')
    errors=[]; warnings=[]
    if df['pair_id'].duplicated().any(): errors.append('Repeated pair_id')
    if not set(df.language).issubset(LANGS): warnings.append('Unexpected language labels')
    if not set(df.split).issubset({'train','validation','test'}): errors.append('Split labels must be train, validation, test')
    for col in ['english','local']:
        if (df[col].str.strip()=='').any():errors.append(f'Empty {col} entries')
    n=len(df); d=DSU(n); owners={}
    for i,r in enumerate(df.itertuples(index=False)):
        lang,eng,loc=r.language,r.english,r.local
        for key in [('en',norm(eng)),('loc',lang,norm(loc)),('en_fp',punctuation_fingerprint(eng)),('loc_fp',lang,punctuation_fingerprint(loc))]:
            if key in owners:d.union(i,owners[key])
            else: owners[key]=i
    comp=defaultdict(set)
    for i,sp in enumerate(df.split):comp[d.find(i)].add(sp)
    crosses=sum(len(v)>1 for v in comp.values())
    if crosses:errors.append(f'{crosses} grouped components cross splits under this approximate normalization')
    if 'group_id' in df:
        groups=df.groupby('group_id')['split'].nunique()
        if (groups>1).any(): errors.append(f'{int((groups>1).sum())} provided group_ids cross splits')
    summary={'pairs':n,'by_language_split':df.groupby(['language','split']).size().to_dict(),
             'connected_components_approx':len(comp),'cross_split_components_approx':crosses,
             'duplicate_exact_language_pair_count':int(df.duplicated(['language','english','local']).sum()),
             'errors':errors,'warnings':warnings,
             'IMPORTANT':'Normalization is an independent audit approximation; verify equivalence with original P1 split code.'}
    summary['by_language_split']={f'{k[0]}:{k[1]}':int(v) for k,v in summary['by_language_split'].items()}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(summary,indent=2,ensure_ascii=False));
    if errors:raise SystemExit(2)
if __name__=='__main__':main()

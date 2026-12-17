"""Optional tokenizer diagnostics for the EXACT checkpoints and texts.
Requires: pip install transformers==4.44.2 sentencepiece
Inputs: CSV with language,english,local. No model weight download is necessary.
Counts are calculated on unique local texts. Original run aggregation must be checked.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
MODELS={'E5':'intfloat/multilingual-e5-base','MiniLM':'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','LaBSE':'sentence-transformers/LaBSE'}
REVS={'E5':'d128750597153bb5987e10b1c3493a34e5a4502a','MiniLM':'e8f8c211226b894fcb81acc59f3b34ba3efd5f42','LaBSE':'836121a0533e5664b21c7aacc5d22951f2b8b25b'}
LIMITS={'E5':512,'MiniLM':128,'LaBSE':256}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pairs',required=True);ap.add_argument('--out',default='outputs/tokenizers.csv');ap.add_argument('--model',choices=MODELS,default=None);a=ap.parse_args()
    df=pd.read_csv(a.pairs,keep_default_na=False)
    if not {'language','local'}.issubset(df):raise ValueError('Expected language,local')
    rows=[]
    for model in ([a.model] if a.model else MODELS):
        tok=AutoTokenizer.from_pretrained(MODELS[model],revision=REVS[model],use_fast=True)
        for lang,sub in df[['language','local']].drop_duplicates().groupby('language'):
            texts=sub.local.tolist()
            counts=[];unknown=0;truncated=0
            for raw in texts:
                s=('query: '+raw) if model=='E5' else raw
                ids=tok(s,add_special_tokens=True,truncation=False)['input_ids']
                words=max(len(str(raw).split()),1)
                counts.append(len(ids)/words)
                unknown+=sum(i==tok.unk_token_id for i in ids) if tok.unk_token_id is not None else 0
                truncated+=len(ids)>LIMITS[model]
            rows.append({'model':model,'language':lang,'unique_local_texts':len(texts),
               'mean_token_ids_per_whitespace_word':float(np.mean(counts)),
               'unknown_token_occurrences':unknown,'truncated_fraction':truncated/len(texts)})
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print('NOTE: Definition includes special tokens; confirm original manuscript P1_08 subword-ratio convention before comparing.')
if __name__=='__main__':main()

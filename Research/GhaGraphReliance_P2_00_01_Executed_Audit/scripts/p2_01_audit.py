"""GhaGraphReliance P2_01: exploratory complementarity audit from immutable Paper 1 ZIP.
Uses publisher-observed validation relevance only. Never accesses candidate-test labels.
"""
import argparse, hashlib, io, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

LANGS=['Ewe','Fante','Ga','Kusaal','Twi']; DIRS=['en_to_local','local_to_en']
METHODS={'E5':('P1_08_Models','intfloat__multilingual-e5-base_original'),
         'LaBSE':('P1_03_Baselines','LaBSE'),
         'TFIDF':('P1_03_Baselines','character_tfidf'),
         'Graph':('P1_07_Graph','graph_paths')}
SEEDS=[20261102,20261103,20261104]

def member(z,folder,filename):
    direct=folder+'\\'+filename
    if direct in z.namelist():return direct
    direct=folder+'/'+filename
    if direct in z.namelist():return direct
    raise FileNotFoundError(f'Missing ZIP entry: {folder}/{filename}')

def readcsv(z,folder,f): return pd.read_csv(io.BytesIO(z.read(member(z,folder,f))),encoding='utf-8-sig',keep_default_na=False,dtype={'query_id':str,'candidate_id':str,'group_id':str})

def score(z,folder,prefix,lang,direction):
    name=(f'{prefix}_{lang}_{direction}_scores.npz' if folder=='P1_08_Models' else f'{lang}_{direction}_{prefix}_scores.npz')
    with np.load(io.BytesIO(z.read(member(z,folder,name))),allow_pickle=False) as data:
        return np.array(data['scores']), data['query_ids'].astype(str), data['candidate_ids'].astype(str)

def ranks(s): return np.argsort(-s,axis=1,kind='stable')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bundle',required=True);ap.add_argument('--splits',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    bundle=Path(a.bundle); sha=hashlib.sha256(bundle.read_bytes()).hexdigest()
    records=[];task=[];integrity=[]
    with zipfile.ZipFile(bundle) as z:
        with zipfile.ZipFile(a.splits) as zs:
            qrels=readcsv(zs,'Revised_Split_Run_1','observed_qrels.csv')
        qrels=qrels[(qrels.partition=='validation')&(qrels.relevance==1)]
        gmetrics=readcsv(z,'P1_07_Graph','query_metrics.csv');groups=gmetrics[gmetrics.model=='graph_paths'][['language','direction','query_id','group_id']]
        if groups.duplicated(['language','direction','query_id']).any():raise ValueError('Duplicate graph query IDs')
        groupmap=groups.set_index(['language','direction','query_id']).group_id.to_dict()
        for lang in LANGS:
            for direction in DIRS:
                mats={};qids=None;cids=None
                for label,(folder,prefix) in METHODS.items():
                    S,q,c=score(z,folder,prefix,lang,direction)
                    if not np.isfinite(S).all():raise ValueError('Nonfinite scores')
                    if qids is None:qids=q;cids=c
                    if not np.array_equal(q,qids) or not np.array_equal(c,cids):raise ValueError(f'ID mismatch {lang}/{direction}/{label}')
                    if S.shape!=(len(q),len(c)):raise ValueError('Matrix dimension mismatch')
                    mats[label]=S
                for seed in SEEDS:
                    S,q,c=score(z,'P1_07_Graph',f'rewired_{seed}',lang,direction)
                    if not np.array_equal(q,qids) or not np.array_equal(c,cids):raise ValueError('Rewiring ID mismatch')
                    mats[f'Rewired_{seed}']=S
                subset=qrels[(qrels.language==lang)&(qrels.direction==direction)]
                positives=subset.groupby('query_id').candidate_id.agg(set).to_dict()
                ci={c:i for i,c in enumerate(cids)}
                correct=[]
                for q in qids:
                    if q not in positives:raise ValueError(f'No relevance for {q}')
                    if not positives[q].issubset(ci):raise ValueError(f'Missing relevant candidate: {q}')
                    correct.append({ci[c] for c in positives[q]})
                order={k:ranks(v) for k,v in mats.items()}
                hits={k:np.array([int(int(order[k][i,0]) in correct[i]) for i in range(len(qids))]) for k in mats}
                topk_overlap=[]
                for i,qid in enumerate(qids):
                    sE=mats['E5'][i];sG=mats['Graph'][i]
                    idxE=order['E5'][i];idxG=order['Graph'][i]
                    topE=set(idxE[:min(10,len(cids))]); topG=set(idxG[:min(10,len(cids))]);
                    rewire_overlap=np.mean([len(set(order[f'Rewired_{seed}'][i,:10])&topG)/10 for seed in SEEDS])
                    r={'language':lang,'direction':direction,'query_id':qid,'group_id':groupmap[(lang,direction,qid)],
                       'candidate_count':len(cids),'observed_positives':len(correct[i]),
                       'e5_s1':hits['E5'][i],'labse_s1':hits['LaBSE'][i],'tfidf_s1':hits['TFIDF'][i],'graph_s1':hits['Graph'][i],
                       'graph_unique_vs_e5':int(hits['Graph'][i]==1 and hits['E5'][i]==0),
                       'graph_harm_if_oracle_switched':int(hits['Graph'][i]==0 and hits['E5'][i]==1),
                       'oracle_union_e5_graph':int(hits['Graph'][i] or hits['E5'][i]),
                       'e5_graph_top1_agreement':int(idxE[0]==idxG[0]),
                       'e5_graph_top10_overlap_fraction':len(topE&topG)/min(10,len(cids)),
                       'graph_rewired_top10_overlap_mean':rewire_overlap,
                       'e5_top1_margin':float(sE[idxE[0]]-sE[idxE[1]]),
                       'graph_top1_margin':float(sG[idxG[0]]-sG[idxG[1]]),
                       'graph_nonzero_candidate_fraction':float(np.mean(sG!=0)),
                       'graph_allzero':int(np.all(sG==0))}
                    for seed in SEEDS:r[f'rewired_{seed}_s1']=hits[f'Rewired_{seed}'][i]
                    records.append(r)
                task.append({'language':lang,'direction':direction,'queries':len(qids),
                             **{k+'_s1':float(np.mean(v)) for k,v in hits.items()}})
                integrity.append({'language':lang,'direction':direction,'queries':len(qids),'candidates':len(cids),'relevance_rows':len(subset),'aligned_methods':len(mats)})
    df=pd.DataFrame(records); assert len(df)==4155,f'Unexpected query count: {len(df)}'
    df.to_csv(out/'query_level_reliance.csv',index=False)
    per_task=df.groupby(['language','direction'],sort=True).agg(queries=('query_id','size'),e5_s1=('e5_s1','mean'),graph_s1=('graph_s1','mean'),labse_s1=('labse_s1','mean'),tfidf_s1=('tfidf_s1','mean'),graph_unique=('graph_unique_vs_e5','mean'),graph_harm=('graph_harm_if_oracle_switched','mean'),oracle_union=('oracle_union_e5_graph','mean'),top1_agreement=('e5_graph_top1_agreement','mean'),top10_overlap=('e5_graph_top10_overlap_fraction','mean'),graph_rewired_overlap=('graph_rewired_top10_overlap_mean','mean')).reset_index()
    per_task.to_csv(out/'task_complementarity.csv',index=False)
    pd.DataFrame(integrity).to_csv(out/'input_integrity.csv',index=False)
    m=per_task.select_dtypes(include='number').drop(columns='queries').mean().to_dict()
    m={k:float(v) for k,v in m.items()}
    macro={'macro':m,'query_pooled':{'graph_unique_count':int(df.graph_unique_vs_e5.sum()),'graph_harm_count':int(df.graph_harm_if_oracle_switched.sum()),'e5_correct_count':int(df.e5_s1.sum()),'graph_correct_count':int(df.graph_s1.sum()),'oracle_union_count':int(df.oracle_union_e5_graph.sum())},
           'queries':len(df),'global_groups':int(df.group_id.nunique()),'bundle_sha256':sha,'revised_splits_sha256':hashlib.sha256(Path(a.splits).read_bytes()).hexdigest(),'runtime_seconds':time.perf_counter()-start,
           'scope':'Previously inspected validation data. Exploratory. Publisher-observed relevance only. No model training or candidate-test evaluation.',
           'interpretation':'Oracle union uses labels and is not deployable. Graph sensitivity is not graph utility; no independent linguistic validation.'}
    (out/'summary.json').write_text(json.dumps(macro,indent=2),encoding='utf-8')
    (out/'REPORT.md').write_text('# Paper 2 — Exploratory Graph Reliance Audit\n\n'
        +f'Input SHA-256: `{sha}`. Evaluated {len(df):,} validation queries and {df.group_id.nunique():,} global groups.\n\n'
        +f'Equal-task macro E5 S@1: {m["e5_s1"]*100:.4f}%; graph S@1: {m["graph_s1"]*100:.4f}%.\n\n'
        +f'Graph-only-correct/E5-wrong: {m["graph_unique"]*100:.4f}% (macro); graph-wrong/E5-correct: {m["graph_harm"]*100:.4f}% (macro).\n\n'
        +f'Oracle-union E5+graph S@1: {m["oracle_union"]*100:.4f}% (macro), maximum opportunity relative to E5 {100*(m["oracle_union"]-m["e5_s1"]):.4f} percentage points.\n\n'
        +f'E5 vs graph top-1 agreement: {m["top1_agreement"]*100:.3f}% (macro). Top-10 overlap: {m["top10_overlap"]*100:.3f}% (macro).\n\n'
        +'**Limitations:** This is an exploratory, label-based oracle analysis. It does not demonstrate that any trainable selector can identify beneficial queries. Original language validation is pending. Paper 1 validation is previously inspected; no confirmatory claims.\n',encoding='utf-8')
    print(json.dumps({'queries':len(df),'groups':df.group_id.nunique(),'macro':m,'out':str(out)},indent=2))
if __name__=='__main__':main()

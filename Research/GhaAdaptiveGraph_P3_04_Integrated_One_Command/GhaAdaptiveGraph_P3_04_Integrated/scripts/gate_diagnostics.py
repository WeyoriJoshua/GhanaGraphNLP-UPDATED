#!/usr/bin/env python3
"""Post-hoc gate interventions, exact fold-specific graphs, and paired hit changes.
Interventions are diagnostic on trained gated-RGCN checkpoints; not retrained models.
"""
import argparse,json,sys,hashlib,traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from run_paper3 import Encoder,TokenGraph,GraphEncoder,groups,metrics_from_similarity

def save_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2,default=str),encoding='utf8')

@torch.inference_mode()
def predict_gate_variants(model,graph,encoder,ev,device,batch=256):
 """All variants share the same trained checkpoint, E5, graph and held-out candidates."""
 model.eval();edges=graph.edges
 src=torch.as_tensor(edges[:,0],device=device,dtype=torch.long)
 dst=torch.as_tensor(edges[:,1],device=device,dtype=torch.long)
 rel=torch.as_tensor(edges[:,2],device=device,dtype=torch.long)
 h=model.token_vectors(src,dst,rel,len(graph.vocab))
 v={kind:{} for kind in ('learned','gate_off','gate_on','gate_half')};gate={}
 en=ev.english.astype(str).tolist();tg=ev.target.astype(str).tolist();langs=ev.language.astype(str).tolist()
 for role in ('query','passage'):
  for side,texts,labels in (('en',en,['en']*len(en)),('target',tg,langs)):
   embs={name:[] for name in v};ga=[]
   for k in range(0,len(texts),batch):
    base=torch.as_tensor(encoder.encode(texts[k:k+batch],role),dtype=torch.float32,device=device)
    ids=graph.batch(labels[k:k+batch],texts[k:k+batch],device)
    token=F.embedding(ids,h,padding_idx=0)
    mask=(ids!=0).unsqueeze(-1)
    pooled=(token*mask).sum(1)/mask.sum(1).clamp(min=1)
    cov=mask.float().mean(dim=1);avg=(pooled**2).sum(-1,keepdim=True).sqrt()
    g=torch.sigmoid(model.gate_layer(torch.cat([pooled,cov,avg],-1)))
    assert torch.isfinite(g).all(), 'Nonfinite gate activations'
    proj=model.qmap(pooled) if role=='query' else model.pmap(pooled)
    factor=torch.sigmoid(model.alpha)
    versions={'learned':g,'gate_off':torch.zeros_like(g),'gate_on':torch.ones_like(g),'gate_half':torch.full_like(g,0.5)}
    for name,m in versions.items():
     z=F.normalize(base+factor*m*proj,dim=-1)
     if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite '+name+' embedding')
     embs[name].append(z.cpu().numpy())
    ga.append(g.flatten().cpu().numpy())
   key=f'{side}_{role}'
   for name in v:v[name][key]=np.concatenate(embs[name],axis=0)
   gate[key]=np.concatenate(ga)
 return v,gate

def bootstrap_method_pair(query_csv, path, replications=400, seed=20261116):
 """Per-run gate_on/off vs learned group-paired stratified macro bootstrap.
 Report only if query rows have matching group/seed, not across seeds as independent samples.
 """
 if replications<1:return
 df=pd.read_csv(query_csv)
 tasks=sorted(set(zip(df.language,df.direction)))
 grps=sorted(df.overlap_group_id.unique());gidx={x:i for i,x in enumerate(grps)}
 rng=np.random.default_rng(seed);n=len(grps)
 weights=rng.multinomial(n,[1/n]*n,size=replications)
 rows=[]
 for target in ('gate_off_hit1','gate_on_hit1','gate_half_hit1'):
  taskdiff=[];emp=[]
  for lang,direction in tasks:
   f=df[(df.language==lang)&(df.direction==direction)]
   delta=f[target].to_numpy(float)-f.learned_hit1.to_numpy(float)
   gg=f.overlap_group_id.map(gidx).to_numpy(int)
   numer=np.bincount(gg,weights=delta,minlength=n);denom=np.bincount(gg,minlength=n)
   wnum=weights@numer;wden=weights@denom
   taskdiff.append(np.divide(wnum,wden,out=np.zeros_like(wnum,dtype=float),where=wden>0))
   emp.append(float(np.mean(delta)))
  b=np.mean(taskdiff,axis=0)*100
  rows.append({'comparison':target+' minus learned','difference_pp':np.mean(emp)*100,'ci95_low_pp':np.quantile(b,0.025),'ci95_high_pp':np.quantile(b,0.975),'groups':n,'replicates':replications})
 pd.DataFrame(rows).to_csv(path,index=False)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--train',required=True);ap.add_argument('--register',required=True);ap.add_argument('--output',required=True)
 ap.add_argument('--backend',choices=['hash','e5'],default='e5');ap.add_argument('--model',default='intfloat/multilingual-e5-base')
 ap.add_argument('--device',default='cuda');ap.add_argument('--encoder-batch',type=int,default=32)
 ap.add_argument('--max-vocab',type=int,default=6000);ap.add_argument('--max-tokens',type=int,default=12);ap.add_argument('--width',type=int,default=64)
 ap.add_argument('--outer-folds',type=int,default=3);ap.add_argument('--graph-control-seed',type=int,default=8118)
 ap.add_argument('--max-pairs-per-language',type=int,default=0)
 ap.add_argument('--bootstrap',type=int,default=200)
 a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(a.train,dtype=str).fillna('');df=df[df.partition=='train'].copy()
 if a.max_pairs_per_language:
  small=[]
  for lg,sub in df.groupby('language'):
   for _,g in sub.groupby('overlap_group_id',sort=True):
    if sum(len(y) for y in small if isinstance(y,pd.DataFrame) and (y.language==lg).all())>=a.max_pairs_per_language:break
    small.append(g)
  df=pd.concat(small,ignore_index=True)
 df=df.reset_index(drop=True)
 enc=Encoder(a.backend,a.model,a.device,batch=a.encoder_batch)
 reg=pd.read_csv(a.register)
 summary_rows=[];gate_rows=[];changes=[];progress=[]
 for rr in reg.itertuples():
  control=str(rr.control);seed=int(rr.seed);run=Path(rr.run_dir)
  work=out/f'{control}_seed{seed}';work.mkdir(exist_ok=True)
  sentinel=work/'DIAGNOSTICS_COMPLETE.json'
  if sentinel.exists():
   print('SKIP COMPLETED GATE ANALYSIS',run,flush=True)
   progress.append({'control':control,'seed':seed,'status':'REUSED_DIAGNOSTICS','output':str(work)})
   continue
  queryfile=work/'gate_query_diagnostics.csv';taskfile=work/'gate_ablation_tasks.csv';activationfile=work/'gate_activation_summary.csv'
  if queryfile.exists():queryfile.unlink()
  taskrows=[];actrows=[];gatequeryrows=0
  print('GATE ANALYSIS',control,seed,flush=True)
  for fold,(tr,te) in enumerate(GroupKFold(n_splits=a.outer_folds).split(df,groups=groups(df))):
   sub=df.iloc[tr].reset_index(drop=True);ev=df.iloc[te].reset_index(drop=True)
   graph=TokenGraph(sub,max_vocab=a.max_vocab,max_tokens=a.max_tokens)
   if control=='no_edges':graph.edges=np.empty((0,3),dtype=np.int64)
   if control=='rewired':
    rng=np.random.default_rng(a.graph_control_seed+fold)
    for typ in range(4):
     ix=np.where(graph.edges[:,2]==typ)[0]
     if len(ix):graph.edges[ix,0]=rng.permutation(graph.edges[ix,0])
   saved=run/f'outer_{fold:02d}'/'gated_rgcn.pt'
   if not saved.exists():raise FileNotFoundError(saved)
   state=torch.load(saved,map_location='cpu',weights_only=True)
   model=GraphEncoder(graph.num_nodes,enc.dim,a.width,kind='rgcn',gate=True).to(a.device)
   model.load_state_dict(state['state_dict'],strict=True)
   if any(not torch.isfinite(t).all() for t in model.parameters()):raise FloatingPointError(f'Non-finite gated checkpoint {saved}')
   variations,gates=predict_gate_variants(model,graph,enc,ev,a.device)
   for key,vals in gates.items():
    side,role=key.split('_')
    # language for the English side refers to the evaluation pairing language.
    for language,ids in ev.groupby('language').indices.items():
     vv=vals[np.array(ids)]
     actrows.append({'control':control,'seed':seed,'fold':fold,'language':language,'side':side,'role':role,'n':len(vv),
        'mean':float(np.mean(vv)),'std':float(np.std(vv)),'p05':float(np.quantile(vv,.05)),'median':float(np.median(vv)),
        'p95':float(np.quantile(vv,.95)),'frac_below_0p1':float(np.mean(vv<.1)),'frac_above_0p9':float(np.mean(vv>.9))})
   per_fold=run/f'outer_{fold:02d}'/'query_metrics.csv'
   # The archived P3_03 package may retain root all_query_metrics.csv
   # but omit redundant per-fold copies; use root and filter by fold.
   if per_fold.exists():
    saved_queries=pd.read_csv(per_fold,usecols=['pair_id','language','direction','method','hit1'])
   else:
    saved_queries=pd.read_csv(run/'all_query_metrics.csv',usecols=['fold','pair_id','language','direction','method','hit1'])
    saved_queries=saved_queries[saved_queries.fold==fold].drop(columns=['fold'])
   truth=saved_queries.pivot(index=['pair_id','language','direction'],columns='method',values='hit1')
   qrows=[]
   for language,indices in ev.groupby('language').indices.items():
    ix=np.asarray(indices)
    for direction in ('en_to_target','target_to_en'):
     src_side='en' if direction=='en_to_target' else 'target';dest_side='target' if direction=='en_to_target' else 'en'
     src_key=src_side+'_query';dest_key=dest_side+'_passage'
     records={};scores={}
     for name,embs in variations.items():
      similarity=embs[src_key][ix] @ embs[dest_key][ix].T
      rec=metrics_from_similarity(similarity)
      records[name]=rec
      scores[name]={'success1':float(np.mean(rec['success'])),'mrr':float(np.mean(rec['mrr'])),'recall10':float(np.mean(rec['recall10']))}
      taskrows.append({'control':control,'seed':seed,'fold':fold,'language':language,'direction':direction,
                       'intervention':name,'n_queries':len(ix),**scores[name]})
     for j,i in enumerate(ix):
      record=ev.iloc[i];pk=(record.pair_id,language,direction)
      old_learned=int(truth.loc[pk,'gated_rgcn']);new_learned=int(records['learned']['success'][j])
      qrows.append({'control':control,'seed':seed,'fold':fold,'pair_id':record.pair_id,
       'overlap_group_id':record.overlap_group_id,'language':language,'direction':direction,
       'gate_query':float(gates[src_key][i]),'gate_correct_candidate':float(gates[dest_key][i]),
       'learned_hit1':new_learned,'gate_off_hit1':int(records['gate_off']['success'][j]),
       'gate_on_hit1':int(records['gate_on']['success'][j]),'gate_half_hit1':int(records['gate_half']['success'][j]),
       'e5_hit1':int(truth.loc[pk,'e5']),'rgcn_hit1':int(truth.loc[pk,'rgcn']),
       'old_learned_hit1':old_learned,'learned_disagrees_old':int(new_learned!=old_learned)})
   chunk=pd.DataFrame(qrows);chunk.to_csv(queryfile,mode='a',index=False,header=not queryfile.exists());gatequeryrows+=len(chunk)
   del model,variations,gates
   if a.device=='cuda':torch.cuda.empty_cache()
  tq=pd.read_csv(queryfile)
  mismatches=int(tq.learned_disagrees_old.sum())
  if mismatches/len(tq)>0.0005:
   raise AssertionError(f'Gate old-vs-optimized rankings differ in {mismatches}/{len(tq)} queries; do not pool. Investigate.')
  pd.DataFrame(taskrows).to_csv(taskfile,index=False)
  pd.DataFrame(actrows).to_csv(activationfile,index=False)
  # Descriptive gate-behavior analysis: does a high gate correlate with better
  # or worse retrieval relative to the frozen encoder and ungated R-GCN?
  tq['gate_query_band']=pd.cut(tq.gate_query,bins=[-0.001,0.1,0.25,0.5,0.75,0.9,1.001],
       labels=['0–0.10','0.10–0.25','0.25–0.50','0.50–0.75','0.75–0.90','0.90–1.00'])
  tq['gain_vs_e5']=tq.learned_hit1-tq.e5_hit1
  tq['gain_vs_rgcn']=tq.learned_hit1-tq.rgcn_hit1
  behavior=tq.groupby(['language','direction','gate_query_band'],observed=True).agg(
       n=('pair_id','size'),mean_gate=('gate_query','mean'),gain_vs_e5=('gain_vs_e5','mean'),
       gain_vs_rgcn=('gain_vs_rgcn','mean'),learned_success=('learned_hit1','mean')).reset_index()
  behavior['control']=control;behavior['seed']=seed
  behavior.to_csv(work/'gate_behavior_by_activation_band.csv',index=False)
  if a.bootstrap>0:bootstrap_method_pair(queryfile,work/'gate_ablation_bootstrap.csv',a.bootstrap,seed)
  save_json(sentinel,{'status':'COMPLETE','control':control,'seed':seed,'query_rows':len(tq),
    'learned_prediction_disagreements_with_saved':mismatches,
    'warning':'Ablations are posthoc interventions on trained gate checkpoint, not re-trained architecture baselines'})
  progress.append({'control':control,'seed':seed,'status':'COMPLETE','output':str(work),'query_rows':len(tq),'disagreements':mismatches})
  pd.DataFrame(progress).to_csv(out/'GATE_DIAGNOSTIC_REGISTER.csv',index=False)
 # Consolidate already completed outputs as well as newly computed.
 taskcsv=[];activ=[]
 for rr in reg.itertuples():
  folder=out/f'{rr.control}_seed{int(rr.seed)}'
  if (folder/'DIAGNOSTICS_COMPLETE.json').exists():
   taskcsv.append(pd.read_csv(folder/'gate_ablation_tasks.csv'))
   activ.append(pd.read_csv(folder/'gate_activation_summary.csv'))
 if taskcsv:
  alltask=pd.concat(taskcsv,ignore_index=True);alltask.to_csv(out/'all_gate_ablation_tasks.csv',index=False)
  per=(alltask.groupby(['control','seed','intervention','language','direction'],as_index=False)['success1'].mean()
       .groupby(['control','seed','intervention'],as_index=False)['success1'].mean())
  per.to_csv(out/'per_seed_gate_ablation_macro.csv',index=False)
  per.groupby(['control','intervention'],as_index=False).agg(mean=('success1','mean'),sd=('success1','std'),seed_count=('success1','count')).to_csv(out/'gate_ablation_descriptive.csv',index=False)
 if activ:pd.concat(activ,ignore_index=True).to_csv(out/'all_gate_activation_summary.csv',index=False)
 save_json(out/'FINAL_STATUS.json',{'status':'COMPLETED_POSTHOC_GATE_DIAGNOSTICS',
  'run_count':len(reg),'warning':'Posthoc gate interventions do not establish that trained gating improves robustness under a matched retraining design'})
 print('GATE DIAGNOSTICS COMPLETE',out,flush=True)
if __name__=='__main__':main()

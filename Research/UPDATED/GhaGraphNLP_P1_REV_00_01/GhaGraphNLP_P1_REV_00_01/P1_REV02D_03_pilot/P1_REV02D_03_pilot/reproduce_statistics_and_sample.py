import zipfile,json,hashlib,pandas as pd,numpy as np, pathlib, shutil
from scipy.stats import rankdata
import argparse
p=argparse.ArgumentParser(); p.add_argument('--root',type=pathlib.Path,required=True); R=p.parse_args().root;  B=R/'P1_REV02C_benchmark_results.zip'; Z=zipfile.ZipFile(B); A=zipfile.ZipFile(R/'P1_REV00_01_initial_v3.zip'); out=R/'P1_REV02D_03_pilot'; out.mkdir(exist_ok=False); (out/'statistics').mkdir(exist_ok=True); (out/'review').mkdir(exist_ok=True)
q=pd.read_csv(Z.open('query_metrics.csv')); keys=['task','query_id']; base=q[q.method=='binary_idf_graph'].set_index(keys).sort_index(); assert len(base)==4155
for _,x in q.groupby('method'): assert x.set_index(keys).sort_index().index.equals(base.index) and x.set_index(keys).sort_index().group_id.equals(base.group_id)
read=lambda name:pd.read_csv(A.open(next(n for n in A.namelist() if n.endswith('\\'+name))))
queries=read('validation_queries.csv').set_index(keys); candidates=read('validation_candidates.csv').set_index(['task','candidate_id']); rel=read('validation_qrels.csv'); positives=set(map(tuple,rel.loc[rel.relevance>0,['task','query_id','candidate_id']].to_numpy())); assert queries.index.is_unique and candidates.index.is_unique
for x in q.itertuples(): assert int((x.task,x.query_id,x.predicted_top1_id) in positives)==x.success_at_1
# paired group bootstrap, equal-weight task macro, fixed corpus and conditional on query clusters
methods=sorted(q.method.unique()); tasks=sorted(base.index.get_level_values(0).unique()); groups=sorted(base.group_id.unique()); ng=len(groups); gi=pd.Categorical(base.group_id,categories=groups).codes; ti=pd.Categorical(base.index.get_level_values(0),categories=tasks).codes
metrics=['success_at_1','reciprocal_rank']; vals=np.stack([q[q.method==m].set_index(keys).loc[base.index,metrics].to_numpy() for m in methods],axis=1); cnt=np.zeros((ng,len(tasks))); np.add.at(cnt,(gi,ti),1); sums=np.zeros((ng,len(tasks),len(methods),2)); np.add.at(sums,(gi,ti),vals)
point=(sums.sum(0)/cnt.sum(0)[:,None,None]).mean(0); rng=np.random.default_rng(20261208); boot=[]
for k in range(0,5000,100):
 w=rng.multinomial(ng,np.ones(ng)/ng,size=100); den=w@cnt; assert (den>0).all(); numer=(w@sums.reshape(ng,-1)).reshape(100,len(tasks),len(methods),2); boot.append((numer/den[:,:,None,None]).mean(1))
boot=np.concatenate(boot); rows=[]
for i,m in enumerate(methods):
 for j,metric in enumerate(metrics):
  lo,hi=np.quantile(boot[:,i,j],[.025,.975]); rows.append([m,metric,point[i,j],lo,hi])
pd.DataFrame(rows,columns=['method','metric','estimate','ci_low','ci_high']).to_csv(out/'statistics/method_intervals.csv',index=False)
contrasts=[('lexical_em','binary_idf_graph'),('e5_csls','e5_reused_cosine'),('binary_idf_graph','e5_reused_cosine'),('binary_idf_graph','aggregate_table'),('binary_idf_graph','labse'),('lexical_em','e5_csls'),('binary_idf_graph','count_idf_graph')]; rows=[]
for a,b in contrasts:
 i,j=methods.index(a),methods.index(b)
 for k,metric in enumerate(metrics):
  d=point[i,k]-point[j,k]; bs=boot[:,i,k]-boot[:,j,k]; lo,hi=np.quantile(bs,[.025,.975]); p=(1+(np.abs(bs-d)>=abs(d)).sum())/(len(bs)+1); rows.append([a,b,metric,d,lo,hi,p])
# factorial interaction
inds=[methods.index(m) for m in ['binary_idf_graph','binary_path','count_idf_graph','count_path']]; d=point[inds[0],0]-point[inds[1],0]-point[inds[2],0]+point[inds[3],0]; bs=boot[:,inds[0],0]-boot[:,inds[1],0]-boot[:,inds[2],0]+boot[:,inds[3],0]; lo,hi=np.quantile(bs,[.025,.975]); rows.append(['binary_x_idf','factorial_interaction','success_at_1',d,lo,hi,(1+(np.abs(bs-d)>=abs(d)).sum())/(len(bs)+1)])
c=pd.DataFrame(rows,columns=['method_a','method_b','metric','effect','ci_low','ci_high','centered_bootstrap_p']); p=c.centered_bootstrap_p.to_numpy(); order=np.argsort(p); adj=np.empty(len(p)); adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); c['holm_p']=adj; c.to_csv(out/'statistics/paired_contrasts.csv',index=False)
# replace historical direction table with verified task results, no unobserved corrections
pd.read_csv(Z.open('task_metrics.csv')).to_csv(out/'statistics/verified_directional_metrics.csv',index=False)
# dual relevance sample: exact top1 comparisons, SRSWOR within task x publisher outcome stratum, 10/stratum. Sample IDs opaque. 
g=base; l=q[q.method=='lexical_em'].set_index(keys).loc[g.index]; frame=pd.DataFrame({'group_id':g.group_id,'graph_candidate':g.predicted_top1_id,'lexical_candidate':l.predicted_top1_id,'graph_publisher':g.success_at_1,'lexical_publisher':l.success_at_1}).reset_index(); frame['stratum']=np.where(frame.graph_candidate==frame.lexical_candidate,'same_candidate',frame.graph_publisher.astype(str)+'_'+frame.lexical_publisher.astype(str)); rng=np.random.default_rng(20261209); sample=[]; design=[]
for (task,st),part in frame.groupby(['task','stratum'],sort=True):
 n=min(10,len(part)); selected=part.iloc[rng.choice(len(part),n,replace=False)].copy(); selected['N_h']=len(part); selected['n_h']=n; selected['pi']=n/len(part); sample.append(selected); design.append([task,st,len(part),n,n/len(part)])
sample=pd.concat(sample,ignore_index=True); sample['sample_id']=[hashlib.sha256(('query-pilot-v1|'+a+'|'+b).encode()).hexdigest()[:24] for a,b in zip(sample.task,sample.query_id)]; assert sample.sample_id.is_unique
sample.to_csv(out/'review/COORDINATOR_query_sample.csv',index=False); pd.DataFrame(design,columns=['task','stratum','N_h','n_h','pi']).to_csv(out/'review/COORDINATOR_sampling_design.csv',index=False)
items=[]; mapping=[]
for x in sample.itertuples():
 for cid in sorted(set([x.graph_candidate,x.lexical_candidate])):
  item=hashlib.sha256(('item-pilot-v1|'+x.sample_id+'|'+cid).encode()).hexdigest()[:24]; lang=x.task.split('_')[0]; direction='English to '+lang if x.task.endswith('en_to_local') else lang+' to English'; items.append(dict(item_id=item,language=lang,direction=direction,source_text=queries.loc[(x.task,x.query_id),'text'],candidate_text=candidates.loc[(x.task,cid),'text'],decision='',confidence='',reason='')); mapping.append(dict(item_id=item,sample_id=x.sample_id,task=x.task,query_id=x.query_id,candidate_id=cid,is_graph=int(cid==x.graph_candidate),is_lexical=int(cid==x.lexical_candidate)))
items=pd.DataFrame(items); mapping=pd.DataFrame(mapping); assert items.item_id.is_unique; mapping.to_csv(out/'review/COORDINATOR_item_key.csv',index=False)
for lang,sub in items.groupby('language'):
 for reviewer in ['A','B']:
  sub.iloc[rng.permutation(len(sub))].to_csv(out/f'review/{lang}_reviewer_{reviewer}.csv',index=False,encoding='utf-8-sig')
items[['item_id']].assign(decision='',adjudicator='',reason='').to_csv(out/'review/COORDINATOR_final_adjudications.csv',index=False)
print(c.to_string(index=False)); print('sample',len(sample),'items',len(items),items.groupby('language').size().to_dict()); print('same',sum(frame.stratum=='same_candidate'))
# manifest
manifest={'source_benchmark_sha256':hashlib.sha256(B.read_bytes()).hexdigest(),'source_initial_audit_sha256':hashlib.sha256((R/'P1_REV00_01_initial_v3.zip').read_bytes()).hexdigest(),'queries':len(frame),'groups':ng,'bootstrap_replicates':5000,'bootstrap_seed':20261208,'sample_seed':20261209,'sample_queries':len(sample),'review_items':len(items),'all_top1_qrels_checked':len(q),'status':'DIAGNOSTIC_ONLY_HUMAN_JUDGMENTS_PENDING'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))

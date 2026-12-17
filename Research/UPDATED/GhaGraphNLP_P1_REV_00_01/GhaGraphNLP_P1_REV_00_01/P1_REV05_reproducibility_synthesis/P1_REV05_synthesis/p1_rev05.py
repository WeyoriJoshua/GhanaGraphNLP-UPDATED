"""Aggregate evidence verification only; no training, no publication gate clearance."""
import argparse, hashlib, json, zipfile, sys, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
NAMES=dict(initial='P1_REV00_01_initial_v3.zip',audit='P1_REV01B_complete_outputs.zip',geometry='P1_REV01D_geometry_results.zip',reconstruction='P1_REV02A_reconstruction_results.zip',structure='P1_REV02B_structure_results.zip',benchmark='P1_REV02C_benchmark_results.zip',statistics='P1_REV02D_03_pilot.zip',resources='P1_REV04AB_experimental_results.zip',external_audit='P1_REV04C_initial_audit.zip',external='P1_REV04C_FLORES_evaluation_results.zip',overlap_pilot='P1_REV01C_overlap_calibration_pilot.zip')
DIRS=dict(initial='p1_initial_v3',audit='p1_semantic_audit',geometry='p1_rev01d_geometry',reconstruction='p1_rev02a_reconstruction',structure='p1_rev02b_structure',benchmark='p1_rev02c_benchmark',resources='p1_rev04ab',external_acquisition='p1_rev04c_flores_source',external_audit='p1_rev04c_flores_audit',external='p1_rev04c_flores_eval')
M=['success_at_1','success_at_5','success_at_10','recall_at_10','reciprocal_rank','ndcg_at_10','tie_adjusted_success_at_1']
LABEL=dict(binary_idf_graph='Graph (binary-IDF)',flattened_binary_idf='Flattened binary-IDF',lexical_em='Lexical EM',e5_reused_cosine='E5 cosine',e5_csls='E5 + CSLS',labse='LaBSE',minilm='MiniLM',char_tfidf='Character TF-IDF',aggregate_table='Aggregate table',count_idf_graph='Count-IDF graph',count_path='Count paths',binary_path='Binary paths',direct_binary_idf='Direct binary-IDF',shared_token_cosine='Shared-token cosine')
def norm(s):return s.replace('\\','/')
def digest(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def sha(p):
 with open(p,'rb') as f:return digest(f)
def require(x,msg):
 if not x:raise ValueError(msg)
class Z:
 def __init__(self,p):self.z=zipfile.ZipFile(p);self.p=p
 def matches(self,n):return [i for i in self.z.infolist() if not i.is_dir() and (norm(i.filename)==norm(n) or norm(i.filename).endswith('/'+norm(n)))]
 def item(self,n):
  m=self.matches(n);require(len(m)==1,f'{self.p}: {n}: {len(m)} matches');return m[0]
 def j(self,n):return json.loads(self.z.read(self.item(n)))
 def csv(self,n):
  with self.z.open(self.item(n)) as f:return pd.read_csv(f)
 def sha(self,i):
  with self.z.open(i) as f:return digest(f)
def cmp(a,b,k,m,tag,checks):
 require(not a.duplicated(k).any() and not b.duplicated(k).any(),tag+' duplicate keys');a=a.set_index(k).sort_index();b=b.set_index(k).sort_index();require(a.index.equals(b.index),tag+' keys mismatch');err=float(np.max(np.abs(a[m].to_numpy(float)-b[m].to_numpy(float))));require(np.isfinite(err) and err<1e-10,tag+' numeric mismatch '+str(err));checks.append(dict(test=tag,rows=len(a),max_error=err,status='PASS'))
def evaluate(q,t,m,external,checks):
 base=['cohort'] if external else []; k=base+['method','task']; require(not q.duplicated(k+['query_id']).any(),'duplicate query keys')
 for i in (1,5,10):require((q[f'success_at_{i}']==(q.first_relevant_rank<=i)).all(),'rank inconsistency')
 require(np.allclose(q.reciprocal_rank,1/q.first_relevant_rank,atol=1e-12,rtol=0),'MRR inconsistency')
 for _,p in q.groupby(base+['task']):
  sets=[set(x.query_id) for _,x in p.groupby('method')];require(all(s==sets[0] for s in sets),'unequal query sets')
 tt=q.groupby(k)[M].mean().reset_index();mm=tt.groupby(base+['method'])[M].mean().reset_index();cmp(tt,t,k,M,'task '+str(external),checks);cmp(mm,m,base+['method'],M,'macro '+str(external),checks)
 k=base+['task','query_id'];g=q[q.method=='binary_idf_graph'].set_index(k).sort_index();f=q[q.method=='flattened_binary_idf'].set_index(k).sort_index();require(g[['first_relevant_rank','predicted_top1_id']].equals(f[['first_relevant_rank','predicted_top1_id']]),'graph-flat rank/id mismatch');cmp(g.reset_index(),f.reset_index(),k,M,'graph-flat '+str(external),checks)
def boot(q,rep):
 base=q[q.method=='binary_idf_graph'].set_index(['task','query_id']).sort_index();methods=sorted(q.method.unique());tasks=sorted(base.index.get_level_values(0).unique());groups=sorted(base.group_id.unique());ng=len(groups);gi=pd.Categorical(base.group_id,categories=groups).codes;ti=pd.Categorical(base.index.get_level_values(0),categories=tasks).codes;vs=[]
 for m in methods:
  x=q[q.method==m].set_index(['task','query_id']).sort_index();require(x.index.equals(base.index) and x.group_id.equals(base.group_id),'bootstrap group mismatch');vs.append(x[['success_at_1','reciprocal_rank']].to_numpy())
 cnt=np.zeros((ng,len(tasks)));np.add.at(cnt,(gi,ti),1);sums=np.zeros((ng,len(tasks),len(methods),2));np.add.at(sums,(gi,ti),np.stack(vs,axis=1));pt=(sums.sum(0)/cnt.sum(0)[:,None,None]).mean(0);rng=np.random.default_rng(20261208);bs=[]
 for k in range(0,rep,100):
  w=rng.multinomial(ng,np.ones(ng)/ng,size=min(100,rep-k));den=w@cnt;require((den>0).all(),'empty bootstrap task');num=(w@sums.reshape(ng,-1)).reshape(len(w),len(tasks),len(methods),2);bs.append((num/den[:,:,None,None]).mean(1))
 return methods,pt,np.concatenate(bs),ng
def main():
 p=argparse.ArgumentParser();p.add_argument('--archives',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--project-root',type=Path);a=p.parse_args();o=a.output;o.mkdir(parents=True,exist_ok=False);t=o/'tables';t.mkdir();f=o/'figures';f.mkdir();(o/'manifests').mkdir();checks=[];hashes=[];A={};S={};ah={}
 for k,n in NAMES.items():
  path=a.archives/n;require(path.is_file(),'missing '+str(path));A[k]=Z(path);ah[k]=sha(path);print('Read',k,flush=True)
 def verify(k,tag,i):
  z=A[k];raw=z.z.read(i);s=json.loads(raw);S[tag]=(s,hashlib.sha256(raw).hexdigest());(o/'manifests'/f'{tag}.json').write_bytes(raw)
  for n,h in s.get('output_hashes',{}).items():
   ms=z.matches(n);require(len(ms)<=1,'ambiguous '+n);actual=z.sha(ms[0]) if ms else '';status='MATCH' if actual==h else ('MISSING_FROM_TRANSFER' if not ms else 'MISMATCH');hashes.append(dict(stage=tag,file=norm(n),scope='archive',expected=h,actual=actual,status=status));require(status!='MISMATCH',tag+'/'+n+' hash mismatch')
   if a.project_root:
    path=a.project_root/'outputs'/DIRS[tag]/norm(n);actual=sha(path) if path.is_file() else '';status='MATCH' if actual==h else ('MISSING_LOCAL' if not actual else 'MISMATCH');hashes.append(dict(stage=tag,file=norm(n),scope='local',expected=h,actual=actual,status=status));require(status!='MISMATCH',str(path)+' hash mismatch')
 for k in ['initial','audit','geometry','reconstruction','structure','benchmark','resources','external']:verify(k,k,A[k].item('PREFLIGHT_STATUS.json' if k in ['initial','audit'] else 'STATUS.json'))
 for i in A['external_audit'].matches('STATUS.json'):verify('external_audit','external_acquisition' if json.loads(A['external_audit'].z.read(i))['stage']=='ACQUIRED' else 'external_audit',i)
 def link(k,key,b,bkey=None):
  require(S[k][0][key]==(S[b][0][bkey] if bkey else S[b][1]),f'broken manifest link {k}.{key}');checks.append(dict(test=f'{k}.{key} -> {b}.{bkey or "manifest SHA256"}',rows=1,max_error=0,status='PASS'))
 for k in ['reconstruction','structure','benchmark','resources']:link(k,'audit_signature','audit','signature')
 for k in ['structure','benchmark','resources','external']:link(k,'training_sha256','reconstruction','training_sha256')
 for k,key,b in [('structure','reconstruction_status_sha256','reconstruction'),('benchmark','reconstruction_status_sha256','reconstruction'),('benchmark','structure_status_sha256','structure'),('resources','benchmark_status_sha256','benchmark'),('external','benchmark_status_sha256','benchmark'),('external','audit_status_sha256','external_audit'),('external_audit','source_status_sha256','external_acquisition'),('external_audit','benchmark_status_sha256','benchmark')]:link(k,key,b)
 link('external_audit','internal_audit_signature','audit','signature');link('geometry','embedding_sha256','reconstruction','embedding_sha256');link('resources','embedding_sha256','reconstruction','embedding_sha256');link('external','revision','external_acquisition','revision');link('external','revision','external_audit','revision');require(S['geometry'][0]['inventory_sha256']==S['audit'][0]['output_hashes']['text_inventory.csv'],'inventory mismatch')
 if a.project_root:
  for n,h in [('inputs/train.csv',S['benchmark'][0]['training_sha256']),('outputs/p1_semantic_embeddings/semantic_embeddings.npz',S['reconstruction'][0]['embedding_sha256']),('outputs/p1_semantic_embeddings/semantic_manifest.json',S['external_audit'][0]['embedding_manifest_sha256'])]:
   path=a.project_root/n;actual=sha(path) if path.is_file() else '';status='MATCH' if actual==h else ('MISSING_LOCAL' if not actual else 'MISMATCH');hashes.append(dict(stage='upstream',file=n,scope='local',expected=h,actual=actual,status=status));require(status!='MISMATCH',n+' hash mismatch')
 for k,fn,n in [('reconstruction','P1_REV02A_matched_reconstruction.zip','p1_rev02a_reconstruct.py'),('structure','P1_REV02B_weighted_structure.zip','p1_rev02b_structure.py'),('benchmark','P1_REV02C_consolidated_benchmark.zip','p1_rev02c_benchmark.py'),('resources','P1_REV04AB_efficiency_robustness.zip','p1_rev04ab.py'),('external','P1_REV04C_external_generalisation.zip','p1_rev04c.py')]:
  path=a.archives/fn;h=S[k][0]['script_sha256'];actual=''
  if path.is_file():z=Z(path);actual=z.sha(z.item(n))
  status='MATCH' if actual==h else ('MISSING_FROM_TRANSFER' if not actual else 'MISMATCH');hashes.append(dict(stage=k,file=n,scope='code_archive',expected=h,actual=actual,status=status));require(status!='MISMATCH',n+' hash mismatch')
 stat=A['statistics'].j('manifest.json');require(stat['source_benchmark_sha256']==ah['benchmark'] and stat['source_initial_audit_sha256']==ah['initial'],'statistical archive mismatch');(o/'manifests'/'statistics.json').write_text(json.dumps(stat,indent=2),encoding='utf-8');checks.append(dict(test='statistical source archives',rows=2,max_error=0,status='PASS'))
 q=A['benchmark'].csv('query_metrics.csv');qt=A['benchmark'].csv('task_metrics.csv');qm=A['benchmark'].csv('macro_metrics.csv');e=A['external'].csv('query_metrics.csv');et=A['external'].csv('task_metrics.csv');em=A['external'].csv('macro_metrics.csv');require(len(q)==58170 and len(e)==110208,'unexpected query counts');evaluate(q,qt,qm,False,checks);evaluate(e,et,em,True,checks)
 rq=A['reconstruction'].csv('query_metrics.csv');cmp(rq,q[q.method.isin(rq.method.unique())],['method','task','query_id'],M+['first_relevant_rank'],'reconstruction reuse',checks)
 rel=A['audit'].csv('validation_qrels.csv');pos=set(map(tuple,rel.loc[rel.relevance>0,['task','query_id','candidate_id']].to_numpy()));require(all(int((r.task,r.query_id,r.predicted_top1_id) in pos)==r.success_at_1 for r in q.itertuples()),'publisher top1 mismatch');checks.append(dict(test='internal publisher top1 qrels',rows=len(q),max_error=0,status='PASS'))
 gaps=A['external'].csv('generalisation_gaps.csv');g=et[['cohort','method','task','success_at_1']].rename(columns={'success_at_1':'external_s1'}).merge(qt[['method','task','success_at_1']].rename(columns={'success_at_1':'internal_s1'}),on=['method','task'],validate='many_to_one');g['delta_s1']=g.external_s1-g.internal_s1;cmp(g,gaps,['cohort','method','task'],['internal_s1','external_s1','delta_s1'],'external gaps',checks)
 print('Recomputing bootstrap intervals',flush=True);methods,pt,bs,ng=boot(q,5000);saved=A['statistics'].csv('paired_contrasts.csv');rows=[]
 for r in saved.itertuples():
  j=['success_at_1','reciprocal_rank'].index(r.metric)
  if r.method_a=='binary_x_idf':ids=[methods.index(m) for m in ['binary_idf_graph','binary_path','count_idf_graph','count_path']];d=pt[ids,j]@np.array([1,-1,-1,1]);v=bs[:,ids,j]@np.array([1,-1,-1,1])
  else:i,k=methods.index(r.method_a),methods.index(r.method_b);d=pt[i,j]-pt[k,j];v=bs[:,i,j]-bs[:,k,j]
  lo,hi=np.quantile(v,[.025,.975]);rows.append(dict(method_a=r.method_a,method_b=r.method_b,metric=r.metric,effect=d,ci_low=lo,ci_high=hi))
 c=pd.DataFrame(rows);cmp(c,saved,['method_a','method_b','metric'],['effect','ci_low','ci_high'],'internal bootstrap contrasts',checks)
 rows=[];exsaved=A['external'].csv('paired_contrasts.csv')
 for cohort,part in e.groupby('cohort'):
  methods,pt,bs,ng=boot(part,1000)
  for r in exsaved.query('cohort==@cohort').itertuples():
   x,y=r.contrast.split(' - ');i,k=methods.index(x),methods.index(y);lo,hi=np.quantile(bs[:,i,0]-bs[:,k,0],[.025,.975]);rows.append(dict(cohort=cohort,contrast=r.contrast,delta_s1=pt[i,0]-pt[k,0],lower95=lo,upper95=hi,groups=ng))
 ec=pd.DataFrame(rows);cmp(ec,exsaved,['cohort','contrast'],['delta_s1','lower95','upper95','groups'],'external bootstrap contrasts',checks)
 stress=A['resources'].csv('query_stress.csv');sk=['method','condition','task'];sm=['clean_success_at_1','stress_success_at_1','clean_mrr','stress_mrr','top1_same'];require(not stress.duplicated(sk+['query_id']).any(),'stress duplicate');st=stress.groupby(sk)[sm].mean().reset_index();cmp(st,A['resources'].csv('query_stress_task.csv'),sk,sm,'stress task',checks);ss=st.groupby(sk[:2])[sm].mean().reset_index();ss['delta_s1']=ss.stress_success_at_1-ss.clean_success_at_1;cmp(ss,A['resources'].csv('query_stress_macro.csv'),sk[:2],sm+['delta_s1'],'stress macro',checks)
 pool=A['resources'].csv('candidate_pool_stress.csv');pk=['method','fraction','repeat'];pc=['subset_success_at_1','full_matched_success_at_1','subset_reciprocal_rank','full_matched_reciprocal_rank'];pm=pool.groupby(pk)[pc].mean().reset_index();cmp(pm,A['resources'].csv('candidate_pool_macro.csv'),pk,pc,'candidate pool macro',checks)
 lat=A['resources'].csv('latency_summary.csv');storage=A['resources'].csv('storage.csv');raw=A['resources'].csv('latency_raw.csv');lk=['task','method','mode','candidates','fraction','batch_requested','batch_actual'];lr=raw.groupby(lk).seconds.agg(['median','mean','size']).reset_index();lr['median_batch_ms']=lr['median']*1000;lr['mean_batch_ms']=lr['mean']*1000;lr['observations']=lr['size'];cmp(lr,lat,lk,['median_batch_ms','mean_batch_ms','observations'],'latency summaries',checks)
 paired=e[e.cohort=='conservative_sensitivity'].merge(e[e.cohort=='exact_screened'][['method','task','query_id','success_at_1']],on=['method','task','query_id'],suffixes=('_reduced','_full'),validate='one_to_one');require(len(paired)==len(e[e.cohort=='conservative_sensitivity']),'cohort nesting mismatch');matched=paired.groupby(['method','task'])[['success_at_1_reduced','success_at_1_full']].mean().groupby('method').mean().reset_index();matched['delta_s1']=matched.success_at_1_reduced-matched.success_at_1_full
 tables={'partition_counts':A['initial'].csv('partition_counts.csv'),'geometry_internal':A['geometry'].csv('training_geometry.csv'),'overlap_thresholds':A['geometry'].csv('cross_partition_threshold_rates.csv'),'internal_macro':qm,'internal_tasks':qt,'internal_intervals':A['statistics'].csv('method_intervals.csv'),'internal_contrasts':saved,'internal_contrasts_recomputed':c,'rewiring_macro':A['structure'].csv('macro_metrics.csv'),'rewiring_diagnostics':A['structure'].csv('rewiring_diagnostics.csv'),'operator_internal':A['reconstruction'].csv('operator_diagnostics.csv'),'external_audit':A['external_audit'].csv('audit_summary.csv'),'external_macro':em,'external_tasks':et,'external_contrasts':ec,'external_gaps_task':gaps,'external_gaps_macro':g.groupby(['cohort','method'])[['internal_s1','external_s1','delta_s1']].mean().reset_index(),'external_matched_queries':matched,'external_geometry':A['external'].csv('embedding_geometry.csv'),'operator_external':A['external'].csv('operator_diagnostics.csv'),'efficiency_storage':storage,'efficiency_latency':lat,'efficiency_construction':A['resources'].csv('construction.csv'),'efficiency_neural':A['resources'].csv('neural_profile.csv'),'efficiency_score_checks':A['resources'].csv('score_checks.csv'),'robustness_macro':ss,'robustness_changed_only':stress[stress.changed==1].groupby(sk)[sm].mean().groupby(sk[:2]).mean().reset_index(),'candidate_pool_macro':pm}
 for n,d in tables.items():d.to_csv(t/(n+'.csv'),index=False)
 ann=[]
 for k in ['overlap_pilot','geometry','statistics']:
  d=A[k].csv('COORDINATOR_final_adjudications.csv');ann.append(dict(source=k,template_rows=len(d),decisions_in_transferred_template=int(d.decision.notna().sum()),status='CURRENT_REVIEW_EVIDENCE_PENDING'))
 pd.DataFrame(ann).to_csv(o/'annotation_status.csv',index=False);pd.DataFrame(hashes).to_csv(o/'artifact_verification.csv',index=False);pd.DataFrame(checks).to_csv(o/'numerical_verification.csv',index=False)
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
 def save(fig,n):
  fig.tight_layout();fig.savefig(f/(n+'.png'),dpi=300,bbox_inches='tight');fig.savefig(f/(n+'.svg'),bbox_inches='tight');plt.close(fig)
 d=qm.sort_values('success_at_1');fig,ax=plt.subplots(figsize=(8,5.4));ax.barh(d.method.map(LABEL),d.success_at_1*100);ax.set(xlabel='Success@1 (%)',title='Internal validation: ten directional tasks',xlim=(0,100));save(fig,'01_internal_benchmark')
 d=tables['external_gaps_macro'].query("cohort=='exact_screened'").sort_values('external_s1');fig,ax=plt.subplots(figsize=(8.5,6));y=np.arange(len(d));ax.barh(y-.18,d.internal_s1*100,.36,label='Internal Ewe/Twi');ax.barh(y+.18,d.external_s1*100,.36,label='FLORES+ Ewe/Akuapem Twi');ax.set(yticks=y,yticklabels=d.method.map(LABEL),xlabel='Success@1 (%)',xlim=(0,100));ax.legend(loc='lower right');save(fig,'02_cross_corpus')
 cached=lat.query("fraction==1 and batch_actual==1 and mode=='cached_cpu'").groupby('method').median_batch_ms.mean();s=storage.groupby('method').operator_array_bytes.mean()/1024**2;fig,ax=plt.subplots(figsize=(6.5,4))
 for m in ['binary_idf_graph','flattened_binary_idf']:
  ax.scatter(s[m],cached[m],s=65);ax.annotate(LABEL[m],(s[m],cached[m]),xytext=(6,7),textcoords='offset points')
 ax.set(xlabel='Mean operator array payload (MiB)',ylabel='Mean task-median cached latency (ms)',xlim=(0,10),ylim=(0,3));save(fig,'03_storage_latency')
 d=ss.pivot(index='method',columns='condition',values='delta_s1')*100;fig,ax=plt.subplots(figsize=(8,4.8));im=ax.imshow(d,cmap='RdBu',vmin=-11,vmax=11,aspect='auto');ax.set(xticks=range(len(d.columns)),xticklabels=d.columns,yticks=range(len(d)),yticklabels=[LABEL[m] for m in d.index]);
 for i in range(len(d)):
  for j in range(len(d.columns)):ax.text(j,i,f'{d.iloc[i,j]:.2f}',ha='center',va='center',fontsize=9)
 fig.colorbar(im,ax=ax,label='Success@1 change (pp)');save(fig,'04_surface_stress')
 d=tables['geometry_internal'];fig,ax=plt.subplots(figsize=(7,4));ax.bar(d.scope,d.mean_distinct_pair_cosine);ax.set(ylabel='Mean distinct-pair cosine',ylim=(0,1),title='Training-only E5 embedding concentration');save(fig,'05_geometry')
 rw=tables['rewiring_macro'];null=rw[~rw.realisation.isin(['original','translation_removed'])].success_at_1*100;ra=rw.loc[rw.realisation=='original','success_at_1'].iloc[0]*100;fig,ax=plt.subplots(figsize=(7,3.8));ax.scatter(np.arange(1,len(null)+1),null,label='Rewired',s=22);ax.axhline(ra,label='Authentic',linestyle='--');ax.set(xlabel='Rewiring realisation',ylabel='Success@1 (%)',title='Weighted graph alignment intervention');ax.legend();save(fig,'06_rewiring')
 mi=qm.set_index('method').success_at_1;mx=em.query("cohort=='exact_screened'").set_index('method').success_at_1;gg=tables['external_gaps_macro'].query("cohort=='exact_screened'").set_index('method');red=100*(1-s['binary_idf_graph']/s['flattened_binary_idf'])
 claims=[('C01','Corpus',f"{S['audit'][0]['summary']['pairs']:,} pairs; zero detected exact cross-partition keys",'partition_counts.csv; audit manifest','Reported audit; not semantic independence'),('C02','Equivalence','4,155 internal and 7,872 external identical recorded graph/flat outcomes','operator_internal.csv; operator_external.csv; numerical_verification.csv','Ranks and predictions checked; full scores not regenerated'),('C03','Alignment intervention',f'Authentic {ra:.2f}% vs rewired mean {null.mean():.3f}% S@1','rewiring_macro.csv','Conditional alignment dependence; not graph-specific superiority'),('C04','Internal benchmark',f'EM {100*mi["lexical_em"]:.2f}%; graph {100*mi["binary_idf_graph"]:.2f}% S@1','internal_macro.csv','Publisher labels, validation only'),('C05','Efficiency',f'{red:.2f}% smaller graph array payload; flattened faster on measured hardware','efficiency_storage.csv; efficiency_latency.csv','Not complete serialized graph size'),('C06','External reversal',f'EM {100*gg.loc["lexical_em","internal_s1"]:.2f}% to {100*mx["lexical_em"]:.2f}%; E5 {100*mx["e5_reused_cosine"]:.2f}%; graph {100*mx["binary_idf_graph"]:.2f}%','external_gaps_macro.csv','Two languages; candidate/domain/variety/pretraining confounded'),('C07','CSLS',f'External {100*mx["e5_csls"]:.2f}% S@1','external_macro.csv; external_contrasts.csv','Transductive'),('C08','Robustness','Surface stress tests','robustness_macro.csv; robustness_changed_only.csv','Fixed publisher labels, not semantic robustness'),('C09','Geometry','Scope-dependent concentration and effective rank','geometry_internal.csv; external_geometry.csv','Descriptive, not causal'),('C10','Semantic integrity','No clearance','annotation_status.csv; audit manifest','Blocked'),('C11','Human relevance','No adjudicated retrieval result','annotation_status.csv','Blocked'),('C12','Rights and coverage','Nsanku not evaluated; redistribution unresolved','external_acquisition manifest','Blocked for broad claims')]
 pd.DataFrame(claims,columns=['id','area','finding','evidence','claim_boundary']).to_csv(o/'claim_evidence.csv',index=False)
 review=[('Graph novelty/value','C02,C03,C05','Matched graph-lexical control; storage trade-off; alignment intervention','Conditional computational response'),('Linguistic validation','C10,C11','Pilot templates','Outstanding'),('Benchmark design','C01,C04,C06,C07,C08','Common candidates; external diagnostic evaluation','Semantic gate outstanding'),('Artifacts/reproducibility','C01-C12','Hash register, tables, figures','Local-only artifacts and rights pending'),('Absence of GNN','C02,C03','Explicit operator study, not learned GNN','Scope justification; no invented GNN results')]
 pd.DataFrame(review,columns=['issue_summary_not_verbatim','claim_ids','response_evidence','remaining_action']).to_csv(o/'reviewer_issue_matrix_PROVISIONAL.csv',index=False)
 result=dict(stage='SYNTHESIS_COMPLETE_DIAGNOSTIC_ONLY',publication_ready=False,archive_sha256=ah,verification_counts=pd.Series([x['status'] for x in hashes]).value_counts().to_dict(),numerical_checks=len(checks),internal_records=len(q),external_records=len(e),stress_records=len(stress),environment=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform()),limitations=['No raw-score regeneration or re-encoding','Original blank annotation templates only','Missing archive outputs not assumed verified','Reviewer letter unavailable; issue matrix provisional','Pretraining exposure and data rights unresolved','No candidate-test retrieval or Nsanku evaluation'],script_sha256=sha(Path(__file__)))
 result['output_hashes']={p.relative_to(o).as_posix():sha(p) for p in sorted(o.rglob('*')) if p.is_file()};(o/'STATUS.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result['stage'],flush=True)
if __name__=='__main__':main()

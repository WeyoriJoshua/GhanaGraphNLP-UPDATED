"""Locked N1 external diagnostic only. Never reads or scores the candidate-test partition."""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
from types import SimpleNamespace
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'P2_REV_02A_engine'))
import score_engine as e
from alignment_core import build_alignment_graph, lexical_cosine
LOCK='8de88c6b0b9b44ad2af7ed92ef80fd67de275aab30643e2192d13990fbaef055'
ENGINE='a6524bd0d7f22a979a03673fb7d7653ef9da01b8d14d82a80424a3c7195a16ba'
REV='d128750597153bb5987e10b1c3493a34e5a4502a'
SEED=20261209
MODELS=['R0','R1','R2','probe_G','probe_RW','probe_P','probe_F','EG_probe']
COHORTS=['exact_screened','conservative_sensitivity']
def seed(*xs):return int(e.stablehash('|'.join(map(str,xs)))[:15],16)
def rank(s,pos):
    v=max(s[i] for i in pos); i=min(i for i in pos if s[i]==v);return 1+int(np.count_nonzero(s>v))+int(np.count_nonzero(s[:i]==v))
def graph_calc(g,qs,cs,d):
    ve,vl,Be,Bl,T=g; vs,vt,Bs,Bt=(ve,vl,Be,Bl) if d=='en_to_local' else (vl,ve,Bl,Be)
    left=normalize(vs.transform(qs),norm='l1')@normalize(Bs.T,norm='l1'); right=normalize(Bt,norm='l1');cand=normalize(vt.transform(cs),norm='l2').T
    def calc(t,lo,hi):return (normalize(left[lo:hi]@normalize(t if d=='en_to_local' else t.T,norm='l1')@right,norm='l2')@cand).toarray().astype(np.float32)
    return calc

def summarize(df):
    tasks=[]; contrasts=[]; macro={}
    pairs=[('R1','R0'),('R2','R1'),('probe_G','R1'),('probe_G','probe_RW'),('probe_G','probe_P'),('probe_G','probe_F'),('EG_probe','R0')]
    for cohort,x in df.groupby('cohort',sort=True):
        tt=sorted(set(zip(x.language,x.direction))); gg=sorted(x.group_key.unique()); ti={t:i for i,t in enumerate(tt)};gi={g:i for i,g in enumerate(gg)};t=np.array([ti[k] for k in zip(x.language,x.direction)]);g=x.group_key.map(gi).to_numpy();count=np.zeros((len(gg),len(tt)));np.add.at(count,(g,t),1)
        for m in MODELS:
            r=x[m+'_rank'].to_numpy(); vals=[]
            for i,(l,d) in enumerate(tt):
                a=r[t==i];v=[float((a==1).mean()),float((1/a).mean()),float((a<=10).mean())];vals.append(v);tasks.append(dict(cohort=cohort,language=l,direction=d,method=m,queries=len(a),success=v[0],mrr=v[1],hit10=v[2]))
            macro[cohort+'/'+m]=dict(zip(['success','mrr','hit10'],np.mean(vals,axis=0).tolist()))
        rng=np.random.default_rng(SEED);weights=rng.multinomial(len(gg),np.full(len(gg),1/len(gg)),size=2000);den=weights@count;valid=(den>0).all(1);e.require(valid.sum()>=1900,'Insufficient valid bootstrap draws')
        for a,b in pairs:
            ar=x[a+'_rank'].to_numpy();br=x[b+'_rank'].to_numpy();s=(ar==1).astype(float)-(br==1);num=np.zeros_like(count);np.add.at(num,(g,t),s);bs=((weights[valid]@num)/den[valid]).mean(1)*100; delta=float(100*np.mean([s[t==i].mean() for i in range(len(tt))]));lo,hi=np.quantile(bs,[.025,.975]);contrasts.append(dict(cohort=cohort,contrast=a+'-'+b,delta_pp=delta,ci95_low_pp=lo,ci95_high_pp=hi,bootstrap_valid=int(valid.sum()),corrections=int((s==1).sum()),regressions=int((s==-1).sum()),unchanged=int((s==0).sum()),pooled_top1_change_pct=100*float((x[a+'_top1']!=x[b+'_top1']).mean())))
    return pd.DataFrame(tasks),pd.DataFrame(contrasts),macro

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--evidence',type=Path,default=Path('P2_BATCH_C_P1_EVIDENCE.zip'));ap.add_argument('--archive',type=Path,default=Path('New folder.zip'));ap.add_argument('--output',type=Path,default=Path('outputs/P2_REV_BATCH_C2_external'));ap.add_argument('--smoke',action='store_true');args=ap.parse_args();out=args.output
    e.require(e.digest(args.evidence)==LOCK,'Paper 1 evidence hash mismatch');e.require(e.digest(Path(e.__file__))==ENGINE,'Score engine mismatch');train=e.load_data(args.archive)
    with zipfile.ZipFile(args.evidence) as z:
        e.require(hashlib.sha256(z.read('inputs/train.csv')).hexdigest()==e.TRAIN,'Paper 1 train mismatch');p='outputs/p1_rev04c_flores_audit/'; rd=lambda n:pd.read_csv(io.BytesIO(z.read(p+n)),dtype=str,keep_default_na=False);groups=rd('external_groups.csv').rename(columns={'group_id':'overlap_group_id'});cohorts={c:rd(c+'.csv').rename(columns={'local':'target'}).merge(groups,on='pair_id',validate='one_to_one') for c in COHORTS}
    e.require([len(cohorts[c]) for c in COHORTS]==[2024,1912],'Cohort counts');e.require(set(cohorts[COHORTS[1]].pair_id)<=set(cohorts[COHORTS[0]].pair_id),'Subset');
    if args.smoke:
        sel=set(sorted(cohorts[COHORTS[1]].overlap_group_id.unique(),key=e.stablehash)[:8]);cohorts={c:x[x.overlap_group_id.isin(sel)] for c,x in cohorts.items()};sel=set();
        for l in ['Ewe','Twi']:sel.update(sorted(train[train.language==l].overlap_group_id.unique(),key=e.stablehash)[:80])
        train=train[train.overlap_group_id.isin(sel)]
    cfg={'scope':'SMOKE_ONLY_NOT_RESEARCH' if args.smoke else 'EXTERNAL_DIAGNOSTIC_NOT_CONFIRMATORY','evidence_sha256':LOCK,'archive_sha256':e.ARCHIVE,'source_sha256':e.digest(Path(__file__)),'engine_sha256':ENGINE,'revision':REV,'alpha':.06,'beta':.03,'gamma':0.,'probe_gamma':.01,'normalization':'N1','null_replicates':20,'bootstrap':2000,'seed':SEED,'fit_pairs':len(train),'candidate_test_scored':False,'versions':{n:version(n) for n in ['numpy','pandas','scipy','scikit-learn']}}
    if not args.smoke:cfg['versions'].update({n:version(n) for n in ['torch','sentence-transformers','transformers','huggingface-hub']})
    out.mkdir(parents=True,exist_ok=True);cf=out/'CONFIG.json';e.require(not (out/'EXTERNAL_STATUS.json').exists(),'Completed result exists; do not overwrite');
    if cf.exists():e.require(e.load_json(cf)==cfg,'Changed configuration; use new output folder')
    else:e.write_json(cf,cfg)
    enc=e.Encoder(SimpleNamespace(backend='hash-smoke',model='intfloat/multilingual-e5-base',device='cpu' if args.smoke else 'cuda',batch_size=32),out)
    if not args.smoke:
        from sentence_transformers import SentenceTransformer
        enc.model=SentenceTransformer('intfloat/multilingual-e5-base',revision=REV,device='cuda',trust_remote_code=False,local_files_only=True);enc.dim=enc.model.get_sentence_embedding_dimension()
    records=[];diags=[];maxerr=0.;inventory=[]
    for lang in ['Ewe','Twi']:
        tr=train[train.language==lang];graph=e.build_graph(tr);w0,w1,W,_,_=build_alignment_graph(tr,cap=12,max_vocab=2000,iters=5,min_support=2,min_score=.025,top_k=6)
        for d in e.DIRECTIONS:
            vq,vc,w=(w0,w1,W) if d=='en_to_local' else (w1,w0,W.T.tocsr());direct=normalize(w,norm='l1',axis=1);flat=e.flat_operator(graph,d);vec=e.fit_lexical(tr,d);rewired=[]
            for r in range(20):
                sr=seed(SEED,lang,d,'rewire',r);g,diag=e.rewire_translation(graph,sr);rewired.append(g[-1]);diags.append(dict(language=lang,direction=d,rep=r,seed=sr,edge_fraction_changed=1-graph[-1].multiply(g[-1]).nnz/graph[-1].nnz,**diag))
            for cohort,ev0 in cohorts.items():
                ev=ev0[ev0.language==lang];qs,cs,groups,pos=e.inventory(ev,d); qe=enc.encode(qs,'query');ce=enc.encode(cs,'passage');cvec=vec.transform(cs);calc=graph_calc(graph,qs,cs,d);inventory.append(dict(cohort=cohort,language=lang,direction=d,queries=len(qs),candidates=len(cs),fit_pairs=len(tr)))
                for lo in range(0,len(qs),48):
                    hi=min(lo+48,len(qs));q=qs[lo:hi];E=(qe[lo:hi]@ce.T).astype(np.float32);raw=calc(graph[-1],lo,hi);fr=e.flat_score(flat,q,cs);err=float(np.max(abs(raw-fr)));maxerr=max(maxerr,err);e.require(err<=1e-7,'Flat raw score tolerance');G=e.normalized_scores(raw);F=e.normalized_scores(fr);D=e.normalized_scores(lexical_cosine(q,cs,vq,vc,direct,cap=12));C=e.normalized_scores((vec.transform(q)@cvec.T).toarray().astype(np.float32));B=E+.06*D+.03*C;RW=np.mean([e.normalized_scores(calc(t,lo,hi)) for t in rewired],axis=0,dtype=np.float32);pp=[]
                    for r in range(20):
                        P=np.stack([G[j,np.random.default_rng(seed(SEED,lang,d,'perm',r,s)).permutation(len(cs))] for j,s in enumerate(q)]);e.require(np.array_equal(np.sort(P,axis=1),np.sort(G,axis=1)),'Permutation invariant');pp.append(P)
                    P=np.mean(pp,axis=0,dtype=np.float32);sc=dict(R0=E,R1=B,R2=B,probe_G=B+.01*G,probe_RW=B+.01*RW,probe_P=B+.01*P,probe_F=B+.01*F,EG_probe=E+.01*G);e.require(all(np.isfinite(s).all() for s in sc.values()),'Nonfinite score')
                    for j,s in enumerate(q):
                        row=dict(cohort=cohort,language=lang,direction=d,query_key=e.stablehash(s),group_key=groups[lo+j],candidate_count=len(cs));
                        for m,mat in sc.items():row[m+'_rank']=rank(mat[j],pos[lo+j]);row[m+'_top1']=int(mat[j].argmax())
                        records.append(row)
                print('Completed',cohort,lang,d,len(qs),flush=True)
    df=pd.DataFrame(records);e.require(len(df)==sum(x['queries'] for x in inventory),'Query count');e.require(df.R1_rank.equals(df.R2_rank) and df.R1_top1.equals(df.R2_top1),'Zero-weight identity');e.require(len(inventory)==8 and len(diags)==80,'Task/control inventory');
    if not args.smoke:e.require(df.groupby('cohort').size().to_dict()=={'exact_screened':4048,'conservative_sensitivity':3824},'Full query counts')
    task,ct,macro=summarize(df); files={'query_ranks.csv':df,'task_metrics.csv':task,'contrasts.csv':ct,'rewiring_diagnostics.csv':pd.DataFrame(diags),'task_inventory.csv':pd.DataFrame(inventory)}
    for n,x in files.items():x.to_csv(out/n,index=False)
    report={'config':cfg,'query_condition_records':len(df),'macro':macro,'flat_raw_max_abs_error':maxerr,'flat_rank_disagreements':int((df.probe_G_rank!=df.probe_F_rank).sum()),'flat_top1_disagreements':int((df.probe_G_top1!=df.probe_F_top1).sum()),'artifacts':{n:e.digest(out/n) for n in ['CONFIG.json',*files]},'limitations':['No candidate test scoring. FLORES+ prior Paper 1 evaluation and unresolved semantic review.','Training-only fitting, fixed development-derived N1 coefficients; R2 is identical to R1 by construction. Active probe is descriptive, not a tuned deployment policy.','Mean normalized control scores over 20 draws before ranking; not a uniform null.','Cohorts overlap; report separately; 95% group bootstrap intervals are pointwise, conditional, exploratory. No cross-cohort independence assumption.','Observed translations as positives; candidate pools differ between cohorts; no pure domain-shift attribution.']};e.write_json(out/'EXTERNAL_STATUS.json',report)
    zp=out.parent/('P2_REV_BATCH_C2_SMOKE.zip' if args.smoke else 'P2_REV_BATCH_C2_EXTERNAL_RESULTS.zip');
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for n in ['EXTERNAL_STATUS.json',*report['artifacts']]:z.write(out/n,n)
    with zipfile.ZipFile(zp) as z:e.require(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in report['artifacts'].items()),'Output archive hash failure')
    print('EXTERNAL_DIAGNOSTIC_RESULTS:',zp)
if __name__=='__main__':main()

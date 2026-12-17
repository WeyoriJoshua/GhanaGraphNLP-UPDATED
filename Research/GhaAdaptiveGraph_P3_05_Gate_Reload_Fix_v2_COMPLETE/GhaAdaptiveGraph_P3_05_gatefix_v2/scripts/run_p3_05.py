#!/usr/bin/env python3
"""P3_05: paired, group-disjoint, capacity-aware bilingual graph attribution.
Single resumable entrypoint. Development study only; NOT an untouched test.
"""
import argparse,gc,hashlib,json,os,random,time,traceback,sys
import psutil
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
import torch.nn.functional as F
from p3_04_reference import Encoder,TokenGraph,sha,groups,set_seed
from p3_05_models import GraphEncoder05,apply_graph_control,CONTROLS,MODELS

LANGUAGES=('Ewe','Fante','Ga','Kusaal','Twi')


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,default=str),encoding='utf-8')
    tmp.replace(path)


def digest(data):return hashlib.sha256(json.dumps(data,sort_keys=True,default=str).encode()).hexdigest()


def to_numpy(t):return t.detach().float().cpu().numpy()


def require_finite(t,where):
    if not torch.isfinite(t).all():raise FloatingPointError('Nonfinite tensor in '+where)


class PrecomputedEncoder:
    """Frozen embeddings precomputed once and cached on disk across every run.
    Cache never fits vectorizers or language labels and does not access heldout qrels.
    """
    def __init__(self,df,folder,backend,model,device,batch,hash_dim=256):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        self.folder=folder
        self.input_id=digest({'pairs':df.pair_id.astype(str).tolist(),
           'en':df.english.astype(str).tolist(),'target':df.target.astype(str).tolist()})
        spec={'dataset_content_id':self.input_id,'backend':backend,'model':model,
              'hash_dim':hash_dim if backend=='hash' else None,'prefixes':['query: ','passage: '],
              'cache_schema':'p3_05_v1_float32_normed'}
        old=folder/'metadata.json'
        if old.exists():
            meta=json.loads(old.read_text())
            if meta['config']!=spec:raise RuntimeError('Embedding cache incompatible; choose a new --cache-dir')
            print('REUSE FROZEN EMBEDDING CACHE',folder,flush=True)
        else:
            encoder=Encoder(backend,model,device,hash_dim=hash_dim,batch=batch)
            # one encoding for each unique string + role, amortized across seeds/controls/folds
            alltexts=list(dict.fromkeys(df.english.astype(str).tolist()+df.target.astype(str).tolist()))
            for role in ['query','passage']:
                arr=[]
                for start in range(0,len(alltexts),256):
                    arr.append(encoder.encode(alltexts[start:start+256],role))
                np.save(folder/f'{role}.npy',np.concatenate(arr,axis=0))
            (folder/'texts.json').write_text(json.dumps(alltexts,ensure_ascii=False),encoding='utf-8')
            meta={'config':spec,'dimensions':encoder.dim,'unique_texts':len(alltexts),
                  'created_by':'GhaAdaptiveGraph P3_05','trained':False,
                  'note':'Frozen E5 encodings of unlabeled text; no retrieval fitting'}
            write_json(old,meta)
            del encoder;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        self.dim=int(meta['dimensions'])
        texts=json.loads((folder/'texts.json').read_text(encoding='utf-8'))
        self.pos={t:i for i,t in enumerate(texts)}
        self.arrays={role:np.load(folder/f'{role}.npy',mmap_mode='r') for role in ('query','passage')}
        if any(x.shape!=(len(texts),self.dim) for x in self.arrays.values()):
            raise RuntimeError('Corrupt embedding cache dimensions')

    def encode(self,texts,role):
        try:idx=[self.pos[str(x)] for x in texts]
        except KeyError as e:raise RuntimeError('Text missing from frozen encoder cache') from e
        x=np.ascontiguousarray(self.arrays[role][idx],dtype=np.float32)
        if not np.isfinite(x).all():raise FloatingPointError('Nonfinite cached embedding')
        return x


def canonical_metrics(sim):
    """Only ranking function used by ordinary, reloaded and gate-override inference."""
    if sim.ndim!=2 or sim.shape[0]!=sim.shape[1]:raise ValueError('Expected paired square candidates')
    if not np.isfinite(sim).all():raise FloatingPointError('Nonfinite retrieval similarity')
    n=len(sim);rows=np.arange(n)
    top=np.argmax(sim,axis=1)
    truth=sim[rows,rows]
    rank=1+(sim>truth[:,None]).sum(axis=1)+((sim==truth[:,None])&(rows[None,:]<rows[:,None])).sum(axis=1)
    hit=(top==rows).astype(np.int8)
    if not np.array_equal(hit,(rank==1).astype(np.int8)):
        raise AssertionError('Top-1 and rank disagree, including tie behavior')
    return hit,(1/rank).astype(np.float32),(rank<=10).astype(np.int8),top


def as_torch_edges(graph,device):
    return torch.as_tensor(np.ascontiguousarray(graph.edges),dtype=torch.long,device=device).reshape(-1,3)


def train_model(kind,sub,graph,enc,device,args,seed,fold):
    # model/fold seeds identical across graph controls, preventing initialization confounding
    seed_key=int(seed+fold*97+MODELS.index(kind))
    set_seed(seed_key)
    mod=GraphEncoder05(graph.num_nodes,enc.dim,args.width,kind).to(device)
    opt=torch.optim.AdamW(mod.parameters(),lr=args.lr,weight_decay=1e-4)
    edges=as_torch_edges(graph,device)
    en=sub.english.astype(str).tolist();tg=sub.target.astype(str).tolist();langs=sub.language.astype(str).tolist()
    enq=torch.as_tensor(enc.encode(en,'query'),device=device)
    enp=torch.as_tensor(enc.encode(en,'passage'),device=device)
    tgq=torch.as_tensor(enc.encode(tg,'query'),device=device)
    tgp=torch.as_tensor(enc.encode(tg,'passage'),device=device)
    eni=graph.batch(['en']*len(en),en,device);tgi=graph.batch(langs,tg,device)
    logs=[]
    for epoch in range(args.epochs):
        mod.train();order=np.random.permutation(len(sub));total=0.;count=0
        for ib,start in enumerate(range(0,len(sub),args.batch_size)):
            if args.train_max_batches and ib>=args.train_max_batches:break
            ix=torch.as_tensor(order[start:start+args.batch_size],device=device)
            if len(ix)<2:continue
            opt.zero_grad(set_to_none=True)
            hidden=mod.token_vectors(edges);require_finite(hidden,kind+' hidden')
            a=mod(enq[ix],eni[ix],hidden,'query');b=mod(tgp[ix],tgi[ix],hidden,'passage')
            c=mod(tgq[ix],tgi[ix],hidden,'query');d=mod(enp[ix],eni[ix],hidden,'passage')
            label=torch.arange(len(ix),device=device)
            loss=(F.cross_entropy((a@b.T)/0.07,label)+F.cross_entropy((c@d.T)/0.07,label))/2
            require_finite(loss,kind+' loss')
            loss.backward()
            for name,p in mod.named_parameters():
                if p.grad is not None:require_finite(p.grad,kind+' gradient '+name)
            torch.nn.utils.clip_grad_norm_(mod.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            for name,p in mod.named_parameters():require_finite(p,kind+' weight '+name)
            total+=float(loss.detach())*len(ix);count+=len(ix)
        if not count:raise RuntimeError('No training minibatches')
        logs.append({'epoch':epoch+1,'train_loss':total/count,'trained_examples':count,'steps':min(args.train_max_batches if args.train_max_batches else 10**9,(len(sub)+args.batch_size-1)//args.batch_size)})
    return mod,logs,seed_key


@torch.no_grad()
def inference(mod,ev,graph,enc,device,override=None,collect_gates=False,precomputed_hidden=None):
    """Encode with one shared graph aggregation when comparing checkpoint/gate states.

    On CUDA, index_add_ of graph edges can reduce in a different floating-point
    order on separate calls. Those tiny differences can flip near-tied ranks.
    Shared hidden is computed from the trained model, never replaced by zeros or
    detached from a different graph or learned parameter state.
    """
    mod.eval()
    hidden=mod.token_vectors(as_torch_edges(graph,device)) if precomputed_hidden is None else precomputed_hidden
    require_finite(hidden,'inference hidden')
    out={}; gates={}
    for role in ('query','passage'):
        for side,texts,langs in [('en',ev.english.astype(str).tolist(),['en']*len(ev)),
                                 ('target',ev.target.astype(str).tolist(),ev.language.astype(str).tolist())]:
            chunks=[];gchunks=[]
            for start in range(0,len(ev),256):
                end=start+256
                base=torch.as_tensor(enc.encode(texts[start:end],role),device=device)
                ids=graph.batch(langs[start:end],texts[start:end],device)
                result,gate=mod(base,ids,hidden,role,override=override,return_gates=True)
                require_finite(result,'embedding '+mod.kind)
                chunks.append(to_numpy(result))
                if collect_gates:gchunks.append(to_numpy(gate).reshape(-1))
            key=f'{side}_{role}'
            out[key]=np.vstack(chunks)
            if collect_gates:gates[key]=np.concatenate(gchunks)
    return out,gates


def append_gz(path,df):
    df.to_csv(path,mode='a',index=False,header=not Path(path).exists(),compression='gzip')


def evaluation_rows(vectors, ev, fold, model, gate_data=None):
    tasks=[];queries=[]
    for lang,idx in ev.groupby('language').indices.items():
        idx=np.array(idx)
        for direction in ('en_to_target','target_to_en'):
            source='en' if direction=='en_to_target' else 'target'
            target='target' if direction=='en_to_target' else 'en'
            sim=vectors[source+'_query'][idx]@vectors[target+'_passage'][idx].T
            hit,mrr,r10,top=canonical_metrics(sim)
            tasks.append({'fold':fold,'language':lang,'direction':direction,'method':model,
                          'n_queries':len(idx),'success1':float(hit.mean()),'mrr':float(mrr.mean()),'recall10':float(r10.mean())})
            for j,global_i in enumerate(idx):
                row=ev.iloc[global_i]
                q={'fold':fold,'pair_id':row.pair_id,'overlap_group_id':row.overlap_group_id,
                   'language':lang,'direction':direction,'method':model,'hit1':int(hit[j]),
                   'mrr':float(mrr[j]),'recall10':int(r10[j]),'candidate_count':len(idx)}
                if gate_data is not None:
                    q['gate_query']=float(gate_data[source+'_query'][global_i]);q['gate_true_candidate']=float(gate_data[target+'_passage'][global_i])
                queries.append(q)
    return tasks,queries


def integrity_pairing(q):
    if q.duplicated(['fold','pair_id','language','direction','method']).any():
        raise RuntimeError('Duplicate query-level model predictions')
    count=q.groupby(['fold','pair_id','language','direction']).method.nunique()
    if count.nunique()!=1:raise RuntimeError('Incomplete method predictions per query')
    if q.groupby('method').size().nunique()!=1:raise RuntimeError('Incomplete cross-method query coverage')
    return {'n_methods':int(q.method.nunique()),'n_query_records':len(q),
            'n_directional_queries':int(len(count)),'n_unique_pairs':int(q.pair_id.nunique()),
            'n_overlap_groups':int(q.overlap_group_id.nunique())}


def load_train(path,limit):
    df=pd.read_csv(path,dtype=str).fillna('')
    needed={'pair_id','english','target','language','overlap_group_id','partition'}
    if not needed.issubset(df.columns):raise ValueError('Missing columns '+str(needed-set(df.columns)))
    df=df[df.partition=='train'].copy()
    df=df[df.language.isin(LANGUAGES)].copy()
    if df[list(needed)].eq('').any().any():raise ValueError('Null/empty training records')
    if df.pair_id.duplicated().any():raise ValueError('Duplicate IDs')
    if limit:
        # consistent per-language, group-preserving sampling for SOFTWARE tests only
        parts=[]
        for language,s in df.groupby('language'):
            n=0
            for _,g in s.groupby('overlap_group_id',sort=True):
                if n>=limit:break
                parts.append(g);n+=len(g)
        df=pd.concat(parts,ignore_index=True)
    return df.reset_index(drop=True)


def aggregate_tasks(task):
    # Equal weight to ten language×direction tasks, then equal outer folds.
    return task.groupby(['method','language','direction'],as_index=False)['success1'].mean().groupby('method',as_index=False)['success1'].mean()


def run_fold(df,indices,fold,run,args,enc,control,seed,rep):
    train_idx,eval_idx=indices
    train=df.iloc[train_idx].reset_index(drop=True);ev=df.iloc[eval_idx].reset_index(drop=True)
    if set(train.overlap_group_id)&set(ev.overlap_group_id):raise AssertionError('Outer group leakage')
    inner_rows=[]
    for i,(a,b) in enumerate(GroupKFold(args.inner_folds).split(train,groups=groups(train))):
        overlap=len(set(train.iloc[a].overlap_group_id)&set(train.iloc[b].overlap_group_id))
        if overlap:raise AssertionError('Inner group leakage')
        inner_rows.append({'fold':fold,'inner_fold':i,'train_count':len(a),'validation_count':len(b),'shared_groups':0})
    pd.DataFrame(inner_rows).to_csv(run/'inner_integrity.csv',index=False)
    graph=TokenGraph(train,max_vocab=args.max_vocab,max_tokens=args.max_tokens)
    stats=apply_graph_control(graph,control,args.rewire_seed,fold,rep,args.swap_fraction)
    stats['train_pairs']=len(train);stats['eval_pairs']=len(ev)
    write_json(run/'graph_stats.json',stats)
    tasks=[];queries=[];train_histories=[];parameters=[];resource=[]
    e5={}
    for role in ('query','passage'):
        for side,txt in [('en',ev.english.astype(str).tolist()),('target',ev.target.astype(str).tolist())]:
            e5[f'{side}_{role}']=enc.encode(txt,role)
    t,q=evaluation_rows(e5,ev,fold,'e5');tasks.extend(t);queries.extend(q)
    for kind in args.models.split(','):
        kind=kind.strip()
        if not kind:continue
        print('    TRAIN',kind,flush=True)
        t0=time.perf_counter()
        if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
        mod,losses,seed_key=train_model(kind,train,graph,enc,args.device,args,seed,fold)
        if args.device=='cuda':torch.cuda.synchronize()
        resource.append({'method':kind,'train_seconds':time.perf_counter()-t0,
            'rss_bytes_at_train_end':psutil.Process().memory_info().rss,
            'cuda_peak_allocator_bytes':int(torch.cuda.max_memory_allocated()) if args.device=='cuda' else None,
            'device':args.device,'fold':fold})
        parameters.append({'method':kind,'parameters':mod.num_parameters(),
                           'gate_trainable':int(kind=='gated_rgcn'),
                           'trained_seed':seed_key,'fold':fold})
        torch.save({'state_dict':mod.state_dict(),'kind':kind,'width':args.width,
                    'fold':fold,'seed':seed_key,'control':control,'replicate':rep},run/f'{kind}.pt')
        train_histories.extend([dict(method=kind,**x) for x in losses])
        # One authentic trained graph aggregation per checkpoint's full evaluation.
        # Reused for checkpoint replay and posthoc gate interventions, preventing
        # independent CUDA scatter reduction order from confounding comparisons.
        mod.eval()
        with torch.no_grad():
            shared_hidden=mod.token_vectors(as_torch_edges(graph,args.device))
            require_finite(shared_hidden,'saved model graph aggregation')
        vectors,gates=inference(mod,ev,graph,enc,args.device,
            collect_gates=(kind=='gated_rgcn'),precomputed_hidden=shared_hidden)
        t,q=evaluation_rows(vectors,ev,fold,kind,gates if gates else None)
        tasks.extend(t);queries.extend(q)
        if kind=='gated_rgcn':
            state=torch.load(run/f'{kind}.pt',map_location='cpu',weights_only=True)['state_dict']
            reloaded=GraphEncoder05(graph.num_nodes,enc.dim,args.width,kind).to(args.device)
            reloaded.load_state_dict(state,strict=True)
            # Independent verification that checkpoint parameters exactly equal
            # the trained module parameters, not merely that ranks agree.
            state_equal=all(torch.equal(p.detach().cpu(),state[n])
                            for n,p in mod.named_parameters())
            buffers_equal=all(torch.equal(b.detach().cpu(),state[n])
                              for n,b in mod.named_buffers())
            if not (state_equal and buffers_equal):
                raise RuntimeError('Gate saved checkpoint differs from trained model state')
            vv,_=inference(reloaded,ev,graph,enc,args.device,
                           precomputed_hidden=shared_hidden)
            _,qq=evaluation_rows(vv,ev,fold,kind)
            previous={(x['pair_id'],x['direction'],x['language']):x['hit1'] for x in q}
            mismatches=sum(int(x['hit1']!=previous[(x['pair_id'],x['direction'],x['language'])]) for x in qq)
            max_embed_error=max(float(np.max(np.abs(vectors[k]-vv[k]))) for k in vectors)
            if mismatches or max_embed_error > 1e-6:
                raise RuntimeError(f'Gate checkpoint mismatch with shared graph state: '
                                   f'{mismatches} query hits; max embedding error {max_embed_error}')
            # Separately quantify independently recomputed graph-aggregation drift.
            # It is diagnostic only and explicitly reported; a tie flip is not
            # disguised as checkpoint state corruption.
            with torch.no_grad():
                independently_aggregated=reloaded.token_vectors(as_torch_edges(graph,args.device))
                require_finite(independently_aggregated,'independent graph aggregation')
                graph_delta=float((shared_hidden-independently_aggregated).abs().max().item())
            replay_vec,_=inference(reloaded,ev,graph,enc,args.device,
                precomputed_hidden=independently_aggregated)
            _,replay_q=evaluation_rows(replay_vec,ev,fold,kind)
            replay_hit_flips=sum(int(x['hit1']!=previous[(x['pair_id'],x['direction'],x['language'])])
                                 for x in replay_q)
            write_json(run/'gate_recheck.json',{'matching_query_hits':len(qq),
                'checkpoint_shared_graph_top1_mismatches':mismatches,
                'checkpoint_shared_graph_max_embedding_error':max_embed_error,
                'state_dict_exact_match':state_equal and buffers_equal,
                'independent_graph_aggregation_max_abs_difference':graph_delta,
                'independent_aggregation_top1_flips':replay_hit_flips,
                'shared_graph_required_for_posthoc_comparison':True,
                'same_ranker':'canonical_metrics',
                'note':'CUDA graph scatter summation may vary; independent reaggregation drift is recorded, not hidden.'})
            for name,override in [('gate_off_posthoc',0.0),('gate_half_posthoc',0.5),('gate_open_posthoc',1.0)]:
                vec,_=inference(reloaded,ev,graph,enc,args.device,override=override,
                                 precomputed_hidden=shared_hidden)
                a,b=evaluation_rows(vec,ev,fold,name);tasks.extend(a);queries.extend(b)
            del reloaded, independently_aggregated, replay_vec
        del shared_hidden
        del mod
        if args.device=='cuda':torch.cuda.empty_cache()
    pd.DataFrame(train_histories).to_csv(run/'training_histories.csv',index=False)
    pd.DataFrame(parameters).to_csv(run/'parameter_counts.csv',index=False)
    pd.DataFrame(resource).to_csv(run/'resource_phases.csv',index=False)
    pd.DataFrame(tasks).to_csv(run/'task_metrics.csv',index=False)
    q=pd.DataFrame(queries)
    integrity=integrity_pairing(q)
    q.to_csv(run/'query_metrics.csv.gz',index=False,compression='gzip')
    del q
    write_json(run/'INTEGRITY.json',integrity)
    return stats,integrity


def bootstrap_differences(delta,groups_array,tasks_array,replicates,seed):
    """Group bootstrap of equal-task macro Success@1 paired differences."""
    if not replicates:return (float(np.mean(delta)*100),np.nan,np.nan)
    gf=pd.DataFrame({'g':groups_array,'task':tasks_array,'d':delta})
    tasks=sorted(gf.task.unique());grp=sorted(gf.g.unique());gi={g:i for i,g in enumerate(grp)}
    num=np.zeros((len(tasks),len(grp)));den=np.zeros_like(num)
    for k,task in enumerate(tasks):
        f=gf[gf.task==task].groupby('g').d.agg(['sum','count'])
        for g,row in f.iterrows():j=gi[g];num[k,j]=row['sum'];den[k,j]=row['count']
    point=np.mean([num[i].sum()/den[i].sum() for i in range(len(tasks))])*100
    rng=np.random.default_rng(seed)
    w=rng.multinomial(len(grp),np.ones(len(grp))/len(grp),size=replicates)
    vals=np.divide(w@num.T,w@den.T,out=np.full((replicates,len(tasks)),np.nan),where=(w@den.T)>0)
    if not np.isfinite(vals).all():raise RuntimeError('Bootstrap produced missing tasks; increase groups')
    d=vals.mean(axis=1)*100
    return point,float(np.quantile(d,.025)),float(np.quantile(d,.975))


def read_config_queries(record,args):
    folder=Path(record['path'])
    qs=[pd.read_csv(folder/f'outer_{fold:02d}'/'query_metrics.csv.gz') for fold in range(args.outer_folds)]
    q=pd.concat(qs,ignore_index=True)
    integrity=integrity_pairing(q)
    if integrity['n_unique_pairs']!=len(df_global):
        raise RuntimeError('Unexpected held-out pair total in '+record['name'])
    return q


def analyze(root,register,args):
    """Recompute output from completed fold files, streaming one configuration at a time.

    Never retain all fifteen large query-level data frames simultaneously. This
    permits analysis on a Windows laptop without GPU memory or huge CPU RAM.
    """
    summary=[];all_tasks=[];contrasts=[];behavior=[]
    regmap={x['name']:x for x in register}
    for rec in register:
        base=Path(rec['path']);frames=[]
        for fold in range(args.outer_folds):
            folder=base/f'outer_{fold:02d}'
            if not (folder/'COMPLETED.json').exists():raise RuntimeError('Missing completed fold '+str(folder))
            frames.append(pd.read_csv(folder/'task_metrics.csv'))
        t=pd.concat(frames,ignore_index=True)
        macro=aggregate_tasks(t)
        for row in macro.itertuples():
            summary.append({'control':rec['control'],'replicate':rec['replicate'],
                            'seed':rec['seed'],'method':row.method,'success1':row.success1})
        t['seed']=rec['seed'];t['control']=rec['control'];t['replicate']=rec['replicate']
        all_tasks.append(t)
    out=pd.DataFrame(summary)
    out.to_csv(root/'per_configuration_macro.csv',index=False)
    out.groupby(['control','replicate','method'],as_index=False).agg(
        mean=('success1','mean'),sd=('success1','std'),n_seeds=('seed','count')
    ).to_csv(root/'control_descriptive.csv',index=False)
    pd.concat(all_tasks,ignore_index=True).to_csv(root/'all_task_metrics.csv',index=False)
    gatecomp=[('gated_vs_rgcn','gated_rgcn','rgcn'),
        ('gated_vs_fixedhalf','gated_rgcn','fixedhalf_rgcn'),
        ('gated_vs_capacity','gated_rgcn','capacity_mlp'),
        ('rgcn_vs_capacity','rgcn','capacity_mlp'),
        ('sage_vs_capacity','sage','capacity_mlp'),
        ('gate_open_posthoc_vs_learned','gate_open_posthoc','gated_rgcn')]
    def gate_behavior(q,rec):
        if 'gated_rgcn' not in set(q.method):return
        for ref in ['e5','rgcn','capacity_mlp']:
            paired=pair_queries(q,'gated_rgcn',q,ref,keep_gate=True)
            paired['gate_band']=pd.cut(paired.gate_query,[-.001,.1,.25,.5,.75,.9,1.001],include_lowest=True)
            for (lang,direction,band),f in paired.groupby(['language','direction','gate_band'],observed=True):
                behavior.append({'seed':rec['seed'],'control':rec['control'],
                    'replicate':rec['replicate'],'language':lang,'direction':direction,
                    'gate_band':str(band),'comparison':'gated minus '+ref,
                    'count':len(f),'mean_gate':f.gate_query.mean(),
                    'difference_pp':f.delta.mean()*100})
    for seed in [int(x) for x in args.seeds.split(',')]:
        orig=regmap.get(f'original_seed{seed}')
        if orig is None:continue
        source=read_config_queries(orig,args)
        gate_behavior(source,orig)
        original_methods=set(source.method)
        for title,m1,m2 in gatecomp:
            if m1 not in original_methods or m2 not in original_methods:continue
            joined=pair_queries(source,m1,source,m2)
            effect,lo,hi=bootstrap_differences(joined.delta.values,
                joined.overlap_group_id.values,joined.task.values,args.bootstrap,seed+179)
            contrasts.append({'seed':seed,'contrast':title,'comparison':m1+' minus '+m2,
                'difference_pp':effect,'ci95_low_pp':lo,'ci95_high_pp':hi,
                'n_queries':len(joined),'n_groups':joined.overlap_group_id.nunique()})
        for control in ['no_edges','cross_removed']+[f'typed_rewired_rep{i}' for i in range(args.rewire_replicates)]:
            other=regmap.get(f'{control}_seed{seed}')
            if other is None:continue
            cand=read_config_queries(other,args)
            gate_behavior(cand,other)
            common=original_methods & set(cand.method)
            for method in ['capacity_mlp','sage','rgcn','gated_rgcn','fixedhalf_rgcn']:
                if method not in common:continue
                joined=pair_queries(source,method,cand,method)
                effect,lo,hi=bootstrap_differences(joined.delta.values,
                    joined.overlap_group_id.values,joined.task.values,args.bootstrap,seed+197)
                contrasts.append({'seed':seed,'contrast':'original_vs_'+control,
                    'comparison':method+' original minus '+control,
                    'difference_pp':effect,'ci95_low_pp':lo,'ci95_high_pp':hi,
                    'n_queries':len(joined),'n_groups':joined.overlap_group_id.nunique()})
            del cand
        del source
    c=pd.DataFrame(contrasts)
    c.to_csv(root/'paired_structural_and_gate_contrasts.csv',index=False)
    if len(c):
        c.groupby(['contrast','comparison'],as_index=False).agg(
            seed_mean_pp=('difference_pp','mean'),seed_sd_pp=('difference_pp','std'),
            n_seeds=('seed','count')
        ).to_csv(root/'seed_level_effects.csv',index=False)
    pd.DataFrame(behavior).to_csv(root/'gate_behavior_by_band.csv',index=False)
    return len(summary),len(contrasts)


def pair_queries(left,method_l,right,method_r,keep_gate=False):
    keys=['fold','pair_id','language','direction']
    l=left[left.method==method_l].copy()
    r=right[right.method==method_r].copy()
    cols=keys+['overlap_group_id','hit1']+(['gate_query','gate_true_candidate'] if keep_gate and 'gate_query' in l else [])
    a=l[cols].rename(columns={'hit1':'left_hit'})
    b=r[keys+['overlap_group_id','hit1']].rename(columns={'hit1':'right_hit','overlap_group_id':'right_group'})
    p=a.merge(b,on=keys,how='outer',validate='one_to_one',indicator=True)
    if len(p)!=len(a) or len(p)!=len(b) or not (p['_merge']=='both').all():
        raise RuntimeError('Unmatched query IDs in paired contrast')
    if not (p.overlap_group_id==p.right_group).all():raise AssertionError('Inconsistent group labels')
    p['delta']=p.left_hit-p.right_hit
    p['task']=p.language.astype(str)+'|'+p.direction.astype(str)
    return p


def args_main():
    p=argparse.ArgumentParser(description='GhaAdaptiveGraph P3_05 unified capacity+topology+gate controls')
    p.add_argument('--train',default='inputs/train.csv');p.add_argument('--output',default='outputs/p3_05_full')
    p.add_argument('--cache-dir',default='outputs/p3_05_cache')
    p.add_argument('--backend',choices=['e5','hash'],default='e5');p.add_argument('--model',default='intfloat/multilingual-e5-base')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--encoder-batch',type=int,default=32)
    p.add_argument('--seeds',default='20261113,20261114,20261115');p.add_argument('--controls',default='original,typed_rewired,cross_removed,no_edges')
    p.add_argument('--rewire-replicates',type=int,default=2);p.add_argument('--rewire-seed',type=int,default=8118)
    p.add_argument('--swap-fraction',type=float,default=1.0)
    p.add_argument('--outer-folds',type=int,default=3);p.add_argument('--inner-folds',type=int,default=2)
    p.add_argument('--epochs',type=int,default=6);p.add_argument('--train-max-batches',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=128);p.add_argument('--max-vocab',type=int,default=6000)
    p.add_argument('--max-tokens',type=int,default=12);p.add_argument('--width',type=int,default=64);p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--bootstrap',type=int,default=300);p.add_argument('--models',default=','.join(MODELS))
    p.add_argument('--max-pairs-per-language',type=int,default=0,help='Nonzero is software smoke test, NOT publishable')
    return p.parse_args()


def main():
    global df_global
    args=args_main();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    if args.outer_folds<2 or args.inner_folds<2:raise ValueError('Need >=2 folds')
    if args.rewire_replicates<1 or args.rewire_replicates>10:raise ValueError('Rewire replicates must be 1..10')
    if not (0<args.swap_fraction<=4):raise ValueError('Swap fraction must lie in (0,4]')
    seeds=[int(x) for x in args.seeds.split(',')]
    if len(seeds)!=len(set(seeds)):raise ValueError('Duplicate seeds')
    controls=[x.strip() for x in args.controls.split(',')]
    if len(controls)!=len(set(controls)) or not set(controls).issubset(CONTROLS):raise ValueError('Invalid controls')
    mods=[x.strip() for x in args.models.split(',')]
    if not set(mods).issubset(MODELS):raise ValueError('Invalid models')
    if 'gated_rgcn' not in mods:raise ValueError('Gate-specific audit requires gated_rgcn')
    if 'capacity_mlp' not in mods:raise ValueError('Capacity-matched control required')
    df_global=load_train(args.train,args.max_pairs_per_language)
    if df_global.overlap_group_id.nunique()<args.outer_folds:raise ValueError('Insufficient overlap groups')
    source_hash=sha(args.train)
    spec={k:v for k,v in vars(args).items() if k not in ('output','cache_dir','train','device','encoder_batch')}
    spec['input_sha256']=source_hash;spec['effective_pairs']=len(df_global)
    spec['script_hashes']={x.name:sha(x) for x in [Path(__file__),Path(__file__).parent/'p3_05_models.py',Path(__file__).parent/'p3_04_reference.py']}
    cfg_hash=digest(spec)
    spec_path=out/'P3_05_CONFIG.json'
    if spec_path.exists():
        old=json.loads(spec_path.read_text())
        if old['config_hash']!=cfg_hash:raise RuntimeError('Output has incompatible configuration; choose a new --output')
    else:write_json(spec_path,{'config_hash':cfg_hash,'parameters':spec,'device':args.device,
                            'notes':'No previously trained P3_04 checkpoints reused under new architectures'})
    enc=PrecomputedEncoder(df_global,args.cache_dir,args.backend,args.model,args.device,args.encoder_batch)
    folds=list(GroupKFold(n_splits=args.outer_folds).split(df_global,groups=groups(df_global)))
    settings=[]
    for ctrl in controls:
        if ctrl=='typed_rewired':settings.extend((ctrl,i) for i in range(args.rewire_replicates))
        else:settings.append((ctrl,0))
    register=[];start=time.perf_counter()
    for control,rep in settings:
        for seed in seeds:
            name=('typed_rewired_rep'+str(rep) if control=='typed_rewired' else control)+f'_seed{seed}'
            folder=out/name;folder.mkdir(exist_ok=True)
            rspec={'base_config':cfg_hash,'control':control,'replicate':rep,'seed':seed}
            rhash=digest(rspec)
            record={'name':name,'control':control,'replicate':rep,'seed':seed,
                    'path':str(folder),'run_config_hash':rhash,'status':'INCOMPLETE'}
            try:
                for fold,idx in enumerate(folds):
                    frun=folder/f'outer_{fold:02d}';frun.mkdir(exist_ok=True)
                    done=frun/'COMPLETED.json'
                    if done.exists():
                        old=json.loads(done.read_text())
                        required=['task_metrics.csv','query_metrics.csv.gz','training_histories.csv','parameter_counts.csv','resource_phases.csv','INTEGRITY.json','graph_stats.json'] + [f'{model}.pt' for model in mods]
                        if old.get('config_hash')!=rhash or not all((frun/p).exists() for p in required):
                            raise RuntimeError('Completed fold failed provenance/expected-files check '+str(frun))
                        if old.get('checkpoint_sha256')!={model:sha(frun/f'{model}.pt') for model in mods}:
                            raise RuntimeError('Checkpoint SHA-256 mismatch on resume: '+str(frun))
                        print('RESUME',name,'fold',fold,flush=True)
                        continue
                    print('P3_05',name,'fold',fold,flush=True)
                    fold_start=time.perf_counter()
                    stats,integ=run_fold(df_global,idx,fold,frun,args,enc,control,seed,rep)
                    write_json(done,{'status':'COMPLETE','config_hash':rhash,'elapsed_seconds':time.perf_counter()-fold_start,
                                     'checkpoint_sha256':{model:sha(frun/f'{model}.pt') for model in mods},
                                     'graph_stats':stats,'evaluation':integ})
                write_json(folder/'COMPLETED.json',{'status':'COMPLETE','config_hash':rhash,'folds':args.outer_folds})
                record['status']='COMPLETE'
            except Exception as err:
                record['error']=str(err);record['traceback']=traceback.format_exc()
                register.append(record)
                pd.DataFrame(register).to_csv(out/'RUN_REGISTER.csv',index=False)
                write_json(out/'FINAL_STATUS.json',{'status':'FAILED_OR_INTERRUPTED','completed':sum(x['status']=='COMPLETE' for x in register),
                    'requested':len(settings)*len(seeds),'last_failure':record,'resume_instructions':'Rerun identical command; do not delete completed folds.'})
                raise
            register.append(record)
            pd.DataFrame(register).to_csv(out/'RUN_REGISTER.csv',index=False)
    try:
        nmodels,ncontrasts=analyze(out,register,args)
        write_json(out/'FINAL_STATUS.json',{'status':'COMPLETED_EXPLORATORY_P3_05','requested_configurations':len(settings)*len(seeds),
             'complete_configurations':len(register),'outer_folds_per_config':args.outer_folds,
             'per_config_method_records':nmodels,'paired_contrasts':ncontrasts,'elapsed_seconds':time.perf_counter()-start,
             'input_sha256':source_hash,'config_hash':cfg_hash,'backend':args.backend,
             'smoke_test_only':args.backend=='hash' or args.max_pairs_per_language>0,
             'limitations':['Development-only: no protected test','Three seeds do not create independent datasets',
             'Graph is training-derived token co-occurrence, not verified alignment','No independent language-expert judgments',
             'Rewiring preserves binary typed directed degrees and reciprocal relationships, not weighted frequency counts',
             'CapacityMLP matches R-GCN tensor shapes but not every gradient distribution or inductive bias',
             'Fixed-half and learned gate have a small active parameter-budget difference',
             'Group bootstrap is conditional on trained seeds and corpus; no model-selection nested CV',
             'Gating posthoc overrides are diagnostic only; fixedhalf architecture is separately retrained']})
        print('P3_05 COMPLETE',out,flush=True)
    except Exception:
        write_json(out/'FINAL_STATUS.json',{'status':'INCOMPLETE_ANALYSIS','message':traceback.format_exc(),
           'note':'Training folds preserved; rerun identical command after fixing analysis.'})
        raise

if __name__=='__main__':main()

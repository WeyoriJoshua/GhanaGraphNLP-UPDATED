"""External diagnostic evaluation. No external fitting or candidate-test scoring."""
import argparse, csv, gc, json, re, sys, time, platform
from pathlib import Path
from collections import defaultdict, Counter
from urllib.request import urlopen, Request
from urllib.parse import quote
import numpy as np
from core import (sha,sid,canonical,identity,fingerprint,read_csv,write_csv,dump,load_pairs,build_candidates,Union,LANGS)
from p1_rev02a_reconstruct import lexical,csls
from p1_rev02c_benchmark import MODELS,OLD,FIELDS,verify_files,char_model,token_score,evaluate,aggregate

E5='d128750597153bb5987e10b1c3493a34e5a4502a'
MODELS={**MODELS,'e5_reused_cosine':('intfloat/multilingual-e5-base',E5,512)}
CODES={'Ewe':{'ewe','ee'},'Fante':{'fat','fante'},'Ga':{'gaa','ga'},'Kusaal':{'kus','kusaal'},'Twi':{'twi','tw','aka','akan'}}
COLS=['dataset','language','pair_id','english','local','source_id','document','variety']
EXPECTED={'flores':{'Ewe','Twi'},'nsanku':set(LANGS)}
METHODS=OLD|{'labse','minilm','char_tfidf','shared_token_cosine'}

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def fresh(p):
    p=Path(p); p.mkdir(parents=True,exist_ok=False); return p
def outcsv(p,rows,fields=None):
    if fields is None:
        if not rows: return
        fields=list(rows[0])
    write_csv(p,rows,fields)
def hashes(root): return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='STATUS.json'}
def fetch(url):
    with urlopen(Request(url,headers={'User-Agent':'GhaGraphNLP-research/1.0','Accept':'application/vnd.github+json'}),timeout=90) as f: return f.read()
def jsonurl(url): return json.loads(fetch(url))
def row(dataset,lang,source_id,en,lo,doc='',variety=''):
    en,lo=canonical(en),canonical(lo)
    if not en or not lo or not str(source_id).strip(): raise ValueError('Blank source ID/text')
    return dict(dataset=dataset,language=lang,pair_id=sid(dataset,lang,str(source_id)),english=en,local=lo,source_id=str(source_id),document=doc,variety=variety)
def validate_pairs(rows,dataset):
    if not rows or {r['language'] for r in rows}!=EXPECTED[dataset]: raise ValueError('Missing expected language scope')
    if len({r['pair_id'] for r in rows})!=len(rows): raise ValueError('Duplicate source IDs')
    if any(r['dataset']!=dataset or not r['english'] or not r['local'] for r in rows): raise ValueError('Invalid source records')
    return rows

def flores_join(en,lo,lang):
    def index(rs,code):
        d={}
        for r in rs:
            if r['iso_639_3']!=code or r['iso_15924']!='Latn' or r['split']!='devtest': raise ValueError('Unexpected FLORES metadata')
            k=str(r['id']);
            if k in d: raise ValueError('Duplicate FLORES ID')
            d[k]=r
        return d
    x=index(en,'eng'); y=index(lo,{'Ewe':'ewe','Twi':'twi'}[lang])
    if set(x)!=set(y) or len(x)!=1012: raise ValueError('Expected 1012 identical devtest IDs')
    glot={'Ewe':'ewee1241','Twi':'akua1239'}[lang]
    if any(v['glottocode']!=glot for v in y.values()): raise ValueError('Unexpected local variety')
    rows=[]
    for k in sorted(x):
        if x[k].get('url')!=y[k].get('url'): raise ValueError('FLORES source URL mismatch')
        rows.append(row('flores',lang,k,x[k]['text'],y[k]['text'],x[k].get('url',''),glot))
    return rows

def acquire_flores(a):
    from huggingface_hub import HfApi,hf_hub_download
    if not a.accept_terms: raise ValueError('Accept the FLORES+ terms on Hugging Face, then use --accept-terms')
    api=HfApi(); repo='openlanguagedata/flores_plus'; revision=api.dataset_info(repo,revision=a.revision or 'main').sha
    names=api.list_repo_files(repo,repo_type='dataset',revision=revision)
    paths={}
    for code in ('eng','ewe','twi'):
        matches=[n for n in names if re.fullmatch(r'devtest/'+code+r'_Latn(?:_[a-z0-9]+)?\.jsonl',n)]
        if code=='twi' and len(matches)>1: matches=[n for n in matches if 'akua1239' in n]
        if len(matches)!=1: raise ValueError(f'Cannot identify unique FLORES {code} file: {matches}')
        paths[code]=matches[0]
    out=fresh(a.output); raw=out/'raw'; raw.mkdir(); data={}; files={}
    import shutil
    for code,path in paths.items():
        p=Path(hf_hub_download(repo,path,repo_type='dataset',revision=revision)); target=raw/(code+'.jsonl'); shutil.copyfile(p,target)
        data[code]=[json.loads(s) for s in target.read_text(encoding='utf-8-sig').splitlines() if s.strip()]; files[code]=dict(path=path,sha256=sha(target))
    rows=validate_pairs(flores_join(data['eng'],data['ewe'],'Ewe')+flores_join(data['eng'],data['twi'],'Twi'),'flores')
    outcsv(out/'external_pairs.csv',rows,COLS)
    dump(out/'STATUS.json',dict(stage='ACQUIRED',dataset='flores',revision=revision,source='https://huggingface.co/datasets/openlanguagedata/flores_plus',permission_note='User confirmed acceptance of dataset access conditions; CC BY-SA 4.0; no public raw redistribution',source_files=files,counts=dict(Counter(r['language'] for r in rows)),output_hashes=hashes(out)))
    print('ACQUIRED FLORES',len(rows),revision)

def discover_nsanku(a):
    # Metadata-only; no Bible text downloads before permission.
    base='https://api.github.com/repos/GhanaNLP/nsanku'
    rev=jsonurl(base+'/commits/'+quote(a.revision or 'main',safe=''))['sha']
    items=jsonurl(base+'/git/trees/'+rev+'?recursive=1')
    if items.get('truncated'): raise ValueError('Truncated GitHub tree')
    paths=[x['path'] for x in items['tree'] if x['type']=='blob' and x['path'].startswith('input/') and x['path'].lower().endswith('.csv')]
    if not paths: raise ValueError('No reference CSVs in input/')
    out=fresh(a.output); mapping={}
    for lang,codes in CODES.items():
        candidates=[p for p in paths if set(re.split(r'[^a-z]+',Path(p).stem.lower()))&codes and set(re.split(r'[^a-z]+',Path(p).stem.lower()))&{'en','eng','english'}]
        mapping[lang]={'path':candidates[0] if len(candidates)==1 else '', 'english_column':'','local_column':'','id_column':'','document_column':'','variety':'','candidate_paths':candidates}
    dump(out/'nsanku_mapping.json',dict(revision=rev,permission_note='',languages=mapping)); dump(out/'discovery.json',dict(revision=rev,reference_csvs=paths))
    print('DISCOVERY_COMPLETE; review nsanku_mapping.json and permission requirements')

def nsanku_inputs(mapping):
    if not re.fullmatch('[0-9a-f]{40}',mapping['revision']): raise ValueError('Pin an exact Nsanku commit')
    if not mapping.get('permission_note','').strip(): raise ValueError('Document actual permission from rights holder before downloading text')
    if set(mapping['languages'])!=set(LANGS): raise ValueError('Require mappings for five languages')
    files={}
    for lang,cfg in mapping['languages'].items():
        p=cfg['path']; pp=Path(p)
        if not p.startswith('input/') or pp.suffix.lower()!='.csv' or '..' in pp.parts or '\\' in p: raise ValueError('Select only an original input CSV: '+lang)
        files[lang]=p
    if len(set(files.values()))!=5: raise ValueError('Require distinct reference files per language')
    return files

def nsanku_read(mapping,raw):
    rows=[]
    for lang,cfg in mapping['languages'].items():
        if not all(cfg.get(k,'').strip() for k in ('english_column','local_column','variety')) or cfg['english_column']==cfg['local_column']: raise ValueError('Explicitly confirm English/local reference columns and variety: '+lang)
        rs=read_csv(raw/(lang+'.csv'))
        for i,r in enumerate(rs,2):
            source=r[cfg['id_column']] if cfg.get('id_column') else str(i)
            doc=r[cfg['document_column']] if cfg.get('document_column') else ''
            rows.append(row('nsanku',lang,source,r[cfg['english_column']],r[cfg['local_column']],doc,cfg['variety']))
    return validate_pairs(rows,'nsanku')

def acquire_nsanku(a):
    mapping=readj(a.mapping); files=nsanku_inputs(mapping); out=fresh(a.output); raw=out/'raw'; raw.mkdir(); info=[]
    for lang,p in files.items():
        url='https://raw.githubusercontent.com/GhanaNLP/nsanku/'+mapping['revision']+'/'+quote(p,safe='/'); target=raw/(lang+'.csv'); target.write_bytes(fetch(url)); rs=read_csv(target)
        info.append(dict(language=lang,path=p,headers=list(rs[0]) if rs else [],rows=len(rs),sha256=sha(target)))
    dump(out/'headers.json',info); dump(out/'mapping.json',mapping)
    print('REFERENCE_FILES_ACQUIRED; inspect headers.json and fill mapping.json, then run normalize-nsanku')

def normalize_nsanku(a):
    source=Path(a.source); mapping=readj(a.mapping); files=nsanku_inputs(mapping); headers=readj(source/'headers.json')
    if mapping['revision']!=readj(source/'mapping.json')['revision'] or files!={r['language']:r['path'] for r in headers}: raise ValueError('Mapping must match downloaded revision and paths')
    for r in headers:
        if sha(source/'raw'/(r['language']+'.csv'))!=r['sha256']: raise ValueError('Raw input checksum changed')
    rows=nsanku_read(mapping,source/'raw'); out=fresh(a.output); outcsv(out/'external_pairs.csv',rows,COLS); dump(out/'mapping.json',mapping)
    dump(out/'STATUS.json',dict(stage='ACQUIRED',dataset='nsanku',revision=mapping['revision'],source='https://github.com/GhanaNLP/nsanku',permission_note=mapping['permission_note'],source_files=headers,counts=dict(Counter(r['language'] for r in rows)),output_hashes=hashes(out)))
    print('ACQUIRED NSANKU',len(rows))

def upstream(a):
    expected_helpers={'core.py':'4626fd32d11143b6281508d09dd5645fa25f932f6529fe35dfb567e6e04a5429','p1_rev02a_reconstruct.py':'b59c1f137be7c390d1f974687683814df2a38b5ddf8ce4a591eaea5a2aa9a366','p1_rev02c_benchmark.py':'278b672696aaa9a2ce836eded4f14b6ff7589b65625eb96d5a085e8451b9193a'}
    for f,h in expected_helpers.items():
        if sha(Path(__file__).parent/f)!=h: raise ValueError('Benchmark helper changed: '+f)
    audit=Path(a.audit); bench=Path(a.benchmark); s=readj(audit/'PREFLIGHT_STATUS.json'); b=readj(bench/'STATUS.json'); e=readj(a.manifest)
    if s['execution']!='COMPLETED' or s['synthetic'] or b['execution']!='COMPLETED_DIAGNOSTIC_ONLY' or b['candidate_test_scored'] or b['audit_signature']!=s['signature'] or sha(a.train)!=b['training_sha256'] or b['training_sha256']!='e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5' or sha(Path(__file__).parent/'core.py')!=b['core_sha256']: raise ValueError('Incompatible upstream experiment')
    verify_files(audit,s,['text_inventory.csv','input_hashes.json']); verify_files(bench,b,['encoder_manifest.json','task_metrics.csv'])
    if sha(a.embeddings)!=e['embedding_sha256'] or sha(audit/'text_inventory.csv')!=e['inventory_sha256'] or (e['model_revision'],e['prefix'],e['max_seq_length'])!=(E5,'query: ',512): raise ValueError('E5 reference mismatch')
    train,err=load_pairs([{'path':a.train,'partition':'train'}],{'pair_id':'pair_id','language':'language','english':'english','local':'target','group_id':'overlap_group_id'})
    if err or len(train)!=18561: raise ValueError('Training integrity failure')
    inv=read_csv(audit/'text_inventory.csv')
    if len(inv)!=35212: raise ValueError('Unexpected reference inventory count')
    with np.load(a.embeddings,allow_pickle=False) as z: ids=z['text_ids'].tolist(); E=z['embeddings'].astype(np.float64)
    if E.shape!=(len(inv),768) or len(set(ids))!=len(inv) or set(ids)!={r['text_id'] for r in inv} or not np.isfinite(E).all() or not np.allclose(np.linalg.norm(E,axis=1),1,atol=1e-4): raise ValueError('Invalid reference embeddings')
    return train,inv,{k:i for i,k in enumerate(ids)},E,s,b,e,readj(bench/'encoder_manifest.json')

def encoder(name,texts,a,e,encinfo):
    import torch
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    repo,rev,maxlen=MODELS[name]; p=Path(snapshot_download(repo_id=repo,revision=rev,local_files_only=True))
    expected=e['checkpoint_file_hashes'] if name=='e5_reused_cosine' else encinfo[name]['checkpoint_files']
    if p.name!=rev or not expected: raise ValueError('Invalid checkpoint provenance')
    for f,h in expected.items():
        if sha(p/f.replace('\\','/'))!=h: raise ValueError('Checkpoint changed: '+name+' '+f)
    m=SentenceTransformer(str(p),device=a.device,local_files_only=True,trust_remote_code=False); m.max_seq_length=maxlen; m.eval(); m.requires_grad_(False)
    prefix='query: ' if name=='e5_reused_cosine' else ''
    with torch.inference_mode(): X=m.encode([prefix+t for t in texts],batch_size=a.batch_size,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True).astype(np.float64)
    if X.shape[0]!=len(texts) or not np.isfinite(X).all() or not np.allclose(np.linalg.norm(X,axis=1),1,atol=1e-4): raise ValueError('Invalid external embeddings')
    del m; gc.collect()
    if a.device=='cuda': torch.cuda.empty_cache()
    return X

def screen(rows,inv,ix,E,ext):
    from sklearn.feature_extraction.text import TfidfVectorizer
    by=defaultdict(list); extkeys=defaultdict(set)
    for r in inv: by[r['scope']].append(r)
    for r in rows:
        extkeys['English'].add(r['english']); extkeys[r['language']].add(r['local'])
    diagnostics={}
    for scope,texts in sorted(extkeys.items()):
        ref=by[scope]; texts=sorted(texts); tr=[identity(r['text']) for r in ref if 'train' in r['partitions'].split('|')]; rt=[identity(r['text']) for r in ref]
        # Use all lengths for semantic screening; char zero-vector flagged separately.
        v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False,dtype=np.float32).fit(tr)
        R=v.transform(rt); X=v.transform([identity(t) for t in texts]); F=E[[ix[r['text_id']] for r in ref]]; F=F/np.linalg.norm(F,axis=1,keepdims=True)
        maps=[defaultdict(list) for _ in range(3)]
        for r in ref:
            for d,k in zip(maps,(identity(r['text']),fingerprint(r['text']),fingerprint(r['text'],True))):
                if k: d[k].append(r)
        for i in range(0,len(texts),64):
            sub=texts[i:i+64]; G=np.stack([ext[t] for t in sub]); G=G/np.linalg.norm(G,axis=1,keepdims=True); A=G@F.T; B=(X[i:i+64]@R.T).toarray()
            for j,t in enumerate(sub):
                keys=(identity(t),fingerprint(t),fingerprint(t,True)); hit=[r for d,k in zip(maps,keys) if k for r in d.get(k,[])]; n=int(np.argmax(A[j])); c=int(np.argmax(B[j])); charzero=bool(X[i+j].nnz==0)
                diagnostics[scope,t]=dict(scope=scope,text_id=sid(scope,t),exact_or_normalized=bool(hit),exact_partitions='|'.join(sorted({p for r in hit for p in r['partitions'].split('|')})),semantic_max=float(A[j,n]),semantic_matches=int((A[j]>=.95).sum()),semantic_nearest_id=ref[n]['text_id'],char_max=float(B[j,c]),char_matches=int((B[j]>=.90).sum()),char_nearest_id=ref[c]['text_id'],short_text=len(identity(t))<20,char_zero=charzero)
    return diagnostics

def groups(rows):
    u=Union(len(rows)); seen={}
    for i,r in enumerate(rows):
        keys=[('English',identity(r['english'])),(r['language'],identity(r['local']))]
        if r['document']: keys.append(('document',r['document']))
        for k in keys:
            if k in seen: u.join(i,seen[k])
            else: seen[k]=i
    members=defaultdict(list)
    for i,r in enumerate(rows): members[u.root(i)].append(r['pair_id'])
    return {r['pair_id']:sid(*sorted(members[u.root(i)])) for i,r in enumerate(rows)}

def filter_rows(rows,diag):
    # Screen all original records, then preserve entire external dependence components.
    g=groups(rows); bad_exact=set(); bad_strict=set()
    for r in rows:
        d=[diag['English',r['english']],diag[r['language'],r['local']]]; k=g[r['pair_id']]
        if any(x['exact_or_normalized'] for x in d): bad_exact.add(k)
        if any(x['semantic_max']>=.95 or x['char_max']>=.90 or x['short_text'] or x['char_zero'] for x in d): bad_strict.add(k)
    return {name:[r for r in rows if g[r['pair_id']] not in bad] for name,bad in [('exact_screened',bad_exact),('conservative_sensitivity',bad_exact|bad_strict)]},g

def prep_eval(rows,g):
    Q,C,R,P=build_candidates([dict(r,partition='external') for r in rows],'external'); rel=defaultdict(dict); qg=defaultdict(set)
    for r in R: rel[r['query_id']][r['candidate_id']]=r['relevance']
    for r in P: qg[r['query_id']].add(g[r['pair_id']])
    if any(len(v)!=1 for v in qg.values()): raise ValueError('Inconsistent query grouping')
    return Q,C,rel,{k:next(iter(v)) for k,v in qg.items()}

def bootstrap(rows,rep=1000):
    # Group-resampling within each external dataset/cohort; shared global groups across tasks.
    keys=sorted({r['group_id'] for r in rows}); tasks=sorted({r['task'] for r in rows}); ix={k:i for i,k in enumerate(keys)}; ti={k:i for i,k in enumerate(tasks)}; rng=np.random.default_rng(20261208)
    methods=sorted({r['method'] for r in rows}); arr=np.zeros((len(keys),len(tasks),len(methods))); den=np.zeros_like(arr); mi={m:i for i,m in enumerate(methods)}
    for r in rows:
        k=(ix[r['group_id']],ti[r['task']],mi[r['method']]); arr[k]+=r['success_at_1']; den[k]+=1
    vals=[]
    for _ in range(rep):
        w=rng.multinomial(len(keys),np.full(len(keys),1/len(keys))); d=np.einsum('g,gtm->tm',w,den)
        if (d==0).any(): continue
        vals.append((np.einsum('g,gtm->tm',w,arr)/d).mean(0))
    base=(arr.sum(0)/den.sum(0)).mean(0); V=np.asarray(vals); result=[]
    for a,b in [('lexical_em','binary_idf_graph'),('binary_idf_graph','e5_reused_cosine'),('e5_csls','e5_reused_cosine'),('binary_idf_graph','aggregate_table')]:
        if a not in mi or b not in mi: continue
        i,j=mi[a],mi[b]; lo,hi=(np.quantile(V[:,i]-V[:,j],[.025,.975]).tolist() if len(vals)>=.9*rep and len(keys)>=10 else [None,None]); result.append(dict(contrast=a+' - '+b,delta_s1=float(base[i]-base[j]),lower95=lo,upper95=hi,groups=len(keys),valid_replicates=len(vals),requested_replicates=rep))
    return result

def audit_run(a):
    if not a.allow_blocked_diagnostic: raise ValueError('Explicit diagnostic acknowledgement required')
    if min(a.batch_size,a.bootstrap)<1: raise ValueError('Positive batch size and bootstrap required')
    source=Path(a.source); p=readj(source/'STATUS.json'); verify_files(source,p,['external_pairs.csv']); rows=validate_pairs(read_csv(source/'external_pairs.csv'),p['dataset'])
    if p['stage']!='ACQUIRED' or not p.get('permission_note'): raise ValueError('Source acquisition not confirmed')
    tr,inv,ix,E,s,b,e,info=upstream(a); out=fresh(a.output); texts=sorted({r[k] for r in rows for k in ('english','local')}); X=encoder('e5_reused_cosine',texts,a,e,info); ext=dict(zip(texts,X))
    diag=screen(rows,inv,ix,E,ext); cohorts,g=filter_rows(rows,diag)
    outcsv(out/'text_screen.csv',list(diag.values())); outcsv(out/'external_groups.csv',[dict(pair_id=k,group_id=v) for k,v in sorted(g.items())]); summary=[]
    for lang in sorted(EXPECTED[p['dataset']]):
        full=[r for r in rows if r['language']==lang]; es=[r for r in cohorts['exact_screened'] if r['language']==lang]; cs=[r for r in cohorts['conservative_sensitivity'] if r['language']==lang]
        summary.append(dict(language=lang,raw_pairs=len(full),unique_pairs=len({(r['english'],r['local']) for r in full}),exact_screened_pairs=len(es),conservative_pairs=len(cs),raw_groups=len({g[r['pair_id']] for r in full})))
    outcsv(out/'audit_summary.csv',summary)
    for name,rs in cohorts.items(): outcsv(out/(name+'.csv'),rs,COLS)
    np.savez_compressed(out/'external_e5.npz',texts=np.asarray(texts),embeddings=X)
    dump(out/'STATUS.json',dict(stage='AUDITED_DIAGNOSTIC_ONLY',dataset=p['dataset'],revision=p['revision'],source_status_sha256=sha(source/'STATUS.json'),internal_audit_signature=s['signature'],benchmark_status_sha256=sha(Path(a.benchmark)/'STATUS.json'),embedding_manifest_sha256=sha(a.manifest),exact_policy='identity, punctuation and digit-masked; entire external component excluded',semantic_threshold=.95,char_threshold=.90,semantic_human_review=False,publication_ready=False,script_sha256=sha(__file__),output_hashes=hashes(out)))
    print('AUDITED_DIAGNOSTIC_ONLY; inspect audit_summary.csv before evaluation')

def evaluate_run(a):
    if not a.allow_blocked_diagnostic: raise ValueError('Explicit diagnostic acknowledgement required')
    if min(a.batch_size,a.bootstrap)<1: raise ValueError('Positive batch size and bootstrap required')
    source=Path(a.source); p=readj(source/'STATUS.json'); verify_files(source,p); tr,inv,ix,E,s,b,e,info=upstream(a); del E
    if p['stage']!='AUDITED_DIAGNOSTIC_ONLY' or p['internal_audit_signature']!=s['signature'] or p['benchmark_status_sha256']!=sha(Path(a.benchmark)/'STATUS.json') or p['embedding_manifest_sha256']!=sha(a.manifest): raise ValueError('Incompatible external audit')
    out=fresh(a.output); (out/'scores').mkdir(); g={r['pair_id']:r['group_id'] for r in read_csv(source/'external_groups.csv')}; cohorts={n:read_csv(source/(n+'.csv')) for n in ('exact_screened','conservative_sensitivity')}
    texts=sorted({r[k] for rs in cohorts.values() for r in rs for k in ('english','local')}); enc={}
    with np.load(source/'external_e5.npz',allow_pickle=False) as z: old=dict(zip(z['texts'].tolist(),z['embeddings']))
    enc['e5_reused_cosine']={t:old[t] for t in texts}
    if texts:
        for name in ('labse','minilm'): enc[name]=dict(zip(texts,encoder(name,texts,a,e,info)))
    tfidf=char_model([r[k] for r in tr for k in ('english','local')]); internal={(r['method'],r['task']):r for r in read_csv(Path(a.benchmark)/'task_metrics.csv')}; allrows=[]; taskrows=[]; mac=[]; diag=[]; coverage=[]; contrasts=[]; gaps=[]; geometry=[]
    for cohort,rs in cohorts.items():
        Q,C,rel,qg=prep_eval(rs,g); rr=[]; eligible=[]
        for lang in sorted(EXPECTED[p['dataset']]):
            for direction in ('en_to_local','local_to_en'):
                task=lang+'_'+direction; qs=sorted([r for r in Q if r['task']==task],key=lambda r:r['query_id']); cs=sorted([r for r in C if r['task']==task],key=lambda r:r['candidate_id']); coverage.append(dict(cohort=cohort,task=task,queries=len(qs),candidates=len(cs),evaluated=len(qs)>=2 and len(cs)>=2))
                if len(qs)<2 or len(cs)<2: continue
                eligible.append(task); print(cohort,task,flush=True); start=time.perf_counter(); sk,tk=('english','local') if direction=='en_to_local' else ('local','english'); pairs=[(r[sk],r[tk]) for r in tr if r['language']==lang]; qt=[r['text'] for r in qs]; ct=[r['text'] for r in cs]; qids=[r['query_id'] for r in qs]; cids=[r['candidate_id'] for r in cs]
                mats,d=lexical(pairs,qt,ct)
                for m,em in enc.items(): mats[m]=np.stack([em[t] for t in qt])@np.stack([em[t] for t in ct]).T
                mats['e5_csls']=csls(mats['e5_reused_cosine']); mats['char_tfidf']=(tfidf.transform(qt)@tfidf.transform(ct).T).toarray(); mats['shared_token_cosine']=token_score(qt,ct)
                if set(mats)!=METHODS: raise ValueError('Incomplete method set')
                sv={w for x,y in pairs for w in x.split()}; tv={w for x,y in pairs for w in y.split()}; qtok=[w for t in qt for w in t.split()]; ctok=[w for t in ct for w in t.split()]
                diag.append(dict(cohort=cohort,task=task,seconds=time.perf_counter()-start,query_token_coverage=sum(w in sv for w in qtok)/max(1,len(qtok)),candidate_token_coverage=sum(w in tv for w in ctok)/max(1,len(ctok)),**d))
                A=np.stack([enc['e5_reused_cosine'][t] for t in qt]); A=A/np.linalg.norm(A,axis=1,keepdims=True); n=len(A); centroid=np.linalg.norm(A.mean(0)); mean=(n*n*centroid**2-n)/(n*(n-1)); singular=np.linalg.svd(A-A.mean(0),compute_uv=False); power=singular**2; weights=power/power.sum() if power.sum()>0 else np.array([]); positive=weights[weights>0]; rank=float(np.exp(-np.sum(positive*np.log(positive)))) if len(positive) else 0.; geometry.append(dict(cohort=cohort,task=task,n=n,centroid_norm=float(centroid),mean_distinct_cosine=float(mean),centered_effective_rank=rank,dominant_variance_fraction=float(weights.max()) if len(weights) else 0.))
                result=evaluate(mats,qids,cids,rel,task)
                for r in result: r['group_id']=qg[r['query_id']]; r['cohort']=cohort
                rr.extend(result); np.savez_compressed(out/'scores'/f'{cohort}_{task}.npz',query_ids=np.asarray(qids),candidate_ids=np.asarray(cids),**mats)
        if not rr: continue
        t,m=aggregate(rr); allrows.extend(rr); taskrows.extend(dict(cohort=cohort,**r) for r in t); mac.extend(dict(cohort=cohort,complete_task_coverage=len(eligible)==2*len(EXPECTED[p['dataset']]),**r) for r in m)
        for r in t:
            orig=internal[r['method'],r['task']]; gaps.append(dict(cohort=cohort,method=r['method'],task=r['task'],internal_s1=float(orig['success_at_1']),external_s1=r['success_at_1'],delta_s1=r['success_at_1']-float(orig['success_at_1']),internal_queries=int(orig['queries']),external_queries=r['queries']))
        contrasts.extend(dict(cohort=cohort,**r) for r in bootstrap(rr,a.bootstrap))
    for name,rs in [('query_metrics',allrows),('task_metrics',taskrows),('macro_metrics',mac),('operator_diagnostics',diag),('coverage',coverage),('paired_contrasts',contrasts),('generalisation_gaps',gaps),('embedding_geometry',geometry)]: outcsv(out/(name+'.csv'),rs)
    dump(out/'STATUS.json',dict(stage='COMPLETED_DIAGNOSTIC_ONLY' if allrows else 'NO_EVALUABLE_COHORT',dataset=p['dataset'],revision=p['revision'],audit_status_sha256=sha(source/'STATUS.json'),training_sha256=sha(a.train),benchmark_status_sha256=sha(Path(a.benchmark)/'STATUS.json'),candidate_test_scored=False,external_fitting=False,publication_ready=False,semantic_human_review=False,device=a.device,python=platform.python_version(),script_sha256=sha(__file__),helper_sha256={f:sha(Path(__file__).parent/f) for f in ('core.py','p1_rev02a_reconstruct.py','p1_rev02c_benchmark.py')},method_count=len(METHODS),evaluated_records=len(allrows),bootstrap_replicates=a.bootstrap,output_hashes=hashes(out)))
    print('COMPLETED_DIAGNOSTIC_ONLY' if allrows else 'NO_EVALUABLE_COHORT')

def self_test():
    rows=[row('flores','Ewe','1','a long English sentence one','a long local sentence one','doc1','ewee1241'),row('flores','Ewe','2','a long English sentence two','a long local sentence two','doc2','ewee1241'),row('flores','Ewe','3','a long English sentence three','a long local sentence three','doc2','ewee1241')]
    diag={(scope,t):dict(exact_or_normalized=False,semantic_max=.1,char_max=.1,short_text=False,char_zero=False) for r in rows for scope,t in [('English',r['english']),('Ewe',r['local'])]}; diag['English',rows[1]['english']]['semantic_max']=.96
    co,g=filter_rows(rows,diag); assert len(co['exact_screened'])==3 and len(co['conservative_sensitivity'])==1
    Q,C,R,qg=prep_eval(rows,g); assert len(Q)==len(C)==6 and len(set(qg.values()))==2
    mats,d=lexical([('a b','x y'),('b c','y z')],['a','b'],['x','y']); assert d['equivalence_max_abs_error']<1e-10
    assert np.allclose(csls(np.eye(2),1),2*np.eye(2)-2)
    # All 14 methods on a tiny bidirectional task, aggregation, bootstrap and screening.
    tr=[dict(scope='English',text_id='r1',text='a long English sentence one',partitions='train'),dict(scope='English',text_id='r2',text='a different English sentence',partitions='validation'),dict(scope='Ewe',text_id='r3',text='a different local sentence',partitions='train')]
    E=np.eye(3); ext={t:np.array([0.,1.,0.]) for _,t in diag}; dr=screen(rows,tr,{'r1':0,'r2':1,'r3':2},E,ext); assert dr['English',rows[0]['english']]['exact_or_normalized'] and dr['English',rows[0]['english']]['semantic_max']==1
    rr=[]
    for task in sorted({q['task'] for q in Q}):
        qs=[q for q in Q if q['task']==task]; cs=[c for c in C if c['task']==task]; qids=[q['query_id'] for q in qs]; cids=[c['candidate_id'] for c in cs]; A=np.zeros((len(qids),len(cids))); rr+=evaluate({m:A for m in METHODS},qids,cids,R,task)
    for r in rr: r['group_id']=qg[r['query_id']]
    assert len(rr)==84 and len(aggregate(rr)[1])==14 and len(bootstrap(rr,20))==4
    # FLORES pairing by ID rather than row order, required count, variety validation.
    def fl(code,glot): return [dict(id=str(i),iso_639_3=code,iso_15924='Latn',split='devtest',glottocode=glot,text=f'text {i}',url='doc') for i in range(1012)]
    f=flores_join(fl('eng','stan1293'),list(reversed(fl('ewe','ewee1241'))),'Ewe'); assert len(f)==1012 and all(r['english']==r['local'] for r in f)
    print('SELF_TEST_PASSED')

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='stage',required=True); sub.add_parser('self-test')
    f=sub.add_parser('acquire-flores'); f.add_argument('--accept-terms',action='store_true'); f.add_argument('--revision'); f.add_argument('--output',required=True)
    f=sub.add_parser('discover-nsanku'); f.add_argument('--revision'); f.add_argument('--output',required=True)
    f=sub.add_parser('acquire-nsanku'); f.add_argument('--mapping',required=True); f.add_argument('--output',required=True)
    f=sub.add_parser('normalize-nsanku'); f.add_argument('--mapping',required=True); f.add_argument('--source',required=True); f.add_argument('--output',required=True)
    for stage in ('audit','evaluate'):
        f=sub.add_parser(stage); f.add_argument('--source',required=True); f.add_argument('--output',required=True); f.add_argument('--train',default='inputs/train.csv'); f.add_argument('--audit',default='outputs/p1_semantic_audit'); f.add_argument('--benchmark',default='outputs/p1_rev02c_benchmark'); f.add_argument('--embeddings',default='outputs/p1_semantic_embeddings/semantic_embeddings.npz'); f.add_argument('--manifest',default='outputs/p1_semantic_embeddings/semantic_manifest.json'); f.add_argument('--device',choices=['cuda','cpu'],default='cuda'); f.add_argument('--batch-size',type=int,default=8); f.add_argument('--bootstrap',type=int,default=1000); f.add_argument('--allow-blocked-diagnostic',action='store_true')
    a=p.parse_args(); {'self-test':lambda _:self_test(),'acquire-flores':acquire_flores,'discover-nsanku':discover_nsanku,'acquire-nsanku':acquire_nsanku,'normalize-nsanku':normalize_nsanku,'audit':audit_run,'evaluate':evaluate_run}[a.stage](a)
if __name__=='__main__': main()

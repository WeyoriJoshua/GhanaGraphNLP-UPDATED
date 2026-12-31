"""Paper 1 audit utilities; no training or automatic repartitioning."""
import csv, hashlib, json, math, unicodedata as ud
from collections import defaultdict
from pathlib import Path
import numpy as np

LANGS=('Ewe','Fante','Ga','Kusaal','Twi')
PARTS=('train','validation','candidate_test')

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def sid(*parts): return hashlib.sha256(json.dumps(parts,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)
def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if not r.fieldnames or len(set(r.fieldnames))!=len(r.fieldnames): raise ValueError(f'Invalid CSV header: {path}')
        rows=list(r)
        if any(None in x or any(v is None for v in x.values()) for x in rows): raise ValueError(f'Malformed CSV rows: {path}')
        return rows

def write_csv(path,rows,fields):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with open(tmp,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise'); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def canonical(s): return ' '.join(ud.normalize('NFC',s.replace('\u009d','')).split())
def identity(s): return canonical(ud.normalize('NFKC',s)).casefold()
def fingerprint(s,digits=False):
    # Preserve letters and combining marks. Punctuation is removed, not text used for scoring.
    chars=[]
    for c in identity(s):
        if ud.category(c).startswith('P'): continue
        chars.append('0' if digits and ud.category(c)=='Nd' else c)
    return ' '.join(''.join(chars).split())

class Union:
    def __init__(self,n): self.p=list(range(n))
    def root(self,i):
        while self.p[i]!=i: self.p[i]=self.p[self.p[i]]; i=self.p[i]
        return i
    def join(self,i,j):
        a,b=self.root(i),self.root(j)
        if a!=b: self.p[max(a,b)]=min(a,b)

def load_pairs(sources,columns):
    result=[]; seen=set(); errors=[]
    for source in sources:
        for lineno,r in enumerate(read_csv(source['path']),2):
            try:
                row={k:r[v] for k,v in columns.items() if v}
                p=source.get('partition') or row.get('partition','')
                p={'training':'train','val':'validation','dev':'validation','test':'candidate_test','candidate-test':'candidate_test'}.get(p.strip().lower(),p.strip().lower())
                l=next((x for x in LANGS if x.casefold()==row['language'].strip().casefold()),None)
                en,lo=canonical(row['english']),canonical(row['local'])
                pid=row['pair_id'].strip()
                if not pid or '|' in pid or not en or not lo or l is None or p not in PARTS: raise ValueError('missing ID/text or invalid language/partition')
                if pid in seen: raise ValueError('duplicate pair_id')
                seen.add(pid)
                result.append(dict(pair_id=pid,language=l,english=en,local=lo,partition=p,original_group=row.get('group_id','').strip(),source_document=row.get('document_id','').strip(),source_path=str(source['path']),source_row=lineno))
            except (ValueError,KeyError) as e: errors.append({'file':str(source['path']),'row':lineno,'reason':str(e)})
    return result,errors

def audit_groups(rows,accepted=()):
    u=Union(len(rows)); key_rows=defaultdict(list); by_id={r['pair_id']:i for i,r in enumerate(rows)}
    for i,r in enumerate(rows):
        for scope,text in [('English',r['english']),(r['language'],r['local'])]:
            for kind,val in [('identity',identity(text)),('punctuation',fingerprint(text)),('digit',fingerprint(text,True))]:
                if val: key_rows[(scope,kind,val)].append(i)
        if r['original_group']: key_rows[('global','original_group',r['original_group'])].append(i)
        if r['source_document']: key_rows[('global','document',r['source_document'])].append(i)
    collisions=[]
    for (scope,kind,val),idx in key_rows.items():
        for i in idx[1:]: u.join(idx[0],i)
        ps=sorted({rows[i]['partition'] for i in idx})
        if len(ps)>1: collisions.append(dict(scope=scope,kind=kind,key_sha256=sid(val),partitions='|'.join(ps),pair_ids='|'.join(sorted(rows[i]['pair_id'] for i in idx))))
    for a,b in accepted:
        if a not in by_id or b not in by_id: raise ValueError('Adjudication references unknown pair ID')
        u.join(by_id[a],by_id[b])
    comps=defaultdict(list)
    for i in range(len(rows)): comps[u.root(i)].append(i)
    crossing=[]; groups=[]
    for idx in comps.values():
        ids=sorted(rows[i]['pair_id'] for i in idx); g=sid(*ids)
        ps=sorted({rows[i]['partition'] for i in idx})
        for i in idx: groups.append({'pair_id':rows[i]['pair_id'],'proposed_group_id':g,'partition':rows[i]['partition'],'language':rows[i]['language']})
        if len(ps)>1: crossing.append({'proposed_group_id':g,'partitions':'|'.join(ps),'pair_ids':'|'.join(ids)})
    return groups,collisions,crossing

def text_inventory(rows):
    out={}
    for r in rows:
        for scope,txt in [('English',r['english']),(r['language'],r['local'])]:
            tid=sid(scope,txt)
            if tid not in out: out[tid]={'text_id':tid,'scope':scope,'text':txt,'partitions':set(),'pair_ids':set()}
            out[tid]['partitions'].add(r['partition']); out[tid]['pair_ids'].add(r['pair_id'])
    return out

def near_flags(inventory,threshold=.90,min_chars=20,batch=128,embeddings=None,semantic_threshold=.95):
    from sklearn.feature_extraction.text import TfidfVectorizer
    scopes=defaultdict(list)
    for v in inventory.values(): scopes[v['scope']].append(v)
    result=[]; coverage=[]
    for scope,items in sorted(scopes.items()):
        items=sorted(items,key=lambda x:x['text_id']); texts=[identity(x['text']) for x in items]
        train=[t for t,x in zip(texts,items) if 'train' in x['partitions']]
        if not train: coverage.append({'scope':scope,'status':'NO_TRAIN_TEXT'}); continue
        try:
            vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False,dtype=np.float32).fit(train); X=vec.transform(texts)
        except ValueError: coverage.append({'scope':scope,'status':'EMPTY_VOCABULARY'}); continue
        coverage.append({'scope':scope,'status':'SCREENED','texts':len(items),'zero_char_vectors':int((X.getnnz(axis=1)==0).sum())})
        E=None
        if embeddings is not None: E=np.stack([embeddings[x['text_id']] for x in items]); E=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-12)
        for start in range(0,len(items),batch):
            for kind,mat,cut in [('character',(X[start:start+batch]@X.T).toarray(),threshold)]+([('semantic',E[start:start+batch]@E.T,semantic_threshold)] if E is not None else []):
                aa,bb=np.where(mat>=cut)
                for a,b in zip(aa,bb):
                    i=start+int(a); j=int(b)
                    if i>=j or min(len(texts[i]),len(texts[j]))<min_chars: continue
                    x,y=items[i],items[j]
                    if not any(p!=q for p in x['partitions'] for q in y['partitions']): continue
                    result.append({'flag_id':sid(kind,x['text_id'],y['text_id']),'kind':kind,'scope':scope,'similarity':float(mat[a,b]),'text_id_a':x['text_id'],'text_id_b':y['text_id'],'pair_ids_a':'|'.join(sorted(x['pair_ids'])),'pair_ids_b':'|'.join(sorted(y['pair_ids'])),'partitions_a':'|'.join(sorted(x['partitions'])),'partitions_b':'|'.join(sorted(y['partitions'])),'text_a':x['text'],'text_b':y['text'],'decision':'pending'})
    return result,coverage

def build_candidates(rows,partition='validation'):
    queries={}; candidates={}; rel=set(); provenance=[]
    for r in rows:
        if r['partition']!=partition: continue
        for direction,src,tgt,srcscope,tgtscope in [('en_to_local',r['english'],r['local'],'English',r['language']),('local_to_en',r['local'],r['english'],r['language'],'English')]:
            task=r['language']+'_'+direction; q=sid(task,'query',src); c=sid(task,'candidate',tgt)
            queries[q]={'task':task,'query_id':q,'text':src}; candidates[c]={'task':task,'candidate_id':c,'text':tgt}; rel.add((task,q,c)); provenance.append({'task':task,'query_id':q,'candidate_id':c,'pair_id':r['pair_id']})
    return sorted(queries.values(),key=lambda r:(r['task'],r['query_id'])),sorted(candidates.values(),key=lambda r:(r['task'],r['candidate_id'])),[dict(task=t,query_id=q,candidate_id=c,relevance=1) for t,q,c in sorted(rel)],provenance

def metrics(scores,relevant,k=10):
    if not scores or not relevant or not set(relevant)<=set(scores): raise ValueError('Empty scores/qrels or relevance outside candidates')
    if any(not math.isfinite(float(x)) for x in scores.values()): raise ValueError('Non-finite score')
    ranked=sorted(scores,key=lambda c:(-scores[c],c)); positives=set(relevant); first=next(i for i,c in enumerate(ranked,1) if c in positives)
    top=ranked[:k]; dcg=sum((2**relevant.get(c,0)-1)/math.log2(i+2) for i,c in enumerate(top)); ideal=sum((2**v-1)/math.log2(i+2) for i,v in enumerate(sorted(relevant.values(),reverse=True)[:k])); high=scores[ranked[0]]; ties=[c for c in ranked if scores[c]==high]
    return {'success_at_1':int(first==1),'success_at_5':int(first<=5),'success_at_10':int(first<=10),'recall_at_10':len(positives.intersection(top))/len(positives),'reciprocal_rank':1/first,'ndcg_at_10':dcg/ideal,'tie_adjusted_success_at_1':len(positives.intersection(ties))/len(ties),'first_relevant_rank':first,'candidate_count':len(ranked),'tie_count':len(ties),'predicted_top1_id':ranked[0]}

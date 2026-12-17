"""Derived data preparation; immutable raw inputs. No training or split creation."""
import csv, json, hashlib, unicodedata, collections, datetime, uuid, sys, platform
from pathlib import Path

def sha(data): return hashlib.sha256(data).hexdigest()
def uid(*values): return sha(json.dumps(values,ensure_ascii=False,separators=(',',':')).encode())
def canon(s): return ' '.join(unicodedata.normalize('NFC',s).split())
def writecsv(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def run(root):
    root=Path(root).resolve(); cp=root/'configs/p1_audit_v1_2.json';config=json.loads(cp.read_text(encoding='utf-8'))
    policy=config['policy']
    if policy['validation_basis']!='publisher_documentation' or policy['missing_pairs']!='quarantine': raise ValueError('Unsupported policy; version code before changing operations.')
    out=root/'artifacts/audits'/('P1_00_v1_2_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True,exist_ok=False)
    manifest=[];originals=[];quarantine=[];changes=[];extras=[];fatal=[];complete=[];grouped={};membership=[];stats=[]
    sources=config['sources']
    if len(sources)!=5 or {s['language'] for s in sources}!={'Ewe','Fante','Ga','Kusaal','Twi'}: raise ValueError('Five unique language sources required.')
    for d in config['required_documents']:
        p=root/d['path']
        if not p.is_file() or sha(p.read_bytes())!=d['sha256']:fatal.append({'code':'DOCUMENT_HASH_OR_MISSING','role':d['role']})
    for s in sources:
        p=(root/s['path']).resolve();lang=s['language']
        if out.is_relative_to(p.parent): raise ValueError('Output overlaps source directory.')
        if not p.is_file():fatal.append({'code':'MISSING_SOURCE','language':lang});continue
        data=p.read_bytes();h=sha(data)
        manifest.append({'language':lang,'filename':p.name,'sha256':h,'expected_sha256':s['expected_sha256'],'origin_candidate':s['origin_candidate'],'source_binding':'user-supplied download; upstream revision and byte matching not independently confirmed'})
        if h!=s['expected_sha256']:fatal.append({'code':'SOURCE_HASH_MISMATCH','language':lang});continue
        try:
            reader=csv.reader(data.decode('utf-8-sig').splitlines(keepends=True),strict=True);header=next(reader)
            if len(header)!=len(set(header)) or not all(x.strip() for x in header):raise ValueError('Invalid headers')
            if s['english_column']==s['target_column'] or any(s[k] not in header for k in ['english_column','target_column']):raise ValueError('Invalid mapping')
            rows=[]
            for rec,values in enumerate(reader,2):
                if len(values)!=len(header):raise ValueError('Invalid width at record '+str(rec))
                rows.append((rec,dict(zip(header,values))))
        except (UnicodeError,csv.Error,ValueError,StopIteration) as e:fatal.append({'code':'PARSE_FAILURE','language':lang,'detail':str(e)});continue
        missing=0;source_ids=collections.Counter(r.get('id','') for _,r in rows)
        for rec,r in rows:
            record_uid=uid(h,rec);en=r[s['english_column']];target=r[s['target_column']]
            base={'record_uid':record_uid,'language':lang,'source_id':r.get('id',''),'source_sha256':h,'csv_record':rec,'english_raw':en,'target_raw':target}
            originals.append(dict(base,raw_fields_json=json.dumps(r,ensure_ascii=False)))
            x={k:v for k,v in r.items() if k not in ['id',s['english_column'],s['target_column']] and v.strip()}
            if x:extras.append({'record_uid':record_uid,'language':lang,'extra_fields_json':json.dumps(x,ensure_ascii=False),'status':'pending_expert_review_no_automatic_promotion'})
            if not en.strip() or not target.strip():
                missing+=1;quarantine.append(dict(base,reason='missing_bilingual_text',extra_fields_json=json.dumps(x,ensure_ascii=False)));continue
            cleaned=[]
            for field,text in [('english',en),('target',target)]:
                allowed=text.replace('\u009d','');result=canon(allowed)
                if result!=text:changes.append({'record_uid':record_uid,'field':field,'before':text,'after':result,'operations':';'.join(op for op,applies in [('remove_U009D','\u009d' in text),('NFC',allowed!=unicodedata.normalize('NFC',allowed)),('whitespace',unicodedata.normalize('NFC',allowed)!=result)] if applies)})
                bad=[f'U+{ord(ch):04X}' for ch in result if ch=='\ufffd' or (unicodedata.category(ch)=='Cc' and ch not in '\t\r\n')]
                if bad:fatal.append({'code':'UNRESOLVED_CHARACTER','record_uid':record_uid,'field':field,'characters':bad})
                if not result:fatal.append({'code':'EMPTY_AFTER_NORMALIZATION','record_uid':record_uid})
                cleaned.append(result)
            a,b=cleaned;pair_id=uid(lang,a,b)
            pair={'pair_id':pair_id,'language':lang,'english':a,'target':b}
            grouped.setdefault(pair_id,pair);membership.append({'record_uid':record_uid,'pair_id':pair_id,'language':lang,'source_id':r.get('id',''),'repeated_source_id':source_ids[r.get('id','')]>1})
            complete.append(pair)
        stats.append({'language':lang,'raw':len(rows),'quarantined':missing,'complete_before_merging':len(rows)-missing,'unique_derived_pairs':sum(x['language']==lang for x in grouped.values())})
    pairs=list(grouped.values());forward=collections.defaultdict(set);reverse=collections.defaultdict(set)
    for p in pairs:
        forward[p['language'],p['english']].add(p['target']);reverse[p['language'],p['target']].add(p['english'])
    ambiguity=[]
    for direction,groups in [('english_to_local',forward),('local_to_english',reverse)]:
        for (lang,text),candidates in groups.items():
            if len(candidates)>1:ambiguity.append({'language':lang,'direction':direction,'query':text,'candidate_count':len(candidates),'candidates_json':json.dumps(sorted(candidates),ensure_ascii=False),'status':'observed_links_not_independently_adjudicated'})
    # Group nonempty derived edges globally by English and language-scoped local text.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for p in pairs:
        a,b=find(('en',p['english'].casefold())),find((p['language'],p['target'].casefold()))
        if a!=b:parent[max(a,b)]=min(a,b)
    components=collections.defaultdict(list)
    for p in pairs:components[find(('en',p['english'].casefold()))].append(p['pair_id'])
    group_rows=[{'pair_id':p,'overlap_group_id':uid(sorted(v))} for v in components.values() for p in sorted(v)]
    for s in sources:
        p=root/s['path']
        if p.is_file() and sha(p.read_bytes())!=s['expected_sha256']:fatal.append({'code':'RAW_CHANGED','language':s['language']})
    summary={'protocol':'P1_00_v1.2','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),'config_sha256':sha(cp.read_bytes()),'code_sha256':sha(Path(__file__).read_bytes()) if '__file__' in globals() else 'embedded_notebook','raw_rows':len(originals),'quarantined':len(quarantine),'complete_before_duplicate_merge':len(complete),'derived_unique_pairs':len(pairs),'merged_duplicate_excess':len(complete)-len(pairs),'cleaning_changes':len(changes),'extra_field_records':len(extras),'ambiguity_groups':len(ambiguity),'overlap_components':len(components),'largest_component_pairs':max(map(len,components.values()),default=0),'per_language':stats,'fatal_technical_issues':fatal,'validation_basis':'publisher_reported_human_translation_and_annotation','independent_linguistic_review':'not_performed','technical_status':'PASS_WITH_DOCUMENTED_EXCLUSIONS' if not fatal else 'BLOCKED','benchmark_release_status':'BLOCKED','training_authorized':False,'remaining':['Dataset licence identifier and permissions unresolved; do not infer paper licence applies to data.','Publisher paper reports 41,513 pairs; uploaded snapshot has 22,964; equivalence not established.','Download date/repository revision and file provenance binding pending.','Alternative fields preserved, not evaluated as accepted translations.','Observed multi-positive links and identical-text pairs need benchmark policy review.','Expert review remains a later blueprint requirement before release, not certified here.','Splits, prior test exposure and graph information boundaries require separate validation.']}
    def dump(name,obj):(out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    dump('audit_report.json',summary);dump('source_manifest.json',manifest)
    for name,records,fields in [
        ('raw_records.csv',originals,['record_uid','language','source_id','source_sha256','csv_record','english_raw','target_raw','raw_fields_json']),
        ('quarantine.csv',quarantine,['record_uid','language','source_id','source_sha256','csv_record','english_raw','target_raw','reason','extra_fields_json']),
        ('prepared_pairs.csv',pairs,['pair_id','language','english','target']),
        ('duplicate_membership.csv',membership,['record_uid','pair_id','language','source_id','repeated_source_id']),
        ('cleaning_ledger.csv',changes,['record_uid','field','before','after','operations']),
        ('extra_fields_review.csv',extras,['record_uid','language','extra_fields_json','status']),
        ('ambiguity_review.csv',ambiguity,['language','direction','query','candidate_count','candidates_json','status']),
        ('overlap_groups.csv',group_rows,['pair_id','overlap_group_id'])]:writecsv(out/name,records,fields)
    artifacts={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}
    dump('gate.json',{'technical_status':summary['technical_status'],'benchmark_release_status':'BLOCKED','training_authorized':False,'source_hashes':{s['language']:s['sha256'] for s in manifest},'config_sha256':summary['config_sha256'],'artifact_sha256':artifacts,'limitations':summary['remaining']})
    return out,summary
if __name__=='__main__':
    out,summary=run(Path(__file__).resolve().parents[1]);print(json.dumps(summary,indent=2));print(out)

"""P1_00 audit. Standard library only; never edits inputs or trains models."""
from pathlib import Path
import csv, json, hashlib, unicodedata, collections, datetime, platform, sys, uuid

LANGUAGES = {'Ewe', 'Fante', 'Ga', 'Kusaal', 'Twi'}
def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()
def norm(s):
    return ' '.join(unicodedata.normalize('NFC', s).split())
def key(s):
    return norm(s).casefold()
def audit(root, config):
    root = Path(root).resolve()
    config = json.loads(json.dumps(config))
    report = {'protocol':'P1_00_v1', 'status':'BLOCKED', 'training_authorized':False,
              'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'environment':{'python':sys.version, 'platform':platform.platform()},
              'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
              'issues':[], 'documents':[], 'sources':[], 'profiles':[], 'samples':[], 'pairs':[]}
    def issue(code, detail, language=None):
        report['issues'].append({'code':code,'detail':detail,'language':language})
    docs = config.get('required_documents', [])
    if {d.get('role') for d in docs} != {'master_blueprint','project_instructions'}:
        issue('DOCUMENT_CONTRACT','Both required document roles must be present.')
    for d in docs:
        p = root / d.get('path','')
        if not d.get('path') or not p.is_file(): issue('MISSING_DOCUMENT',d.get('role','unknown')); continue
        h=digest(p); report['documents'].append({'role':d['role'],'sha256':h})
        if d.get('sha256') != h: issue('DOCUMENT_HASH',d['role'])
    sources=config.get('sources',[])
    if len(sources)!=5 or {s.get('language') for s in sources}!=LANGUAGES:
        issue('LANGUAGE_CONTRACT','Exactly one source per required language is required.')
    seen_paths=set()
    for s in sources:
        lang=s.get('language'); p=(root/s.get('path','')).resolve()
        if str(p) in seen_paths: issue('REUSED_INPUT_PATH',str(p),lang)
        seen_paths.add(str(p))
        if not s.get('path') or not p.is_file(): issue('MISSING_SOURCE',s.get('path',''),lang); continue
        before=digest(p); entry={'language':lang,'path':str(p),'sha256':before,'bytes':p.stat().st_size}
        report['sources'].append(entry)
        provenance=s.get('provenance',{})
        for field in ['origin','release','retrieved_on','license','permission_evidence']:
            if not str(provenance.get(field,'')).strip(): issue('MISSING_PROVENANCE',field,lang)
        try:
            datetime.date.fromisoformat(provenance.get('retrieved_on',''))
        except ValueError: issue('INVALID_RETRIEVAL_DATE','Use YYYY-MM-DD.',lang)
        try:
            with p.open(encoding=s.get('encoding','utf-8-sig'),newline='') as f:
                reader=csv.reader(f, delimiter=s.get('delimiter',','), strict=True)
                header=next(reader)
                if not header or len(header)!=len(set(header)) or any(not c.strip() for c in header):
                    issue('INVALID_HEADER','Empty or duplicate column names.',lang); continue
                rows=[]
                for number,row in enumerate(reader,2):
                    if len(row)!=len(header):
                        issue('ROW_WIDTH',f'CSV record {number}: expected {len(header)}, got {len(row)}',lang); continue
                    rows.append(row)
        except (UnicodeError,csv.Error,StopIteration,ValueError,OSError) as exc:
            issue('PARSE_ERROR',str(exc),lang); continue
        entry.update({'rows':len(rows),'columns':header,'encoding':s.get('encoding'),'delimiter':s.get('delimiter')})
        if not rows: issue('EMPTY_SOURCE','No data records.',lang)
        for j,col in enumerate(header):
            vals=[r[j] for r in rows]; counts=collections.Counter(vals)
            report['profiles'].append({'language':lang,'column':col,'rows':len(vals),'empty':sum(not x.strip() for x in vals),'distinct':len(counts),'max_characters':max(map(len,vals),default=0),'replacement_characters':sum('\ufffd' in x for x in vals),'non_nfc':sum(x!=unicodedata.normalize('NFC',x) for x in vals),'single_token':sum(len(x.split())==1 for x in vals)})
        # Deterministic samples from throughout the file, never an inferred repair.
        indices=sorted(set(round(i*(len(rows)-1)/min(19,max(1,len(rows)-1))) for i in range(min(20,len(rows)))))
        for i in indices: report['samples'].append({'language':lang,'record':i+2,'raw':dict(zip(header,rows[i]))})
        en=s.get('english_column'); target=s.get('target_column')
        if en not in header or target not in header or en==target:
            issue('UNCONFIRMED_MAPPING','Set distinct exact english_column and target_column after inspecting samples.',lang); continue
        review=s.get('review',{})
        if review.get('source_sha256')!=before: issue('STALE_OR_MISSING_REVIEW','Review must bind to current source SHA-256.',lang)
        for field in ['schema_confirmed','alignment_confirmed','issues_resolved']:
            if review.get(field) is not True: issue('REVIEW_REQUIRED',field,lang)
        if not review.get('reviewer','').strip() or not review.get('notes','').strip(): issue('REVIEW_EVIDENCE','Reviewer and notes required.',lang)
        ei,ti=header.index(en),header.index(target)
        for i,row in enumerate(rows,2):
            a,b=row[ei],row[ti]
            if not a.strip() or not b.strip(): issue('EMPTY_TEXT',f'record {i}',lang)
            if any('\ufffd' in x or any(unicodedata.category(c)=='Cc' and c not in '\t\n\r' for c in x) for x in (a,b)):
                issue('TEXT_CORRUPTION',f'record {i}',lang)
            report['pairs'].append({'language':lang,'record':i,'english':a,'target':b,'english_key':key(a),'target_key':key(b)})
        if digest(p)!=before: issue('INPUT_CHANGED','Input changed during audit.',lang)
    pairs=report['pairs']; exact=collections.Counter((r['language'],r['english'],r['target']) for r in pairs)
    normalized=collections.Counter((r['language'],r['english_key'],r['target_key']) for r in pairs)
    translations=collections.defaultdict(set); reverse=collections.defaultdict(set)
    for r in pairs:
        translations[r['language'],r['english_key']].add(r['target_key'])
        reverse[r['language'],r['target_key']].add(r['english_key'])
    report['diagnostics']={'exact_duplicate_excess':sum(v-1 for v in exact.values()),'normalized_duplicate_excess':sum(v-1 for v in normalized.values()),'one_to_many_groups':sum(len(v)>1 for v in translations.values()),'many_to_one_groups':sum(len(v)>1 for v in reverse.values()),'identical_source_target':sum(r['english_key']==r['target_key'] for r in pairs)}
    # Components join repeated English pivots globally AND repeated target text within language.
    # This identifies stronger split constraints than English-only grouping.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    for r in pairs: union(('en',r['english_key']), (r['language'],r['target_key']))
    components=collections.defaultdict(list)
    for r in pairs: components[find(('en',r['english_key']))].append(r)
    report['components']=[{'group_id':hashlib.sha256(json.dumps(sorted(set((r['language'],r['english_key'],r['target_key']) for r in group)),ensure_ascii=False).encode()).hexdigest(),'rows':len(group),'languages':sorted(set(r['language'] for r in group))} for group in components.values()]
    # Diagnostics require adjudication; duplicates/polysemy are not automatically errors.
    if any(report['diagnostics'].values()):
        issue('DATA_POLICY_REVIEW','Duplicates, ambiguity or identical texts detected. A documented row-level policy and follow-up audit are required; no automatic deletion.')
    if not report['issues']: report['status']='FOUNDATIONAL_CHECKS_PASSED'
    return report

def save_report(root,report):
    root=Path(root).resolve(); out=root/'artifacts'/'audits'/('P1_00_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
    # Refuse to place output inside a source tree.
    for source in report['sources']:
        if out.is_relative_to(Path(source['path']).parent): raise ValueError('Output overlaps input directory.')
    out.mkdir(parents=True,exist_ok=False)
    (out/'audit_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'gate.json').write_text(json.dumps({'status':report['status'],'training_authorized':False,'report_sha256':digest(out/'audit_report.json'),'config_sha256':report['config_sha256'],'source_hashes':{s['language']:s['sha256'] for s in report['sources']},'scope':'P1_00 only. No model training authorization; subsequent split and graph-leakage audits remain mandatory.'},indent=2),encoding='utf-8')
    return out

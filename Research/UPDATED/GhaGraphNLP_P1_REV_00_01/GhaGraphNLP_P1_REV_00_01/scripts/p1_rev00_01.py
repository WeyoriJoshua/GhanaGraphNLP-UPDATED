"""Run read-only dataset and evidence audit; no model training or protected test scoring."""
import argparse, collections, csv, json, math, platform, sys, traceback
from pathlib import Path
from core import *

ROOT=Path(__file__).resolve().parents[1]

def historical(out,cfg):
    source=json.loads((ROOT/'configs/manuscript_tables.json').read_text(encoding='utf8')); tables=source['tables']
    audit=[]
    for row in tables[8][1:]:
        l,d,e,lex,joint,reported=row; calc=float(joint)-float(lex); err=abs(calc-float(reported))
        audit.append(dict(language=l,direction=d,reported_e5=e,reported_lexical=lex,reported_joint=joint,reported_difference_pp=reported,calculated_difference_pp=round(calc,4),discrepancy_pp=round(err,4),status='MISMATCH' if err>.025 else 'ROUNDING_COMPATIBLE'))
    write_csv(out/'manuscript_direction_audit.csv',audit,list(audit[0]))
    expected={'lexical_em':(69.12,.7553),'binary_idf_graph':(40.29,.4947),'aggregate_table':(35.77,.4498),'direct_binary_idf':(13.93,.1640),'e5':(42.26,.4900),'labse':(34.47,.4135),'char_tfidf':(24.42,.2769),'minilm':(9.88,.1356),'e5_csls':(54.22,.5898)}
    results=[]; missing=[]
    for method,(s,m) in expected.items():
        spec=cfg.get('historical',{}).get(method)
        rec=dict(method=method,reported_s1_pp=s,reported_mrr=m,computed_s1_pp='',computed_mrr='',rows='',tasks='',sha256='',status='MISSING_ARTIFACT',note='No mapped historical query CSV supplied')
        if spec and Path(spec['path']).is_file():
            rec['sha256']=sha(spec['path'])
            try:
                cols=spec.get('columns',{'query_id':'query_id','language':'language','direction':'direction','success_at_1':'success_at_1','reciprocal_rank':'reciprocal_rank'}); rows=read_csv(spec['path']); buckets=collections.defaultdict(list); seen=set()
                for x in rows:
                    y={k:x[v] for k,v in cols.items()}; lang=next(l for l in LANGS if l.casefold()==y['language'].strip().casefold()); direction=y['direction'].strip().lower(); direction=spec.get('direction_map',{}).get(direction,direction)
                    if direction not in ('en_to_local','local_to_en'): raise ValueError('Specify explicit direction_map')
                    key=(lang,direction,y['query_id']); a,b=float(y['success_at_1']),float(y['reciprocal_rank'])
                    if not y['query_id'] or key in seen or a not in (0,1) or not math.isfinite(b) or not 0<=b<=1 or (a==1)!=(b==1): raise ValueError('invalid/duplicate query outcome')
                    seen.add(key); buckets[key[:2]].append((a,b))
                counts={'Ewe':316,'Fante':300,'Ga':744,'Kusaal':306,'Twi':412}
                expect={(l,d):n-(l=='Twi' and d=='en_to_local') for l,n in counts.items() for d in ('en_to_local','local_to_en')}
                if {k:len(v) for k,v in buckets.items()}!=expect: raise ValueError('Historical task counts do not match manuscript (4155 queries)')
                sa=100*sum(sum(x[0] for x in v)/len(v) for v in buckets.values())/10; mr=sum(sum(x[1] for x in v)/len(v) for v in buckets.values())/10
                rec.update(computed_s1_pp=sa,computed_mrr=mr,rows=len(rows),tasks=len(buckets),status='AGGREGATE_MATCH_ONLY' if abs(sa-s)<=.00500001 and abs(mr-m)<=.00005001 else 'AGGREGATE_MISMATCH',note='Counts and rounded aggregate only; candidate IDs, qrels, fit boundaries and model configuration not independently authenticated')
            except Exception as e: rec.update(status='INVALID_ARTIFACT',note=str(e))
        else: missing.append(method)
        results.append(rec)
    write_csv(out/'historical_evidence_registry.csv',results,list(results[0]))
    dump(out/'historical_audit_summary.json',{'direction_rows':len(audit),'direction_mismatches':sum(x['status']=='MISMATCH' for x in audit),'missing_methods':missing,'note':'No automatic relabelling or experimental verification.'})
    return results,audit

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--output',required=True); p.add_argument('--resume',action='store_true'); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path(a.config).read_text(encoding='utf8')); sources=cfg['sources']; paths=[Path(a.config),*map(lambda x:Path(x['path']),sources),ROOT/'configs/manuscript_tables.json',Path(__file__),ROOT/'scripts/core.py']
    for k in ('semantic_embeddings','semantic_manifest','adjudications'):
        if cfg.get(k): paths.append(Path(cfg[k]))
    paths += [Path(x['path']) for x in cfg.get('historical',{}).values()]
    hashes={str(x.resolve()):sha(x) if x.is_file() else 'MISSING' for x in paths}; signature=sid(hashes)
    state=out/'PREFLIGHT_STATUS.json'
    if state.exists():
        old=json.loads(state.read_text(encoding='utf8'))
        if a.resume and old.get('signature')==signature and old.get('execution')=='COMPLETED' and all((out/k).is_file() and sha(out/k)==v for k,v in old.get('output_hashes',{}).items()): print(json.dumps(old,indent=2)); return 0 if old['data_gate']=='PASS_BOUNDED' else 2
        if not a.resume or old.get('signature')!=signature: raise ValueError('Output directory already used; choose a new directory. --resume requires identical inputs/code.')
    dump(state,{'execution':'RUNNING','signature':signature}); dump(out/'input_hashes.json',hashes)
    try:
        hist,table=historical(out,cfg)
        if not cfg.get('synthetic',False) and any(p not in cfg.get('expected_counts',{}).get(l,{}) for l in LANGS for p in PARTS): raise ValueError('Real audit requires all expected language/partition counts; version justified changes explicitly')
        rows,errs=load_pairs(sources,cfg['columns']); write_csv(out/'invalid_rows.csv',errs,['file','row','reason'])
        if not rows: raise ValueError('No valid processed pairs')
        count=collections.Counter((r['language'],r['partition']) for r in rows)
        counts=[{'language':l,'partition':p,'actual':count[l,p],'expected':cfg.get('expected_counts',{}).get(l,{}).get(p,'')} for l in LANGS for p in PARTS]
        write_csv(out/'partition_counts.csv',counts,['language','partition','actual','expected'])
        mismatches=[x for x in counts if x['expected']!='' and x['actual']!=x['expected']]
        dup=collections.defaultdict(list)
        for r in rows: dup[(r['language'],r['english'],r['local'])].append(r['pair_id'])
        duplicate_pairs=[{'language':k[0],'pair_ids':'|'.join(sorted(v))} for k,v in dup.items() if len(v)>1]; write_csv(out/'duplicate_pairs.csv',duplicate_pairs,['language','pair_ids'])
        inv=text_inventory(rows)
        write_csv(out/'text_inventory.csv',[dict(text_id=k,scope=v['scope'],text=v['text'],partitions='|'.join(sorted(v['partitions'])),pair_ids='|'.join(sorted(v['pair_ids']))) for k,v in sorted(inv.items())],['text_id','scope','text','partitions','pair_ids'])
        embeddings=None; sem='NOT_RUN'
        if cfg.get('semantic_embeddings'):
            manifest=json.loads(Path(cfg['semantic_manifest']).read_text(encoding='utf8')); file=Path(cfg['semantic_embeddings'])
            if manifest['embedding_sha256']!=sha(file) or manifest['inventory_sha256']!=sha(out/'text_inventory.csv') or not manifest.get('model_revision'): raise ValueError('Semantic embedding provenance mismatch')
            with np.load(file,allow_pickle=False) as z:
                ids=z['text_ids'].astype(str); vals=z['embeddings']
                if vals.ndim!=2 or vals.shape[0]!=len(ids) or len(set(ids))!=len(ids) or set(ids)!=set(inv) or not np.isfinite(vals).all() or np.any(np.linalg.norm(vals,axis=1)==0): raise ValueError('Invalid semantic embedding inventory')
                embeddings=dict(zip(ids,vals))
            sem='SCREENED_EXTERNAL_EMBEDDINGS'
        flags,coverage=near_flags(inv,float(cfg.get('char_threshold',.9)),int(cfg.get('min_chars',20)),int(cfg.get('batch_size',128)),embeddings,float(cfg.get('semantic_threshold',.95)))
        accepted=[]; decisions={}
        if cfg.get('adjudications'):
            for r in read_csv(cfg['adjudications']):
                if r['flag_id'] in decisions or r['decision'] not in ('confirmed_overlap','not_overlap','uncertain') or not r.get('reviewer_id','').strip() or not r.get('reason','').strip(): raise ValueError('Invalid adjudication row')
                decisions[r['flag_id']]=r['decision']
            if not set(decisions)<=set(x['flag_id'] for x in flags): raise ValueError('Adjudication IDs do not match current screening')
        for flag in flags:
            flag['decision']=decisions.get(flag['flag_id'],'pending')
            if flag['decision']=='confirmed_overlap': accepted.extend((x,y) for x in flag['pair_ids_a'].split('|') for y in flag['pair_ids_b'].split('|'))
        fields=['flag_id','kind','scope','similarity','text_id_a','text_id_b','pair_ids_a','pair_ids_b','partitions_a','partitions_b','text_a','text_b','decision']
        write_csv(out/'near_duplicate_flags.csv',flags,fields)
        groups,collisions,crossing=audit_groups(rows,accepted)
        write_csv(out/'proposed_groups.csv',groups,['pair_id','proposed_group_id','partition','language']); write_csv(out/'exact_overlap.csv',collisions,['scope','kind','key_sha256','partitions','pair_ids']); write_csv(out/'cross_partition_components.csv',crossing,['proposed_group_id','partitions','pair_ids'])
        unresolved=sum(x['decision'] in ('pending','uncertain') for x in flags)
        qs,cs,rels,prov=build_candidates(rows)
        write_csv(out/'validation_queries.csv',qs,['task','query_id','text']);write_csv(out/'validation_candidates.csv',cs,['task','candidate_id','text']);write_csv(out/'validation_qrels.csv',rels,['task','query_id','candidate_id','relevance']);write_csv(out/'validation_provenance.csv',prov,['task','query_id','candidate_id','pair_id'])
        summary={'pairs':len(rows),'count_mismatches':mismatches,'invalid_rows':len(errs),'duplicate_pairs':len(duplicate_pairs),'cross_partition_components':len(crossing),'exact_overlap_keys':len(collisions),'near_duplicate_flags':len(flags),'unresolved_flags':unresolved,'semantic_screening':sem,'screening_coverage':coverage,'validation_queries':len(qs),'validation_candidates':len(cs),'validation_qrels':len(rels),'candidate_test_scored':False,'notes':'Audit-only; no automatic split changes. Thresholds are candidate-generation heuristics, not proof of semantic disjointness.'}
        dump(out/'dataset_audit.json',summary)
        blocked=bool(any(count[l,p]==0 for l in LANGS for p in PARTS) or errs or mismatches or duplicate_pairs or crossing or unresolved or any(x['status']!='SCREENED' for x in coverage) or not cfg.get('synthetic',False) and sem=='NOT_RUN')
        gate='BLOCKED' if blocked else 'PASS_BOUNDED'; evidence='BLOCKED' if any(x['status']!='AGGREGATE_MATCH_ONLY' for x in hist) or any(x['status']=='MISMATCH' for x in table) else 'AGGREGATE_ONLY'
        report={'execution':'COMPLETED','signature':signature,'data_gate':gate,'historical_evidence_gate':evidence,'synthetic':cfg.get('synthetic',False),'semantic_screening':sem,'publication_ready':False,'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__},'summary':summary,'output_hashes':{x.name:sha(x) for x in out.iterdir() if x.is_file() and x!=state}}
        dump(state,report); print(json.dumps(report,indent=2)); return 2 if blocked else 0
    except Exception as e:
        dump(state,{'execution':'FAILED','signature':signature,'error':str(e),'publication_ready':False}); traceback.print_exc(); return 1
if __name__=='__main__': sys.exit(main())

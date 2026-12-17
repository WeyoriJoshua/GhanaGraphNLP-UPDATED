"""Compare conservative source reconstruction with processed pairs; does not assign splits."""
import argparse,collections
from pathlib import Path
from core import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads(Path(a.config).read_text(encoding='utf8'));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    sources=cfg['raw_sources']; seen={}; provenance=[]; quarantine=[]; summary=[]; unverified=[]
    if len(sources)!=5 or {x['language'] for x in sources}!=set(LANGS):raise ValueError('Require one explicit raw mapping per language')
    for s in sources:
        file=Path(s['path']); actual=sha(file); expected=s.get('sha256'); revision=s.get('revision');
        if expected and actual!=expected:raise ValueError(f'Raw hash mismatch: {file}')
        if not expected or not revision:unverified.append(s['language'])
        rows=read_csv(file);incomplete=dups=0
        for i,r in enumerate(rows,2):
            en,lo=canonical(r[s['english_column']]),canonical(r[s['local_column']]);srcid=f'{s["language"]}:{actual}:{i}'
            if not en or not lo:incomplete+=1;quarantine.append({'source_record_id':srcid,'language':s['language'],'reason':'incomplete'});continue
            key=(s['language'],en,lo);pid=sid(*key)
            if key in seen:dups+=1
            else:seen[key]=dict(reconstructed_pair_id=pid,language=s['language'],english=en,local=lo)
            provenance.append({'source_record_id':srcid,'reconstructed_pair_id':pid,'source_revision':revision or 'UNVERIFIED'})
        summary.append({'language':s['language'],'raw':len(rows),'incomplete':incomplete,'excess_duplicates':dups,'unique':len(rows)-incomplete-dups,'sha256':actual,'revision':revision or 'UNVERIFIED'})
    write_csv(out/'reconstructed_pairs.csv',list(seen.values()),['reconstructed_pair_id','language','english','local']);write_csv(out/'source_provenance.csv',provenance,['source_record_id','reconstructed_pair_id','source_revision']);write_csv(out/'quarantine.csv',quarantine,['source_record_id','language','reason']);write_csv(out/'raw_counts.csv',summary,list(summary[0]));status={'reconstructed_pairs':len(seen),'unverified_source_hash_or_revision':unverified,'comparison':'NOT_RUN','publication_ready':False}
    if cfg.get('processed_config'):
        c=json.loads(Path(cfg['processed_config']).read_text(encoding='utf8')); rows,errs=load_pairs(c['sources'],c['columns']); keys={(r['language'],r['english'],r['local']) for r in rows}; diffs=[dict(language=k[0],english=k[1],local=k[2],status=label) for label,ks in [('RAW_ONLY',set(seen)-keys),('PROCESSED_ONLY',keys-set(seen))] for k in sorted(ks)];write_csv(out/'reconstruction_differences.csv',diffs,['language','english','local','status']);status.update(comparison='MATCH_CANONICAL_SET' if not diffs and not errs else 'MISMATCH',differences=len(diffs),invalid_processed_rows=len(errs))
    dump(out/'raw_reconstruction_status.json',status);print(json.dumps(status,indent=2));return 2 if unverified or status['comparison']!='MATCH_CANONICAL_SET' else 0
if __name__=='__main__':raise SystemExit(main())

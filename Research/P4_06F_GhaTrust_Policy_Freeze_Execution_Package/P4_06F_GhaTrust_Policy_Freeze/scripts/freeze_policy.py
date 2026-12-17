"""P4_06F: validation-only policy replay + tamper-evident freeze evidence.
No test paths, test data, or authorization mode is supported.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd

FILES = ['P4_06C_LOCK.json', 'CONSENSUS_SELECTION.csv', 'CALIBRATION_STATUS.json',
         'RUN_STATUS(5).json', 'VALIDATION_SCREENING_THRESHOLDS.csv', 'validation_confidence_evidence.csv']
EXPECTED_REV = 'd128750597153bb5987e10b1c3493a34e5a4502a'
METHODS = ['text', 'graph', 'rewired_mean', 'permuted', 'lexical', 'graph_lexical', 'aligned_direct', 'aligned_direct_char']
LANGUAGES = ['Ewe', 'Fante', 'Ga', 'Kusaal', 'Twi']
DIRECTIONS = ['en_to_local', 'local_to_en']

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def strict(condition, message):
    if not condition: raise ValueError(message)

def run(indir, outdir):
    indir, outdir = Path(indir), Path(outdir)
    strict(indir.resolve()!=outdir.resolve(), 'Inputs and outputs must be different directories')
    strict(all((indir / f).is_file() for f in FILES), 'Required input file missing')
    lock=json.loads((indir/'P4_06C_LOCK.json').read_text(encoding='utf-8-sig'))
    status=json.loads((indir/'CALIBRATION_STATUS.json').read_text(encoding='utf-8-sig'))
    run_status=json.loads((indir/'RUN_STATUS(5).json').read_text(encoding='utf-8-sig'))
    strict(lock['status']=='DEVELOPMENT_CONFIGURATION_LOCKED_TEST_BLOCKED','Development lock invalid')
    strict(not lock['test_evaluation_authorized'] and not lock['test_candidate_opened'], 'Test boundary violated in P4_06C lock')
    strict(not run_status['test_evaluation_authorized'] and not status['test_evaluation_authorized'], 'Test boundary violated in status')
    strict(lock['encoder_revision']=='UNPINNED_HF_REVISION_REQUIRES_RESOLUTION', 'Unexpected P4_06C revision state; do not overwrite historical evidence')
    strict(run_status['encoder_revision']==status['locked_revision']==EXPECTED_REV,'Pinned E5 revision inconsistency')
    strict(run_status['input_train_sha256']==lock['source_data']['train_sha256'],'Train hash inconsistency')
    strict(run_status['input_validation_sha256']==lock['source_data']['validation_sha256'],'Validation hash inconsistency')
    strict(status['input_evidence_sha256']==digest(indir/'validation_confidence_evidence.csv'),'Calibration evidence hash mismatch')
    strict(status['method_tasks']==80 and status['zero_accept_tasks']==31,'Calibration summary changed')

    configs=pd.read_csv(indir/'CONSENSUS_SELECTION.csv')
    policies=pd.read_csv(indir/'VALIDATION_SCREENING_THRESHOLDS.csv')
    df=pd.read_csv(indir/'validation_confidence_evidence.csv',dtype={'group_key':str,'query_key':str})
    strict(len(df)==run_status['rows']==33240, 'Unexpected confidence count')
    strict(run_status['queries']==4155 and run_status['tasks']==10 and run_status['methods']==8,'Run metadata inconsistent')
    strict(len(configs)==8 and set(configs.method)==set(METHODS),'Configuration methods mismatch')
    strict(len(policies)==80 and not policies[['method','language','direction']].duplicated().any(), 'Invalid policy keys')
    strict(set(policies.method)==set(METHODS) and set(policies.language)==set(LANGUAGES) and set(policies.direction)==set(DIRECTIONS), 'Policy task coverage invalid')
    strict((df.partition=='validation').all() and set(df.method)==set(METHODS) and set(df.language)==set(LANGUAGES) and set(df.direction)==set(DIRECTIONS),'Wrong evidence partition or methods')
    strict(df[['method','language','direction','query_key']].notna().all().all() and not df[['method','language','direction','query_key']].duplicated().any(),'Duplicate evidence keys')
    strict(df[['margin','success_at_1','top1_score','top2_score']].notna().all().all(),'Missing confidence fields')
    strict(np.isfinite(df[['margin','top1_score','top2_score']].to_numpy(dtype=float)).all(),'Nonfinite confidence fields')
    strict((df.margin>=-1e-10).all() and np.allclose(df.margin,df.top1_score-df.top2_score,atol=1e-7,rtol=1e-7), 'Margin arithmetic invalid')
    strict(df.success_at_1.isin([0,1]).all(),'Incorrect labels')

    for method, x in configs.set_index('method').iterrows():
        strict(method in lock['methods'],'Method omitted from lock')
        strict(np.isclose(float(x.graph_alpha),float(lock['methods'][method]['graph_alpha'])),'Configuration graph alpha mismatch')
        strict(np.isclose(float(x.lexical_beta),float(lock['methods'][method]['lexical_beta'])),'Configuration lexical beta mismatch')
        d=df[df.method==method]
        strict(np.isclose(d.graph_alpha,float(x.graph_alpha)).all() and np.isclose(d.lexical_beta,float(x.lexical_beta)).all(),'Evidence weight mismatch')

    replay=[]
    for p in policies.itertuples(index=False):
        part=df[(df.method==p.method)&(df.language==p.language)&(df.direction==p.direction)]
        strict(len(part)==int(p.n_validation_queries),f'Query count mismatch: {p.method} {p.language} {p.direction}')
        if p.status=='ABSTAIN_ALL':
            strict(pd.isna(p.threshold) and int(p.accepted_queries)==0 and int(p.accepted_groups)==0,'Bad abstain-all record')
            strict(pd.isna(p.error_groups) and pd.isna(p.screening_upper_bound),'Abstain-all must have undefined risk')
            mask=np.zeros(len(part),dtype=bool)
        else:
            strict(p.status=='CALIBRATION_SCREEN_PASSED' and np.isfinite(p.threshold),'Unexpected policy status')
            strict(np.isfinite(p.screening_upper_bound) and 0<=p.screening_upper_bound<=0.10+1e-10,'Invalid screening upper bound')
            mask=(part.margin.to_numpy()>float(p.threshold))
        accepted=part.loc[mask]
        n=len(accepted)
        groups=accepted.groupby('group_key',dropna=False)['success_at_1'].min() if n else pd.Series(dtype=int)
        error_groups=int((groups==0).sum())
        strict(n==int(p.accepted_queries) and len(groups)==int(p.accepted_groups), f'Policy acceptance mismatch: {p.method} {p.language} {p.direction}')
        if n: strict(error_groups==int(p.error_groups), f'Policy error groups mismatch: {p.method} {p.language} {p.direction}')
        replay.append(dict(method=p.method,language=p.language,direction=p.direction,status=p.status,
                           threshold=(None if pd.isna(p.threshold) else float(p.threshold)),
                           queries=len(part), accepted=n, accepted_groups=len(groups),
                           error_groups=(error_groups if n else None),
                           query_risk=(float(1-accepted.success_at_1.mean()) if n else None),
                           group_any_error_risk=(error_groups/len(groups) if len(groups) else None),
                           coverage=n/len(part)))
    replay=pd.DataFrame(replay)
    strict(int((replay.accepted==0).sum())==31,'Zero-accept count mismatch')
    strict(int((replay.status=='CALIBRATION_SCREEN_PASSED').sum())==49,'Passed policy count mismatch')
    strict(int(replay[(replay.language=='Ga')].accepted.sum())==0, 'Ga outcome mismatch')
    outdir.mkdir(parents=True,exist_ok=True)
    replay.to_csv(outdir/'P4_06F_POLICY_REPLAY.csv',index=False)
    primary=replay[replay.method=='aligned_direct_char'].groupby('language',as_index=False).agg(accepted=('accepted','sum'),queries=('queries','sum'))
    primary['coverage']=primary.accepted/primary.queries
    primary.to_csv(outdir/'P4_06F_PRIMARY_LANGUAGE_COVERAGE.csv',index=False)
    file_hashes={f:digest(indir/f) for f in FILES}
    frozen={
       'stage':'P4_06F','status':'POLICY_FROZEN_TEST_BLOCKED',
       'claim_scope':'RETROSPECTIVE VALIDATION SCREENING ONLY; NO RISK GUARANTEE',
       'model_id':lock['encoder'],'pinned_encoder_revision':EXPECTED_REV,
       'historical_encoder_equivalence':'UNVERIFIED',
       'data':{'train_pairs':18561,'validation_pairs':2078,'unique_validation_queries':4155,'validation_evidence_rows':33240,
               'train_sha256':run_status['input_train_sha256'],'validation_sha256':run_status['input_validation_sha256']},
       'methods':lock['methods'],'primary_method':lock['primary_method'],'primary_comparator':lock['primary_comparator'],
       'target_group_any_error':lock['primary_target_group_any_error'],'nominal_alpha':lock['nominal_alpha'],
       'policy_acceptance_rule':'strictly margin > threshold',
       'policy_source':'VALIDATION_SCREENING_THRESHOLDS.csv; embedded input SHA256',
       'calibration_method':lock['calibration_rule'],
       'n_policies':80,'screening_passed':49,'abstain_all':31,
       'primary_language_coverage':primary.to_dict('records'),
       'test_candidate_opened':False,'test_evaluation_authorized':False,
       'authorization_status':'BLOCKED_PENDING_DOCUMENTED_GOVERNANCE_AND_HISTORICAL_EXPOSURE_APPROVAL',
       'unresolved': ['dataset licensing and provenance approval','linguistic relevance validation','historical exposure attestation and revised split gate',
                      'prospective exchangeability/independence not established','historical encoder revision equivalence unverified'],
       'input_sha256':file_hashes,
       'replay_sha256':digest(outdir/'P4_06F_POLICY_REPLAY.csv'),
    }
    canonical=json.dumps(frozen,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')
    frozen['manifest_sha256_pre_digest']=hashlib.sha256(canonical).hexdigest()
    (outdir/'P4_06F_FROZEN_POLICY_MANIFEST.json').write_text(json.dumps(frozen,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    review={'status':'NOT_AUTHORIZED','test_evaluation_authorized':False,
      'checklist':[
       {'item':'Train/validation structural checks','status':'PASSED_P4_06B'},
       {'item':'Frozen E5/tokenizer weights available','status':'VERIFIED_LOCAL_CURRENT_REVISION'},
       {'item':'Validation policy replay','status':'PASSED_80_OF_80'},
       {'item':'Candidate-test historical exposure','status':'DOCUMENTED_EVIDENCE_NOT_FORMAL_CLEARANCE'},
       {'item':'Source and license authorization','status':'OPEN'},
       {'item':'Linguistic relevance and provenance','status':'OPEN'},
       {'item':'Prospective test independence','status':'UNESTABLISHED'},
       {'item':'Formal risk guarantee','status':'NOT_CLAIMED'}]}
    (outdir/'P4_06F_AUTHORIZATION_REVIEW.json').write_text(json.dumps(review,indent=2)+'\n',encoding='utf-8')
    result={'status':'POLICY_FROZEN_TEST_BLOCKED','policies':80,'screening_passed':49,'abstain_all':31,
            'evidence_rows':33240,'test_evaluation_authorized':False,'manifest_sha256':digest(outdir/'P4_06F_FROZEN_POLICY_MANIFEST.json'),
            'errors':[]}
    (outdir/'P4_06F_STATUS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',default='inputs');p.add_argument('--output',default='outputs/p4_06f_freeze')
    a=p.parse_args();run(a.inputs,a.output)

#!/usr/bin/env python3
"""Read-only P4_06G evidence audit. NEVER reads candidate test data or authorizes evaluation."""
import argparse,csv,hashlib,json,datetime,pathlib,sys
EXPECTED={
 'train_sha256':'e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5',
 'validation_sha256':'92486c2296becffd973ea9f9caec4f9921410c449b4aad074c4e837335bfae96',
 'revision':'d128750597153bb5987e10b1c3493a34e5a4502a',
 'frozen_policy_manifest_sha256':'8780ef80627ae8ab108f6398464e604a8b8944024081ae757a0ec5be103d6492'
}
FILES=['P4_06F_FROZEN_POLICY_MANIFEST.json','P4_06F_AUTHORIZATION_REVIEW.json','P4_06C_LOCK.json','split_audit_report.json','P4_06A_Execution_Evidence.csv','P4_06A_Historical_Exposure_Search.csv']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def readj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def search_counts(path):
 with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
 paths={r.get('Path','') for r in rows}
 mentions={'candidate_test_evaluated_true':0,'candidate_test_evaluated_false':0,'definitive_test_authorized_true':0,'definitive_test_authorized_false':0,'freeze_status_blocked':0}
 for r in rows:
  line=(r.get('Line') or '').lower()
  for key,needle in [('candidate_test_evaluated_true','candidate_test_evaluated'),('candidate_test_evaluated_false','candidate_test_evaluated'),('definitive_test_authorized_true','definitive_test_authorized'),('definitive_test_authorized_false','definitive_test_authorized'),('freeze_status_blocked','freeze_status')]:
   if needle not in line:continue
   if key.endswith('_true') and 'true' in line:mentions[key]+=1
   if key.endswith('_false') and 'false' in line:mentions[key]+=1
   if key.endswith('_blocked') and 'blocked' in line:mentions[key]+=1
 return {'matching_rows':len(rows),'distinct_paths':len(paths),'literal_flag_counts':mentions,'caveat':'Keyword matches are not runtime access logs; flag counts may include quoted documentation and are not exhaustive.'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--inputs',default='inputs');ap.add_argument('--output',default='outputs/p4_06g_governance');a=ap.parse_args()
 inp=pathlib.Path(a.inputs);out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True)
 errors=[]
 for name in FILES:
  if not (inp/name).is_file():errors.append(f'Missing {name}')
 if errors:
  print(json.dumps({'status':'INPUT_ERROR_TEST_BLOCKED','errors':errors,'test_evaluation_authorized':False},indent=2));return 2
 policy=readj(inp/FILES[0]);review=readj(inp/FILES[1]);lock=readj(inp/FILES[2]);split=readj(inp/FILES[3]);
 if sha(inp/FILES[0])!=EXPECTED['frozen_policy_manifest_sha256']:errors.append('Frozen policy manifest bytes differ from audited reference')
 if policy.get('pinned_encoder_revision')!=EXPECTED['revision']:errors.append('Frozen encoder revision mismatch')
 if policy.get('primary_method')!='aligned_direct_char' or policy.get('primary_comparator')!='text':errors.append('Primary method/comparator mismatch')
 if policy.get('n_policies')!=80 or policy.get('screening_passed')!=49 or policy.get('abstain_all')!=31:errors.append('Frozen policy counts mismatch')
 for key in ('train_sha256','validation_sha256'):
  if policy.get('data',{}).get(key)!=EXPECTED[key]:errors.append(f'Policy {key} mismatch')
 if lock.get('source_data',{}).get('train_sha256')!=EXPECTED['train_sha256']:errors.append('Lock training hash mismatch')
 if lock.get('source_data',{}).get('validation_sha256')!=EXPECTED['validation_sha256']:errors.append('Lock validation hash mismatch')
 if split.get('partition_pairs')!={'train':18561,'validation':2078,'test_candidate':2243}:errors.append('Split counts mismatch')
 if split.get('split_structure_status')!='PASS':errors.append('Split integrity not passed')
 if policy.get('test_evaluation_authorized') is not False or lock.get('test_evaluation_authorized') is not False:errors.append('An input improperly claims test authorization')
 if review.get('test_evaluation_authorized') is not False:errors.append('Historical authorization record unexpectedly claims permission')
 if split.get('freeze_status')!='BLOCKED':errors.append('Historical split freeze unexpectedly changed')
 evidence=search_counts(inp/'P4_06A_Execution_Evidence.csv');broad=search_counts(inp/'P4_06A_Historical_Exposure_Search.csv')
 inventory=[{'artifact':f,'sha256':sha(inp/f),'bytes':(inp/f).stat().st_size} for f in FILES]
 gates=[
  {'gate':'Split structural integrity','status':'DOCUMENTED_PASS','basis':'split_audit_report.json; structural-only checks'},
  {'gate':'Frozen model and acceptance policy','status':'DOCUMENTED_PASS' if not errors else 'FAILED_INTEGRITY','basis':'P4_06F manifest byte hash and P4_06C settings'},
  {'gate':'Historical runtime test exposure','status':'UNRESOLVED','basis':'keyword searches and source safeguards; no full runtime-access attestation'},
  {'gate':'Source provenance and licensing','status':'UNRESOLVED','basis':'license texts, permitted uses and source-by-source traceability not provided'},
  {'gate':'Linguistic relevance assessment','status':'UNRESOLVED','basis':'no human adjudication protocol/results supplied'},
  {'gate':'Domain/document/semantic leakage','status':'UNRESOLVED','basis':'exact and punctuation checks do not establish semantic separation'},
  {'gate':'Institutional/owner authorization','status':'UNRESOLVED','basis':'no signed accountable approval supplied'},
  {'gate':'Formal risk-control guarantee','status':'NOT_ESTABLISHED','basis':'independence and exchangeability assumptions unverified'}]
 result={
  'stage':'P4_06G','status':'EVIDENCE_AUDITED_TEST_BLOCKED' if not errors else 'INTEGRITY_FAILED_TEST_BLOCKED',
  'execution_timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'test_candidate_opened_by_this_script':False,'test_evaluation_authorized':False,
  'authorization_decision':'NOT_AUTHORIZED',
  'frozen_policy_sha256':EXPECTED['frozen_policy_manifest_sha256'],
  'frozen_policy_revision':EXPECTED['revision'],
  'historical_exposure_keyword_summary':evidence,
  'historical_source_keyword_summary':broad,
  'gates':gates,'integrity_errors':errors,
  'evidence_inventory':inventory,
  'limitations':['Search results are not proof of no historical exposure.',
    'A dataset partition filename does not establish legal permission or independent test status.',
    'This script cannot approve test access, even when all machine-checkable checks pass.',
    'Formal research/owner approval and documentation are separate from computational integrity.']}
 (out/'P4_06G_EVIDENCE_AUDIT.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 with (out/'P4_06G_GATE_REGISTER.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['gate','status','basis']);w.writeheader();w.writerows(gates)
 with (out/'P4_06G_EVIDENCE_INVENTORY.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['artifact','sha256','bytes']);w.writeheader();w.writerows(inventory)
 (out/'P4_06G_DECISION_RECORD.md').write_text('# P4_06G Governance Decision Record\n\n**Decision: NOT AUTHORIZED. Test-candidate evaluation remains blocked.**\n\nMachine-checkable evidence integrity: '+('PASS' if not errors else 'FAILED')+'\n\nHistorical runtime exposure, licensing/provenance, linguistic relevance adjudication, semantic leakage and accountable approvals remain unresolved. The audit does not access test-candidate data.\n\nA retrospective holdout, if eventually approved, must be distinguished from prospective independent confirmation. See `P4_06G_GATE_REGISTER.csv`.\n',encoding='utf-8')
 print(json.dumps({'status':result['status'],'evidence_files':len(inventory),'gates':len(gates),'unresolved_gates':sum(g['status']=='UNRESOLVED' for g in gates),'test_evaluation_authorized':False,'errors':errors},indent=2))
 return 1 if errors else 0
if __name__=='__main__':sys.exit(main())

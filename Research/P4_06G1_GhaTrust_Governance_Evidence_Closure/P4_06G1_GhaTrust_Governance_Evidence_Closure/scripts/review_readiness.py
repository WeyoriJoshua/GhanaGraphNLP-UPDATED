import csv,hashlib,json,datetime,argparse
from pathlib import Path
EXPECTED='8780ef80627ae8ab108f6398464e604a8b8944024081ae757a0ec5be103d6492'
def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def run(root):
 inp=root/'inputs'; out=root/'outputs';out.mkdir(exist_ok=True)
 original=json.loads((inp/'P4_06G_EVIDENCE_AUDIT.json').read_text(encoding='utf-8-sig'))
 policy=inp/'P4_06F_FROZEN_POLICY_MANIFEST.json'
 errors=[]
 if sha256(policy)!=EXPECTED:errors.append('Frozen policy changed: SHA-256 mismatch')
 if original.get('authorization_decision')!='NOT_AUTHORIZED' or original.get('test_evaluation_authorized') is not False: errors.append('Original governance audit inconsistent')
 with (root/'EVIDENCE_CLOSURE_REGISTER.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 if len(rows)!=5:errors.append('Expected five unresolved gates')
 for r in rows:
  if r.get('current_status')!='UNRESOLVED':errors.append('Do not overwrite original unresolved status for '+r.get('gate','?'))
  if r.get('review_decision') not in ('PENDING','EVIDENCE_SUBMITTED_FOR_REVIEW','REVIEWED_WITH_LIMITATIONS','REJECTED'):
   errors.append('Invalid review decision for '+r.get('gate','?'))
  # Never interpret populated reviewer fields as authorization.
 completeness=sum(bool(r.get('submitted_evidence_path','').strip()) and bool(r.get('reviewer_name_role','').strip()) for r in rows)
 report={'stage':'P4_06G.1','status':'EVIDENCE_CLOSURE_IN_PROGRESS_TEST_BLOCKED','test_evaluation_authorized':False,'authorization_decision':'NOT_AUTHORIZED','frozen_policy_sha256':EXPECTED,'gates_pending_human_closure':5,'gates_with_evidence_and_named_reviewer':completeness,'original_governance_status':original.get('status'),'format_or_integrity_errors':errors,'note':'This audit never grants dataset rights, ethical approval, statistical risk guarantees or test access.'}
 (out/'P4_06G1_READINESS_REPORT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
 summary='# P4_06G.1 readiness\n\n**NOT AUTHORIZED.**\n\nOriginal status: '+str(original.get('status'))+'\n\n'+str(completeness)+'/5 gates have a named reviewer and supplied evidence path (not independently verified).\n\n'+('Integrity errors: '+str(errors) if errors else 'Machine-checkable format and policy hash passed.')+'\n\nNo candidate-test dataset was opened.\n'
 (out/'P4_06G1_READINESS_REPORT.md').write_text(summary,encoding='utf8')
 print(json.dumps(report,indent=2))
 return 1 if errors else 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parents[1]));a=p.parse_args();raise SystemExit(run(Path(a.root)))

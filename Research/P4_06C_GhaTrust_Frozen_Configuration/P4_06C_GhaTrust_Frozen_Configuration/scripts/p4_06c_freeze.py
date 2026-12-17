#!/usr/bin/env python3
"""Development-only configuration lock. Does not read test_candidate.csv."""
import argparse,csv,hashlib,json,collections,subprocess,sys
from pathlib import Path
from p4_06b_preflight import run as preflight
METHODS=['text','graph','rewired_mean','permuted','lexical','graph_lexical','aligned_direct','aligned_direct_char']
EXPECTED_GRID_A={0.0,0.003,0.01,0.03,0.06}
EXPECTED_GRID_B={0.0,0.003,0.01,0.03,0.06}
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main(inputs,out):
 out.mkdir(parents=True,exist_ok=True)
 if preflight(inputs,out/'preflight')!=0:raise ValueError('P4_06B integrity preflight failed')
 p=inputs/'development_inner_weight_selection.csv'
 rows=list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
 folds={0,1,2}
 choices={}
 audit=[]
 for method in METHODS:
  chosen=[]
  for fold in sorted(folds):
   rs=[r for r in rows if r['method']==method and int(r['outer_fold'])==fold]
   ss=[r for r in rs if int(r['selected'])==1]
   if len(ss)!=1:raise ValueError(f'{method} fold {fold}: expected exactly one selected weight')
   c=ss[0]
   a,b=float(c['graph_alpha']),float(c['lexical_beta'])
   if a not in EXPECTED_GRID_A or b not in EXPECTED_GRID_B:raise ValueError('Out-of-grid parameter')
   chosen.append((a,b))
   audit.append({'method':method,'outer_fold':fold,'alpha':a,'beta':b})
  count=collections.Counter(chosen)
  # Deterministic consensus: max frequency; ties: lexicographic smallest (alpha,beta).
  fixed=min(chosen,key=lambda x:(-count[x],x[0],x[1]))
  choices[method]={'graph_alpha':fixed[0],'lexical_beta':fixed[1],
                   'selected_folds':count[fixed], 'selected_from':'three development inner selections'}
 expected={'text':(0,0),'graph':(.01,0),'rewired_mean':(.01,0),'permuted':(0,0),
           'lexical':(0,.03),'graph_lexical':(.01,.03),'aligned_direct':(.06,0),
           'aligned_direct_char':(.06,.03)}
 if any((v['graph_alpha'],v['lexical_beta'])!=expected[k] for k,v in choices.items()):
  raise ValueError('Consensus disagrees with audited expected selections; stop and investigate')
 reference=Path(__file__).resolve().parent.parent/'reference_source'
 source_hashes={x.name:digest(x) for x in sorted(reference.glob('*.py'))}
 cfg={'stage':'P4_06C','status':'DEVELOPMENT_CONFIGURATION_LOCKED_TEST_BLOCKED',
      'source_data':{'train_sha256':digest(inputs/'train.csv'),'validation_sha256':digest(inputs/'validation.csv'),
                     'inner_selection_sha256':digest(p)},
      'retrieval_backend':'e5','encoder':'intfloat/multilingual-e5-base',
      'encoder_revision':'UNPINNED_HF_REVISION_REQUIRES_RESOLUTION',
      'source_sha256':source_hashes,
      'methods':choices,'primary_method':'aligned_direct_char','primary_comparator':'text',
      'primary_target_group_any_error':0.10,'nominal_alpha':0.05,
      'calibration_rule':'Validation only; strict margin > threshold; group-any-accepted-error Clopper-Pearson upper bound, Bonferroni over candidate thresholds per method-language-direction. Exploratory only, not a formal guarantee.',
      'risk_unit':'accepted group with >=1 accepted query error',
      'calibration_status':'AWAITING_VALIDATION_QUERY_LEVEL_SCORES',
      'score_requirements':['method','language','direction','group_key','query_key','margin','success_at_1','candidate_count'],
      'evidence_requirement':'Scores must be freshly computed on validation split using fixed train-only fitted retrieval and full within-language validation candidate pools. Do not reuse OOF train scores.',
      'test_candidate_opened':False,'test_evaluation_authorized':False,
      'dataset_governance':'BLOCKED; historical exposure and licensing/linguistic provenance still need formal authorization',
      'claim_scope':'retrospective development-only configuration; no held-out confirmation or deployment risk guarantee',
      'remaining_blockers':['verify identical source/scoring to P4_02','pin E5 model revision/tokenizer',
         'generate validation confidence evidence with fixed weights','fit calibration thresholds',
         'complete governance/exposure attestation and declare test release separately']}
 encoded=json.dumps(cfg,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
 cfg['configuration_sha256_pre_signature']=hashlib.sha256(encoded).hexdigest()
 (out/'P4_06C_LOCK.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding='utf-8')
 with (out/'CONSENSUS_SELECTION.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['method','graph_alpha','lexical_beta','selected_folds','selected_from']);w.writeheader()
  for m in METHODS:w.writerow({'method':m,**choices[m]})
 print(json.dumps({'status':cfg['status'],'methods':len(choices),'primary_method':cfg['primary_method'],
                  'train_pairs':18561,'validation_pairs':2078,'test_evaluation_authorized':False,'errors':[]},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('inputs'));p.add_argument('--output',type=Path,default=Path('outputs/p4_06c_freeze'));a=p.parse_args()
 try:main(a.inputs,a.output)
 except Exception as e:print(json.dumps({'status':'FAILED_FREEZE','error':str(e)}));sys.exit(1)

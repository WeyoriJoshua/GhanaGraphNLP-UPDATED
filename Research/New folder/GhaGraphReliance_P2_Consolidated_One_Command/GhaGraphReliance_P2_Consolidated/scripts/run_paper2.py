"""Consolidated P2 run: preflight -> nested experiment -> verification/report, one invocation."""
import argparse,csv,hashlib,json,platform,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def preflight(path,langs,folds):
    df=pd.read_csv(path,keep_default_na=False,dtype={'overlap_group_id':str})
    expected={'partition','pair_id','overlap_group_id','language','english','target'}
    missing=sorted(expected-set(df.columns))
    if missing:raise ValueError(f'Missing input columns: {missing}')
    if len(df)!=18561 or not (df.partition=='train').all():raise ValueError('Expected exactly 18,561 Paper 1 training records, no validation/test records')
    if df.pair_id.duplicated().any():raise ValueError('Duplicate pair_id')
    if df[['overlap_group_id','language','english','target']].eq('').any().any():raise ValueError('Empty required field')
    if langs and not set(langs.split(',')).issubset(set(df.language)):raise ValueError('Unknown requested language')
    from p2_03b_nested_pilot import groupsplit
    group_index=groupsplit(df,folds)
    assert df.groupby('overlap_group_id').apply(lambda x:len(set(group_index[x.index]))==1,include_groups=False).all(), 'Group assigned to multiple folds'
    return {'rows':len(df),'languages':sorted(df.language.unique().tolist()),'unique_groups':int(df.overlap_group_id.nunique()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'outer_folds':folds,'group_assignment_check':'passed'}

def verify(out,integrity):
    required=['summary.json','nested_oof_query_metrics.csv','task_metrics.csv','fold_integrity.csv']
    absent=[x for x in required if not (out/x).is_file()]
    if absent:raise RuntimeError('Missing experiment outputs: '+', '.join(absent))
    resource_status='available' if all((out/x).is_file() for x in ['resource_phases.csv','resource_environment.json']) else 'not available in original archived pilot; new executions will log resources'
    s=json.loads((out/'summary.json').read_text())
    if s['input_sha256']!=integrity['sha256']:raise RuntimeError('Input hash mismatch')
    data=pd.read_csv(out/'nested_oof_query_metrics.csv')
    task=pd.read_csv(out/'task_metrics.csv')
    fc=pd.read_csv(out/'fold_integrity.csv')
    if len(data)!=s['outer_evaluated_queries']:raise RuntimeError('Query count mismatch')
    if not (fc.shared_groups==0).all():raise RuntimeError('Group overlap reported')
    for col in ['text_success','graph_success','fusion_success','text_only_success','graph_aware_success']:
        if not data[col].isin([0,1]).all():raise RuntimeError(f'Invalid outcomes: {col}')
        calc=float(data.groupby(['language','direction'])[col].mean().mean())
        if abs(calc-float(s['macro'][col]))>1e-10:raise RuntimeError(f'Macro metric disagreement: {col}')
    improvements=[]
    for lang,sub in task.groupby('language'):
        improvements.append({'language':str(lang),'text_s1':float(sub.text_success.mean()),'graph_s1':float(sub.graph_success.mean()),'always_fuse_s1':float(sub.fusion_success.mean()),'text_selector_s1':float(sub.text_only_success.mean()),'graph_selector_s1':float(sub.graph_aware_success.mean()),'graph_minus_text_selector_pp':float(100*(sub.graph_aware_success-sub.text_only_success).mean())})
    pd.DataFrame(improvements).to_csv(out/'language_summary.csv',index=False)
    lines=['# Consolidated Paper 2 execution report','','**Scope:** Training-derived nested grouped TF-IDF / original graph-path pilot; not frozen E5, not a protected test.','','## Execution verification',f'- Input records: {integrity["rows"]:,}',f'- Global groups: {integrity["unique_groups"]:,}',f'- Input SHA-256: `{integrity["sha256"]}`',f'- Outer evaluation queries: {len(data):,}',f'- Shared outer groups: {int(fc.shared_groups.sum())}',f'- Languages: {", ".join(sorted(data.language.unique()))}','','## Macro Success@1 (equal task weighting)']
    for k,v in s['macro'].items():lines.append(f'- {k}: {100*v:.4f}%')
    lines +=['','## Interpretation','These results are a computational methodology pilot. Alpha was informed by previously inspected validation data; therefore the results are exploratory. Candidate pools are fold-specific and differ from Paper 1; independent linguistic validation and a new protected test are pending. No E5-based nested experiment is claimed.']
    (out/'EXECUTION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'status':'verified','evaluated_queries':len(data),'languages':sorted(data.language.unique().tolist()),'macro':s['macro'],'verification':'recomputed query metrics, hashes, group overlap and files','resource_logs':resource_status}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,default=ROOT/'inputs'/'train.csv')
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'full_five_language')
    p.add_argument('--languages',default='',help='Comma-separated subset, e.g. Ewe')
    p.add_argument('--outer-folds',type=int,default=3)
    p.add_argument('--inner-folds',type=int,default=2)
    p.add_argument('--max-features',type=int,default=2000)
    p.add_argument('--alpha',type=float,default=0.005)
    p.add_argument('--verify-existing',action='store_true',help='Verify an already completed output without re-executing')
    a=p.parse_args()
    start=time.time();a.output.mkdir(parents=True,exist_ok=True)
    state={'started_utc':datetime.now(timezone.utc).isoformat(),'mode':'verify-existing' if a.verify_existing else 'run','python':sys.version,'platform':platform.platform(),'parameters':{k:str(v) for k,v in vars(a).items()}}
    statepath=a.output/'PIPELINE_STATUS.json'
    try:
        print('[1/3] Input and group-integrity preflight',flush=True)
        integrity=preflight(a.train,a.languages,a.outer_folds)
        (a.output/'PREFLIGHT.json').write_text(json.dumps(integrity,indent=2))
        state['preflight']='passed';statepath.write_text(json.dumps(state,indent=2))
        if not a.verify_existing:
            print('[2/3] Nested graph/text reconstruction, inner training, outer prediction',flush=True)
            cmd=[sys.executable,str(ROOT/'scripts'/'p2_03b_nested_pilot.py'),'--train',str(a.train),'--output',str(a.output),'--outer-folds',str(a.outer_folds),'--inner-folds',str(a.inner_folds),'--max-features',str(a.max_features),'--alpha',str(a.alpha)]
            if a.languages:cmd+=['--languages',a.languages]
            with (a.output/'PIPELINE_RUN.log').open('w',encoding='utf-8') as f:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout:
                    print(line,end='',flush=True);f.write(line);f.flush()
                result=proc.wait()
            if result!=0:raise RuntimeError('Nested experiment failed; inspect PIPELINE_RUN.log')
            state['experiment']='completed';statepath.write_text(json.dumps(state,indent=2))
        else:print('[2/3] Reusing existing computation (no training)',flush=True)
        print('[3/3] Output verification and merged research report',flush=True)
        state['results']=verify(a.output,integrity)
        state['status']='SUCCESS'
    except Exception as e:
        state['status']='FAILED';state['error']=repr(e)
        raise
    finally:
        state['elapsed_seconds']=round(time.time()-start,2)
        statepath.write_text(json.dumps(state,indent=2),encoding='utf-8')
        print('Status:',state['status'],'| output:',a.output,flush=True)

if __name__=='__main__':main()

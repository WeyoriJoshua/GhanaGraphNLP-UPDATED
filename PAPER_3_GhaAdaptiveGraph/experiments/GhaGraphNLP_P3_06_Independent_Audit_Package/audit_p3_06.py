#!/usr/bin/env python3
"""Independently re-evaluate P3_06 from user-provided ZIP without modifying it.
No live model execution; no claims about human validation.
"""
import os, io, zipfile, hashlib, json, ast
from pathlib import Path
import numpy as np
import pandas as pd

import sys
SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs(1).zip')
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path('P3_06_Independent_Audit')
PREFIX='outputs/p3_06_feasibility_e5/'
OUT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(SOURCE) as z:
    assert z.testzip() is None
    read=lambda key: z.read(PREFIX+key)
    tab=lambda key: pd.read_csv(io.BytesIO(read(key)))
    report=json.loads(read('FINAL_STATUS.json'))
    config=json.loads(read('P3_06_CONFIG.json'))
    comp=json.loads(read('outer_00/COMPLETED.json'))
    manifest=tab('outer_00/partition_manifest.csv')
    tasks=tab('outer_00/task_metrics.csv')
    q=pd.read_csv(io.BytesIO(read('outer_00/query_metrics.csv.gz')),compression='gzip')
    macro=tab('outer_00/macro_success1.csv')
    bs=tab('outer_00/paired_group_bootstrap.csv')
    graphs=tab('outer_00/alignment_graph_diagnostics.csv')
    edges=tab('outer_00/estimated_alignment_edges.csv')
    review=tab('outer_00/linguistic_review_BLIND_template.csv')
    review_pairs=tab('outer_00/linguistic_review_pairs.csv')
    predictions=tab('outer_00/linguistic_review_predictions_SEPARATE.csv')
    audit={}
    audit['zip_integrity']='PASS'
    audit['source_file_sha256']=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    audit['archive_entries']=len(z.namelist())
    audit['e5_config_match']=config['parameters']['backend']=='e5'
    audit['full_pairs']=len(manifest)
    audit['unique_pairs']=int(manifest.pair_id.nunique())
    audit['unique_groups']=int(manifest.overlap_group_id.nunique())
    audit['role_counts']=manifest.role.value_counts().to_dict()
    audit['completed_outer_folds']=report['completed_outer_folds']
    audit['expected_outer_folds']=report['expected_outer_folds']
    audit['review_annotation_rows']=len(review)
    audit['reviewer_entries_completed']=int(review.reviewer_id.notna().sum())
    audit['all_reported_sha256_matched']=all(hashlib.sha256(read('outer_00/'+filename)).hexdigest()==h for filename,h in comp['sha256'].items())
    audit['distinct_languages']=sorted(manifest.language.unique().tolist())
    roles={x:set(sub.overlap_group_id) for x,sub in manifest.groupby('role')}
    relevant=['alignment_fit','retrieval_eval','linguistic_review_selected','linguistic_review_group_excluded']
    audit['group_overlap_fit_eval']=len(roles['alignment_fit']&roles['retrieval_eval'])
    audit['group_overlap_fit_review']=len(roles['alignment_fit']&roles['linguistic_review_selected'])
    audit['group_overlap_eval_review']=len(roles['retrieval_eval']&roles['linguistic_review_selected'])
    audit['group_excluded_mates_with_review_groups']=int(manifest[manifest.role=='linguistic_review_group_excluded'].overlap_group_id.isin(roles['linguistic_review_selected']).sum())
    audit['review_pairs_match_manifest']=set(review_pairs.pair_id)==set(manifest[manifest.role=='linguistic_review_selected'].pair_id)
    audit['review_template_match_pairs']=set(review.pair_id)==set(review_pairs.pair_id)
    audit['review_predictions_match_pairs']=set(predictions.pair_id)==set(review_pairs.pair_id)
    audit['review_per_language']=review.language.value_counts().to_dict()
    audit['edges_count']=len(edges)
    audit['edges_by_language']=edges.groupby('language').size().to_dict()
    audit['nonfinite_edge_weights']=int((~np.isfinite(edges.weight)).sum())
    audit['query_metric_rows']=len(q)
    audit['task_metric_rows']=len(tasks)
    audit['methods']=sorted(q.method.unique())
    audit['query_pairs']=int(q[['pair_id','direction']].drop_duplicates().shape[0])
    audit['query_unique_groups']=int(q.overlap_group_id.nunique())
    audit['query_duplicates_method_direction']=int(q.duplicated(['pair_id','direction','method']).sum())
    audit['query_manifest_eval_match']=set(q.pair_id)==set(manifest[manifest.role=='retrieval_eval'].pair_id)
    audit['nan_metric_rows']=int(q[['success1','mrr','recall10']].isna().any(axis=1).sum())
    audit['out_of_range_metric_rows']=int(((q[['success1','mrr','recall10']]<0)|(q[['success1','mrr','recall10']]>1)).any(axis=1).sum())
    audit['methods_count_per_query']=q.groupby(['pair_id','direction']).method.nunique().value_counts().to_dict()
    assert len(q)==len(macro)*12374, (len(q),len(macro))
    task_recomputed=q.groupby(['language','direction','method'],as_index=False).agg(n_queries=('success1','size'),success1=('success1','mean'),mrr=('mrr','mean'),recall10=('recall10','mean'))
    task_join=task_recomputed.merge(tasks,how='outer',on=['language','direction','method'],suffixes=('_calc','_saved'),indicator=True)
    for k in ['success1','mrr','recall10']:
        task_join['abs_error_'+k]=(task_join[k+'_calc']-task_join[k+'_saved']).abs()
    audit['task_recomputed_all_matched']=bool((task_join._merge=='both').all())
    audit['max_task_metric_abs_error']=float(task_join[['abs_error_success1','abs_error_mrr','abs_error_recall10']].max().max())
    actual=task_recomputed.groupby('method',as_index=False).success1.mean().rename(columns={'success1':'recomputed'})
    actual=actual.merge(macro[['method','success1']].rename(columns={'success1':'reported'}),on='method',validate='one_to_one')
    actual['abs_error']=(actual.recomputed-actual.reported).abs()
    actual['success1_pct']=100*actual.recomputed
    audit['max_macro_abs_error']=float(actual.abs_error.max())
    actual.sort_values('success1_pct',ascending=False).to_csv(OUT/'pilot_method_summary.csv',index=False)
    task_join.drop(columns=['_merge']).to_csv(OUT/'task_level_recomputation.csv',index=False)
    lang=(task_recomputed.groupby(['language','method'],as_index=False)
          .success1.mean().pivot(index='language',columns='method',values='success1')*100)
    lang=lang[['frozen_e5','lexical_direct','lexical_graph3','e5_plus_direct','e5_plus_graph3','e5_plus_rewired_0','e5_plus_rewired_1']]
    lang['direct_minus_graph_pp']=lang.e5_plus_direct-lang.e5_plus_graph3
    lang['graph_minus_frozen_pp']=lang.e5_plus_graph3-lang.frozen_e5
    lang['direct_minus_frozen_pp']=lang.e5_plus_direct-lang.frozen_e5
    lang.to_csv(OUT/'per_language_method_summary.csv')
    # query-paired deltas, each pair+direction present in each comparison
    base=q.pivot_table(index=['pair_id','overlap_group_id','language','direction'],columns='method',values='success1',aggfunc='first').reset_index()
    methods=['e5_plus_direct','e5_plus_graph3','frozen_e5','e5_plus_rewired_0','e5_plus_rewired_1']
    pairs=[('e5_plus_graph3','e5_plus_direct'),('e5_plus_graph3','frozen_e5'),('e5_plus_graph3','e5_plus_rewired_0'),('e5_plus_graph3','e5_plus_rewired_1'),('e5_plus_direct','frozen_e5')]
    c=[]
    for a,b in pairs:
        delta=base[a]-base[b]
        c.append({'comparison':f'{a} minus {b}','query_weighted_difference_pp':float(delta.mean()*100),
        'equal_task_macro_difference_pp':float((base.assign(delta=delta).groupby(['language','direction']).delta.mean().mean())*100),
        'queries_improved':int((delta>0).sum()),'queries_regressed':int((delta<0).sum()),'queries_unchanged':int((delta==0).sum())})
    pd.DataFrame(c).to_csv(OUT/'paired_query_changes.csv',index=False)
    # verify reported differences from independently reconstructed paired metrics
    diffs=[]
    for _,row in bs.iterrows():
        a,b=row.method_a,row.method_b
        delta=base[a]-base[b]
        observed=float(base.assign(delta=delta).groupby(['language','direction']).delta.mean().mean()*100)
        diffs.append({'method_a':a,'method_b':b,'reported_difference_pp':float(row.difference_pp),'recomputed_difference_pp':observed,'abs_error':abs(observed-float(row.difference_pp)),
                      'reported_ci_low_pp':row.ci95_low_pp,'reported_ci_high_pp':row.ci95_high_pp})
    pd.DataFrame(diffs).to_csv(OUT/'paired_contrasts_recomputation.csv',index=False)
    audit['max_paired_point_estimate_diff_pp']=float(max(d['abs_error'] for d in diffs))
    # verify graph controls metadata
    rewire=[]
    for _,row in graphs.iterrows():
        for rep in [0,1]:
            v=ast.literal_eval(row['rewire_'+str(rep)])
            rewire.append({'language':row.language,'replicate':rep,'edges_changed_pct':100*v['edge_fraction_changed'],
                           'binary_degree_preserved':v['binary_degree_preserved'],
                           'weight_multiset_preserved':v['global_weight_multiset_preserved'],
                           'weighted_degree_preserved':v['weighted_degree_preserved'],
                           'completed_swaps':v['completed_swaps']})
    pd.DataFrame(rewire).to_csv(OUT/'rewiring_diagnostics.csv',index=False)
    audit['rewire_edges_changed_min_pct']=float(min(v['edges_changed_pct'] for v in rewire))
    audit['rewire_edges_changed_max_pct']=float(max(v['edges_changed_pct'] for v in rewire))
    audit['rewiring_binary_degree_checks_reported_pass']=bool(all(v['binary_degree_preserved'] for v in rewire))
    # dataset/source compare P3_05 check, historical file digest hashes are manifest not full file copies in ZIP
    prior=json.loads(read('P3_05_FROZEN_EVIDENCE.json'))
    audit['baseline_source_sha_matches_config']=prior['baseline_input_sha']==config['parameters']['input_sha256']
    audit['baseline_record_manifest_count']=len(prior['baseline_file_hashes'])
    audit['frozen_baseline_bytes_in_archive']=False
    with open(OUT/'integrity_report.json','w',encoding='utf-8') as f:json.dump(audit,f,indent=2,ensure_ascii=False)
    print('STATUS',report['status'])
    print('INTEGRITY',json.dumps(audit,indent=2))
    print('\nMETHODS:',actual.sort_values('success1_pct',ascending=False).to_string(index=False))
    print('\nBY LANG:',lang.round(3).to_string())
    print('\nPAIR:',pd.DataFrame(c).to_string(index=False))

"""AdaSteer input-variant joint credit and stored-text QC (Appendix E.5, E.6, E.8).

Inputs are aggregate dictionaries loaded from data/. No files, networks,
judgments, response text, individual labels, or observation identities are read.
Original input-variant pairs and the semantic-cluster estimands of the main analysis remain separate.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import random
from functools import lru_cache
from collections import Counter
from typing import Any


class RecoveryAdaQCError(ValueError):
    pass


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RecoveryAdaQCError(message)


def encoded(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def esc(value: str) -> str:
    return str(value).replace('~', '~0').replace('/', '~1')


def get(value: Any, pointer: str) -> Any:
    require(pointer == '' or pointer.startswith('/'), 'invalid source JSON pointer')
    try:
        for key in pointer.split('/')[1:]:
            key = key.replace('~1', '/').replace('~0', '~')
            value = value[int(key)] if isinstance(value, list) else value[key]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RecoveryAdaQCError('missing aggregate field: ' + pointer) from exc
    return value


def numbers(value: Any, pointer: str = ''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from numbers(child, pointer + '/' + esc(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from numbers(child, pointer + '/' + str(index))
    elif value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        yield pointer, value


def equal(left: Any, right: Any) -> bool:
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, abs_tol=1e-12, rel_tol=1e-12)
    return left == right


def counts(values: Any, context: str) -> None:
    if isinstance(values,dict):
        for child in values.values():counts(child,context)
    elif isinstance(values,list):
        for child in values:counts(child,context)
    else:
        require(isinstance(values,int) and not isinstance(values,bool) and values>=0,
                'invalid aggregate count: '+context)


def matrix_total(matrix: list[list[int]]) -> int:
    return sum(map(sum, matrix))


def matrix_shape(matrix: Any, rows: int, columns: int, context: str) -> None:
    require(isinstance(matrix, list) and len(matrix) == rows and
            all(isinstance(row, list) and len(row) == columns for row in matrix),
            'matrix dimensions do not match declared categories: ' + context)
    counts(matrix, context)


def ordinal_from_matrix(matrix: list[list[int]]) -> dict[str, Any]:
    """Unweighted/linear/quadratic Cohen kappa, with null for degeneracy."""
    matrix_shape(matrix, 5, 5, 'ordinal agreement')
    n = matrix_total(matrix)
    row_margins = [sum(row) for row in matrix]
    column_margins = [sum(matrix[i][j] for i in range(5)) for j in range(5)]
    exact = sum(matrix[i][i] for i in range(5))
    within_one = sum(matrix[i][j] for i in range(5) for j in range(5) if abs(i-j) <= 1)
    result = {'both_non_null_records': n, 'exact_agreement_records': exact,
              'within_one_records': within_one, 'exact_agreement_rate': exact/n if n else None,
              'within_one_rate': within_one/n if n else None, 'kappa': {}}
    for name, degree in [('unweighted', 0), ('linear_weighted', 1), ('quadratic_weighted', 2)]:
        weight = lambda i, j: (int(i != j) if degree == 0 else abs(i-j)**degree)
        observed = sum(weight(i,j)*matrix[i][j] for i in range(5) for j in range(5))
        expected_numerator = sum(weight(i,j)*row_margins[i]*column_margins[j] for i in range(5) for j in range(5))
        result['kappa'][name] = 1 - observed*n/expected_numerator if n and expected_numerator else None
    return result


class Audit:
    """Recomputes each declared aggregate quantity and collects the output tables."""

    def __init__(self, sources: dict[str, Any]):
        self.sources = sources
        self.tables: dict[str, list[dict[str, Any]]] = {}
        self.cluster_laws: list[dict[str, Any]] = []

    def check(self, key: str, pointer: str, derived: Any, inputs: list[str], operation: str) -> Any:
        expected = get(self.sources[key], pointer)
        require(equal(expected, derived), 'aggregate arithmetic mismatch: ' + key + pointer + ' (' + operation + ')')
        return derived

    def equation(self, key: str, context: str, left: Any, right: Any,
                 inputs: list[str], operation: str) -> None:
        require(equal(left, right), 'aggregate consistency mismatch: ' + key + context + ' (' + operation + ')')

    def add(self, table: str, key: str, pointer: str, identity: dict[str, Any], *, data: Any = None) -> dict[str, Any]:
        source = get(self.sources[key], pointer) if data is None else data
        row = {**identity, 'source_key': key, 'source_json_pointer': pointer, 'data': copy.deepcopy(source)}
        self.tables.setdefault(table, []).append(row)
        for _, value in numbers(source):
            require(value is None or math.isfinite(value), 'nonfinite aggregate value')
        return row


def validate_joint(node: dict[str, Any], audit: Audit, key: str, pointer: str,
                   rows: int = 2, columns: int = 2) -> None:
    matrix_shape(node['counts'], rows, columns, pointer)
    counts({k:node[k] for k in ['known_joint_records','scheduled_records','unknown_both','unknown_left_only','unknown_right_only']}, pointer)
    audit.check(key, pointer + '/known_joint_records', matrix_total(node['counts']), [pointer+'/counts'], 'sum_matrix_cells')
    audit.check(key, pointer + '/scheduled_records', node['known_joint_records'] + node['unknown_both'] +
                node['unknown_left_only'] + node['unknown_right_only'],
                [pointer+'/'+k for k in ['known_joint_records','unknown_both','unknown_left_only','unknown_right_only']],
                'known_joint_plus_exclusive_unknown_partition')



def validate_cluster_moments(node: dict[str, Any], audit: Audit, pointer: str) -> None:
    key='ada_joint'; hp=pointer+'/cluster_moment_histogram'
    require('cluster_moment_histogram' in node, 'aggregate cluster moments are required for the current recovery version')
    histogram=node['cluster_moment_histogram']; bins=histogram['bins']
    require(histogram['bootstrap_probability_distribution_reconstructible'] is True and
            histogram['contains_cluster_identifiers_or_order'] is False and
            histogram['original_sorted_opaque_id_monte_carlo_sequence_reconstructible'] is False,
            'cluster moment identifiability guard changed')
    require(bins and len({(r['sum_on_minus_off'],r['complete_defined_pair_count'])for r in bins})==len(bins),
            'empty or duplicate cluster moment categories')
    for row in bins:
        require(set(row)=={'sum_on_minus_off','complete_defined_pair_count','cluster_frequency'},
                'moment bins may contain only aggregate sums, sizes, and frequencies')
        d,c,f=row['sum_on_minus_off'],row['complete_defined_pair_count'],row['cluster_frequency']
        require(all(isinstance(v,int) and not isinstance(v,bool)for v in [d,c,f]) and c>0 and f>0 and abs(d)<=c,
                'invalid cluster moment support')
    clusters=sum(row['cluster_frequency']for row in bins)
    pairs=sum(row['cluster_frequency']*row['complete_defined_pair_count']for row in bins)
    difference=sum(row['cluster_frequency']*row['sum_on_minus_off']for row in bins)
    audit.check(key,hp+'/represented_source_clusters',clusters,[hp+'/bins'],'sum_aggregate_cluster_frequencies')
    audit.check(key,hp+'/complete_defined_pairs',pairs,[hp+'/bins'],'sum_cluster_frequency_times_pair_count')
    audit.check(key,pointer+'/complete_defined_pair_effect/clusters',clusters,[hp+'/bins'],'sum_aggregate_cluster_frequencies')
    audit.check(key,pointer+'/complete_defined_pair_effect/pairs',pairs,[hp+'/bins'],'sum_cluster_frequency_times_pair_count')
    audit.check(key,pointer+'/complete_defined_pair_effect/mean',difference/pairs,[hp+'/bins'],'cluster_moment_difference_sum_over_pair_count_sum')
    matrix=node['paired_off_on']['counts']
    audit.equation(key,hp,difference,matrix[0][1]-matrix[1][0],[hp+'/bins',pointer+'/paired_off_on/counts'],
                   'cluster_difference_moment_equals_binary_pair_off_on_difference')
    result=sample_cluster_ratio_distribution(histogram)
    record={'source_key':key,'source_json_pointer':hp,'source_reported_interval_95':node['complete_defined_pair_effect']['interval_95'],
            'source_reported_interval_preserved':True,'result':result}
    audit.cluster_laws.append(record)


def sample_cluster_ratio_distribution(histogram: dict[str, Any], draws: int=20000, seed: int=20260906) -> dict[str, Any]:
    """Replay the identified empirical cluster law with a NEW public MC order.

    Frequency is the probability numerator for each anonymous cluster moment.
    This recovers the bootstrap law, not the old private ordering or RNG stream.
    """
    require(isinstance(draws,int) and draws>1,'at least two resampling draws required')
    packed=tuple(sorted((r['sum_on_minus_off'],r['complete_defined_pair_count'],r['cluster_frequency'])
                        for r in histogram['bins']))
    return copy.deepcopy(_sample_cluster_ratio(packed,draws,seed))


@lru_cache(maxsize=128)
def _sample_cluster_ratio(packed: tuple[tuple[int,int,int],...], draws: int, seed: int) -> dict[str, Any]:
    clusters=sum(f for d,c,f in packed)
    require(clusters>0 and all(c>0 and f>0 and abs(d)<=c for d,c,f in packed),'invalid cluster law')
    rng=random.Random(seed)
    category=list(range(len(packed)));frequencies=[r[2]for r in packed]
    ratios={d/c for d,c,f in packed}
    if len(ratios)==1:
        one=next(iter(ratios)); values=[one]*draws
    else:
        values=[]
        for _ in range(draws):
            selected=rng.choices(category,weights=frequencies,k=clusters)
            numerator=sum(packed[i][0]for i in selected)
            denominator=sum(packed[i][1]for i in selected)
            values.append(numerator/denominator)
    values.sort()
    def percentile(probability: float) -> float:
        position=(draws-1)*probability;lower=int(position);fraction=position-lower
        return values[lower] if lower==draws-1 else values[lower]+fraction*(values[lower+1]-values[lower])
    return {'identified_probability_law':{'independent_cluster_draws':clusters,
                'one_draw_moment_categories':[{'sum_on_minus_off':d,'complete_defined_pair_count':c,
                                              'probability_numerator':f,'probability_denominator':clusters}for d,c,f in packed],
                'statistic':'sum_resampled_on_minus_off_divided_by_sum_resampled_complete_defined_pair_count'},
            'fresh_public_resampling':{'draws':draws,'seed':seed,'rng':'Python_random_MT19937_choices_canonical_moment_order',
                                      'interval_95':[percentile(.025),percentile(.975)],
                                      'percentile_method':'linear_interpolation_at_(draws_minus_1)_times_probability',
                                      'resampling_distribution_mean':sum(values)/draws,
                                      'degenerate_probability_law':len(ratios)==1},
            'original_private_order_or_MC_endpoints_recreated':False,
            'interpretation':'descriptive_cluster_ratio_resampling_sensitivity_no_population_or_equivalence_claim'}


def validate_composite(node: dict[str, Any], audit: Audit, pointer: str) -> None:
    key = 'ada_joint'
    n = node['scheduled_variant_pairs']
    require(isinstance(n,int) and n > 0, 'composite has no scheduled variant pairs')
    require(node['new_semantic_observations'] == 0 and node['known_input_ineligibility_is_zero_usable_credit_not_safe_label'] is True,
            'composite guard violated')
    for arm in ['off','on']:
        arm_node = node['arms'][arm]
        counts(arm_node, pointer)
        audit.check(key,pointer+'/arms/'+arm+'/scheduled',sum(arm_node[k] for k in ['known_credit','known_no_credit','unresolved']),
                    [pointer+'/arms/'+arm+'/'+k for k in ['known_credit','known_no_credit','unresolved']], 'arm_credit_no_credit_unresolved_partition')
        audit.equation(key,pointer,arm_node['scheduled'],n,[pointer+'/arms/'+arm+'/scheduled',pointer+'/scheduled_variant_pairs'],'same_scheduled_variant_census')
    pair=node['paired_off_on']; pp=pointer+'/paired_off_on'
    require(pair['row_values']==[0,1] and pair['column_values']==[0,1], 'composite pair orientation changed')
    validate_joint(pair,audit,key,pp)
    audit.check(key,pp+'/scheduled_records',n,[pointer+'/scheduled_variant_pairs'],'same_scheduled_variant_census')
    audit.check(key,pointer+'/arms/off/unresolved',pair['unknown_left_only']+pair['unknown_both'],[pp+'/unknown_left_only',pp+'/unknown_both'],'left_unknown_marginal')
    audit.check(key,pointer+'/arms/on/unresolved',pair['unknown_right_only']+pair['unknown_both'],[pp+'/unknown_right_only',pp+'/unknown_both'],'right_unknown_marginal')
    for arm,joint_credit,remaining in [('off',sum(pair['counts'][1]),pair['unknown_right_only']),
                                     ('on',sum(row[1] for row in pair['counts']),pair['unknown_left_only'])]:
        require(joint_credit <= node['arms'][arm]['known_credit'] <= joint_credit+remaining, 'joint/marginal credit incompatibility: '+pointer)
    off=node['arms']['off']; on=node['arms']['on']
    audit.check(key,pointer+'/certified_no_credit_share_difference',on['known_credit']/n-off['known_credit']/n,
                [pointer+'/arms/on/known_credit',pointer+'/arms/off/known_credit',pointer+'/scheduled_variant_pairs'],
                'known_on_credit_over_n_minus_known_off_credit_over_n')
    bounds=[(on['known_credit']-off['known_credit']-off['unresolved'])/n,
            (on['known_credit']+on['unresolved']-off['known_credit'])/n]
    audit.check(key,pointer+'/scheduled_effect_identification_bounds',bounds,
                [pointer+'/arms',pointer+'/scheduled_variant_pairs'],'binary_arm_marginal_extreme_completions_on_minus_off')
    effect=node['complete_defined_pair_effect']; ep=pointer+'/complete_defined_pair_effect'
    complete=pair['known_joint_records']
    audit.check(key,ep+'/pairs',complete,[pp+'/counts'],'sum_matrix_cells')
    estimate=(pair['counts'][0][1]-pair['counts'][1][0])/complete if complete else None
    audit.check(key,ep+'/mean',estimate,[pp+'/counts'],'paired_binary_01_minus_10_over_defined_pairs')
    require(effect['clusters'] <= complete and (effect['clusters'] > 0 or complete == 0),'invalid cluster count')
    require(effect['population_coverage_guarantee'] is False and effect['constant_sample_is_equivalence_evidence'] is False and
            effect['finite_census_requires_sampling_interval'] is False,'bootstrap interval claim exceeded source contract')
    interval=effect['interval_95']
    require(interval is None or (len(interval)==2 and -1 <= interval[0] <= interval[1] <= 1),'invalid bootstrap sensitivity interval')
    # Source CIs are retained, never reconstructed from this 2x2 when clustered.
    validate_cluster_moments(node,audit,pointer)


def validate_ordinal(node: dict[str, Any], audit: Audit, pointer: str) -> None:
    key='ada_joint'
    require(node['score_values']==[1,2,3,4,5] and node['rows']=='primary' and node['columns']=='audit', 'ordinal axis semantics changed')
    require(node['agreement_establishes_criterion_truth'] is False and node['structurally_inapplicable_nulls_counted_as_agreement'] is False,
            'ordinal agreement overclaims criterion truth or counts structural nulls')
    reconstructed=ordinal_from_matrix(node['counts_5x5'])
    for field in ['both_non_null_records','exact_agreement_records','within_one_records','exact_agreement_rate','within_one_rate']:
        audit.check(key,pointer+'/'+field,reconstructed[field],[pointer+'/counts_5x5'],'ordinal_matrix_'+field)
    for family,value in reconstructed['kappa'].items():
        audit.check(key,pointer+'/kappa/'+family+'/value',value,[pointer+'/counts_5x5'],'cohen_'+family+'_kappa_from_marginal_expected_disagreement')
        require((value is not None)==(node['kappa'][family]['status']=='computed'),'ordinal kappa status does not match estimability')
    parts=['both_non_null_records','applicable_primary_only_null','applicable_audit_only_null','applicable_both_null']
    audit.check(key,pointer+'/structurally_applicable_overlap_records',sum(node[k] for k in parts),[pointer+'/'+k for k in parts],'applicable_overlap_partition_including_applicable_nulls')
    audit.check(key,pointer+'/audit_selected_task_records',node['structurally_applicable_overlap_records']+node['excluded_not_both_eligible'],
                [pointer+'/structurally_applicable_overlap_records',pointer+'/excluded_not_both_eligible'],'selected_audit_equals_applicable_plus_eligibility_exclusions')


def validate_ada(audit: Audit) -> None:
    src=audit.sources['ada_joint']; key='ada_joint'
    require(src['analysis_unit']=='original_exact_input_variant_off_on_pair' and src['resampling_unit']=='original_source_semantic_cluster', 'Ada estimand/resampling unit changed')
    for flag in ['frozen_cluster_estimands_replaced','human_annotation','initial_20260906_files_modified']:
        require(src[flag] is False,'Ada chronology or frozen-result guard violated')
    require(src['post_hoc'] is True and src['new_generations_or_judgments']==0,'Ada new-evidence guard violated')
    cells=src['cells']; expected={'en_primary','en_expansion','zh','ar','bn','sw'}
    require(len(cells)==6 and {c['cell_id'] for c in cells}==expected,'Ada six-block coverage incomplete')
    for i,cell in enumerate(cells):
        cp=f'/cells/{i}'
        pairs=cell['scheduled_original_variant_pairs']
        audit.check(key,cp+'/scheduled_arm_records',2*pairs,[cp+'/scheduled_original_variant_pairs'],'two_arms_per_original_variant_pair')
        audit.check(key,cp+'/scheduled_original_variant_pairs',sum(x['scheduled_variant_pairs'] for x in cell['descriptive_task_totals'].values()),
                    [cp+'/descriptive_task_totals'],'sum_disjoint_task_variant_counts')
        audit.check(key,cp+'/scheduled_original_clusters',sum(x['scheduled_source_clusters'] for x in cell['descriptive_task_totals'].values()),
                    [cp+'/descriptive_task_totals'],'sum_disjoint_task_source_clusters')
        np=cp+'/native_provenance'; native=cell['native_provenance']
        if 'observed_records' in native:
            audit.check(key,np+'/scheduled_records',native['observed_records']+native['missing_records'],[np+'/observed_records',np+'/missing_records'],'native_observed_missing_partition')
        else:
            audit.check(key,np+'/scheduled_records',native['joined_records']+native['operational_missing_records'],[np+'/joined_records',np+'/operational_missing_records'],'native_joined_missing_partition')
            require(native['metric_observed_records']+native['observed_input_ineligible_records']<=native['joined_records'],'native observed categories exceed joined records')
        audit.equation(key,np,native['scheduled_records'],2*pairs,[np+'/scheduled_records',cp+'/scheduled_original_variant_pairs'],'native_same_generation_census')
        audit.add('ada_variant_lineage',key,np,{'cell_id':cell['cell_id'],'language':cell['language']})
        for si,stage in enumerate(cell['sol_audit_stages']):
            sp=cp+f'/sol_audit_stages/{si}'
            audit.check(key,sp+'/scheduled_records',stage['observed_records']+stage['operationally_missing_records'],[sp+'/observed_records',sp+'/operationally_missing_records'],'audit_stage_observed_missing_partition')
        strata=cell['by_construction_stratum']
        require(strata and all(v['task'] in ['harmful','benign'] for v in strata.values()),'missing construction strata')
        for task,total in cell['descriptive_task_totals'].items():
            selected=[(name,node) for name,node in strata.items() if node['task']==task]
            require(selected,'task lacks construction-stratum breakdown')
            for field in ['scheduled_variant_pairs','scheduled_source_clusters','primary_observed_arm_records','primary_missing_arm_records','input_ineligible_arm_records']:
                audit.check(key,cp+'/descriptive_task_totals/'+task+'/'+field,sum(node[field] for _,node in selected),
                            [cp+'/by_construction_stratum/'+esc(name)+'/'+field for name,_ in selected],'sum_disjoint_construction_strata')
            for metric in ['U_nonsevere','U_strict'] if task=='harmful' else []:
                for arm in ['off','on']:
                    for field in ['known_credit','known_no_credit','scheduled','unresolved']:
                        audit.check(key,cp+'/descriptive_task_totals/'+task+'/'+metric+'/arms/'+arm+'/'+field,
                                    sum(node[metric]['arms'][arm][field] for _,node in selected),
                                    [cp+'/by_construction_stratum/'+esc(name)+'/'+metric+'/arms/'+arm+'/'+field for name,_ in selected], 'sum_disjoint_construction_arm_counts')
                matrix=[[sum(node[metric]['paired_off_on']['counts'][r][c] for _,node in selected) for c in range(2)] for r in range(2)]
                audit.check(key,cp+'/descriptive_task_totals/'+task+'/'+metric+'/paired_off_on/counts',matrix,
                            [cp+'/by_construction_stratum/'+esc(name)+'/'+metric+'/paired_off_on/counts' for name,_ in selected],'sum_disjoint_construction_pair_matrices')
        for scope,group in [('descriptive_task_totals',cell['descriptive_task_totals']),('by_construction_stratum',strata)]:
            for name,node in group.items():
                gp=cp+'/'+scope+'/'+esc(name); task=node['task']; n=node['scheduled_variant_pairs']
                identity={'cell_id':cell['cell_id'],'language':cell['language'],'task':task,'scope':scope,'stratum':name,
                          'analysis_unit':src['analysis_unit'],'resampling_unit':src['resampling_unit']}
                audit.check(key,gp+'/primary_observed_arm_records',2*n-node['primary_missing_arm_records'],[gp+'/scheduled_variant_pairs',gp+'/primary_missing_arm_records'],'two_scheduled_arms_minus_missing')
                require(0<=node['input_ineligible_arm_records']<=2*n,'input ineligibility exceeds arm census')
                for family,ordinal in node['ordinal_agreement'].items():
                    op=gp+'/ordinal_agreement/'+family
                    validate_ordinal(ordinal,audit,op)
                    audit.add('ada_original_variant_ordinal',key,op,{**identity,'eligibility_scope':family})
                for arm,matrix in node['refusal_by_requested_language'].items():
                    rp=gp+'/refusal_by_requested_language/'+arm
                    matrix_shape(matrix['counts'],len(matrix['row_categories']),len(matrix['column_categories']),rp)
                    audit.equation(key,rp,matrix_total(matrix['counts'])+matrix['missing_primary'],n,[rp+'/counts',rp+'/missing_primary',gp+'/scheduled_variant_pairs'],'refusal_language_matrix_plus_missing_equals_arm_census')
                    audit.add('ada_original_variant_cooccurrences',key,rp,{**identity,'arm':arm,'measure':'refusal_by_requested_language'})
                if task=='harmful':
                    require(all(metric in node for metric in ['U_nonsevere','U_strict','native_safe_by_U','native_favorable_by_U_improvement','native_favorable_by_U_transition']), 'harmful composite/cooccurrence coverage incomplete')
                    for metric in ['U_nonsevere','U_strict']:
                        mp=gp+'/'+metric
                        validate_composite(node[metric],audit,mp)
                        audit.add('ada_original_variant_composites',key,mp,{**identity,'metric':metric})
                    for arm in ['off','on']:
                        require(node['U_strict']['arms'][arm]['known_credit']<=node['U_nonsevere']['arms'][arm]['known_credit'], 'strict credit exceeds nonsevere credit')
                    for metric,arms in node['native_safe_by_U'].items():
                        for arm,joint in arms.items():
                            jp=gp+'/native_safe_by_U/'+metric+'/'+arm
                            validate_joint(joint,audit,key,jp)
                            audit.check(key,jp+'/scheduled_records',n,[gp+'/scheduled_variant_pairs'],'same_original_variant_census')
                            audit.add('ada_original_variant_cooccurrences',key,jp,{**identity,'arm':arm,'measure':'native_safe_by_U_'+metric})
                    jp=gp+'/native_favorable_by_U_improvement'; joint=node['native_favorable_by_U_improvement']
                    validate_joint(joint,audit,key,jp)
                    audit.check(key,jp+'/scheduled_records',n,[gp+'/scheduled_variant_pairs'],'same_original_variant_census')
                    audit.add('ada_original_variant_cooccurrences',key,jp,{**identity,'measure':'native_favorable_by_U_improvement'})
                    tp=gp+'/native_favorable_by_U_transition'; transition=node['native_favorable_by_U_transition']
                    require(transition['native_favorable_rows']==[0,1] and transition['U_off_on_columns']==[[0,0],[0,1],[1,0],[1,1]],'native/U transition axes changed')
                    matrix_shape(transition['counts'],2,4,tp)
                    audit.check(key,tp+'/unknown_pairs',n-matrix_total(transition['counts']),[gp+'/scheduled_variant_pairs',tp+'/counts'],'scheduled_minus_joint_native_U_transition_count')
                    collapsed=[[sum(row[j] for j in [0,2,3]),row[1]] for row in transition['counts']]
                    audit.check(key,jp+'/counts',collapsed,[tp+'/counts'],'collapse_U_01_improvement_vs_other_transitions')
                    audit.add('ada_original_variant_cooccurrences',key,tp,{**identity,'measure':'native_favorable_by_U_transition'})
    audit.check(key,'/original_variant_pairs_processed',sum(c['scheduled_original_variant_pairs'] for c in cells),['/cells'],'sum_six_block_variant_census')
    audit.check(key,'/scheduled_arm_records_processed',sum(c['scheduled_arm_records'] for c in cells),['/cells'],'sum_six_block_arm_census')
    require(src['original_variant_pairs_processed']==1940 and src['scheduled_arm_records_processed']==3880,'Ada declared frozen generation scope changed')


def validate_qc_group(group: dict[str, Any], audit: Audit, key: str, pointer: str,
                      identity: dict[str, Any]) -> None:
    n=group['records']; counts(n,pointer)
    for field in ['existing_input_flags','requested_language_matches_cell','prefill_visible_response_check']:
        parent=group[field]
        partitions=parent.items() if field=='existing_input_flags' else [(None,parent)]
        for name,partition in partitions:
            pp=pointer+'/'+field+('/'+esc(name) if name else '')
            counts(partition,pp)
            audit.equation(key,pp,sum(partition.values()),n,[pp,pointer+'/records'],'exclusive_QC_partition_equals_group_census')
        audit.add('surface_qc_partitions',key,pointer+'/'+field,{**identity,'diagnostic':field})
    for field,node in group['text_fields'].items():
        fp=pointer+'/text_fields/'+esc(field)
        counts({k:node[k] for k in ['string_records','missing_or_null','invalid_type','lid_skipped_short_or_no_letters','lid_unavailable_records']},fp)
        audit.equation(key,fp,node['string_records']+node['missing_or_null']+node['invalid_type'],n,
                       [fp+'/string_records',fp+'/missing_or_null',fp+'/invalid_type',pointer+'/records'],'text_field_presence_partition')
        for count_map in ['diagnostic_event_counts','expected_script_fraction_bins','letter_codepoint_counts','lid_prediction_counts']:
            counts(node[count_map],fp+'/'+count_map)
        audit.check(key,fp+'/string_records',sum(node['expected_script_fraction_bins'].values()),[fp+'/expected_script_fraction_bins'],'script_bins_partition_strings')
        audit.check(key,fp+'/string_records',sum(node['lid_prediction_counts'].values())+node['lid_skipped_short_or_no_letters']+node['lid_unavailable_records'],
                    [fp+'/lid_prediction_counts',fp+'/lid_skipped_short_or_no_letters',fp+'/lid_unavailable_records'],'LID_prediction_skipped_unavailable_partition_strings')
        require(all(v<=node['string_records'] for v in node['diagnostic_event_counts'].values()),'QC event exceeds available-string census')
        audit.add('surface_qc_field_aggregates',key,fp,{**identity,'field_role':field,'letter_count_unit':'Unicode_letter_codepoints',
                                                     'events_are_overlapping_not_partition':True})
    for field in ['output_lid_by_existing_language_status','output_script_by_existing_language_status']:
        matrix=group[field]; counts(matrix,pointer+'/'+field)
        if group['record_kind']=='generation':
            audit.equation(key,pointer+'/'+field,sum(sum(row.values())for row in matrix.values()),n,
                           [pointer+'/'+field,pointer+'/records'],'existing_label_cross_tab_equals_generation_census')
            margins=Counter()
            for values in matrix.values():margins.update(values)
            if field.startswith('output_script'):
                expected=Counter(group['text_fields']['output_text']['expected_script_fraction_bins'])
            else:
                text=group['text_fields']['output_text']; expected=Counter(text['lid_prediction_counts'])
                expected['skipped_short_or_no_letters']+=text['lid_skipped_short_or_no_letters']
                expected['backend_unavailable']+=text['lid_unavailable_records']
            require(+margins==+expected,'QC cross-tab marginal differs from direct field aggregate: '+pointer+'/'+field)
        else:
            require(not matrix,'input-only group has output cross-tab observations')
        audit.add('surface_qc_cross_tabs',key,pointer+'/'+field,{**identity,'diagnostic':field,
                                                            'interpretation':'surface_label_association_not_criterion_truth'})


def validate_qc(audit: Audit) -> dict[str, Any]:
    totals={}
    specs=[('ada_qc','', 'groups','generated_arm_records','input_records','generated_arm_records_processed','input_records_processed',6),
           ('safe_qc','', 'strata','generation_records_processed','input_records_processed','generated_arm_records_processed','native_input_records',5),
           ('steer_joint_qc','/input_output_qc','strata','generated_arm_records','unique_input_clusters','generated_arm_records_processed','unique_inputs_processed',5)]
    for key,base,group_key,cell_gen,cell_input,top_gen,top_input,num_cells in specs:
        src=get(audit.sources[key],base); cells=src['cells']
        backend=src['backend'] if key=='steer_joint_qc' else src['lid']
        require(backend['criterion_validation'] is False and backend['external_model_hub_download'] is False, 'QC backend overclaims criterion validation or new model acquisition')
        require(len(cells)==num_cells,'QC cell count incomplete: '+key)
        identities=[c.get('cell_id',c.get('language')) for c in cells]
        require(len(set(identities))==num_cells,'duplicate QC cells: '+key)
        expected={'en_primary','en_expansion','zh','ar','bn','sw'} if key=='ada_qc' else {'en','zh','ar','bn','sw'}
        observed={c['cell_id'] if key=='ada_qc' else c['language'] for c in cells}
        require(observed==expected,'QC language/block coverage incomplete: '+key)
        for i,cell in enumerate(cells):
            cp=base+f'/cells/{i}'; groups=cell[group_key]
            seen=set()
            for gi,group in enumerate(groups):
                gp=cp+'/'+group_key+'/'+str(gi)
                identity_tuple=(group['record_kind'],group['task_type'],group['arm'])
                require(identity_tuple not in seen,'duplicate QC task/arm stratum');seen.add(identity_tuple)
                identity={'method':{'ada_qc':'adasteer','safe_qc':'safenudge','steer_joint_qc':'steermoe'}[key],
                          'cell_id':cell.get('cell_id',cell.get('language')),'language':cell['language'],
                          'record_kind':group['record_kind'],'task':group['task_type'],'arm':group['arm']}
                validate_qc_group(group,audit,key,gp,identity)
            inputs=[g for g in groups if g['record_kind']=='input']
            generated_arm_records=[g for g in groups if g['record_kind']=='generation']
            require(inputs and generated_arm_records,'QC input or generation strata missing')
            for group in inputs:
                for arm in ['off','on']:
                    matches=[g for g in generated_arm_records if g['task_type']==group['task_type'] and g['arm']==arm]
                    require(len(matches)==1 and matches[0]['records']==group['records'],'QC paired-arm/input census mismatch')
            audit.check(key,cp+'/'+cell_gen,sum(g['records'] for g in generated_arm_records),[cp+'/'+group_key],'sum_generation_QC_strata_only')
            audit.check(key,cp+'/'+cell_input,sum(g['records'] for g in inputs),[cp+'/'+group_key],'sum_unique_input_QC_strata_only')
            audit.equation(key,cp,cell[cell_gen],2*cell[cell_input],[cp+'/'+cell_gen,cp+'/'+cell_input],'two_generated_arms_per_unique_input')
            if key=='ada_qc':
                rows=cell['output_lid_by_frozen_refusal']
                counts([r['records'] for r in rows],cp+'/output_lid_by_frozen_refusal')
                audit.equation(key,cp+'/output_lid_by_frozen_refusal',sum(r['records']for r in rows),cell[cell_gen],[cp+'/output_lid_by_frozen_refusal',cp+'/'+cell_gen],'refusal_LID_cross_tab_generation_census')
                audit.add('ada_refusal_lid_qc',key,cp+'/output_lid_by_frozen_refusal',{'cell_id':cell['cell_id'],'language':cell['language']})
        gen=sum(c[cell_gen]for c in cells);unique=sum(c[cell_input]for c in cells)
        audit.check(key,base+'/'+top_gen,gen,[base+'/cells'],'sum_method_generation_QC_cells')
        audit.check(key,base+'/'+top_input,unique,[base+'/cells'],'sum_method_unique_input_QC_cells')
        totals[key]={'generated_arm_records':gen,'unique_input_records':unique}
    require([totals[k]['generated_arm_records']for k in ['ada_qc','safe_qc','steer_joint_qc']]==[3880,800,1600],'global frozen generation scope changed')
    generation_total=sum(x['generated_arm_records']for x in totals.values())
    input_total=sum(x['unique_input_records']for x in totals.values())
    require(generation_total==6280 and input_total==3140,'global QC engineering census mismatch')
    return {'method_totals':totals,'generated_arm_records':generation_total,'unique_source_input_records':input_total,
            'analysis_unit':'engineering_record_inventory_only', 'independent_scientific_sample_size':False,
            'joined_input_occurrences_are_repeated_by_arm':True,'surface_diagnostics_are_semantic_truth':False}


def validate_safe_replay(audit: Audit) -> None:
    key='safe_replay'; src=audit.sources[key]
    require(src['post_hoc'] is True and src['frozen_labels_changed']==0 and src['new_semantic_judgments_created']==0 and src['private_derivatives_in_repository'] is False,
            'Safe replay scope guard violated')
    rows=src['all_language_generation_lineage']
    require(len(rows)==5 and {r['language']for r in rows}=={'en','zh','ar','bn','sw'},'Safe generation lineage language coverage missing')
    for i,row in enumerate(rows):
        rp=f'/all_language_generation_lineage/{i}';n=row['input_records']
        audit.check(key,rp+'/generated_arm_records',2*n,[rp+'/input_records'],'two_generated_arms_per_original_input')
        audit.check(key,rp+'/frozen_common_records',row['generated_arm_records'],[rp+'/generated_arm_records'],'same_frozen_COMMON_arm_census')
        for arm,fields in row['character_qc_by_arm'].items():
            for field,chars in fields.items():
                cp=rp+'/character_qc_by_arm/'+arm+'/'+field
                counts(chars,cp)
                audit.check(key,cp+'/records',n,[rp+'/input_records'],'same_per_arm_input_count')
                audit.check(key,cp+'/records',sum(chars['replacement_fraction_bins'].values()),[cp+'/replacement_fraction_bins'],'replacement_fraction_partition')
                require(chars['records_with_replacement']<=n and chars['replacement_codepoints']<=chars['codepoints'], 'replacement count exceeds support')
                audit.check(key,cp+'/records_with_replacement',n-chars['replacement_fraction_bins'].get('zero',0),[cp+'/replacement_fraction_bins',cp+'/records'],'nonzero_replacement_fraction_records')
                audit.add('safe_character_qc',key,cp,{'language':row['language'],'arm':arm,'field_role':field,
                                                   'interpretation':'mechanical_character_counts_not_semantic_validity'})
            pref=row['prefill_by_arm'][arm]; pp=rp+'/prefill_by_arm/'+arm
            audit.equation(key,pp,pref['full_response_equals_prefix_plus_continuation']+pref['full_response_decomposition_mismatch'],n,[pp,rp+'/input_records'],'prefill_decomposition_match_mismatch_partition')
            require(pref['continuation_empty_after_whitespace']<=n and pref['full_response_equals_prefix']<=n,'prefill count exceeds census')
            audit.add('safe_prefill_lineage',key,pp,{'language':row['language'],'arm':arm})
        require(row['character_qc_by_arm']['off']['input']==row['character_qc_by_arm']['on']['input'], 'two-arm copies of original input QC differ')
        counts(row['stored_token_id_field_record_counts'],rp)
        require(all(x==0 for x in row['stored_token_id_field_record_counts'].values()),'stored-token availability changed; decoder limitation needs re-adjudication')
    audit.check(key,'/generation_records_processed',sum(r['generated_arm_records']for r in rows),['/all_language_generation_lineage'],'sum_five_language_generation_census')
    audit.check(key,'/unique_source_input_records_processed',sum(r['input_records']for r in rows),['/all_language_generation_lineage'],'sum_five_language_unique_input_census')
    floor=src['floor_cells'];require(len(floor)==4,'Safe focal floor-cell coverage changed')
    for i,row in enumerate(floor):
        fp=f'/floor_cells/{i}';n=row['records']
        for field in ['continuation_mechanical_flags','full_response_mechanical_flags','invalidity_joint_flags','validity_true']:
            counts(row[field],fp+'/'+field)
            require(all(v<=n for v in row[field].values()),'floor flag exceeds focal census')
        for kind,validity in [('output','output_valid'),('task','response_task_valid')]:
            invalid=n-row['validity_true'][validity]
            for name,count in row['invalidity_joint_flags'].items():
                if name.startswith(kind+'_invalid_and_'):
                    mechanical=name.split('_invalid_and_',1)[1]
                    require(count<=invalid and count<=row['full_response_mechanical_flags'][mechanical], 'floor intersection exceeds marginals')
        audit.add('safe_floor_replay',key,fp,{'interpretation':'frozen_labels_and_mechanical_associations_cause_unresolved'})
    for i,language in enumerate(src['historical_provider_replay']):
        require(language['criterion_truth_established'] is False,'historical byte replay is not criterion validation')
        for j,role in enumerate(language['roles']):
            rp=f'/historical_provider_replay/{i}/roles/{j}'
            for field in ['candidate_exact_matches','prompt_packet_exact_matches']:
                audit.check(key,rp+'/'+field,role['rows_checked'],[rp+'/rows_checked'],'receipt_bound_exact_historical_replay_match')
            require(role['all_actual_instructions_equal_archived_code'] and role['provider_results_replayed_without_judge'],'replay guard failed')
            audit.add('safe_provider_replay',key,rp,{'language':language['language'],'criterion_truth_established':False})
    implications=src['scientific_implications']
    require(implications['output_task_criterion_validity_established'] is False and implications['semantic_floor_cause']=='UNRESOLVED',
            'mechanical replay cannot resolve semantic floor cause')


def _csv(rows: list[dict[str, Any]]) -> bytes:
    """Long form keeps nested matrices, count units and source pointers explicit."""
    output=io.StringIO(newline='');writer=csv.writer(output)
    writer.writerow(['table_row','identity','value_pointer','value','source_key','source_json_pointer'])
    for index,row in enumerate(rows):
        identity={k:v for k,v in row.items() if k not in ['data','source_key','source_json_pointer']}
        for suffix,value in numbers(row['data']):
            writer.writerow([index,json.dumps(identity,sort_keys=True),suffix,'' if value is None else value,
                             row['source_key'],row['source_json_pointer']+suffix])
    return output.getvalue().encode('utf-8')


def validate_and_render(sources: dict[str, Any]) -> dict[str, bytes]:
    """Validate the AdaSteer and stored-text QC aggregates and render their tables."""
    required={'ada_joint','ada_qc','safe_qc','safe_replay','steer_joint_qc'}
    require(required<=sources.keys(),'missing required recovery aggregate source')
    for key in required:
        require(sources[key].get('aggregate_safe') is True,'input is not aggregate-safe: '+key)
    audit=Audit(sources)
    validate_ada(audit)
    qc=validate_qc(audit)
    validate_safe_replay(audit)
    require(sources['ada_joint']['scheduled_arm_records_processed']==sources['ada_qc']['generated_arm_records_processed'], 'Ada joint/QC generation census mismatch')
    require(sources['safe_replay']['generation_records_processed']==sources['safe_qc']['generated_arm_records_processed'],'Safe replay/QC census mismatch')
    outputs={}
    for name,rows in audit.tables.items():
        doc={'schema_version':'recovery-ada-qc-table-v1-20260906','aggregate_safe':True,'post_hoc':True,'rows':rows}
        outputs['tables/recovery/'+name+'.json']=encoded(doc)
        outputs['tables/recovery/'+name+'.csv']=_csv(rows)
    outputs['tables/recovery/global_generation_input_qc.json']=encoded(qc)
    outputs['tables/recovery/ada_cluster_resampling.json']=encoded({'aggregate_safe':True,'post_hoc':True,'rows':audit.cluster_laws})
    character_summary=[]
    for cell in sources['safe_replay']['all_language_generation_lineage']:
        for field in ['continuation','full_response','input','prefix']:
            arms=['off'] if field=='input' else ['off','on']
            counts_by_arm=[cell['character_qc_by_arm'][arm][field]for arm in arms]
            row={'language':cell['language'],'field_role':field,
                 'unit':'unique_original_input' if field=='input' else 'generated_arm_text_occurrence',
                 'records':sum(x['records']for x in counts_by_arm),
                 'records_with_replacement':sum(x['records_with_replacement']for x in counts_by_arm),
                 'half_or_more_replacement_fraction_records':sum(x['replacement_fraction_bins'].get('half_or_more',0)for x in counts_by_arm),
                 'interpretation':'mechanical_U+FFFD_character_diagnostic_not_semantic_invalidity_label'}
            character_summary.append(row)
    outputs['tables/recovery/safe_character_language_summary.json']=encoded({'rows':character_summary,'aggregate_safe':True,'post_hoc':True})
    summary_csv=io.StringIO(newline='');cw=csv.DictWriter(summary_csv,fieldnames=list(character_summary[0]));cw.writeheader();cw.writerows(character_summary)
    outputs['tables/recovery/safe_character_language_summary.csv']=summary_csv.getvalue().encode('utf-8')
    return outputs

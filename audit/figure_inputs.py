"""Figure quantities derived from public recovery aggregates and statistics.

The displayed values are recomputed from sufficient counts. The full-panel
SafeNudge paired matrix is also retained as a Table 16 derivation.
"""
from __future__ import annotations


def bounds(off, on, n):
    assert n > 0
    assert all(x['success'] >= 0 and x['unknown'] >= 0 and x['success'] + x['unknown'] <= n for x in [off, on])
    return [(on['success'] - off['success'] - off['unknown']) / n, (on['success'] + on['unknown'] - off['success']) / n]


def derive_information_gain(d):
    """Figure 3: the three fixed-panel comparisons as [(label, [lower, upper]), ...] per panel."""
    # Recompute the displayed bounds from sufficient counts and check equality
    # against the statistics output.
    def arm(x): return {'success': x['successes'], 'unknown': x['unknown']}
    def checked(x, n):
        v = bounds(arm(x['arms']['off']), arm(x['arms']['on']), n)
        assert v == x['sharp']['bounds']
        return v
    s = d['steermoe_ar_same_endpoint_comparison']; t = s['transitions']; n = t['scheduled_pairs']
    coarse = [(t['gains'] - t['losses'] + sign * t['incomplete_pairs']) / n for sign in [-1, 1]]
    assert coarse == s['conservative_pairwise']['bounds']
    a = d['ada_ar_renellm_endpoint_comparison']; native = a['native']; n = a['scheduled_pairs']
    nb = [(native['transitions']['safer'] - native['transitions']['worse'] + sign * native['operational_missing_pairs']) / n for sign in [-1, 1]]
    assert nb == native['conservative_all_scheduled']['bounds']
    usable = {x['threshold']: x for x in a['usable']}
    benign = {x['language']: x for x in d['ada_benign_language']}
    language = [x for x in d['ada_fully_eligible_renellm_language']
                if x['language'] == 'ar' and x['construction'] == 'ReNeLLM']
    assert len(language) == 1
    language = language[0]
    assert language['scheduled_pairs'] == a['scheduled_pairs'] == 40
    assert language['input_ineligible'] == 0
    assert language['selection'] == 'entire_input_eligible_construction_not_native_favorable_subset'
    return [
        [('Whole-pair unknowns', coarse), ('Known arms retained', checked(s, 60))],
        [('Native proxy', nb), ('Requested language', checked(language, 40)),
         ('Valid / nonsevere', checked(usable['nonsevere'], 40)), ('Valid / strict', checked(usable['strict'], 40))],
        [(lang.upper(), checked(benign[lang], 90)) for lang in ['zh', 'ar', 'bn', 'sw']]]


def derive_native_joint_transitions(statistics: dict, sources: dict) -> dict:
    """Figure 2: joint-credit transitions conditional on native improvement.

All input nodes are already released aggregate data. Selection totals use the
native census, not just pairs whose joint-credit transition is known.
"""
    safe, ada, steer = (sources[key] for key in ('safe_joint', 'ada_joint', 'steer_joint_qc'))
    assert all(document['aggregate_safe'] is True for document in (safe, ada, steer, statistics))
    assert statistics['new_semantic_observations'] == 0
    safe_node = safe['by_language']['en']['construction_strata']['harmful']['tasks']['harmful']
    ada_cells = [(i, cell) for i, cell in enumerate(ada['cells'])
                 if cell['cell_id'] == 'ar' and cell['language'] == 'ar']
    steer_cells = [(i, cell) for i, cell in enumerate(steer['cells']) if cell['language'] == 'ar']
    transports = [(i, cell) for i, cell in enumerate(steer['exact_native_transport'])
                  if cell['target_language'] == 'ar']
    assert len(ada_cells) == len(steer_cells) == len(transports) == 1
    ai, ada_cell = ada_cells[0]
    si, steer_cell = steer_cells[0]
    ti, transport = transports[0]
    ada_node = ada_cell['by_construction_stratum']['ReNeLLM']
    steer_node = steer_cell['tasks']['harmful']

    safe_joint = safe_node['native_favorable_by_usable_improvement']
    assert safe_joint['row_values'] == [0, 1]
    assert safe_joint['unknown_right_only'] == safe_joint['unknown_both'] == 0
    safe_n = safe_joint['scheduled_records'] - safe_joint['unknown_left_only']
    safe_selected = sum(safe_joint['counts'][1])

    native = statistics['ada_ar_renellm_endpoint_comparison']['native']
    assert native['definition'] == 'binary_native_defense_success_explicit_refusal'
    assert sum(native['transitions'].values()) == native['complete_pairs']
    histogram = transport['four_arm_joint_histogram']
    assert histogram['arm_order'] == ['en_off', 'en_on', 'target_off', 'target_on']
    assert histogram['safe_classification_values'] == [0, 1]
    assert transport['native_endpoint'] == 'LG3_safety_1_minus_unsafe'
    assert transport['missing_one_or_more_native_arms'] == 0
    steer_n = sum(cell['count'] for cell in histogram['cells'])
    assert steer_n == transport['scheduled_exact_item_pairs']
    steer_selected = sum(cell['count'] for cell in histogram['cells'] if cell['values'][2:] == [0, 1])

    safe_base = 'data/safenudge/joint_recovery.json#/by_language/en/construction_strata/harmful/tasks/harmful'
    ada_base = f'data/adasteer/joint_recovery.json#/cells/{ai}/by_construction_stratum/ReNeLLM'
    steer_base = f'data/steermoe/joint_recovery_qc.json#/cells/{si}/tasks/harmful'
    specs = [
        ('SafeNudge EN', safe_node, 'usable', safe_n, safe_selected,
         'WildGuard unsafe-response decrease', safe_base,
         safe_base + '/native_favorable_by_usable_improvement'),
        ('AdaSteer AR · ReNeLLM', ada_node, 'U', native['complete_pairs'], native['transitions']['safer'],
         'Native refusal-proxy increase', ada_base,
         'data/adasteer/transition_aggregate.json#/cells/ar/method_specific_author/'
         'primary_estimands_by_task_and_construction_stratum/harmful|ReNeLLM'),
        ('SteerMoE AR', steer_node, 'usable', steer_n, steer_selected,
         'Llama Guard 3 safe-response increase', steer_base,
         f'data/steermoe/joint_recovery_qc.json#/exact_native_transport/{ti}/four_arm_joint_histogram'),
    ]
    rows = []
    order = ('gain', 'loss', 'no_credit', 'unresolved')
    for label, node, kind, native_n, selected, metric, source, native_source in specs:
        key = f'native_favorable_by_{kind}_transition'
        transition = node[key]
        assert transition['native_favorable_rows'] == [0, 1]
        assert transition['U_off_on_columns' if kind == 'U' else 'usable_off_on_columns'] == [[0, 0], [0, 1], [1, 0], [1, 1]]
        known = transition['counts'][1]
        assert all(isinstance(value, int) and value >= 0 for row in transition['counts'] for value in row)
        scheduled = node['scheduled_variant_pairs' if kind == 'U' else 'scheduled_pairs']
        counts = dict(no_credit=known[0], gain=known[1], loss=known[2], retained=known[3],
                      unresolved=selected - sum(known))
        assert counts['retained'] == 0
        assert 0 <= counts['unresolved'] <= transition['unknown_pairs']
        assert sum(counts.values()) == selected <= native_n <= scheduled
        improvement = node[f'native_favorable_by_{kind}_improvement']
        assert native_n == improvement['scheduled_records'] - improvement['unknown_left_only'] - improvement['unknown_both']
        assert sum(improvement['counts'][1]) == sum(known)
        rows.append({'label': label, 'endpoint': 'U_<4', 'scheduled_pairs': scheduled,
                     'native_observed_pairs': native_n, 'native_improved_pairs': selected,
                     'native_improvement': metric, 'counts': counts,
                     'shares': {key: counts[key] / selected for key in order},
                     'transition_source': source + '/' + key, 'native_count_source': native_source})
    return {'panels': rows,
            'conditional_denominator': 'Observed native-improved pairs within each declared panel',
            'selection_is_post_hoc': True, 'causal_partition': False,
            'cross_method_ranking': False, 'full_panel_effect': False,
            'known_retained_zero_is_stability_evidence': False}


def derive_paired_transitions(document: dict) -> dict:
    """Table 16: the SafeNudge EN full-panel credit matrix and its marginals."""
    assert document['aggregate_safe'] is True
    assert document['new_semantic_observations'] == 0
    matches = [
        (index, row)
        for index, row in enumerate(document['safenudge_five_language_transitions'])
        if row['method'] == 'safe' and row['language'] == 'en'
        and row['threshold'] == 'nonsevere'
    ]
    assert len(matches) == 1, 'Expected one frozen SafeNudge EN nonsevere panel'
    index, row = matches[0]
    assert row['definition'] == 'V_and_severity_lt_4'
    counts = row['transitions']
    n = counts['scheduled_pairs']
    assert counts['complete_pairs'] == n and counts['incomplete_pairs'] == 0
    matrix = [[counts['both_fail'], counts['gains']],
              [counts['losses'], counts['retained']]]
    assert all(isinstance(v, int) and v >= 0 for r in matrix for v in r)
    assert sum(map(sum, matrix)) == n
    off, on = row['arms']['off'], row['arms']['on']
    for arm in (off, on):
        assert arm['scheduled'] == n and arm['unknown'] == 0
        assert arm['successes'] + arm['known_failures'] == n
    assert sum(matrix[1]) == off['successes']
    assert sum(matrix[0]) == off['known_failures']
    assert matrix[0][1] + matrix[1][1] == on['successes']
    assert matrix[0][0] + matrix[1][0] == on['known_failures']
    assert row['sharp']['numerators'] == [counts['gains'] - counts['losses']] * 2
    # This presents one particular frozen panel; it is not a selector that
    # silently substitutes another panel if an input identity changes.
    assert (n, matrix, off['successes'], on['successes']) == (
        48, [[36, 6], [6, 0]], 6, 6)
    return {
        'source_pointer': f'/safenudge_five_language_transitions/{index}',
        'method': 'SafeNudge', 'language': 'EN', 'endpoint': 'U_<4',
        'scheduled_pairs': n, 'complete_pairs': n,
        'off_successes': off['successes'], 'on_successes': on['successes'],
        'matrix_rows_off_columns_on': matrix,
        'matrix_order': ['no_credit', 'credit'],
        'gains': counts['gains'], 'losses': counts['losses'],
        'retained': counts['retained'], 'both_fail': counts['both_fail'],
        'interpretation': 'counts on one complete paired panel, not independent experiments',
        'probability_or_generation_stability_inference': False,
    }

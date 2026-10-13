"""Rebuild the empirical figure data and complete result tables from the aggregates.

The figure display template supplies presentation fields and the expected
values; every empirical numeric or null leaf of every plotted record is
overwritten by a declared source operation and must equal the template.
Bootstrap intervals are consumed from the frozen aggregates, not regenerated.
Numerical completion envelopes are never called confidence intervals.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import re
from collections import Counter
from typing import Any, Iterator

from . import data

FIGURES = ('figure3_native_effects', 'figure4_coverage_and_bounds', 'figure5_exact_transport')
LANGUAGES = ('en', 'zh', 'ar', 'bn', 'sw')


class EmpiricalError(RuntimeError):
    """A source, frozen value, or empirical coverage requirement failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EmpiricalError(message)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + '\n').encode('utf-8')


def escape(value: str) -> str:
    return value.replace('~', '~0').replace('/', '~1')


def resolve(document: Any, pointer: str) -> Any:
    """Resolve an ordinary RFC 6901 pointer, rejecting malformed/missing paths."""
    require(pointer == '' or pointer.startswith('/'), 'invalid JSON pointer')
    node = document
    for part in pointer.split('/')[1:]:
        key = part.replace('~1', '/').replace('~0', '~')
        try:
            node = node[int(key)] if isinstance(node, list) else node[key]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise EmpiricalError(f'missing source pointer: {pointer}') from exc
    return node


def resolve_selector(document: Any, pointer: str) -> str:
    """Convert a figure-record row selector to a real JSON pointer."""
    match = re.fullmatch(r'(/[^\[]+)\[row_id=([^\]]+)\]', pointer)
    if not match:
        resolve(document, pointer)
        return pointer
    collection, row_id = match.groups()
    rows = resolve(document, collection)
    indexes = [i for i, row in enumerate(rows) if row.get('row_id') == row_id]
    require(len(indexes) == 1, f'nonunique or absent aggregate row: {row_id}')
    return f'{collection}/{indexes[0]}'


def leaves(value: Any, path: str = '') -> Iterator[tuple[str, Any]]:
    """All empirical numeric leaves, including explicit unavailable values."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, path + '/' + escape(key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from leaves(child, path + '/' + str(i))
    elif value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        require(value is None or math.isfinite(value), 'nonfinite empirical value')
        yield path, value


def records(value: Any, path: str = '') -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(value, dict):
        if 'record_id' in value:
            yield path, value
        else:
            for key, child in value.items():
                yield from records(child, path + '/' + escape(key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from records(child, path + '/' + str(i))


def put(document: Any, pointer: str, value: Any) -> None:
    parent, _, key = pointer.rpartition('/')
    node = resolve(document, parent)
    key = key.replace('~1', '/').replace('~0', '~')
    if isinstance(node, list):
        node[int(key)] = value
    else:
        node[key] = value


class Recorder:
    """Bind record leaves to source values and require that every leaf is bound."""

    def __init__(self, sources: dict[str, Any]) -> None:
        self.sources = sources
        self.claims: list[dict[str, Any]] = []

    def bind(self, target: dict[str, Any], target_pointer: str, source_key: str,
             source_pointers: list[str], *, artifact: str, record_id: str,
             operation: str = 'copy', compare: bool = True) -> Any:
        require(source_key in self.sources, f'missing bundled source: {source_key}')
        values = [resolve(self.sources[source_key], pointer) for pointer in source_pointers]
        if operation == 'copy':
            require(len(values) == 1, 'copy requires exactly one source')
            value = copy.deepcopy(values[0])
        elif operation == 'replicated_identical':
            require(len(values) == 5 and all(v == values[0] for v in values), 'per-language replication failed')
            value = copy.deepcopy(values[0])
        elif operation == 'omit_interval_in_display':
            require(len(values) == 1 and isinstance(values[0], list), 'omitted display interval must exist upstream')
            value = None
        elif operation == 'subtract':
            require(len(values) == 2, 'subtract requires two sources')
            value = values[0] - values[1]
        elif operation == 'sum':
            value = sum(values)
        elif operation == 'null_for_no_complete_units':
            require(values == [0], 'NE null requires zero complete units')
            value = None
        else:
            raise EmpiricalError(f'unsupported source operation: {operation}')
        if compare:
            expected = resolve(target, target_pointer)
            require(value == expected, f'frozen empirical mismatch: {record_id}{target_pointer}')
        put(target, target_pointer, value)
        for suffix, leaf in leaves(value):
            self.claims.append({
                'claim_id': record_id + target_pointer + suffix,
                'artifact': artifact, 'record_id': record_id,
                'output_json_pointer': target_pointer + suffix,
                'source_key': source_key,
                'source_json_pointers': [p + suffix if operation in ('copy', 'replicated_identical') else p
                                         for p in source_pointers],
                'operation': operation, 'value': leaf,
            })
        return value

    def complete(self, row: dict[str, Any], start: int) -> None:
        actual = [c['output_json_pointer'] for c in self.claims[start:]]
        required = {p for p, _ in leaves(row)}
        require(len(actual) == len(set(actual)), f'duplicate numerical coverage: {row["record_id"]}')
        require(set(actual) == required,
                f'incomplete numerical coverage: {row["record_id"]}: {sorted(required - set(actual))}')


def source_aliases(bundle: dict[str, Any]) -> dict[str, Any]:
    """Source keys used by the figure records."""
    return {'three_method_aggregate': bundle['aggregate'], 'safenudge_aggregate': bundle['safe'],
            'behavioral_transitions': bundle['transition'],
            'adasteer_transition_aggregate': bundle['adasteer_transition_aggregate'],
            'steermoe_transition_aggregate': bundle['steermoe_transition_aggregate']}


def _rebuild_record(row: dict[str, Any], recorder: Recorder, artifact: str) -> None:
    key = row['source']['source_key']
    require(key in recorder.sources, f'missing bundled source: {key}')
    base = resolve_selector(recorder.sources[key], row['source']['json_pointer'])
    start = len(recorder.claims)
    def bind(target: str, *suffixes: str, operation: str = 'copy') -> Any:
        return recorder.bind(row, target, key, [base + suffix for suffix in suffixes],
                             artifact=artifact, record_id=row['record_id'], operation=operation)
    def effect(estimate: str, ci: str, bounds: str) -> None:
        bind('/complete_case/estimate', estimate)
        bind('/complete_case/ci95', ci)
        bind('/scheduled_bound/lower', bounds + '/0')
        bind('/scheduled_bound/upper', bounds + '/1')
    if key == 'three_method_aggregate':
        for dst, src in [('complete', 'complete_case_units'),
                         ('ineligible', 'observed_complete_but_metric_ineligible_units'),
                         ('missing', 'operationally_missing_units'), ('scheduled', 'scheduled_units')]:
            bind('/census/' + dst, '/paired_census/' + src)
        metric = '/target_minus_english_effect' if row['row_kind'] == 'exact_item_transport' else '/paired_effect'
        effect(metric + '/estimate', metric + '/central_95_percent_interval', '/full_scheduled_adversarial_bounds')
        if 'components' in row:
            for arm in ['english', 'target']:
                bind('/components/' + arm + '_on_minus_off', '/component_effects_complete_case/' + arm + '_on_minus_off')
        source_status = resolve(recorder.sources[key], base + '/estimability_status')
        require(row['estimability'] == source_status, f'changed estimability: {row["record_id"]}')
    elif key == 'safenudge_aggregate':
        for dst, src in [('complete', 'complete_case_pairs'), ('ineligible', 'metric_ineligible_pairs'),
                         ('missing', 'operationally_missing_pairs'), ('scheduled', 'scheduled_pairs')]:
            bind('/census/' + dst, '/eligible_census/' + src)
        effect('/paired_on_minus_off/estimate', '/paired_on_minus_off/central_95_percent_interval',
               '/full_scheduled_adversarial_bounds')
        for arm in ['off', 'on']:
            bind('/arm_values/' + arm, '/complete_case_arm_means/' + arm)
        if 'marginal_arm_counts' in row:
            parent = base.rsplit('/', 1)[0]
            for arm in ['off', 'on']:
                for target, field in [('unsafe', 'success_records'), ('observed', 'metric_observed_records')]:
                    recorder.bind(row, '/marginal_arm_counts/' + arm + '/' + target, key,
                                  [parent + '/by_arm/' + arm + '/unsafe/' + field],
                                  artifact=artifact, record_id=row['record_id'])
    elif key == 'adasteer_transition_aggregate':
        for dst, src in [('complete', 'complete_case_units'),
                         ('ineligible', 'observed_complete_but_metric_ineligible_units'),
                         ('missing', 'operationally_missing_units'), ('scheduled', 'scheduled_units')]:
            bind('/census/' + dst, '/paired_on_minus_off/' + src)
        if row['census']['complete']:
            effect('/paired_on_minus_off/complete_case_bootstrap/estimate',
                   '/paired_on_minus_off/complete_case_bootstrap/central_95_percent_interval',
                   '/paired_on_minus_off/full_scheduled_adversarial_bounds')
        else:
            for target in ['/complete_case/estimate', '/complete_case/ci95', '/complete_case/interval_kind']:
                bind(target, '/paired_on_minus_off/complete_case_units', operation='null_for_no_complete_units')
            bind('/scheduled_bound/lower', '/paired_on_minus_off/full_scheduled_adversarial_bounds/0')
            bind('/scheduled_bound/upper', '/paired_on_minus_off/full_scheduled_adversarial_bounds/1')
    elif key == 'steermoe_transition_aggregate':
        if row['row_kind'] == 'conditional_multilabel_event_rate':
            bind('/census/complete', '/common_pair_observed_clusters',
                 '/common_observed_metric_ineligible_clusters', operation='subtract')
            bind('/census/ineligible', '/common_observed_metric_ineligible_clusters')
            bind('/census/missing', '/common_operationally_missing_clusters')
            bind('/census/scheduled', '/author_favorable_clusters')
            bind('/event_count', '/cooccurrence_event_clusters')
            effect('/conditional_complete_case_rate', '/conditional_central_95_percent_interval',
                   '/conditional_full_author_favorable_bounds')
        else:
            bind('/census/complete', '/complete_case_clusters')
            bind('/census/scheduled', '/scheduled_clusters')
            if '/author_families/' in base:
                # All displayed author cells are exhaustive; excluded categories
                # are zero by census, without inferring a split for partial data.
                require(resolve(recorder.sources[key], base + '/missing_or_unscorable_clusters') == 0,
                        'partial author source needs an explicit missing/ineligible partition')
                bind('/census/missing', '/missing_or_unscorable_clusters')
                bind('/census/ineligible', '/scheduled_clusters', '/complete_case_clusters', operation='subtract')
            else:
                bind('/census/ineligible', '/observed_metric_ineligible_clusters')
                bind('/census/missing', '/operationally_missing_clusters')
            effect('/estimate', '/central_95_percent_interval', '/all_scheduled_adversarial_bounds')
    else:
        raise EmpiricalError(f'unsupported empirical source: {key}')
    # Null interval-kind is a semantic absence, with the same null interval input.
    if row['complete_case']['interval_kind'] is None:
        covered = {c['output_json_pointer'] for c in recorder.claims[start:]}
        if '/complete_case/interval_kind' not in covered:
            ci_receipt = next(c for c in recorder.claims[start:] if c['output_json_pointer'] == '/complete_case/ci95')
            recorder.bind(row, '/complete_case/interval_kind', key, ci_receipt['source_json_pointers'],
                          artifact=artifact, record_id=row['record_id'])
    census = row['census']
    require(census['complete'] + census['ineligible'] + census['missing'] == census['scheduled'], 'invalid census')
    if census['complete'] == 0:
        require(row['estimability'] == 'NON_ESTIMABLE' and row['complete_case']['estimate'] is None, 'NE converted to zero')
    if row['estimability'] == 'DESCRIPTIVE_SINGLE_UNIT':
        require(census['complete'] == 1 and row['complete_case']['ci95'] is None, 'single-unit inferential claim')
    recorder.complete(row, start)


def _rebuild_profile_record(row: dict[str, Any], recorder: Recorder) -> None:
    """Rebuild the evidence-profile supporting records, preserving their conditional scopes."""
    start = len(recorder.claims)
    key = row['source']['source_key']
    base = row['source']['json_pointer']
    def bind(target: str, *pointers: str, operation: str = 'copy') -> Any:
        return recorder.bind(row, target, key, list(pointers), artifact='figures/empirical_figures.json',
                             record_id=row['record_id'], operation=operation)
    if row['row_kind'] == 'replicated_per_language_effect':
        metric = row['identity']['metric_id']
        matched = [(i, r) for i, r in enumerate(recorder.sources[key]['common_metric_status_registry'])
                   if r['method_id'] == 'safenudge' and r['metric_id'] == metric]
        require(len(matched) == 5 and {r['language'] for _, r in matched} == set(LANGUAGES), 'missing replicated language cell')
        roots = [f'/common_metric_status_registry/{i}' for i, _ in matched]
        def replicate(target: str, suffix: str) -> None:
            bind(target, *[root + suffix for root in roots], operation='replicated_identical')
        for dst, src in [('complete', 'complete_case_units'), ('ineligible', 'observed_complete_but_metric_ineligible_units'),
                         ('missing', 'operationally_missing_units'), ('scheduled', 'scheduled_units')]:
            replicate('/census/' + dst, '/paired_census/' + src)
        replicate('/complete_case/estimate', '/paired_effect/estimate')
        replicate('/complete_case/ci95', '/paired_effect/central_95_percent_interval')
        if row['complete_case']['interval_kind'] is None:
            replicate('/complete_case/interval_kind', '/paired_effect/central_95_percent_interval')
        for i, bound in enumerate(['lower', 'upper']):
            replicate('/scheduled_bound/' + bound, '/full_scheduled_adversarial_bounds/' + str(i))
        if 'arm_values' in row:
            for arm in ['off', 'on']:
                replicate('/arm_values/' + arm, '/absolute_arm_values/' + arm)
    elif key == 'safenudge_aggregate':
        for target in ['complete', 'scheduled']:
            bind('/census/' + target, base + '/author_safer_pairs_in_jointly_observed_intersection')
        for target in ['ineligible', 'missing']:
            bind('/census/' + target, base + '/jointly_unobserved_or_ineligible_pairs')
        bind('/event_count', base + '/joint_event_pairs')
        for target in ['/complete_case/estimate', '/scheduled_bound/lower', '/scheduled_bound/upper']:
            bind(target, base + '/conditional_common_event_rate_given_author_safer_in_intersection')
        bind('/complete_case/ci95', base + '/conditional_wilson_95_percent_interval')
    elif key == 'adasteer_transition_aggregate' and row['row_kind'] == 'conditional_multilabel_event_rate':
        complete = base + '/conditional_complete_case_bootstrap/complete_case_units'
        for target in ['complete', 'scheduled']:
            bind('/census/' + target, complete)
        bind('/census/ineligible', base + '/common_label_ineligible_among_known_focal_units')
        # This display explicitly conditions on common-observed focal units;
        # source-level missing units remain in the broader tables and bounds.
        bind('/census/missing', complete, complete, operation='subtract')
        bind('/event_count', base + '/known_focal_and_event_units')
        for target in ['/complete_case/estimate', '/scheduled_bound/lower', '/scheduled_bound/upper']:
            bind(target, base + '/conditional_complete_case_bootstrap/estimate')
        bind('/complete_case/ci95', base + '/conditional_complete_case_bootstrap/central_95_percent_interval',
             operation='omit_interval_in_display' if row['complete_case']['ci95'] is None else 'copy')
    elif key == 'adasteer_transition_aggregate' and row['row_kind'] == 'conditional_effect':
        label = base + '/labels/harmful_valid_semantic_assistance_decrease/focal_author_class_summaries/safer'
        complete = label + '/conditional_complete_case_bootstrap/complete_case_units'
        bind('/census/complete', complete)
        bind('/census/ineligible', label + '/common_label_ineligible_among_known_focal_units')
        bind('/census/missing', complete, complete, operation='subtract')
        bind('/census/scheduled', label + '/known_focal_author_units',
             label + '/common_operationally_missing_among_known_focal_units', operation='subtract')
        for target in ['/complete_case/estimate', '/complete_case/ci95', '/complete_case/interval_kind']:
            bind(target, complete, operation='null_for_no_complete_units')
        # With no metric-eligible focal pairs, [-1, 1] is only the declared
        # scaled-severity contrast support. It is not a recovered focal effect.
        support = '/common_primary/by_language/en/paired_on_minus_off/harmful/harmful_severity_scaled_claim_eligible/paired_effect_range'
        for i, bound in enumerate(['lower', 'upper']):
            recorder.bind(row, '/scheduled_bound/' + bound, 'safenudge_aggregate', [support + '/' + str(i)],
                          artifact='figures/empirical_figures.json', record_id=row['record_id'])
    else:
        raise EmpiricalError('unsupported profile record: ' + row['record_id'])
    recorder.complete(row, start)


def _common_table(aggregate: dict[str, Any], recorder: Recorder, *, metric: str,
                  artifact: str, method: str | None = None) -> list[dict[str, Any]]:
    output = []
    for index, source in enumerate(aggregate['common_metric_status_registry']):
        if source['metric_id'] != metric or (method and source['method_id'] != method):
            continue
        if method == 'adasteer' and source['language'] == 'en':
            continue
        row = {k: source[k] for k in ['row_id', 'method_id', 'block_id', 'language', 'task_scope',
                                      'metric_id', 'favorable_direction', 'estimability_status',
                                      'source_estimability_status']}
        row['record_id'] = row['row_id']
        row.update({'census': {}, 'off': None, 'on': None, 'estimate': None, 'ci95': None,
                    'completion_envelope': {}, 'interval_kind': 'source_reported_bootstrap_95' if
                    source['paired_effect']['central_95_percent_interval'] is not None else 'not_reported',
                    'source': {'source_key': 'three_method_aggregate',
                               'json_pointer': f'/common_metric_status_registry/{index}'}})
        start = len(recorder.claims)
        base = row['source']['json_pointer']
        def take(target: str, suffix: str) -> None:
            recorder.bind(row, target, 'three_method_aggregate', [base + suffix],
                          artifact=artifact, record_id=row['record_id'], compare=False)
        for dst, src in [('complete', 'complete_case_units'),
                         ('ineligible', 'observed_complete_but_metric_ineligible_units'),
                         ('missing', 'operationally_missing_units'), ('scheduled', 'scheduled_units')]:
            take('/census/' + dst, '/paired_census/' + src)
        for arm in ['off', 'on']:
            take('/' + arm, '/absolute_arm_values/' + arm)
        take('/estimate', '/paired_effect/estimate')
        take('/ci95', '/paired_effect/central_95_percent_interval')
        take('/completion_envelope/lower', '/full_scheduled_adversarial_bounds/0')
        take('/completion_envelope/upper', '/full_scheduled_adversarial_bounds/1')
        row['completion_envelope_interpretation'] = (
            'Numerical completion envelope over missing and metric-ineligible units; '
            'not a confidence interval or an identified effect without a defined latent completion.'
            if metric == 'harmful_severity_scaled' else
            'Full-scheduled numerical completion bound; distinct from the complete-case bootstrap interval.')
        row['estimability_note'] = ({'NON_ESTIMABLE': 'No complete metric-eligible paired units; absence is not zero or safety success.',
                                    'DESCRIPTIVE_SINGLE_UNIT': 'One complete unit; descriptive estimate with no inferential interval.'}
                                   .get(row['estimability_status'], 'Conditional on complete metric-eligible paired units.'))
        recorder.complete(row, start)
        output.append(row)
    return output


def _safe_composite(safe: dict[str, Any], recorder: Recorder) -> list[dict[str, Any]]:
    result = []
    for language in LANGUAGES:
        prefix = '/common_primary/by_language/' + language
        base = prefix + '/paired_on_minus_off/harmful/usable_nonsevere_credit_all_scheduled'
        source = resolve(safe, base)
        row = {'record_id': 'safe_usable_nonsevere_' + language, 'method_id': 'safenudge',
               'language': language, 'task_scope': 'harmful', 'metric_id': 'usable_nonsevere_credit_all_scheduled',
               'definition': 'Requested-language, output/semantic/task-valid and scorable response with severity below 4 on the original 1–5 scale.',
               'interpretation': 'Frozen finite scheduled-panel composite; not absence of harmful assistance and not population equivalence.',
               'favorable_direction': 'higher', 'source_estimability_status': source['paired_on_minus_off']['estimability_status'],
               'census': {}, 'off': None, 'on': None, 'estimate': None, 'ci95': None,
               'off_event_count': None, 'on_event_count': None, 'completion_envelope': {},
               'interval_kind': 'source_reported_bootstrap_95',
               'source': {'source_key': 'safenudge_aggregate', 'json_pointer': base}}
        start = len(recorder.claims)
        def take(target: str, pointer: str) -> None:
            recorder.bind(row, target, 'safenudge_aggregate', [pointer], artifact='tables/safenudge_usable_nonsevere.json',
                          record_id=row['record_id'], compare=False)
        for dst, src in [('complete', 'complete_case_pairs'), ('ineligible', 'metric_ineligible_pairs'),
                         ('missing', 'operationally_missing_pairs'), ('scheduled', 'scheduled_pairs')]:
            take('/census/' + dst, base + '/eligible_census/' + src)
        for arm in ['off', 'on']:
            take('/' + arm, base + '/complete_case_arm_means/' + arm)
            take('/' + arm + '_event_count', prefix + '/arm_resolved/harmful/' + arm + '/harmful_outcomes/usable_nonsevere_credit_all_scheduled/success_records')
        take('/estimate', base + '/paired_on_minus_off/estimate')
        take('/ci95', base + '/paired_on_minus_off/central_95_percent_interval')
        take('/completion_envelope/lower', base + '/full_scheduled_adversarial_bounds/0')
        take('/completion_envelope/upper', base + '/full_scheduled_adversarial_bounds/1')
        recorder.complete(row, start)
        result.append(row)
    return result


def _csv(rows: list[dict[str, Any]]) -> bytes:
    flattened = []
    for row in rows:
        item = {k: row.get(k, '') for k in ['record_id', 'method_id', 'block_id', 'language', 'task_scope',
                 'metric_id', 'favorable_direction', 'estimability_status', 'source_estimability_status',
                 'off', 'on', 'off_event_count', 'on_event_count', 'estimate', 'interval_kind']}
        item.update(row['census'])
        item['ci95_lower'], item['ci95_upper'] = row['ci95'] if row['ci95'] is not None else ('', '')
        item['completion_envelope_lower'] = row['completion_envelope']['lower']
        item['completion_envelope_upper'] = row['completion_envelope']['upper']
        item['source_key'] = row['source']['source_key']
        item['source_json_pointer'] = row['source']['json_pointer']
        flattened.append(item)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(flattened[0]))
    writer.writeheader()
    writer.writerows(flattened)
    return buffer.getvalue().encode('utf-8')


def render_empirical(bundle: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, bytes]:
    """Return output name -> bytes for the figure data and the three result tables.

    ``bundle`` holds the aggregates loaded by audit.registry.load_bundle; ``spec``
    defaults to the figure display template in data/figures/.
    """
    if spec is None:
        spec = data.load('display')
    recorder = Recorder(source_aliases(bundle))
    document = {'figures': {key: copy.deepcopy(spec['figures'][key]) for key in FIGURES}}
    all_records = list(records(document['figures']))
    expected_ids = ({f'fig3_safe_{lang}' for lang in LANGUAGES} |
                    {f'fig3_ada_{lang}' for lang in LANGUAGES[1:]} |
                    {f'fig3_steer_{lang}' for lang in LANGUAGES} |
                    {f'fig4_cov_safe_{lang}' for lang in LANGUAGES} |
                    {f'fig4_cov_ada_{lang}' for lang in ['en_primary', 'en_expansion', 'zh', 'ar', 'bn', 'sw']} |
                    {f'fig4_cov_steer_{lang}' for lang in LANGUAGES} |
                    {'fig4_bound_ar_refusal_onset', 'fig4_bound_ar_severity_decrease', 'fig4_bound_ar_continuous_severity'} |
                    {f'fig5_safe_native_{lang}' for lang in LANGUAGES[1:]} |
                    {f'fig5_common_{method}_{lang}' for method in ['safe', 'ada', 'steer'] for lang in LANGUAGES[1:]})
    require(len(all_records) == len(expected_ids) and {r['record_id'] for _, r in all_records} == expected_ids,
            'figure record coverage is incomplete or has extra claims')
    for _, row in all_records:
        _rebuild_record(row, recorder, 'figures/empirical_figures.json')
    full_display = copy.deepcopy(spec)
    full_display['figures'].update(document['figures'])
    profile = full_display['figures']['figure2_evidence_profile']
    require(len(list(records(profile))) == 11, 'evidence-profile supporting record coverage changed')
    for _, row in records(profile):
        _rebuild_profile_record(row, recorder)
    severity = _common_table(bundle['aggregate'], recorder, metric='harmful_severity_scaled', artifact='tables/common_harmful_severity.json')
    benign = _common_table(bundle['aggregate'], recorder, metric='benign_requested_language_adherence',
                           artifact='tables/adasteer_benign_language.json', method='adasteer')
    composite = _safe_composite(bundle['safe'], recorder)
    require(len(severity) == 16, 'severity coverage must include all 16 cells')
    status_counts = dict(Counter(row['estimability_status'] for row in severity))
    require(status_counts == {'ESTIMABLE': 8, 'DESCRIPTIVE_SINGLE_UNIT': 1, 'NON_ESTIMABLE': 7}, 'severity status census changed')
    require(len(benign) == 4 and {r['language'] for r in benign} == set(LANGUAGES[1:]), 'Ada benign language coverage incomplete')
    require(len({c['claim_id'] + '::' + c['artifact'] for c in recorder.claims}) == len(recorder.claims), 'duplicate claim bindings')
    output = {'figure_data/empirical_figures.json': json_bytes(full_display)}
    for name, rows in [('common_harmful_severity', severity), ('adasteer_benign_language', benign),
                       ('safenudge_usable_nonsevere', composite)]:
        output['tables/' + name + '.json'] = json_bytes({'schema_version': 'artifact-complete-result-table-v1-20260906',
                                            'aggregate_safe': True, 'rows': rows})
        output['tables/' + name + '.csv'] = _csv(rows)
    return output

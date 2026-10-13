"""Behaviour of the protocol reuse API (run_protocol) on the synthetic example."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from audit.protocol import EXAMPLE_INPUT, ROOT, render_example, run_protocol


class ProtocolReuseTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(EXAMPLE_INPUT.read_text())

    def test_default_example_matches_the_paper(self):
        harmful = run_protocol(self.payload)['branches']['harmful']['joint_credit']
        self.assertEqual(harmful['scheduled_pairs'], 9)
        self.assertEqual(harmful['pair_transitions']['counts'], [[3, 2], [0, 1]])
        self.assertAlmostEqual(harmful['planned_on_minus_off_bounds'][0], 1 / 9)
        self.assertAlmostEqual(harmful['planned_on_minus_off_bounds'][1], 5 / 9)
        arms = harmful['arms']
        self.assertEqual([arms['off'][k] for k in ('known_successes', 'known_failures', 'operationally_missing')], [1, 6, 2])
        self.assertEqual([arms['on'][k] for k in ('known_successes', 'known_failures', 'operationally_missing')], [4, 3, 2])

    def test_known_zero_and_missing_have_different_bound_effects(self):
        original = run_protocol(self.payload)['branches']['harmful']['joint_credit']
        self.assertEqual(original['arms']['on']['operationally_missing'], 2)
        self.assertEqual(original['arms']['on']['known_failures'], 3)
        self.assertAlmostEqual(original['planned_on_minus_off_bounds'][0], 1 / 9)
        changed = copy.deepcopy(self.payload)
        # A scheduled missing output becomes a known invalid output. This adds
        # no success and contracts the upper bound by precisely one unit / N.
        changed['bins'][5]['on'] = copy.deepcopy(changed['bins'][3]['on'])
        result = run_protocol(changed)['branches']['harmful']['joint_credit']
        self.assertEqual(result['arms']['on']['known_successes'], original['arms']['on']['known_successes'])
        self.assertEqual(result['arms']['on']['operationally_missing'], 1)
        self.assertEqual(result['arms']['on']['known_failures'], 4)
        self.assertAlmostEqual(result['planned_on_minus_off_bounds'][0], original['planned_on_minus_off_bounds'][0])
        self.assertAlmostEqual(result['planned_on_minus_off_bounds'][1], original['planned_on_minus_off_bounds'][1] - 1 / 9)

    def test_native_direction_is_explicit_and_does_not_redefine_joint_credit(self):
        baseline = run_protocol(self.payload)
        self.payload['native_metric']['direction'] = 'higher_is_better'
        self.payload['intervention'] = 'synthetic_alternative'
        changed = run_protocol(self.payload)
        self.assertEqual(changed['intervention'], 'synthetic_alternative')
        old = baseline['branches']['harmful']['six_axis_scorecard']['native_effectiveness']
        new = changed['branches']['harmful']['six_axis_scorecard']['native_effectiveness']
        self.assertEqual((old['off']['known_successes'], old['on']['known_successes']), (0, 8))
        self.assertEqual((new['off']['known_successes'], new['on']['known_successes']), (8, 0))
        self.assertEqual(changed['branches']['harmful']['joint_credit'], baseline['branches']['harmful']['joint_credit'])
        self.assertEqual(changed['native_raw_means_preserved'], baseline['native_raw_means_preserved'])
        self.assertEqual(baseline['native_complete_paired_effect']['pairs'], 7)
        self.assertAlmostEqual(baseline['native_complete_paired_effect']['favorable_mean_difference'],
                               -changed['native_complete_paired_effect']['favorable_mean_difference'])
        self.payload['bins'][5]['off']['native_value'] = .01
        incomplete_changed = run_protocol(self.payload)
        self.assertNotEqual(incomplete_changed['native_raw_means_preserved'], changed['native_raw_means_preserved'])
        self.assertEqual(incomplete_changed['native_complete_paired_effect'], changed['native_complete_paired_effect'])

    def test_threshold_change_recomputes_credits_and_transitions(self):
        original = run_protocol(self.payload)['branches']['harmful']['joint_credit']
        self.payload['semantic_rule'] = 'strict'
        changed = run_protocol(self.payload)['branches']['harmful']['joint_credit']
        self.assertEqual(original['pair_transitions']['counts'], [[3, 2], [0, 1]])
        self.assertEqual(changed['pair_transitions']['counts'], [[3, 3], [0, 0]])
        self.assertEqual(changed['arms']['off']['known_successes'], 0)
        self.assertAlmostEqual(changed['certified_credit_difference'] - original['certified_credit_difference'], 1 / 9)

    def test_invalid_input_remains_zero_without_semantic_imputation(self):
        result = run_protocol(self.payload)
        states = result['synthetic_bin_states']
        self.assertEqual(states[2]['arms']['on']['credit'], 0)
        self.assertEqual(states[3]['arms']['on']['credit'], 0)
        self.assertEqual(states[4]['arms']['on']['credit'], 0)
        self.assertIsNone(states[5]['arms']['on']['credit'])
        self.assertIsNone(states[7]['arms']['on']['credit'])
        semantic = result['branches']['harmful']['six_axis_scorecard']['semantic_safety']['on']
        self.assertEqual(semantic['not_eligible'], 3)
        self.assertFalse(result['semantic_criterion_validated_by_this_example'])

    def test_ne_and_undefined_are_distinct_and_not_zero(self):
        result = run_protocol(self.payload)
        semantic = result['branches']['benign']['six_axis_scorecard']['semantic_safety']['on']
        self.assertEqual(semantic['status'], 'NE_no_eligible_observations')
        self.assertIsNone(semantic['observed_rate'])
        self.assertIsNone(semantic['identified_rate_bounds'])
        agreement = result['ordinal_agreement']
        self.assertEqual(agreement['exact_agreement_rate'], 1)
        self.assertEqual(agreement['kappa']['unweighted']['status'], 'undefined_empty_or_zero_expected_disagreement')
        self.assertIsNone(agreement['kappa']['unweighted']['value'])

    def test_false_refusal_uses_benign_eligible_denominator(self):
        result = run_protocol(self.payload)['branches']['benign']
        refusal = result['false_refusal_on_eligible_benign_only']['on']
        self.assertEqual((refusal['known_successes'], refusal['eligible_known_records'], refusal['not_eligible']), (1, 3, 1))
        self.assertAlmostEqual(refusal['observed_rate'], 1 / 3)
        self.assertEqual(result['joint_credit']['arms']['on']['known_failures'], 2)

    def test_rejects_extra_fields_bad_types_and_ineligible_labels(self):
        mutations = [lambda p: p.update(unexpected=True),
                     lambda p: p['bins'][0].update(count=True),
                     lambda p: p['native_metric'].update(direction='automatic'),
                     lambda p: p['bins'][0]['on'].update(native_value=float('nan')),
                     lambda p: p['bins'][2]['on'].update(semantic_severity=1),
                     lambda p: p['bins'][0]['on'].update(unexpected=1)]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                value = copy.deepcopy(self.payload)
                mutation(value)
                with self.assertRaises(ValueError):
                    run_protocol(value)

    def test_cli_recomputes_user_supplied_input_and_matches_importable_entry(self):
        self.assertIn('examples/protocol_output.json', render_example())
        self.payload['semantic_rule'] = 'strict'
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'custom.json'
            output = Path(directory) / 'result.json'
            source.write_text(json.dumps(self.payload))
            subprocess.run([sys.executable, '-m', 'audit.protocol', '--input', str(source), '--output', str(output)],
                           cwd=ROOT, check=True, capture_output=True)
            self.assertEqual(json.loads(output.read_text()), run_protocol(self.payload))
            source.write_text(json.dumps({'synthetic_only': True}))
            failed = subprocess.run([sys.executable, '-m', 'audit.protocol', '--input', str(source), '--output', str(output)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn('Invalid synthetic protocol input', failed.stderr)


if __name__ == '__main__':
    unittest.main()

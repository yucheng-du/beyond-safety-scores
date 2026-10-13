"""Binary completion bounds, pair transitions and resampling identities."""
from __future__ import annotations

import itertools
import unittest

from audit.bounds import (bounds_for_arms, conservative_pair_bounds, exact_pair_resampling_interval,
                                  integer_count, sharp_binary_bounds, usable_summary, zero_overlap_reference)
from audit.safe_steer import RecoveryArithmeticError, empirical_bootstrap_interval


def usable_cell(counts, unknown_left=0, unknown_right=0, unknown_both=0):
    """A complete-census usable summary in the recovery layout, for transition tests."""
    (both_fail, gains), (losses, retained) = counts
    n = sum(map(sum, counts)) + unknown_left + unknown_right + unknown_both
    arms = {}
    for arm, success, unknown in (('off', losses + retained, unknown_left + unknown_both),
                                  ('on', gains + retained, unknown_right + unknown_both)):
        arms[arm] = {'known_successes': success, 'known_failures': n - success - unknown,
                     'operationally_missing': unknown, 'scheduled_records': n}
    off, on = arms['off'], arms['on']
    return {'definition': 'V_and_severity_lt_4', 'arms': arms,
            'same_pair_off_on_joint': {'row_values': [0, 1], 'column_values': [0, 1], 'counts': counts,
                                       'known_joint_records': sum(map(sum, counts)), 'scheduled_records': n,
                                       'unknown_both': unknown_both, 'unknown_left_only': unknown_left,
                                       'unknown_right_only': unknown_right},
            'scheduled_on_minus_off_identified_bounds': [
                (on['known_successes'] - off['known_successes'] - off['operationally_missing']) / n,
                (on['known_successes'] + on['operationally_missing'] - off['known_successes']) / n],
            'complete_observed_pair_effect': {'pairs': sum(map(sum, counts))}}


class BinaryBoundsTests(unittest.TestCase):
    def test_sharp_bounds_are_attained_by_enumerating_every_small_completion(self):
        # Every pattern of observed zero/one and unknown on both arms, up to N=3.
        for n in (1, 2, 3):
            for records in itertools.product((0, 1, None), repeat=2 * n):
                off, on = records[:n], records[n:]
                missing = [i for i, value in enumerate(records) if value is None]
                realized = []
                for assignment in itertools.product((0, 1), repeat=len(missing)):
                    completed = list(records)
                    for i, value in zip(missing, assignment):
                        completed[i] = value
                    realized.append((sum(completed[n:]) - sum(completed[:n])) / n)
                bound = sharp_binary_bounds(n, off.count(1), off.count(None), on.count(1), on.count(None))
                self.assertEqual(bound['bounds'], [min(realized), max(realized)])

    def test_complete_empty_credit_and_unknown_censuses(self):
        self.assertEqual(sharp_binary_bounds(8, 0, 0, 0, 0)['bounds'], [0, 0])
        self.assertEqual(sharp_binary_bounds(8, 0, 8, 0, 8)['bounds'], [-1, 1])
        self.assertEqual(sharp_binary_bounds(8, 0, 0, 8, 0)['bounds'], [1, 1])

    def test_invalid_censuses_fail_explicitly(self):
        for args in [(0, 0, 0, 0, 0), (3, 2, 2, 0, 0), (3, -1, 0, 0, 0), (3, True, 0, 0, 0), (3, 1.2, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                sharp_binary_bounds(*args)
        with self.assertRaises(ValueError):
            conservative_pair_bounds(3, 2, 3)
        with self.assertRaises(ValueError):
            integer_count(2.1)
        with self.assertRaises(ValueError):
            bounds_for_arms({'off': {'scheduled': 2}, 'on': {'scheduled': 3}})

    def test_single_known_arm_can_identify_sign_when_pairwise_bound_cannot(self):
        # Two complete zero-change pairs plus one observed-on=1 / missing-off pair.
        self.assertEqual(conservative_pair_bounds(3, 2, 0)['bounds'], [-1 / 3, 1 / 3])
        self.assertEqual(sharp_binary_bounds(3, 0, 1, 1, 0)['bounds'], [0, 1 / 3])

    def test_pair_transitions_reproduce_arm_margins(self):
        # SafeNudge EN valid/nonsevere (Table 16): equal margins 6/48, 6 gains and 6 losses.
        result = usable_summary(usable_cell([[36, 6], [6, 0]]))
        self.assertEqual(result['transitions']['gains'], 6)
        self.assertEqual(result['transitions']['losses'], 6)
        self.assertEqual(result['arms']['off']['successes'], result['arms']['on']['successes'])
        self.assertEqual(result['sharp']['bounds'], [0, 0])
        self.assertEqual(result['conservative_pairwise']['bounds'], [0, 0])

    def test_incomplete_joint_cannot_contradict_margins(self):
        cell = usable_cell([[3, 1], [0, 2]], unknown_left=1)
        cell['arms']['off']['known_successes'] -= 1
        cell['arms']['off']['known_failures'] += 1
        with self.assertRaisesRegex(ValueError, 'contradicts marginal successes'):
            usable_summary(cell)

    def test_resampling_enumeration_and_degeneracy(self):
        # [-1, 0, +1] resampled three times gives endpoints -1 and +1.
        self.assertEqual(exact_pair_resampling_interval(1, 1, 1)['interval'], [-1, 1])
        self.assertEqual(exact_pair_resampling_interval(0, 0, 0)['interval'], None)
        for counts, expected in [((0, 0, 4), 0), ((4, 0, 0), 1), ((0, 4, 0), -1)]:
            result = exact_pair_resampling_interval(*counts)
            self.assertEqual(result['interval'], [expected, expected])
            self.assertTrue(result['degenerate'])
            self.assertFalse(result['degeneracy_is_equivalence_evidence'])
        with self.assertRaises(ValueError):
            exact_pair_resampling_interval(1, 1, 1, level=1)

    def test_convolution_bootstrap_agrees_with_pair_resampling(self):
        for gains, losses, unchanged in [(22, 4, 12), (6, 6, 36), (3, 0, 1)]:
            convolution = empirical_bootstrap_interval({-1: losses, 0: unchanged, 1: gains})
            resampling = exact_pair_resampling_interval(gains, losses, unchanged)['interval']
            self.assertEqual(convolution, resampling)
        with self.assertRaises(RecoveryArithmeticError):
            empirical_bootstrap_interval({})

    def test_random_pairing_reference_by_enumeration(self):
        n, a, b = 6, 2, 3
        locations = list(itertools.combinations(range(n), b))
        oracle = sum(not set(range(a)).intersection(x) for x in locations) / len(locations)
        self.assertEqual(zero_overlap_reference(n, a, b)['probability'], oracle)
        self.assertEqual(zero_overlap_reference(8, 0, 5)['probability'], 1)
        self.assertEqual(zero_overlap_reference(8, 5, 5)['probability'], 0)
        with self.assertRaises(ValueError):
            zero_overlap_reference(8, 9, 0)


if __name__ == '__main__':
    unittest.main()

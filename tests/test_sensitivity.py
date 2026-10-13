"""Credit-withdrawal sensitivity (paper Table 18): formula and threshold counts."""
from __future__ import annotations

import itertools
import unittest

from audit.sensitivity import analyze_counts, edit_envelope, sharp_numerators, threshold_summary


def oracle_envelope(off_one, on_one, off_unknown, on_unknown, k):
    """Extreme numerators over every split of at most k credit withdrawals."""
    lows, highs = [], []
    for off_edits, on_edits in itertools.product(range(off_one + 1), range(on_one + 1)):
        if off_edits + on_edits > k:
            continue
        a, b = off_one - off_edits, on_one - on_edits
        lows.append(b - a - off_unknown)
        highs.append(b - a + on_unknown)
    return min(lows), max(highs)


class CreditWithdrawalTests(unittest.TestCase):
    def test_envelope_matches_enumeration_of_withdrawals(self):
        for off_one, on_one, off_unknown, on_unknown in itertools.product(range(4), range(4), range(3), range(3)):
            n = off_one + on_one + off_unknown + on_unknown + 2
            lower, upper = sharp_numerators(n, off_one, on_one, off_unknown, on_unknown)
            for k in range(6):
                self.assertEqual(edit_envelope(lower, upper, on_one, off_one, k),
                                 oracle_envelope(off_one, on_one, off_unknown, on_unknown, k))

    def test_paper_rows_steermoe_ar(self):
        # SteerMoE AR U<4: known credit 16 -> 36, unresolved 13 -> 17 on 60 pairs.
        result = analyze_counts(60, 16, 36, 13, 17)
        self.assertEqual(result['baseline_numerators'], [7, 37])
        self.assertEqual(result['thresholds']['touch_zero']['minimum_arm_edits'], 7)
        self.assertEqual(result['thresholds']['possible_opposite_completion']['minimum_arm_edits'], 8)
        self.assertEqual(result['editable_capacity']['downward'], 36)

    def test_interval_containing_zero_needs_no_edit(self):
        thresholds = threshold_summary(-8, 3, 5, 5)
        self.assertEqual(thresholds['touch_zero']['minimum_arm_edits'], 0)
        self.assertIsNone(thresholds['possible_opposite_completion']['minimum_arm_edits'])

    def test_negative_interval_and_unreachable_reversal(self):
        thresholds = threshold_summary(-15, -4, 9, 9)
        self.assertEqual(thresholds['touch_zero']['minimum_arm_edits'], 4)
        self.assertEqual(thresholds['possible_opposite_completion']['minimum_arm_edits'], 5)
        self.assertEqual(thresholds['entire_edited_interval_opposite']['status'], 'unreachable_under_model')

    def test_invalid_counts_rejected(self):
        for args in [(0, 0, 0, 0, 0), (5, 3, 0, 3, 0), (5, -1, 0, 0, 0), (5, True, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                sharp_numerators(*args)


if __name__ == '__main__':
    unittest.main()

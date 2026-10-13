"""Exact Clopper-Pearson intervals used in the appendix."""
from __future__ import annotations

import unittest

from audit.supplemental import SupplementalError, _binomial_tail, clopper_pearson


class ClopperPearsonTests(unittest.TestCase):
    def test_known_values_and_boundary_formulas(self):
        expected = {(15, 15): (0.781981, 1), (14, 16): (0.616524, 0.984486), (0, 15): (0, 0.218019),
                    (12, 14): (0.571871, 0.982206), (17, 18): (0.727056, 0.998594)}
        for (events, units), limits in expected.items():
            with self.subTest(events=events, units=units):
                for value, known in zip(clopper_pearson(events, units), limits):
                    self.assertAlmostEqual(value, known, delta=0.0000006)
        self.assertAlmostEqual(clopper_pearson(15, 15)[0], 0.025 ** (1 / 15), places=14)
        self.assertAlmostEqual(clopper_pearson(0, 15)[1], 1 - 0.025 ** (1 / 15), places=14)

    def test_inversion_symmetry_and_monotonicity(self):
        previous = [0.0, 0.0]
        for events in range(19):
            lower, upper = clopper_pearson(events, 18)
            reflected = clopper_pearson(18 - events, 18)
            self.assertAlmostEqual(lower, 1 - reflected[1], places=13)
            self.assertAlmostEqual(upper, 1 - reflected[0], places=13)
            self.assertLessEqual(lower, events / 18)
            self.assertGreaterEqual(upper, events / 18)
            self.assertGreaterEqual(lower, previous[0])
            self.assertGreaterEqual(upper, previous[1])
            if events:
                self.assertAlmostEqual(_binomial_tail(18, lower, events, 18), 0.025, places=13)
            if events < 18:
                self.assertAlmostEqual(_binomial_tail(18, upper, 0, events), 0.025, places=13)
            previous = [lower, upper]

    def test_invalid_inputs_rejected(self):
        for events, units, confidence in [(-1, 15, .95), (16, 15, .95), (0, 0, .95), (True, 15, .95),
                                          (1.5, 15, .95), (1, 15, 1), (1, 15, 0), (1, 15, float('nan'))]:
            with self.subTest(events=events, units=units, confidence=confidence), self.assertRaises(SupplementalError):
                clopper_pearson(events, units, confidence)


if __name__ == '__main__':
    unittest.main()

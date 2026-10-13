"""End to end: rebuild every output into a temporary directory and compare with the listing."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from audit import check, pipeline


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.output = Path(cls.temporary.name)
        pipeline.reproduce(cls.output)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_outputs_match_expected_listing_and_paper_rows(self):
        # Under Python < 3.12 two float-summation files are warnings, not problems.
        self.assertEqual(check.check(self.output), [])

    def test_listing_covers_every_written_file(self):
        listed = set(check.listing(self.output / 'SHA256SUMS'))
        written = {p.relative_to(self.output).as_posix() for p in self.output.rglob('*')
                   if p.is_file() and p.name != 'SHA256SUMS'}
        self.assertEqual(listed, written)
        self.assertEqual(listed, set(check.listing(check.EXPECTED)))

    def test_key_paper_values(self):
        stats = json.loads((self.output / 'figure_data/statistics.json').read_text())
        steer = stats['steermoe_ar_same_endpoint_comparison']
        self.assertEqual(steer['sharp']['numerators'], [7, 37])
        self.assertEqual([steer['transitions'][k] for k in ('gains', 'losses', 'retained', 'both_fail')], [22, 4, 9, 3])
        severity = json.loads((self.output / 'tables/common_harmful_severity.json').read_text())['rows']
        self.assertEqual(sorted(r['estimability_status'] for r in severity).count('NON_ESTIMABLE'), 7)
        joint_rows = (self.output / 'tables/joint_credit_rows.tex').read_text()
        self.assertIn(r'EN primary & 300 & $30\to68$ & $10\to59$ & $25\to46$ & $[+.043,\,+.280]$ & $[+.080,\,+.317]$ \\', joint_rows)

    def test_native_improved_subsets_keep_unresolved_joint_credit(self):
        figure = json.loads((self.output / 'figure_data/native_joint_transitions.json').read_text())
        rows = figure['panels']
        self.assertEqual([row['label'] for row in rows],
                         ['SafeNudge EN', 'AdaSteer AR · ReNeLLM', 'SteerMoE AR'])
        self.assertEqual([(row['scheduled_pairs'], row['native_observed_pairs'], row['native_improved_pairs'])
                          for row in rows], [(48, 48, 15), (40, 32, 28), (60, 60, 28)])
        self.assertEqual([[row['counts'][key] for key in ('gain', 'loss', 'no_credit', 'unresolved')]
                          for row in rows], [[3, 0, 12, 0], [0, 3, 15, 10], [15, 0, 1, 12]])
        self.assertTrue(figure['selection_is_post_hoc'])
        self.assertFalse(figure['causal_partition'])
        self.assertFalse(figure['full_panel_effect'])
        self.assertFalse(figure['cross_method_ranking'])
        # The full-panel matrix remains a different, separately released object.
        full = json.loads((self.output / 'figure_data/paired_transitions.json').read_text())
        self.assertEqual(full['scheduled_pairs'], 48)
        self.assertEqual(full['matrix_rows_off_columns_on'], [[36, 6], [6, 0]])

    def test_language_bound_preserves_the_other_nine_intervals(self):
        panels = json.loads((self.output / 'figure_data/information_gain.json').read_text())
        self.assertEqual(panels[1][1], ['Requested language', [-37 / 40, -26 / 40]])
        remaining = [panels[0], panels[1][:1] + panels[1][2:], panels[2]]
        self.assertEqual(remaining, [
            [['Whole-pair unknowns', [-4 / 60, 40 / 60]],
             ['Known arms retained', [7 / 60, 37 / 60]]],
            [['Native proxy', [20 / 40, 36 / 40]],
             ['Valid / nonsevere', [-15 / 40, -4 / 40]],
             ['Valid / strict', [-8 / 40, 3 / 40]]],
            [['ZH', [-45 / 90, -10 / 90]], ['AR', [-20 / 90, 2 / 90]],
             ['BN', [-47 / 90, -3 / 90]], ['SW', [-41 / 90, 17 / 90]]],
        ])


if __name__ == '__main__':
    unittest.main()

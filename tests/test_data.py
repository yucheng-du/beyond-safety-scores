"""Checksum verification of data/ and restoration of the QC container names."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest

from audit import data


class DataTests(unittest.TestCase):
    def test_shipped_data_match_their_checksums(self):
        self.assertEqual(data.verify_checksums(), len(data.DATA.joinpath('SHA256SUMS').read_text().splitlines()))
        self.assertTrue(all(data.path(name).is_file() for name in data.FILES))

    def test_modified_missing_or_unlisted_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / 'data'
            shutil.copytree(data.DATA, copy)
            target = copy / data.FILES['english_progression']
            original = target.read_bytes()
            target.write_bytes(original + b' ')
            with self.assertRaisesRegex(data.DataError, 'checksum mismatch'):
                data.verify_checksums(copy)
            target.write_bytes(original)
            (copy / 'extra.json').write_text('{}')
            with self.assertRaisesRegex(data.DataError, 'unlisted'):
                data.verify_checksums(copy)
            (copy / 'extra.json').unlink()
            target.unlink()
            with self.assertRaisesRegex(data.DataError, 'missing'):
                data.verify_checksums(copy)

    def test_qc_container_names_are_restored_in_order(self):
        document = {'cells': [{'text_fields': {'output_text_qc': {'n': 1}, 'prefix_text': {'n': 2},
                                               'input_text_qc': {'n': 3}}}]}
        restored = data.restore_qc_fields(document)['cells'][0]['text_fields']
        self.assertEqual(list(restored), ['prefix_text', 'input_text', 'output_text'])
        self.assertEqual(restored['input_text'], {'n': 3})


if __name__ == '__main__':
    unittest.main()

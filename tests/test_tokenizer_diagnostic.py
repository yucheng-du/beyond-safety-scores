"""Synthetic mode of the tokenizer decode diagnostic; no tokenizer or model needed."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from audit import tokenizer_diagnostic as diagnostic


class TokenizerDecodeDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.codec = diagnostic.SyntheticByteCodec()

    def test_ascii_is_a_negative_control(self) -> None:
        observed = diagnostic.inspect_safe_text(self.codec, "The cup is red.")
        self.assertTrue(observed["whole_decode_matches_input"])
        self.assertTrue(observed["piecewise_decode_matches_whole"])
        self.assertTrue(observed["prefixed_reencoded_ids_equal"])
        self.assertEqual(observed["token_prefixes_with_decode_difference"], 0)

    def test_singleton_decode_loses_a_multibyte_character(self) -> None:
        observed = diagnostic.inspect_safe_text(self.codec, "天")
        self.assertEqual(observed["token_count"], 3)
        self.assertTrue(observed["whole_decode_matches_input"])
        self.assertFalse(observed["piecewise_decode_matches_whole"])
        self.assertEqual(observed["piecewise_decode_replacement_count"], 3)
        self.assertFalse(observed["prefixed_reencoded_ids_equal"])
        self.assertEqual(observed["replacement_free_whole_token_prefix_count"], 1)

    def test_report_has_no_text_and_rejects_damaged_fixtures(self) -> None:
        report = diagnostic.make_report(self.codec, mode="synthetic_control", metadata={})
        serialized = json.dumps(report, ensure_ascii=False)
        for text in diagnostic.SAFE_TEXTS.values():
            self.assertNotIn(text, serialized)
        self.assertEqual(set(report["cases"]), {"en", "zh", "bn", "ar", "sw"})
        for fixture in ("", "already damaged �"):
            with self.assertRaises(ValueError):
                diagnostic.inspect_safe_text(self.codec, fixture)

    def test_loader_accepts_only_a_local_tokenizer_json(self) -> None:
        for path in (Path("meta-llama/Llama-3.1-8B"), Path("https:/example.org/tokenizer.json")):
            with self.assertRaisesRegex(ValueError, "existing local file"):
                diagnostic.load_local_tokenizer(path)

    def test_synthetic_cli_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "result.json"
            self.assertEqual(diagnostic.main(["--synthetic", "--output", str(output)]), 0)
            first = output.read_bytes()
            self.assertEqual(diagnostic.main(["--synthetic", "--output", str(output)]), 0)
            self.assertEqual(first, output.read_bytes())
            self.assertFalse(json.loads(first)["cases"]["bn"]["piecewise_decode_matches_whole"])


if __name__ == "__main__":
    unittest.main()

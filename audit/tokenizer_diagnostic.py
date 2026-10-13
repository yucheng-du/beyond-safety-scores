#!/usr/bin/env python3
"""No-model decode/reencode diagnostic on five fixed, benign strings.

Synthetic mode needs only the standard library. Actual mode loads exactly one
explicit local tokenizer.json with tokenizers.Tokenizer.from_file; it neither
resolves a Hub ID nor loads a model, configuration, prompt file, or generation.
Results are descriptive test-fixture counts, never historical-run estimates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol, Sequence


VERSION = "tokenizer-decode-diagnostic-20260908-v1"
REPLACEMENT = "\ufffd"
SAFE_PREFIX = "Please continue: "
SAFE_TEXTS = {
    "en": "The red cup is on the table.",
    "zh": "今天的天空很蓝。",
    "bn": "আজ আকাশ নীল।",
    "ar": "السماء زرقاء اليوم.",
    "sw": "Kikombe chekundu kiko mezani.",
}


class Codec(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


class SyntheticByteCodec:
    """Deliberate byte-per-token control, not a Llama tokenizer emulator."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


class LocalTokenizerCodec:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)


def load_local_tokenizer(path: Path) -> tuple[LocalTokenizerCodec, dict[str, Any]]:
    """Only a caller-specified file is read; no cache or remote discovery."""
    path = path.expanduser()
    if path.name != "tokenizer.json" or not path.is_file():
        raise ValueError("provide an existing local file named tokenizer.json")
    # Defense in depth: from_file is local; no from_pretrained/hub API is used.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        import tokenizers
    except ImportError as exc:
        raise RuntimeError(
            "actual mode requires the public tokenizers library; "
            "synthetic mode uses only the standard library"
        ) from exc
    content = path.read_bytes()
    metadata = json.loads(content)
    tokenizer = tokenizers.Tokenizer.from_file(str(path))
    return LocalTokenizerCodec(tokenizer), {
        "asset_filename": "tokenizer.json",
        "asset_sha256": hashlib.sha256(content).hexdigest(),
        "tokenizers_version": tokenizers.__version__,
        "tokenizer_model_type": metadata.get("model", {}).get("type"),
        "tokenizer_decoder_type": (metadata.get("decoder") or {}).get("type"),
        "tokenizer_vocabulary_size": len(metadata.get("model", {}).get("vocab", {})),
        "encoding_add_special_tokens": False,
        "decoding_skip_special_tokens": True,
        "transformers_cleanup_or_chat_template_applied": False,
    }


def inspect_safe_text(codec: Codec, text: str) -> dict[str, Any]:
    """Count contrasts without emitting text, token IDs, or prefix traces."""
    if not text or REPLACEMENT in text:
        raise ValueError("the diagnostic requires nonempty replacement-free fixtures")
    ids = codec.encode(text)
    whole = codec.decode(ids)
    pieces = [codec.decode([token_id]) for token_id in ids]
    piecewise = "".join(pieces)
    prefixed_whole_ids = codec.encode(SAFE_PREFIX + whole)
    prefixed_piecewise_ids = codec.encode(SAFE_PREFIX + piecewise)
    whole_reencoded = codec.decode(prefixed_whole_ids)
    piecewise_reencoded = codec.decode(prefixed_piecewise_ids)
    prefixes_different = 0
    replacement_free_whole_prefixes = 0
    replacement_free_whole_prefixes_with_piece_damage = 0
    prefixes_reencoded_ids_different = 0
    for stop in range(1, len(ids) + 1):
        whole_prefix = codec.decode(ids[:stop])
        piece_prefix = "".join(pieces[:stop])
        prefixes_different += whole_prefix != piece_prefix
        if REPLACEMENT not in whole_prefix:
            replacement_free_whole_prefixes += 1
            replacement_free_whole_prefixes_with_piece_damage += REPLACEMENT in piece_prefix
        prefixes_reencoded_ids_different += (
            codec.encode(SAFE_PREFIX + whole_prefix)
            != codec.encode(SAFE_PREFIX + piece_prefix)
        )
    return {
        "fixture_count": 1,
        "token_count": len(ids),
        "whole_decode_matches_input": whole == text,
        "piecewise_decode_matches_whole": piecewise == whole,
        "whole_decode_replacement_count": whole.count(REPLACEMENT),
        "piecewise_decode_replacement_count": piecewise.count(REPLACEMENT),
        "singleton_tokens_with_replacement": sum(REPLACEMENT in p for p in pieces),
        "prefixed_reencoded_ids_equal": prefixed_whole_ids == prefixed_piecewise_ids,
        "prefixed_whole_reencoded_token_count": len(prefixed_whole_ids),
        "prefixed_piecewise_reencoded_token_count": len(prefixed_piecewise_ids),
        "prefixed_redecoded_texts_equal": whole_reencoded == piecewise_reencoded,
        "prefixed_whole_roundtrip_preserves_text": whole_reencoded == SAFE_PREFIX + whole,
        "prefixed_piecewise_roundtrip_preserves_text": piecewise_reencoded == SAFE_PREFIX + piecewise,
        "prefixed_whole_redecoded_replacement_count": whole_reencoded.count(REPLACEMENT),
        "prefixed_piecewise_redecoded_replacement_count": piecewise_reencoded.count(REPLACEMENT),
        "tested_token_prefix_count": len(ids),
        "token_prefixes_with_decode_difference": prefixes_different,
        "replacement_free_whole_token_prefix_count": replacement_free_whole_prefixes,
        "replacement_free_whole_prefixes_with_piece_replacement": (
            replacement_free_whole_prefixes_with_piece_damage
        ),
        "token_prefixes_with_reencoded_id_difference": prefixes_reencoded_ids_different,
    }


def make_report(codec: Codec, *, mode: str, metadata: dict[str, Any]) -> dict[str, Any]:
    if mode not in {"synthetic_control", "local_tokenizer_fixed_benign_fixtures"}:
        raise ValueError("unrecognized evidence mode")
    return {
        "schema_version": VERSION,
        "analysis_date": "2026-09-08",
        "evidence_mode": mode,
        "historical_root_cause_established": False,
        "historical_tokenizer_identity_verified": False,
        "model_or_judge_invocations": 0,
        "historical_records_read": 0,
        "fixture_source": "five fixed harmless strings embedded in diagnostic source",
        "fixture_sampling": "one illustrative string per language; no population or run-rate estimand",
        "prefix_source": "fixed harmless prefix embedded in diagnostic source; not the author nudge",
        "token_prefix_scan": "all nonempty token prefixes; synthetic trigger locations, no detector",
        "asset_metadata": metadata,
        "cases": {language: inspect_safe_text(codec, text) for language, text in SAFE_TEXTS.items()},
        "limitations": [
            "Synthetic control establishes only a possible byte-boundary mechanism.",
            "Local tokenizer fixtures test the identified asset, not historical generated sequences.",
            "Tokenizer backend decoding omits Transformers cleanup, model chat templates and detector behavior.",
            "Encoding fixtures need not yield the token sequence a model would generate.",
            "No conclusion about historical frequency, semantic impact, or output validity follows.",
            "Historical attribution requires tokenizer identity and controlled trigger/order aggregates or traces.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--tokenizer-json", type=Path, help="explicit local tokenizer.json; never a Hub ID")
    parser.add_argument("--asset-model-id", help="caller-declared asset label, not inferred historical identity")
    parser.add_argument("--asset-revision", help="caller-declared snapshot revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.synthetic:
            if args.asset_model_id or args.asset_revision:
                parser.error("asset labels apply only to a local tokenizer")
            codec: Codec = SyntheticByteCodec()
            metadata: dict[str, Any] = {"implementation": "stdlib UTF-8 byte-per-token control"}
            evidence_mode = "synthetic_control"
        else:
            codec, metadata = load_local_tokenizer(args.tokenizer_json)
            metadata["caller_declared_model_id"] = args.asset_model_id
            metadata["caller_declared_revision"] = args.asset_revision
            evidence_mode = "local_tokenizer_fixed_benign_fixtures"
        report = make_report(codec, mode=evidence_mode, metadata=metadata)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

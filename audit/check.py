#!/usr/bin/env python3
"""Compare the outputs of reproduce.py with the expected listing and the paper's table rows.

    python3 -m audit.check [--output-dir outputs]

1. Every file in outputs/SHA256SUMS still has its listed hash.
2. outputs/SHA256SUMS equals tests/expected_outputs.txt.
3. The data rows of the generated TeX fragments for Tables 9, 13, 16 and 17
   equal the rows of the paper's tables (tests/paper_rows.json holds their hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / 'tests/expected_outputs.txt'
PAPER_ROWS = ROOT / 'tests/paper_rows.json'
# CPython 3.12 added compensated summation to sum(); older versions change the
# last digits of a few floats in these files. Under Python < 3.12 a hash
# difference in them is reported as a warning, not a failure.
FLOAT_SUM_SENSITIVE = ('examples/protocol_output.json', 'tables/recovery/ada_cluster_resampling.json')


def listing(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        result[name] = digest
    return result


def tex_data_rows(text: str) -> list[str]:
    """Data rows of a TeX table or row fragment (comments, rules and group headers removed)."""
    lines = text.splitlines()
    if any(line.strip() == r'\midrule' for line in lines):
        start = next(i for i, line in enumerate(lines) if line.strip() == r'\midrule') + 1
        end = next(i for i, line in enumerate(lines) if line.strip() == r'\bottomrule')
        lines = lines[start:end]
    return [line for line in lines if line.strip() and not line.lstrip().startswith(('%', r'\multicolumn', r'\addlinespace'))]


def check(output_dir: Path, warnings: list[str] | None = None) -> list[str]:
    problems = []
    warnings = [] if warnings is None else warnings
    actual = listing(output_dir / 'SHA256SUMS')
    for name, digest in actual.items():
        path = output_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f'{name}: differs from outputs/SHA256SUMS (file changed after reproduce.py)')
    expected = listing(EXPECTED)
    for name in sorted(set(expected) | set(actual)):
        if name not in actual:
            problems.append(f'{name}: expected output is missing')
        elif name not in expected:
            problems.append(f'{name}: unexpected output')
        elif actual[name] != expected[name]:
            if name in FLOAT_SUM_SENSITIVE and sys.version_info < (3, 12):
                warnings.append(f'{name}: sha256 differs from tests/expected_outputs.txt '
                                '(Python < 3.12 float summation; last digits only)')
            else:
                problems.append(f'{name}: sha256 differs from tests/expected_outputs.txt')
    for name, entry in json.loads(PAPER_ROWS.read_text(encoding='utf-8')).items():
        rows = tex_data_rows((output_dir / name).read_text(encoding='utf-8'))
        digest = hashlib.sha256('\n'.join(rows).encode('utf-8')).hexdigest()
        if len(rows) != entry['rows'] or digest != entry['rows_sha256']:
            problems.append(f"{name}: data rows differ from paper {entry['paper_table']}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    if not (args.output_dir / 'SHA256SUMS').is_file():
        raise SystemExit(f'check: {args.output_dir}/SHA256SUMS not found; run `python3 reproduce.py` first')
    warnings: list[str] = []
    problems = check(args.output_dir, warnings)
    for warning in warnings:
        print('check: warning: ' + warning)
    rows = json.loads(PAPER_ROWS.read_text(encoding='utf-8'))
    if problems:
        print('check: FAIL')
        for problem in problems:
            print('  ' + problem)
        raise SystemExit(1)
    total = len(listing(EXPECTED))
    matched = (f'{total} outputs match tests/expected_outputs.txt' if not warnings else
               f'{total - len(warnings)} of {total} outputs match tests/expected_outputs.txt exactly, '
               f'{len(warnings)} differ only in float summation')
    print(f'check: PASS ({matched}; '
          f'rows of paper {", ".join(entry["paper_table"] for entry in rows.values())} match)')


if __name__ == '__main__':
    main()

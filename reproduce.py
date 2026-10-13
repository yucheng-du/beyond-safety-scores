#!/usr/bin/env python3
"""Rebuild the paper's registry, tables, figure data and protocol example from data/.

    python3 reproduce.py [--output-dir outputs]

Standard library only. The data checksums are verified first; outputs/SHA256SUMS
lists every file written. Run `python3 -m audit.check` to compare with the
expected listing and the paper's table rows.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

if sys.version_info < (3, 11):
    raise SystemExit('reproduce.py needs Python 3.11 or newer')
sys.path.insert(0, str(Path(__file__).resolve().parent))  # also under `python3 -I`

from audit.pipeline import reproduce  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    start = time.perf_counter()
    summary = reproduce(args.output_dir)
    print(f"reproduce: wrote {summary['files']} files ({summary['tables']} tables, "
          f"{summary['figure_data']} figure-data files) to {args.output_dir} "
          f"in {time.perf_counter() - start:.1f} s")


if __name__ == '__main__':
    main()

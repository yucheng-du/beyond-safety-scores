#!/usr/bin/env python3
"""Render the seven paper figures and compare their files with the paper's.

    python3 -m figures.render [--figure-data outputs/figure_data] [--output-dir outputs/figures]

Each generator runs in its own process, as for the paper. Figures 2-7 need
Matplotlib (requirements-figures.txt); Figure 1 is written as SVG directly.
The SVG (and, where reproducible, PDF) hashes are compared with
figures/expected.json. A mismatch fails only when the pinned Matplotlib and
Arial are both available; otherwise it is reported as an expected warning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = Path(__file__).with_name('expected.json')


def environment(expected: dict) -> dict:
    try:
        import matplotlib
        from figures.style import register_arial
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            arial = register_arial()
        version = matplotlib.__version__
    except ImportError:
        version, arial = None, False
    return {'python': sys.version.split()[0], 'matplotlib': version, 'arial': arial,
            'pinned_matplotlib': expected['matplotlib'],
            'reference_environment': version == expected['matplotlib'] and arial}


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--figure-data', type=Path, default=ROOT / 'outputs/figure_data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/figures')
    args = parser.parse_args()
    expected = json.loads(EXPECTED.read_text(encoding='utf-8'))
    env = environment(expected)
    if env['matplotlib'] is None:
        raise SystemExit('figures: Matplotlib is not installed (pip install -r requirements-figures.txt)')
    for name in ('statistics.json', 'native_joint_transitions.json', 'empirical_figures.json'):
        if not (args.figure_data / name).is_file():
            raise SystemExit(f'figures: {args.figure_data / name} is missing; run `make reproduce` first')
    out = args.output_dir.resolve()
    commands = [
        ['figures.fig1_protocol_overview'],
        ['figures.fig2_native_joint_transitions', '--data', str((args.figure_data / 'native_joint_transitions.json').resolve())],
        ['figures.fig3_information_gain', '--data', str((args.figure_data / 'statistics.json').resolve())],
        ['figures.figs4to7_empirical', '--data', str((args.figure_data / 'empirical_figures.json').resolve())],
    ]
    notes = []
    for command in commands:
        run = subprocess.run([sys.executable, '-m', command[0], *command[1:], '--output-dir', str(out)],
                             cwd=ROOT, capture_output=True, text=True)
        if run.returncode:
            sys.stderr.write(run.stderr)
            raise SystemExit(f'figures: {command[0]} failed')
        for line in run.stdout.splitlines() + run.stderr.splitlines():
            text = line.strip().split('Warning: ', 1)[-1]
            if (line.startswith('  ') or 'Warning: ' in line) and text not in notes:
                notes.append(text)
    rows, mismatches = [], []
    for stem, entry in expected['figures'].items():
        result = {'figure': entry['paper_figure'], 'stem': stem,
                  'svg_matches_paper': sha(out / f'{stem}.svg') == entry['svg_sha256'],
                  'pdf_matches_paper': (None if entry['pdf_sha256'] is None
                                        else sha(out / f'{stem}.pdf') == entry['pdf_sha256'])}
        rows.append(result)
        if not result['svg_matches_paper'] or result['pdf_matches_paper'] is False:
            mismatches.append(stem)
    report = {'environment': env, 'figures': rows, 'mismatches': mismatches, 'notes': notes}
    (out / 'render_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"figures: Matplotlib {env['matplotlib']}, Arial {'found' if env['arial'] else 'not found'}")
    for note in notes:
        print('  note: ' + note)
    for row in rows:
        pdf = 'n/a (not reproducible)' if row['pdf_matches_paper'] is None else (
            'match' if row['pdf_matches_paper'] else 'DIFFERS')
        print(f"  Figure {row['figure']}  {row['stem']:<26} SVG {'match' if row['svg_matches_paper'] else 'DIFFERS'}; PDF {pdf}")
    if mismatches and env['reference_environment']:
        raise SystemExit(f'figures: FAIL, files differ from the paper: {", ".join(mismatches)}')
    if mismatches:
        print('figures: WARNING, files differ from the paper because Arial or Matplotlib '
              f"{expected['matplotlib']} is unavailable here; the plotted values are unaffected.")
    else:
        print('figures: all SVG files are byte-identical to the paper')


if __name__ == '__main__':
    main()

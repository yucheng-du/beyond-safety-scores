#!/usr/bin/env python3
"""Figure 3: fixed-panel completion bounds and requested-language evidence.

Reads figure_data/statistics.json written by reproduce.py; the displayed
bounds are recomputed by audit.figure_inputs.derive_information_gain.

    python3 -m figures.fig3_information_gain [--data ...] [--output-dir ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from audit.figure_inputs import derive_information_gain as derive
from figures.style import COLORS, check_layout, configure_matplotlib, save_previews

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/figure_data/statistics.json'
OUT = ROOT / 'outputs/figures'
STEM = 'fig3_information_gain'
HASHSALT = 'figure3_information_gain_20261012'
WIDTH, HEIGHT = 6.3, 2.7


def render(document: dict, data_path: Path = DATA, output_dir: Path = OUT) -> dict:
    import matplotlib
    matplotlib.use('Agg')
    configure_matplotlib(9)
    matplotlib.rcParams['svg.hashsalt'] = HASHSALT
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.transforms import Bbox

    rows = derive(document)
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=200, facecolor=COLORS['white'])
    titles = [
        ('(a) SteerMoE Arabic', 'Valid/nonsevere, all 60 pairs'),
        ('(b) AdaSteer Arabic', 'ReNeLLM, all 40 pairs'),
        ('(c) AdaSteer benign', 'Language, all 90 pairs'),
    ]
    tracked, owned, intervals = [], [], []
    for j, ((title, subtitle), panel) in enumerate(zip(titles, rows)):
        x = .025 + j * .333
        band = FancyBboxPatch(
            (x, .85), .294, .13,
            boxstyle='round,pad=0,rounding_size=.012',
            transform=fig.transFigure, facecolor='none',
            edgecolor='none', linewidth=0,
        )
        fig.add_artist(band)
        fig.add_artist(Line2D([x, x + .294], [.845, .845],
                             transform=fig.transFigure, color=COLORS['grid'], linewidth=.55))
        for label, y, size, weight, color in [
            (title, .938, 9.5, 'bold', COLORS['ink']),
            (subtitle, .884, 8.5, 'normal', COLORS['muted']),
        ]:
            artist = fig.text(x + .014, y, label, fontsize=size,
                              fontweight=weight, color=color, va='center')
            tracked.append(artist)
            owned.append((artist, band))

        ax = fig.add_axes([.04 + j * .333, .20, .28, .61])
        ax.set_xlim(-1, 1)
        ax.set_ylim(-.18, 4.15)
        ax.axvline(0, color=COLORS['gray'], lw=.65, zorder=0)
        for spine in ['top', 'right', 'left']:
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color(COLORS['gray'])
        ax.set_yticks([])
        ax.set_xticks([-1, -.5, 0, .5, 1])
        ax.set_xticklabels(['−1', '−.5', '0', '.5', '1'])
        ax.tick_params(axis='x', labelsize=8.5, length=2, width=.65, pad=3)
        ys = [3.1, 1.5] if len(panel) == 2 else [3.65, 2.55, 1.45, .35]
        for (label, (lo, hi)), y in zip(panel, ys):
            color = COLORS['success'] if lo > 0 else COLORS['failure'] if hi < 0 else COLORS['unknown']
            ax.hlines(y, lo, hi, color=color, lw=2.2)
            ax.plot([lo, hi], [y, y], '|', color=color, ms=7, mew=1.05)
            artist = ax.text(-1, y + .22, label, fontsize=9,
                             color=COLORS['ink'], ha='left', va='bottom',
                             bbox={'facecolor': COLORS['white'], 'edgecolor': 'none', 'pad': .6})
            tracked.append(artist)
            fmt = lambda value: f'{value:+.3f}'.replace('-', '−')
            artist = ax.text(0, y - .14, f'[{fmt(lo)}, {fmt(hi)}]',
                             fontsize=8.5, color=COLORS['muted'], ha='center', va='top',
                             bbox={'facecolor': COLORS['white'], 'edgecolor': 'none', 'pad': .6})
            tracked.append(artist)
            intervals.append({'panel': j, 'label': label, 'bounds': [lo, hi], 'color': color})
        tracked.extend(ax.get_xticklabels())

    tracked.append(fig.text(
        .5, .025, 'Binary effect: on − off  •  fixed-panel completion bounds',
        fontsize=9, color=COLORS['muted'], ha='center'))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes, violations, insets = [], [], []
    for artist in tracked:
        box = artist.get_window_extent(renderer)
        boxes.append((artist.get_text(), box))
        if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
            violations.append('outside canvas: ' + artist.get_text())
        if artist.get_fontsize() < 8.5:
            violations.append('font below 8.5 pt: ' + artist.get_text())
    for index, (name, box) in enumerate(boxes):
        for other_name, other in boxes[index + 1:]:
            overlap = Bbox.intersection(box, other)
            if overlap is not None and overlap.width > .1 and overlap.height > .1:
                violations.append('text overlap: ' + name + ' / ' + other_name)
    for artist, band in owned:
        box, owner = artist.get_window_extent(renderer), band.get_window_extent(renderer)
        inset = min(box.x0 - owner.x0, owner.x1 - box.x1,
                    box.y0 - owner.y0, owner.y1 - box.y1) * 72 / fig.dpi
        insets.append(inset)
        if inset < 1.5:
            violations.append('title band inset below 1.5 pt: ' + artist.get_text())
    check_layout(violations)

    output_dir.mkdir(exist_ok=True, parents=True)
    pdf_path, svg_path = [output_dir / (STEM + suffix) for suffix in ['.pdf', '.svg']]
    # Preserve the paper export's neutral metadata for exact byte reproduction;
    # figures.render reports the actual runtime version independently.
    fig.savefig(pdf_path, metadata={'Author': '', 'CreationDate': None, 'ModDate': None,
                                   'Creator': 'Matplotlib v3.10.6, https://matplotlib.org',
                                   'Producer': 'Matplotlib pdf backend v3.10.6'})
    fig.savefig(svg_path, metadata={'Date': None,
                                   'Creator': 'Matplotlib v3.10.6, https://matplotlib.org/'})
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    save_previews(pdf_path, output_dir / STEM)
    svg_root = ET.fromstring(svg_path.read_text())
    svg_texts = svg_root.findall('.//{http://www.w3.org/2000/svg}text')
    svg_images = svg_root.findall('.//{http://www.w3.org/2000/svg}image')
    assert len(svg_texts) == len(tracked) and not svg_images
    ledger = {
        'width_in': WIDTH, 'height_in': HEIGHT, 'intended_latex_width': 'textwidth',
        'minimum_font_pt': min(artist.get_fontsize() for artist in tracked),
        'font_family': 'Arial', 'title_font_pt': 9.5, 'palette': COLORS,
        'text_objects_checked': len(boxes), 'owned_labels_checked': len(owned),
        'minimum_title_band_inset_pt': min(insets),
        'positive_area_text_overlap_count': 0, 'violations': violations,
        'source_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'source_validation': {'status': 'passed', 'basis':
            'All ten displayed bounds recomputed from public sufficient counts'},
        'derived': rows, 'intervals': intervals,
        'axis_limits': [-1, 1], 'interval_semantics': 'fixed-panel completion bounds, not confidence intervals',
        'svg_live_text_count': len(svg_texts), 'svg_image_count': len(svg_images),
        'standalone_render_dpi': [96, 240], 'manuscript_embedding_verified': False,
        'pdf_sha256': hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        'svg_sha256': hashlib.sha256(svg_path.read_bytes()).hexdigest(),
    }
    (output_dir / (STEM + '.layout.json')).write_text(json.dumps(ledger, indent=2) + '\n')
    plt.close(fig)
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    ledger = render(json.loads(args.data.read_text()), args.data, args.output_dir)
    print(json.dumps({'figure': STEM, 'svg_sha256': ledger['svg_sha256'], 'pdf_sha256': ledger['pdf_sha256']}))


if __name__ == '__main__':
    main()

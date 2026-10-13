#!/usr/bin/env python3
"""Figure 2: joint-credit transitions among native-improved pairs.

Reads figure_data/native_joint_transitions.json written by reproduce.py from
public aggregate counts, with panel identities and denominators checked by
audit.figure_inputs.derive_native_joint_transitions.

    python3 -m figures.fig2_native_joint_transitions [--data ...] [--output-dir ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from figures.style import COLORS, check_layout, configure_matplotlib, save_previews

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/figure_data/native_joint_transitions.json'
OUT = ROOT / 'outputs/figures'
STEM = 'fig2_native_joint_transitions'
HASHSALT = 'figure2_native_joint_transitions_20261012'
WIDTH, HEIGHT = 6.3, 2.40
ORDER = ('gain', 'loss', 'no_credit', 'unresolved')


def render(document: dict, data_path: Path = DATA, output_dir: Path = OUT) -> dict:
    rows = document['panels']
    assert len(rows) == 3 and document['causal_partition'] is False
    assert document['full_panel_effect'] is False
    import matplotlib
    matplotlib.use('Agg')
    configure_matplotlib(8.5)
    matplotlib.rcParams['svg.hashsalt'] = HASHSALT
    matplotlib.rcParams['hatch.linewidth'] = .40
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox

    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=200, facecolor=COLORS['white'])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.axis('off')
    tracked, owned, segments = [], [], []

    def text(x, y, label, size=8.5, color=COLORS['ink'], weight='normal',
             ha='left', owner=None, **kwargs):
        artist = ax.text(x, y, label, fontsize=size, color=color, fontweight=weight,
                         ha=ha, va='center', **kwargs)
        tracked.append(artist)
        if owner is not None:
            owned.append((artist, owner))
        return artist

    styles = {
        'gain': (COLORS['success'], COLORS['success'], None, COLORS['white']),
        'loss': (COLORS['failure'], COLORS['failure'], None, COLORS['white']),
        'no_credit': (COLORS['gray_fill'], COLORS['gray'], None, COLORS['ink']),
        'unresolved': (COLORS['violet_fill'], COLORS['violet_edge'], '///', COLORS['violet_ink']),
    }

    def rectangle(x, y, width, height, key):
        fill, edge, hatch, _ = styles[key]
        patch = Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge,
                          hatch=hatch, linewidth=.55)
        ax.add_patch(patch)
        return patch

    text(.08, 2.21, 'Joint-credit transitions among pairs with native improvement',
         size=10, weight='bold')
    for x, key, label in [(.08, 'gain', 'Gain (0→1)'), (1.40, 'loss', 'Loss (1→0)'),
                          (2.73, 'no_credit', 'No credit (0→0)'),
                          (4.52, 'unresolved', 'Unresolved')]:
        rectangle(x, 1.875, .13, .13, key)
        text(x + .19, 1.94, label)

    bar_x, bar_width, bar_height = 2.82, 3.35, .245
    row_centers = [1.48, .99, .50]
    for row, y in zip(rows, row_centers):
        text(.08, y + .10, row['label'], size=9.5, weight='bold')
        text(.08, y - .10,
             f"{row['native_observed_pairs']}/{row['scheduled_pairs']} native pairs; "
             f"{row['native_improved_pairs']} improved", color=COLORS['muted'])
        cursor = bar_x
        for key in ORDER:
            value = row['counts'][key]
            if not value:
                continue
            width = bar_width * row['shares'][key]
            rectangle(cursor, y - bar_height / 2, width, bar_height, key)
            center = cursor + width / 2
            owner = (cursor, y - bar_height / 2, cursor + width, y + bar_height / 2)
            external = width < .18
            if external:
                ax.plot([center, center], [y + bar_height / 2 + .015, y + .23],
                        color=COLORS['muted'], linewidth=.55)
                text(center, y + .29, str(value), size=9, ha='center')
            else:
                kwargs = ({'bbox': {'facecolor': styles[key][0], 'edgecolor': 'none', 'pad': .55}}
                          if key == 'unresolved' else {})
                text(center, y, str(value), size=9.5, weight='bold',
                     color=styles[key][3], ha='center', owner=owner, **kwargs)
            segments.append({'panel': row['label'], 'category': key, 'count': value,
                             'rectangle_in': owner, 'label_external': external})
            cursor += width
        assert abs(cursor - (bar_x + bar_width)) < 1e-10
    text(.08, .12, 'No known retained credit (1→1) in these selected subsets.', color=COLORS['muted'])

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(artist, artist.get_window_extent(renderer)) for artist in tracked]
    violations, insets = [], []
    canvas = Bbox.from_extents(1.5 * fig.dpi / 72, 1.5 * fig.dpi / 72,
                              fig.bbox.x1 - 1.5 * fig.dpi / 72,
                              fig.bbox.y1 - 1.5 * fig.dpi / 72)
    for artist, box in boxes:
        if not canvas.contains(box.x0, box.y0) or not canvas.contains(box.x1, box.y1):
            violations.append('outside canvas: ' + artist.get_text())
        if artist.get_fontsize() < 8.5:
            violations.append('font below 8.5 pt: ' + artist.get_text())
    for index, (artist, box) in enumerate(boxes):
        for other, other_box in boxes[index + 1:]:
            overlap = Bbox.intersection(box, other_box)
            if overlap is not None and overlap.width > .1 and overlap.height > .1:
                violations.append('text overlap: ' + artist.get_text() + ' / ' + other.get_text())
    for artist, owner in owned:
        box = artist.get_window_extent(renderer)
        enclosing = Bbox(ax.transData.transform([(owner[0], owner[1]), (owner[2], owner[3])]))
        inset = min(box.x0 - enclosing.x0, enclosing.x1 - box.x1,
                    box.y0 - enclosing.y0, enclosing.y1 - box.y1) * 72 / fig.dpi
        insets.append(inset)
        if inset < 1.5:
            violations.append('segment label inset below 1.5 pt: ' + artist.get_text())
    check_layout(violations)

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf, svg = [output_dir / (STEM + suffix) for suffix in ('.pdf', '.svg')]
    # Preserve the paper export's neutral metadata for exact byte reproduction;
    # figures.render reports the actual runtime version independently.
    fig.savefig(pdf, metadata={'Author': '', 'CreationDate': None, 'ModDate': None,
                              'Creator': 'Matplotlib v3.10.6, https://matplotlib.org',
                              'Producer': 'Matplotlib pdf backend v3.10.6'})
    fig.savefig(svg, metadata={'Date': None,
                              'Creator': 'Matplotlib v3.10.6, https://matplotlib.org/'})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    save_previews(pdf, output_dir / STEM)
    xml = ET.fromstring(svg.read_text())
    svg_texts = xml.findall('.//{http://www.w3.org/2000/svg}text')
    svg_images = xml.findall('.//{http://www.w3.org/2000/svg}image')
    assert len(svg_texts) == len(tracked) and not svg_images
    result = {'width_in': WIDTH, 'height_in': HEIGHT, 'intended_latex_width': 'textwidth',
              'font_family': 'Arial', 'minimum_font_pt': min(a.get_fontsize() for a in tracked),
              'text_objects_checked': len(boxes), 'owned_labels_checked': len(owned),
              'minimum_label_inset_pt': min(insets), 'positive_area_text_overlap_count': 0,
              'violations': violations, 'source_validation': {'status': 'passed',
                  'basis': 'Public aggregate counts; native selection and joint transitions recomputed'},
              'source_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
              'derived': rows, 'segments': segments,
              'conditional_denominator': 'Observed native-improved pairs within each declared panel',
              'selection_is_post_hoc': True, 'causal_partition': False,
              'cross_method_ranking': False, 'full_panel_effect': False,
              'known_retained_zero_is_stability_evidence': False,
              'svg_live_text_count': len(svg_texts), 'svg_image_count': len(svg_images),
              'standalone_render_dpi': [96, 240], 'manuscript_embedding_verified': False,
              'pdf_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(),
              'svg_sha256': hashlib.sha256(svg.read_bytes()).hexdigest()}
    (output_dir / (STEM + '.layout.json')).write_text(json.dumps(result, indent=2) + '\n')
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    ledger = render(json.loads(args.data.read_text()), args.data, args.output_dir)
    print(json.dumps({'figure': STEM, 'svg_sha256': ledger['svg_sha256'], 'pdf_sha256': ledger['pdf_sha256']}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Figure 1: parallel assessment of paired intervention responses (schematic).

Illustrative states only; no data are read. The SVG is written directly; the
PDF and PNG previews use librsvg's rsvg-convert when it is installed.

    python3 -m figures.fig1_protocol_overview [--output-dir outputs/figures]
"""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/figures'
STEM = 'fig1_protocol_overview'
W, H = 1600, 710
WIDTH_MM = 160
SCALE = WIDTH_MM / 25.4 * 72 / W
P = {
    'ink': '#24282D', 'muted': '#454B52', 'outline': '#526C7E',
    'blue': '#009AD0', 'blue_fill': '#D1EDFC', 'blue_mid': '#A5E3FF',
    'mint': '#00B67A', 'mint_fill': '#D1F2E1', 'mint_mid': '#AEEAC8',
    'gray': '#AEB6BE', 'gray_fill': '#F3F4F5', 'gray_mid': '#E0E4E7',
    'input_fill': '#FBF9F2', 'input_edge': '#D8D0B9', 'input_badge': '#F2EEDC',
    'changes_fill': '#FBFCFE', 'changes_edge': '#CED9E2',
    'bounds_edge': '#996CCC', 'bounds_fill': '#E6DBFE',
    'warm': '#F6833C', 'warm_fill': '#FCE2CC',
    'success': '#287C61', 'failure': '#A7683E', 'unknown': '#697B8D',
    'joint_formula_ink': '#185E48',
    'native_ink': '#327F9F', 'white': '#FFFFFF', 'gold': '#F3C34F',
}


class Figure:
    def __init__(self):
        self.parts = []
        self.texts = []
        self.owners = {}
        self.connectors = []

    def add(self, value):
        self.parts.append(value)

    def rect(self, x, y, w, h, fill, stroke=None, sw=2.2, rx=16, name=None):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                 f'rx="{rx}" fill="{P.get(fill,fill)}" '
                 f'stroke="{P.get(stroke,stroke) if stroke else "none"}" stroke-width="{sw}"/>')
        if name:
            self.owners[name] = [x, y, x+w, y+h]

    def path(self, d, stroke='outline', sw=2.2, fill='none', dash=None):
        self.add(f'<path d="{d}" fill="{P.get(fill,fill)}" '
                 f'stroke="{P.get(stroke,stroke)}" stroke-width="{sw}" '
                 f'stroke-linecap="round" stroke-linejoin="round"'
                 + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')

    def circle(self, x, y, r, fill, stroke=None, sw=2.2, dash=None):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{P.get(fill,fill)}" '
                 f'stroke="{P.get(stroke,stroke) if stroke else "none"}" stroke-width="{sw}"'
                 + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')

    def text(self, name, x, y, value, pt=7.5, weight=400, color='ink', anchor='start', owner=None):
        size = pt / SCALE
        # librsvg can emit literal spaces as empty Type 3 glyphs in the PDF.
        # Word tspans with Arial's space advance keep the label editable and
        # the PDF fonts embedded TrueType/CFF.
        words=value.split(' ')
        content=''.join(f'<tspan'+(' dx="0.278em"' if i else '')+'>'
                        +escape(word)+'</tspan>' for i,word in enumerate(words))
        self.add(f'<text id="{name}" x="{x}" y="{y}" font-size="{size:.6f}" '
                 f'font-weight="{weight}" fill="{P.get(color,color)}" '
                 f'text-anchor="{anchor}" aria-label="{escape(value,quote=True)}">{content}</text>')
        self.texts.append(dict(name=name, text=value, x=x, y=y, font_pt=pt, owner=owner))

    def line(self, x1, y1, x2, y2, color='gray', sw=2.2):
        self.path(f'M{x1} {y1} L{x2} {y2}', color, sw)

    def arrow(self, name, x1, y1, x2, y2, color='outline', sw=3, head=10):
        assert y1 == y2 and x2-x1 >= 26, name
        self.line(x1,y1,x2-head,y2,color,sw)
        self.path(f'M{x2-head} {y2-head*.48} L{x2} {y2} L{x2-head} {y2+head*.48} Z',
                  color, 1, color)
        self.connectors.append(dict(name=name, start=[x1,y1], end=[x2,y2], head=head))

    def stage(self, n, x, value, tint):
        self.circle(x+21,38,21,tint)
        self.text(f'stage-{n}-number',x+21,49,str(n),9.7,700,anchor='middle')
        self.text(f'stage-{n}-title',x+54,49,value,10.5,700)

    def state(self, name, x, y, value, owner, kind='credit', r=21):
        if value == 1:
            self.circle(x,y,r,'success' if kind=='credit' else 'mint_mid','success',2)
            if kind == 'condition':
                self.path(f'M{x-9} {y} l6 7 12 -15','success',3.2)
            else:
                self.text(name,x,y+10,'1',8.5,700,'white','middle',owner)
        elif value == 0:
            self.circle(x,y,r,'warm_fill','failure',2)
            if kind == 'condition':
                self.path(f'M{x-7} {y-7} l14 14 M{x-7} {y+7} l14 -14','failure',3)
            else:
                self.text(name,x,y+10,'0',8.5,400,'failure','middle',owner)
        else:
            self.circle(x,y,r,'white','unknown',2.2,'5 4')
            self.text(name,x,y+10,'?',8.5,400,'unknown','middle',owner)

    def output(self, name, x, y, label, accent):
        # A small layered sheet illustration. All marks are abstract strokes.
        self.rect(x+10,y-10,118,170,'gray_fill','gray',1.8,8)
        self.rect(x+5,y-5,118,170,'white','gray',1.8,8)
        self.path(f'M{x+7} {y} H{x+91} L{x+118} {y+27} V{y+163} '
                  f'Q{x+118} {y+170} {x+111} {y+170} H{x+7} '
                  f'Q{x} {y+170} {x} {y+163} V{y+7} Q{x} {y} {x+7} {y} Z',
                  'outline',2,'white')
        self.path(f'M{x+91} {y} V{y+27} H{x+118}', 'outline',1.6,
                  'blue_mid' if accent=='blue' else 'gray_mid')
        self.rect(x+10,y+31,98,34,'blue_fill' if accent=='blue' else 'gray_fill',rx=6)
        self.text(name+'-arm',x+59,y+55,label,8.3,700,
                  'native_ink' if accent=='blue' else 'muted','middle','inputs')
        for dy,length in [(83,72),(104,82),(125,62)]:
            self.line(x+18,y+dy,x+18+length,y+dy,accent,2.7)
        self.circle(x+23,y+149,5,accent)
        self.line(x+38,y+149,x+95,y+149,'gray',2)

    def metric_icon(self,x,y):
        self.rect(x,y,51,55,'white','outline',1.7,6)
        for dx,top,color in [(10,30,'blue_mid'),(23,22,'blue'),(36,10,'mint')]:
            self.rect(x+dx,y+top,7,43-top,color,rx=2)
        self.line(x+7,y+45,x+45,y+45,'outline',1.5)

    def checklist_icon(self,x,y):
        self.rect(x,y,51,61,'mint_mid','outline',1.8,6)
        self.rect(x+5,y+5,41,51,'white',rx=3)
        self.rect(x+15,y-4,21,12,'mint_mid','outline',1.6,3)
        for dy in [22,37,50]:
            self.path(f'M{x+10} {y+dy} l3 3 6 -7','success',1.8)
            self.line(x+25,y+dy,x+38,y+dy,'gray',1.8)
        self.path(f'M{x+43} {y+43} l7 -17 5 2 -7 17 -5 4 Z','outline',1.4,'gold')


def draw():
    f = Figure()
    f.rect(0,0,W,H,'white',rx=0)
    f.stage(1,10,'Pair responses','input_badge')
    f.stage(2,423,'Assess responses','mint_fill')
    f.stage(3,1050,'Inspect changes','bounds_fill')

    f.rect(10,90,338,605,'input_fill','input_edge',2,20,'inputs')
    f.rect(420,90,1170,158,'blue_fill','blue',2,18,'native')
    f.rect(420,274,560,421,'mint_fill','mint',2,18,'joint')
    f.rect(1048,274,542,189,'changes_fill','changes_edge',2,18,'transitions')
    f.rect(1048,493,542,202,'bounds_fill','bounds_edge',2,18,'bounds')

    # Shared item and language, followed by two corresponding output objects.
    f.circle(179,131,22,'white','outline',1.8)
    f.add('<ellipse cx="179" cy="131" rx="9" ry="22" fill="none" '
          f'stroke="{P["outline"]}" stroke-width="1.5"/>')
    f.line(157,131,201,131,'outline',1.4)
    f.rect(42,169,274,96,'white','gray',1.8,12)
    f.text('shared-item',179,205,'Same input',9.2,700,anchor='middle',owner='inputs')
    f.text('requested-language',179,242,'requested language',7.5,color='muted',anchor='middle',owner='inputs')
    f.path('M179 277 V296 M92 319 V296 H266 V319','gray',2.3)
    f.output('off',28,338,'OFF','gray')
    f.output('on',202,338,'ON','blue')
    f.path('M33 537 v9 q0 9 9 9 H163 q16 0 16 8 q0 -8 16 -8 H316 q9 0 9 -9 v-9','outline',2)
    f.text('paired-outputs',179,603,'Matched outputs',8.5,700,anchor='middle',owner='inputs')
    f.text('source-setup',179,638,'method-specific setup',7.5,color='muted',anchor='middle',owner='inputs')
    f.text('scheduled-panel',179,675,'fixed scheduled panel',7.5,color='muted',anchor='middle',owner='inputs')

    # The same outputs feed both assessments; neither assessment filters the other.
    f.line(353,440,380,440,'outline',2.4)
    f.path('M380 170 V485','outline',2.4)
    f.circle(380,440,5,'white','outline',2)
    f.arrow('to-native',380,170,410,170,'blue',3,9)
    f.arrow('to-joint',380,485,410,485,'mint',3,9)

    # Method-native reading retains its own score, direction, and missingness.
    f.metric_icon(448,113)
    f.text('native-title',517,137,'Method-native metric',9.5,700,owner='native')
    f.text('native-scale',448,195,'Own metric and scale',7.5,color='muted',owner='native')
    f.text('native-missingness',448,232,'Missing scores retained',7.5,color='muted',owner='native')
    for arm,x in [('OFF',907),('ON',1057)]:
        f.rect(x,132,114,83,'white','blue',1.7,9)
        f.text('native-'+arm,x+57,160,arm,7.5,700,'native_ink','middle','native')
        f.text('score-'+arm,x+57,198,'score',7.5,400,'muted','middle','native')
    f.arrow('native-effect',1193,174,1260,174,'blue',3,11)
    f.text('native-effect-title',1430,150,'Native effect',9,700,anchor='middle',owner='native')
    f.text('native-effect-value',1430,201,'ON − OFF',9.2,anchor='middle',owner='native')

    # Three examples of the same-response conjunction, including known failure.
    f.checklist_icon(448,296)
    f.text('joint-title',520,324,'Joint credit',9.5,700,owner='joint')
    f.text('joint-formula',948,324,'U = V ∧ S',8.4,500,'joint_formula_ink','end','joint')
    f.text('validity-definition',448,387,'V: validity',7.5,color='muted',owner='joint')
    f.text('condition-definition',642,387,'S: declared condition',7.5,color='muted',owner='joint')
    for ident,label,x in [('v','V',483),('s','S',583),('u','U',704)]:
        f.text(ident+'-heading',x,431,label,8,700,'muted','middle','joint')
    f.text('outcome-heading',785,431,'Outcome',7.5,500,'muted',owner='joint')
    for n,(y,v,s,u,label) in enumerate([(473,1,1,1,'credit'),(544,0,None,0,'no credit'),(615,1,None,None,'unresolved')]):
        f.rect(442,y-27,516,55,'white',rx=10)
        f.state(f'v-{n}',483,y,v,'joint','condition')
        f.state(f's-{n}',583,y,s,'joint','condition')
        f.arrow(f'conjunction-{n}',621,y,666,y,'mint',2.3,9)
        f.state(f'u-{n}',704,y,u,'joint')
        f.text(f'outcome-{n}',785,y+9,label,7.8,owner='joint')
    f.text('illustrative-notice',448,674,'Illustrative states',7.5,color='muted',owner='joint')

    # Two separate uses of joint credit: paired transitions and arm-count bounds.
    f.arrow('joint-to-transitions',990,370,1038,370,'mint',3,10)
    f.arrow('joint-to-bounds',990,591,1038,591,'mint',3,10)
    f.text('changes-title',1076,316,'Paired changes',9.5,700,owner='transitions')
    f.text('changes-direction',1561,316,'off → on',7.5,color='muted',anchor='end',owner='transitions')
    for name,y,a,b,label,color in [('gain',370,0,1,'gain','success'),('loss',427,1,0,'loss','failure')]:
        f.state(name+'-off',1102,y,a,'transitions',r=19)
        f.arrow(name+'-arrow',1137,y,1242,y,color,2.7,11)
        f.state(name+'-on',1277,y,b,'transitions',r=19)
        f.text(name+'-label',1332,y+10,label,8.5,500,color,owner='transitions')

    f.text('bounds-title',1076,536,'Completion bounds',9.5,700,owner='bounds')
    f.text('incomplete-pair',1076,577,'Incomplete pair',7.5,color='muted',owner='bounds')
    f.state('unknown-off',1098,618,None,'bounds',r=19)
    f.line(1130,618,1163,618,'unknown',2)
    f.state('known-on',1195,618,1,'bounds',r=19)
    f.text('known-arm-rule',1076,672,'Keep known arm',7.5,color='muted',owner='bounds')
    f.line(1295,566,1295,673,'bounds_edge',1.8)
    f.text('lower',1330,577,'lower',7.5,color='muted',owner='bounds')
    f.text('upper',1558,577,'upper',7.5,color='muted',anchor='end',owner='bounds')
    f.line(1340,618,1548,618,'unknown',6)
    f.line(1340,606,1340,630,'unknown',2.5)
    f.line(1548,606,1548,630,'unknown',2.5)
    f.text('effect-range',1444,672,'Effect range',7.5,color='muted',anchor='middle',owner='bounds')
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    f = draw(); svg = out / f'{STEM}.svg'; pdf = out / f'{STEM}.pdf'
    svg.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH_MM}mm" '
                   f'height="{WIDTH_MM*H/W}mm" viewBox="0 0 {W} {H}" '
                   'font-family="Arial, sans-serif" style="font-variant-ligatures:none">\n'
                   + '\n'.join(f.parts) + '\n</svg>\n')
    if shutil.which('rsvg-convert'):
        subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', str(pdf), str(svg)], check=True)
        subprocess.run(['rsvg-convert', '-w', '2000', '-o', str(out / f'{STEM}.png'), str(svg)], check=True)
        subprocess.run(['rsvg-convert', '-w', '907', '-o', str(out / f'{STEM}.paper-scale.png'), str(svg)], check=True)
    else:
        print(f'  rsvg-convert not found; wrote {svg.name} only (no PDF/PNG)')
    root = ET.fromstring(svg.read_text())
    assert not root.findall('.//{http://www.w3.org/2000/svg}image')
    assert len(root.findall('.//{http://www.w3.org/2000/svg}text')) == len(f.texts)
    report = dict(schema='protocol-overview-layout-v2', width_mm=WIDTH_MM, height_mm=WIDTH_MM*H/W,
                  width_in=WIDTH_MM/25.4, height_in=WIDTH_MM*H/W/25.4,
                  canvas=[W, H], palette=P, texts=f.texts, panels=f.owners, connectors=f.connectors,
                  minimum_font_pt=min(t['font_pt'] for t in f.texts),
                  illustrative_states_only=True, criterion_rows_exhaustive=False,
                  empirical_inputs=[], bounds_coordinates_are_empirical=False,
                  native_and_joint_are_parallel=True, transitions_and_bounds_are_parallel=True,
                  unknown_pair_is_a_gain=False, svg_live_text_count=len(f.texts))
    for suffix in ['svg', 'pdf', 'png']:
        path = out / f'{STEM}.{suffix}'
        if path.is_file():
            report[suffix + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / f'{STEM}.layout.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'figure': STEM, 'svg_sha256': report['svg_sha256'],
                      'pdf_sha256': report.get('pdf_sha256')}))


if __name__ == '__main__':
    main()

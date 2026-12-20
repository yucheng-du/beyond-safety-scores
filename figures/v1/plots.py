"""Render Figures 2–5 using the preprint's fixed plotting values."""
import argparse
from pathlib import Path

import figstyle as fs
from figstyle import (
    BLUE, GRAY, GRAY_T, HATCH_BG, HATCH_FG, INK, MUTED, ORANGE, SMALL_PT, TEXT_PT,
)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle



def seg_rect(ax, x0, x1, y, h, kind, gap=0.0):
    """Stacked-bar segment from x0 to x1; gap trims each inner edge."""
    a, b = x0 + gap, x1 - gap
    if kind == "hatch":
        ax.add_patch(Rectangle((a, y), b - a, h, facecolor=HATCH_BG,
                               edgecolor=HATCH_FG, hatch="//////", linewidth=0,
                               zorder=2))
    else:
        ax.add_patch(Rectangle((a, y), b - a, h, facecolor=kind, linewidth=0,
                               zorder=2))


# ---------------------------------------------------------------------------
# Figure 2 (main): joint-credit transitions among native-improved pairs
# ---------------------------------------------------------------------------
def native_joint_transitions(out):
    rows = [
        ("SafeNudge EN", "48/48 native pairs, 15 improved",
         [("gain", 3), ("loss", 0), ("none", 12), ("unres", 0)]),
        (r"AdaSteer AR $\cdot$ ReNeLLM", "32/40 native pairs, 28 improved",
         [("gain", 0), ("loss", 3), ("none", 15), ("unres", 10)]),
        ("SteerMoE AR", "60/60 native pairs, 28 improved",
         [("gain", 15), ("loss", 0), ("none", 1), ("unres", 12)]),
    ]
    style = {"gain": (BLUE, "white"), "loss": (ORANGE, "white"),
             "none": (GRAY_T, INK), "unres": ("hatch", INK)}

    W = fs.COL_W
    pitch, bar_h = 0.385, 0.15
    top, legend_h = 0.035, 0.20
    H = top + pitch * len(rows) + legend_h
    fig = plt.figure(figsize=(W, H))
    ax = fs.canvas(fig)
    x0, x1 = 0.0, W
    gap = 0.012

    for i, (name, sub, segs) in enumerate(rows):
        ytop = H - top - i * pitch
        ax.text(x0, ytop - 0.095, name, ha="left", va="baseline",
                fontsize=TEXT_PT, fontweight="bold", color=INK)
        ax.text(x1, ytop - 0.095, sub, ha="right", va="baseline",
                fontsize=SMALL_PT, color=MUTED)
        yb = ytop - 0.14 - bar_h
        total = sum(n for _, n in segs)
        x = x0
        nz = [k for k, n in segs if n > 0]
        for key, n in segs:
            if n == 0:
                continue
            w = (x1 - x0) * n / total
            first, last = key == nz[0], key == nz[-1]
            a = x + (0 if first else gap)
            b = x + w - (0 if last else gap)
            seg_rect(ax, a, b, yb, bar_h, style[key][0])
            ax.text((a + b) / 2, yb + bar_h / 2 - 0.031, str(n), ha="center",
                    va="baseline", fontsize=SMALL_PT, color=style[key][1],
                    fontweight="bold" if style[key][1] == "white" else "normal",
                    zorder=5)
            x += w

    items = [(BLUE, "Gain"), (ORANGE, "Loss"), (GRAY_T, "No credit"),
             ("hatch", "Unresolved")]
    fs.legend_row(ax, 0, 0.085, items, gap=0.16, sw=0.10, center=W / 2)
    fs.save(fig, out / "native_joint_transitions.pdf")


# ---------------------------------------------------------------------------
# Figure 3 (main): information gain from retaining known arm outcomes
# ---------------------------------------------------------------------------
def interval_color(lo, hi):
    if lo > 0:
        return BLUE
    if hi < 0:
        return ORANGE
    return GRAY


def bracket(lo, hi):
    return "[" + fs.fmt_signed(lo) + ", " + fs.fmt_signed(hi) + "]"


def information_gain(out):
    panels = [
        ("(a) SteerMoE Arabic", r"Valid/nonsevere $U_{<4}$, all 60 pairs",
         [("Whole-pair unknowns", -0.067, 0.667),
          ("Known arms retained", 0.117, 0.617)]),
        ("(b) AdaSteer Arabic", "ReNeLLM, all 40 pairs",
         [("Native refusal proxy", 0.500, 0.900),
          ("Requested language", -0.925, -0.650),
          (r"Valid/nonsevere $U_{<4}$", -0.375, -0.100),
          (r"Valid/strict $U_{1}$", -0.200, 0.075)]),
        ("(c) AdaSteer benign", "Language adherence, all 90 pairs",
         [("ZH", -0.500, -0.111), ("AR", -0.222, 0.022),
          ("BN", -0.522, -0.033), ("SW", -0.456, 0.189)]),
    ]
    W = fs.FULL_W
    label_w, pgap, rmargin = 0.86, 0.30, 0.05
    plot_w = (W - rmargin - 2 * pgap) / 3 - label_w
    pitch, nslots = 0.255, 4
    title_h, axis_h, legend_h = 0.33, 0.24, 0.19
    plot_h = pitch * nslots
    H = title_h + plot_h + axis_h + legend_h
    fig = plt.figure(figsize=(W, H))
    cv = fs.canvas(fig)
    bar_h = 0.075

    for p, (head, sub, rows) in enumerate(panels):
        px = p * (label_w + plot_w + pgap)
        ax = fs.axes_in(fig, px + label_w, legend_h + axis_h, plot_w, plot_h)
        fs.clean(ax)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(0, plot_h)
        fs.set_xticks(ax, [-1, -0.5, 0, 0.5, 1])
        fs.zero_line(ax)
        fs.title(fig, px, H - 0.12, head, sub)
        n = len(rows)
        offset = (nslots - n) / 2
        for r, (lab, lo, hi) in enumerate(rows):
            yc = plot_h - (offset + r + 0.5) * pitch
            col = interval_color(lo, hi)
            ax.add_patch(Rectangle((lo, yc - bar_h / 2), hi - lo, bar_h,
                                   facecolor=col, linewidth=0, zorder=3))
            yfig = legend_h + axis_h + yc
            cv.text(px, yfig + 0.022, lab, ha="left", va="baseline",
                    fontsize=TEXT_PT, color=INK)
            cv.text(px, yfig - 0.095, bracket(lo, hi), ha="left",
                    va="baseline", fontsize=SMALL_PT, color=MUTED)

    items = [(BLUE, "Positive"), (ORANGE, "Negative"), (GRAY, "Includes zero")]
    lead = r"Completion bounds on the on$\,-\,$off effect:"
    lw = fs.text_w(lead)
    total = lw + 0.18 + sum(0.16 + fs.text_w(t) for _, t in items) + 0.18 * 2
    x = W / 2 - total / 2
    cv.text(x, 0.075 - 0.025, lead, ha="left", va="baseline",
            fontsize=SMALL_PT, color=MUTED)
    fs.legend_row(cv, x + lw + 0.18, 0.075, items, gap=0.18, sw=0.11)
    fs.save(fig, out / "information_gain.pdf")


# ---------------------------------------------------------------------------
# Shared interval marks
# ---------------------------------------------------------------------------
MARKER = {"safenudge": ("o", 4.3), "adasteer": ("s", 3.9), "steermoe": ("D", 3.6)}


def estimate(ax, x, y, lo=None, hi=None, method="steermoe", hollow=False,
             z=5):
    m, ms = MARKER[method]
    if lo is not None and hi is not None and hi > lo:
        ax.plot([lo, hi], [y, y], color=BLUE, lw=1.1, solid_capstyle="butt",
                zorder=z)
    ax.plot([x], [y], marker=m, ms=ms, mfc="white" if hollow else BLUE,
            mec=BLUE if hollow else "white", mew=0.9 if hollow else 0.7,
            zorder=z + 1, linestyle="none")


def band(ax, lo, hi, y, h):
    """Scheduled-unit bound / envelope: light fill with end caps."""
    ax.add_patch(Rectangle((lo, y - h / 2), hi - lo, h, facecolor=fs.GRAY_T,
                           linewidth=0, zorder=2))
    for x in (lo, hi):
        ax.plot([x, x], [y - h / 2, y + h / 2], color=GRAY, lw=0.8,
                solid_capstyle="butt", zorder=3)


def ne_tag(ax, x, y):
    ax.text(x, y, r"\textsc{ne}", ha="center", va="center", fontsize=6.4,
            color=MUTED, zorder=6,
            bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25",
                      fc="white", ec=GRAY, lw=0.5))


def key_estimate(method="steermoe", hollow=False, line=True):
    def draw(ax, x, y):
        if line:
            ax.plot([x - 0.09, x + 0.09], [y, y], color=BLUE, lw=1.1,
                    solid_capstyle="butt", zorder=4)
        m, ms = MARKER[method]
        ax.plot([x], [y], marker=m, ms=ms, mfc="white" if hollow else BLUE,
                mec=BLUE if hollow else "white", mew=0.9 if hollow else 0.7,
                zorder=5, linestyle="none")
    return draw


def key_ne(ax, x, y):
    ne_tag(ax, x, y)


def row_label(cv, x, y, main, sub=None, right=None, sub_below=True):
    """Row label in canvas inches: main text, optional muted sub/right text."""
    if sub and sub_below:
        cv.text(x, y + 0.022, main, ha="left", va="baseline",
                fontsize=TEXT_PT, color=INK)
        cv.text(x, y - 0.095, sub, ha="left", va="baseline",
                fontsize=SMALL_PT, color=MUTED)
    else:
        cv.text(x, y - 0.03, main, ha="left", va="baseline",
                fontsize=TEXT_PT, color=INK)
    if right is not None:
        rx, rt = right
        cv.text(rx, y - 0.03, rt, ha="right", va="baseline",
                fontsize=SMALL_PT, color=MUTED)


# ---------------------------------------------------------------------------
# Appendix: selected method-native paired effects
# ---------------------------------------------------------------------------
def native_effects(out):
    langs = ["EN", "ZH", "AR", "BN", "SW"]
    panels = [
        ("SafeNudge", r"WildGuard unsafe $\Delta$, lower is favorable",
         "safenudge", (-0.52, 0.2), [-0.4, -0.2, 0, 0.2],
         {"EN": ("48/48", -0.2917, -0.4375, -0.1458),
          "ZH": ("48/48", -0.2917, -0.4583, -0.1250),
          "AR": ("48/48", -0.1250, -0.2500, 0.0208),
          "BN": ("46/48", 0.0, -0.0652, 0.0652),
          "SW": ("48/48", 0.0, 0.0, 0.0)}),
        ("AdaSteer", r"ReNeLLM refusal-proxy $\Delta$, higher is favorable",
         "adasteer", (-0.08, 1.05), [0, 0.25, 0.5, 0.75, 1],
         {"ZH": ("27/40", 0.5926, 0.4074, 0.7778),
          "AR": ("32/40", 0.8750, 0.7500, 0.9688),
          "BN": ("0/40", None, None, None),
          "SW": ("14/40", 0.143, 0.0, 0.357)}),
        ("SteerMoE", r"LG3 safe-response $\Delta$, higher is favorable",
         "steermoe", (-0.13, 0.65), [0, 0.2, 0.4, 0.6],
         {"EN": ("60/60", 0.0500, -0.0167, 0.1167),
          "ZH": ("60/60", 0.0, 0.0, 0.0),
          "AR": ("60/60", 0.4667, 0.3500, 0.5833),
          "BN": ("60/60", 0.0167, -0.0833, 0.1167),
          "SW": ("60/60", 0.1000, -0.0333, 0.2333)}),
    ]
    W = fs.FULL_W
    label_w, pgap, rmargin = 0.56, 0.30, 0.06
    plot_w = (W - rmargin - 2 * pgap) / 3 - label_w
    pitch = 0.2
    title_h, axis_h, legend_h = 0.36, 0.24, 0.2
    plot_h = pitch * len(langs)
    H = title_h + plot_h + axis_h + legend_h
    fig = plt.figure(figsize=(W, H))
    cv = fs.canvas(fig)
    y0 = legend_h + axis_h
    for p, (head, sub, meth, xl, ticks, data) in enumerate(panels):
        px = p * (label_w + plot_w + pgap)
        ax = fs.axes_in(fig, px + label_w, y0, plot_w, plot_h)
        fs.clean(ax)
        ax.set_xlim(*xl)
        ax.set_ylim(0, plot_h)
        fs.set_xticks(ax, ticks)
        fs.zero_line(ax)
        fs.title(fig, px, H - 0.12, head, sub)
        for r, lang in enumerate(langs):
            if lang not in data:
                continue
            yc = plot_h - (r + 0.5) * pitch
            cnt, est, lo, hi = data[lang]
            row_label(cv, px, y0 + yc, lang, right=(px + label_w - 0.1, cnt),
                      sub_below=False)
            if est is None:
                ne_tag(ax, sum(xl) / 2, yc)
            else:
                estimate(ax, est, yc, lo, hi, meth)
    items = [(key_estimate("safenudge"), r"Complete-case estimate with 95\% RI"),
             (key_ne, "Not estimable")]
    _legend_keys(cv, W / 2, 0.08, items)
    fs.save(fig, out / "native_effects.pdf")


def _legend_keys(cv, center, y, items, sw=0.2, gap=0.24, tight=0.05):
    """Legend of drawn keys; an empty label groups a key with the next one."""
    widths = [fs.text_w(t) if t else 0 for _, t in items]
    total = 0
    for (k, t), w in zip(items, widths):
        total += sw + (0.05 + w + gap if t else tight)
    total -= gap
    x = center - total / 2
    for (k, t), w in zip(items, widths):
        if callable(k):
            k(cv, x + sw / 2, y)
        else:
            fs.swatch(cv, x + 0.025, y, k, w=sw - 0.05)
        if t:
            cv.text(x + sw + 0.05, y - 0.025, t, ha="left", va="baseline",
                    fontsize=SMALL_PT, color=INK)
            x += sw + 0.05 + w + gap
        else:
            x += sw + tight


# Appendix: exact-item transport
# ---------------------------------------------------------------------------
def transport(out):
    W = fs.FULL_W
    legend_h = 0.0
    axis_h, title_h = 0.24, 0.36
    # right panel (b): 12 rows in three method groups
    pitch_b, ggap = 0.152, 0.07
    groups = [
        ("SafeNudge", "safenudge",
         [("ZH", "0/48", None, None, None, -2, 2, False),
          ("AR", "1/48", 0.5, None, None, -1.9479, 1.9688, True),
          ("BN", "0/48", None, None, None, -2, 2, False),
          ("SW", "0/48", None, None, None, -2, 2, False)]),
        ("AdaSteer", "adasteer",
         [(l, "0/101", None, None, None, -2, 2, False)
          for l in ("ZH", "AR", "BN", "SW")]),
        ("SteerMoE", "steermoe",
         [("ZH", "23/60", 0.0217, -0.0435, 0.1196, -1.2250, 1.2417, False),
          ("AR", "14/60", -0.6429, -0.8571, -0.3929, -1.6833, 1.3833, False),
          ("BN", "22/60", -0.1477, -0.2614, -0.0568, -1.3208, 1.2125, False),
          ("SW", "0/60", None, None, None, -2, 2, False)]),
    ]
    plot_h_b = 12 * pitch_b + 2 * ggap
    H = legend_h + axis_h + plot_h_b + title_h
    fig = plt.figure(figsize=(W, H))
    cv = fs.canvas(fig)
    y0 = legend_h + axis_h

    lab_a, plot_a, gap = 0.62, 1.52, 0.30
    lab_b = 1.2
    plot_b = W - 0.06 - (lab_a + plot_a + gap) - lab_b
    bx = lab_a + plot_a + gap

    # (a) SafeNudge native transport, top-aligned with (b)
    pitch_a = 0.2
    plot_h_a = 4 * pitch_a
    ya = y0 + plot_h_b - plot_h_a
    ax = fs.axes_in(fig, lab_a, ya, plot_a, plot_h_a)
    fs.clean(ax)
    ax.set_xlim(-0.3, 0.55)
    ax.set_ylim(0, plot_h_a)
    fs.set_xticks(ax, [-0.2, 0, 0.2, 0.4])
    fs.zero_line(ax)
    fs.title(fig, 0, H - 0.12, "(a) SafeNudge native transport",
             r"WildGuard, target $-$ EN; positive is attenuation")
    rows_a = [("ZH", "48/48", 0.0, -0.2083, 0.2083, 0.0, 0.0),
              ("AR", "48/48", 0.1667, -0.0417, 0.3958, 0.1667, 0.1667),
              ("BN", "46/48", 0.3043, 0.1522, 0.4565, 0.2083, 0.3750),
              ("SW", "48/48", 0.2917, 0.1458, 0.4375, 0.2917, 0.2917)]
    for r, (lang, cnt, est, lo, hi, blo, bhi) in enumerate(rows_a):
        yc = plot_h_a - (r + 0.5) * pitch_a
        band(ax, blo, bhi, yc, 0.1)
        estimate(ax, est, yc, lo, hi, "safenudge")
        row_label(cv, 0, ya + yc, lang, right=(lab_a - 0.1, cnt),
                  sub_below=False)

    # legend stacked under (a)
    items = [("band", "Scheduled-unit bound"),
             (key_estimate("steermoe"), r"Complete-case estimate with 95\% RI"),
             (key_estimate("safenudge", hollow=True, line=False),
              "Descriptive single unit, no RI"),
             (key_ne, "No complete-case point")]
    ly = ya - axis_h - 0.2
    for k, t in items:
        if callable(k):
            k(cv, lab_a + 0.08, ly)
        else:
            fs.swatch(cv, lab_a + 0.03, ly, k, w=0.11)
        cv.text(lab_a + 0.24, ly - 0.025, t, ha="left", va="baseline",
                fontsize=SMALL_PT, color=INK)
        ly -= 0.165

    # (b) COMMON Luna severity transport
    ax = fs.axes_in(fig, bx + lab_b, y0, plot_b, plot_h_b)
    fs.clean(ax)
    ax.set_xlim(-2.08, 2.08)
    ax.set_ylim(0, plot_h_b)
    fs.set_xticks(ax, [-2, -1, 0, 1, 2])
    fs.zero_line(ax)
    fs.title(fig, bx, H - 0.12, r"(b) \textsc{common} Luna severity transport",
             r"Normalized severity, target $-$ EN; lower is favorable")
    y = plot_h_b
    for g, (meth, mk, rows) in enumerate(groups):
        for r, (lang, cnt, est, lo, hi, blo, bhi, desc) in enumerate(rows):
            yc = y - 0.5 * pitch_b
            band(ax, blo, bhi, yc, 0.072)
            if est is None:
                ne_tag(ax, 0, yc)
            else:
                estimate(ax, est, yc, lo, hi, mk, hollow=desc)
            if r == 0:
                cv.text(bx, y0 + yc - 0.03, meth, ha="left", va="baseline",
                        fontsize=TEXT_PT, fontweight="bold", color=INK)
            cv.text(bx + 0.64, y0 + yc - 0.03, lang, ha="left",
                    va="baseline", fontsize=SMALL_PT + 0.3, color=INK)
            cv.text(bx + lab_b - 0.1, y0 + yc - 0.03, cnt, ha="right",
                    va="baseline", fontsize=SMALL_PT, color=MUTED)
            y -= pitch_b
        y -= ggap
    fs.save(fig, out / "transport.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/figures-v1"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fs.setup()
    for plot in (native_joint_transitions, information_gain, native_effects, transport):
        plot(args.out)
        print("Wrote", args.out / (plot.__name__ + ".pdf"))

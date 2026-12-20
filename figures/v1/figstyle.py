"""Shared style for the preprint figures.

Text is typeset by pdflatex (pgf backend) with newtx, so every label uses the
same Times-like serif as the ACL body text. One accent hue marks positive /
favorable / gain, one warm hue marks negative / loss, neutral gray marks
"includes zero", and a light hatched gray marks unknown outcomes.
"""
import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FULL_W = 6.30  # ACL \textwidth (455 pt)
COL_W = 7.7 / 2.54  # ACL \columnwidth (7.7 cm)

# Palette (validated: blue/orange/gray separate under deutan, protan, tritan).
INK = "#1E2126"
MUTED = "#6E737B"
FAINT = "#9CA1A8"
RULE = "#D8DBDF"
GRID = "#ECEEF0"
PANEL = "#F6F7F8"

BLUE = "#3D52D5"
BLUE_T = "#C9D0F5"
BLUE_TT = "#ECEFFC"
ORANGE = "#C8603A"
ORANGE_T = "#EFC3B1"
ORANGE_TT = "#FAEAE3"
GRAY = "#9CA1A8"
GRAY_T = "#E3E5E8"
HATCH_BG = "#F3F4F6"
HATCH_FG = "#B9BEC5"

TITLE_PT = 8.5
TEXT_PT = 7.6
SMALL_PT = 7.0

PREAMBLE = r"""
\usepackage[T1]{fontenc}
\usepackage{newtxtext}
\usepackage{newtxmath}
\usepackage{xcolor}
\expandafter\def\csname ver@underscore.sty\endcsname{}
"""


def setup():
    plt.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": PREAMBLE,
            "font.family": "serif",
            "font.size": TEXT_PT,
            "text.color": INK,
            "axes.edgecolor": RULE,
            "axes.labelcolor": MUTED,
            "axes.linewidth": 0.6,
            "axes.titlesize": TITLE_PT,
            "xtick.color": RULE,
            "xtick.labelcolor": MUTED,
            "xtick.labelsize": SMALL_PT,
            "xtick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "xtick.major.pad": 2.0,
            "ytick.left": False,
            "ytick.labelleft": False,
            "hatch.color": HATCH_FG,
            "hatch.linewidth": 0.45,
            "legend.frameon": False,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
        }
    )


def clean(ax, xgrid=True):
    """Bottom axis only, recessive hairline grid."""
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks([])
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)


def zero_line(ax, x=0.0):
    ax.axvline(x, color=FAINT, linewidth=0.7, zorder=1)


def fmt_signed(v, nd=3, lead=True):
    s = f"{abs(v):.{nd}f}"
    if not lead and s.startswith("0"):
        s = s[1:]
    if v > 0:
        return "$+$" + s
    if v < 0:
        return "$-$" + s
    return s


def fmt_tick(v):
    if abs(v) < 1e-9:
        return "0"
    s = f"{abs(v):g}"
    if s.startswith("0."):
        s = s[1:]
    return ("$-$" if v < 0 else "") + s


def set_xticks(ax, ticks):
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_tick(t) for t in ticks])


def title(fig, x, y, head, sub=None, ha="left"):
    """Bold title with a muted subtitle beneath, in figure inches."""
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, head, ha=ha, va="baseline", fontsize=TITLE_PT,
             fontweight="bold", color=INK)
    if sub:
        fig.text(x / W, (y - 0.135) / H, sub, ha=ha, va="baseline",
                 fontsize=SMALL_PT, color=MUTED)


def axes_in(fig, left, bottom, width, height):
    """Add axes positioned in inches."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([left / W, bottom / H, width / W, height / H])
    ax.patch.set_alpha(0)
    return ax


def canvas(fig):
    """Full-figure axes in inch coordinates for diagram-like drawing."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return ax


def swatch(ax, x, y, kind, w=0.11, h=0.075):
    """Legend swatch at (x, y) baseline-centered, in canvas inches."""
    kw = dict(linewidth=0, zorder=3)
    if kind == "hatch":
        r = Rectangle((x, y - h / 2), w, h, facecolor=HATCH_BG, hatch="//////",
                      edgecolor=HATCH_FG, **kw)
    elif kind == "band":
        r = Rectangle((x, y - h / 2), w, h, facecolor=GRAY_T, edgecolor="none", **kw)
        ax.plot([x, x], [y - h / 2, y + h / 2], color=GRAY, lw=0.8, zorder=4,
                solid_capstyle="butt")
        ax.plot([x + w, x + w], [y - h / 2, y + h / 2], color=GRAY, lw=0.8,
                zorder=4, solid_capstyle="butt")
    else:
        r = Rectangle((x, y - h / 2), w, h, facecolor=kind, **kw)
    ax.add_patch(r)


def text_w(s, size=SMALL_PT, bold=False):
    """Width in inches of a string as LaTeX will typeset it."""
    from matplotlib.backends.backend_pgf import LatexManager
    from matplotlib.font_manager import FontProperties

    prop = FontProperties(size=size, weight="bold" if bold else "normal",
                          family="serif")
    w, _, _ = LatexManager._get_cached_or_new().get_width_height_descent(s, prop)
    return w / 72.27


def legend_row(ax, x0, y, items, gap=0.22, sw=0.11, center=None):
    """Draw a single row of legend keys and labels.

    kind is a color, "hatch", "band", or a callable(ax, x, y) that draws a key.
    If center is given, the row is centered on that x.
    """
    items = [(k, lab, text_w(lab)) for k, lab in items]
    total = sum(sw + 0.05 + w for _, _, w in items) + gap * (len(items) - 1)
    x = center - total / 2 if center is not None else x0
    for kind, label, w in items:
        if callable(kind):
            kind(ax, x + sw / 2, y)
        else:
            swatch(ax, x, y, kind, w=sw)
        ax.text(x + sw + 0.05, y - 0.025, label, ha="left", va="baseline",
                fontsize=SMALL_PT, color=INK)
        x += sw + 0.05 + w + gap
    return total


def save(fig, path):
    fig.savefig(path, metadata={"Creator": "figures/v1", "Producer": None})
    plt.close(fig)

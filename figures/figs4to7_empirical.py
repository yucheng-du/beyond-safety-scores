#!/usr/bin/env python3
"""Figures 4-7: native effects, coverage bounds, transport and evidence profiles.

Figure content and data validation come from figures/empirical_base.py; this
module applies the paper's palette, typography and geometry. It reads the
figure display data written by reproduce.py.

    python3 -m figures.figs4to7_empirical [--data ...] [--output-dir ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import warnings

from figures import empirical_base as base
from figures import style
from figures.style import COLORS, configure_matplotlib
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "outputs/figure_data/empirical_figures.json"
DEFAULT_OUTPUT = ROOT / "outputs/figures"
MIN_FONT_PT = 7.5
METHOD_LINESTYLES = {"safenudge": "-", "adasteer": (0, (3, 1.5)), "steermoe": (0, (1.2, 1.2))}
_ORIGINAL_SAVE = base._save_figure
_ORIGINAL_STATUS = base._status_style
_ORIGINAL_VALIDATE = base._validate_layout


class BoundLine2D(Line2D):
    """A bound legend handle whose endcaps stay at its endpoints."""


class BoundLegendHandler(HandlerBase):
    def create_artists(self, legend, original, xdescent, ydescent, width, height, fontsize, transform):
        center = height / 2 - ydescent
        band = Rectangle((-xdescent, center - 2.2), width, 4.4,
                         facecolor=COLORS["violet_fill"], edgecolor=COLORS["violet_edge"],
                         linewidth=.55, transform=transform)
        caps = Line2D([-xdescent, width - xdescent], [center, center],
                      linestyle="none", marker="|", markersize=6, markeredgewidth=.8,
                      color=COLORS["violet_ink"], transform=transform)
        return [band, caps]


def _style_configuration() -> None:
    configure_matplotlib(font_size=MIN_FONT_PT)
    base.matplotlib.rcParams.update({
        "axes.titlesize": 8.5, "axes.labelsize": MIN_FONT_PT,
        "xtick.labelsize": MIN_FONT_PT, "ytick.labelsize": MIN_FONT_PT,
        "legend.fontsize": MIN_FONT_PT, "svg.hashsalt": "empirical-20261009",
        "hatch.linewidth": .4,
    })
    base.MIN_FONT_PT = MIN_FONT_PT
    base.PALETTE.update({
        "blue": COLORS["blue_ink"], "orange": COLORS["failure"],
        "green": COLORS["success"], "vermillion": COLORS["failure"],
        "purple": COLORS["violet_ink"], "sky": COLORS["blue"],
        "yellow": COLORS["ivory_edge"], "ink": COLORS["ink"],
        "muted": COLORS["muted"], "grid": COLORS["grid"],
        "paper": COLORS["white"], "soft_blue": COLORS["blue_fill"],
        "soft_orange": COLORS["mint_fill"], "soft_green": COLORS["violet_fill"],
        "soft_gray": COLORS["gray_fill"], "eligible": COLORS["mint"],
        "ineligible": COLORS["failure_fill"], "missing": COLORS["gray"],
    })
    # Marker and line style identify the method; hue identifies the endpoint.
    base.METHOD_STYLE.update({
        "safenudge": (COLORS["blue_ink"], "o"),
        "adasteer": (COLORS["blue_ink"], "s"),
        "steermoe": (COLORS["blue_ink"], "D"),
    })
    base._status_style = _status_style
    base._interval_artist = _interval_artist
    base._transport_legend_handles = _transport_legend_handles
    base._save_figure = _save_figure
    base._validate_layout = _validate_layout
    Legend.update_default_handler_map({BoundLine2D: BoundLegendHandler()})


def _status_style(status: str) -> tuple[str, str, str]:
    _, _, glyph = _ORIGINAL_STATUS(status)
    if glyph == "✓":
        return COLORS["mint_fill"], COLORS["success"], glyph
    if glyph == "!":
        return COLORS["failure_fill"], COLORS["failure"], glyph
    return COLORS["gray_fill"], COLORS["unknown"], glyph


def _bound_handle(label: str) -> Line2D:
    return BoundLine2D(
        [0, .5, 1], [0, 0, 0], color=COLORS["violet_fill"], linewidth=4.4,
        path_effects=[patheffects.Stroke(linewidth=5.5, foreground=COLORS["violet_edge"]),
                      patheffects.Normal()],
        marker="|", markevery=[0, 2], markersize=6, markeredgewidth=.8,
        markeredgecolor=COLORS["violet_ink"], label=label,
    )


def _interval_artist(ax, row, y, *, color, marker, draw_bound,
                     figure5_transport_grammar=False) -> None:
    bound = base._bound(row)
    values = base._ci(row)
    if draw_bound and bound is not None:
        low, high = bound
        linestyle = "-" if figure5_transport_grammar or not base._is_ne(row) else (0, (2, 1.5))
        ax.hlines(y, low, high, color=COLORS["violet_fill"], linewidth=4.4,
                  linestyle=linestyle, zorder=1,
                  path_effects=[patheffects.Stroke(linewidth=5.5, foreground=COLORS["violet_edge"]),
                                patheffects.Normal()])
        ax.plot([low, high], [y, y], linestyle="none", marker="|", markersize=6,
                markeredgewidth=.8, color=COLORS["violet_ink"], zorder=2)
    if values is None:
        if base._is_ne(row):
            bbox = None
            if figure5_transport_grammar:
                bbox = {"boxstyle": "round,pad=.18,rounding_size=.15",
                        "facecolor": COLORS["gray_fill"], "edgecolor": COLORS["unknown"],
                        "linewidth": .65}
            ax.text(sum(ax.get_xlim()) / 2, y, "NE", ha="center", va="center",
                    fontsize=MIN_FONT_PT, color=COLORS["unknown"], weight="bold", bbox=bbox, zorder=5)
        return
    endpoint_is_common = "common" in str(row["identity"]["evidence_layer"])
    color = COLORS["success"] if endpoint_is_common else COLORS["blue_ink"]
    linestyle = METHOD_LINESTYLES[base._method_key(row)]
    estimate, low, high = values
    if not base.math.isnan(low):
        ax.hlines(y, low, high, color=color, linewidth=1.3, linestyle=linestyle, zorder=3)
        ax.plot([low, high], [y, y], linestyle="none", marker="|", markersize=5.2,
                markeredgewidth=.8, color=color, zorder=3)
    if base._is_descriptive(row):
        ax.plot(estimate, y, marker="^", markersize=5, markerfacecolor=COLORS["white"],
                markeredgecolor=color, markeredgewidth=1.1, linestyle="none", zorder=4)
    else:
        ax.plot(estimate, y, marker=marker, markersize=4.7, markerfacecolor=color,
                markeredgecolor=COLORS["white"], markeredgewidth=.5, linestyle="none", zorder=4)


def _transport_legend_handles():
    return [
        _bound_handle("scheduled bound / envelope"),
        Line2D([0, .5, 1], [0, 0, 0], color=COLORS["success"], linewidth=1.3,
               marker="D", markevery=[1], markersize=4.5,
               markerfacecolor=COLORS["success"], markeredgecolor=COLORS["white"],
               label="complete-case point; RI when estimable"),
        Patch(facecolor=COLORS["gray_fill"], edgecolor=COLORS["unknown"], linewidth=.65,
              label="boxed NE: no complete-case point"),
    ]


def _evidence_style(fig) -> None:
    ax = fig.axes[0]
    for patch in ax.patches:
        if isinstance(patch, FancyArrowPatch):
            patch.set_mutation_scale(5.5)
            patch.shrinkA = .2
            patch.shrinkB = .2
            patch.set_linewidth(.7)
        if not isinstance(patch, FancyBboxPatch):
            continue
        x = patch.get_x()
        if abs(x - .005) < .001:
            patch.set_facecolor(COLORS["neutral_fill"])
            patch.set_edgecolor(COLORS["neutral_edge"])
            patch.set_clip_on(False)
        elif abs(x - .018) < .001:
            patch.set_facecolor(COLORS["gray_fill"])
            patch.set_edgecolor(COLORS["neutral_edge"])
        elif any(abs(x - stage_x) < .001 for stage_x in (.105, .395, .715)):
            patch.set_facecolor(COLORS["white"])
            patch.set_edgecolor(COLORS["neutral_edge"])
        patch.set_linewidth(.65)
    for text in ax.texts:
        if text.get_rotation() == 90:
            text.set_color(COLORS["ink"])
        if text.get_weight() == "bold" and text.get_text() not in {"✓", "!", "?", "~"}:
            text.set_color(COLORS["ink"])


def _style_figure(fig, basename: str) -> None:
    for artist in fig.findobj(Text):
        if artist.get_text().strip():
            artist.set_fontfamily(["Arial", "DejaVu Sans"])
            artist.set_fontsize(max(MIN_FONT_PT, artist.get_fontsize()))
    if basename == "figure2_evidence_profiles":
        _evidence_style(fig)
    # Explicitly retain the original ticks: changing font metrics can change
    # Matplotlib's automatic locator even when every data value is unchanged.
    if basename == "figure3_native_effects":
        for ax, left, ticks in zip(fig.axes, [.10, .422, .744], [[-.4, -.2, 0, .2], [0, .25, .5, .75, 1], [0, .2, .4, .6]]):
            # Reserve a true gutter for the adjacent panel's language/count label.
            ax.set_position([left, .15, .225, .61])
            ax.set_xticks(ticks)
        for handle in fig.legends[0].legend_handles:
            if isinstance(handle, Line2D) and handle.get_marker() == "$NE$":
                path = TextPath((0, 0), "NE", size=MIN_FONT_PT,
                                prop=FontProperties(family="Arial", weight="bold"))
                bounds = path.get_extents()
                path = path.transformed(Affine2D().translate(-bounds.x0 - bounds.width / 2,
                                                            -bounds.y0 - bounds.height / 2))
                handle.set_marker(path)
                handle.set_markersize(max(bounds.width, bounds.height))
                handle.set_markeredgewidth(0)
    elif basename == "figure4_coverage_bounds":
        fig.axes[-1].set_xticks([-1, -.5, 0, .5, 1])
    elif basename == "figure5_transport":
        fig.axes[0].set_xticks([-.3, -.2, -.1, 0, .1, .2, .3, .4, .5])
        fig.axes[1].set_xticks([-2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2])
    for ax in fig.axes:
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_color(COLORS["ink"])
            title.set_fontweight("bold")
        for spine in ax.spines.values():
            spine.set_linewidth(.6)
            spine.set_color(COLORS["gray"])
        if basename == "figure3_native_effects":
            ax.set_facecolor(COLORS["white"])
            ax.patch.set_alpha(1)
        elif basename == "figure4_coverage_bounds":
            ax.set_facecolor(COLORS["white"])
            for bar in ax.patches:
                if getattr(bar, "get_hatch", lambda: None)() == "///":
                    bar.set_edgecolor(COLORS["failure"])
                elif getattr(bar, "get_hatch", lambda: None)() == "...":
                    bar.set_edgecolor(COLORS["unknown"])
        elif basename == "figure5_transport":
            ax.set_facecolor(COLORS["white"])
            ax.patch.set_alpha(1)
    if basename == "figure4_coverage_bounds":
        # Rebuild only the style-bearing legend, retaining its literal labels.
        fig.legends[-1].remove()
        fig.legend(handles=[_bound_handle("scheduled bound / envelope"),
                            Line2D([0], [0], color=COLORS["success"], marker="D", markersize=4.5,
                                   linewidth=1.3, label="complete-case estimate + 95% RI")],
                   loc="lower center", bbox_to_anchor=(.5, .035), ncol=2, frameon=False,
                   handlelength=2.6, columnspacing=1.8)
        for patch in fig.legends[0].legend_handles:
            if isinstance(patch, Patch):
                if patch.get_hatch() == "///":
                    patch.set_edgecolor(COLORS["failure"])
                elif patch.get_hatch() == "...":
                    patch.set_edgecolor(COLORS["unknown"])


def _strict_geometry_check(fig, basename: str) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [text for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]
    boxes = [(text, text.get_window_extent(renderer)) for text in texts]
    for index, (left_text, left_box) in enumerate(boxes):
        for right_text, right_box in boxes[index + 1:]:
            if base._text_bbox_overlap(left_box, right_box) > 1:
                raise AssertionError(f"text overlap: {left_text.get_text()!r} / {right_text.get_text()!r}")
    if basename == "figure3_native_effects":
        for left_ax, right_ax in zip(fig.axes, fig.axes[1:]):
            left_edge = left_ax.get_window_extent(renderer).x1
            for label in right_ax.get_yticklabels():
                if label.get_window_extent(renderer).x0 < left_edge + 2:
                    raise AssertionError("neighboring language/count label intrudes into preceding panel")
    return {"all_visible_text_pairs_nonoverlapping": True,
            "native_label_gutters_checked": basename == "figure3_native_effects"}


def _fallback_font_layout(exc: AssertionError, fig) -> dict:
    """The layout checks are tuned to Arial; with a fallback font they only warn."""
    if style.ARIAL_AVAILABLE:
        raise exc
    warnings.warn(f"layout checks with the fallback font: {exc}")
    texts = [text for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]
    return {"passed": False, "fallback_font_warning": str(exc),
            "minimum_font_pt": min(float(text.get_fontsize()) for text in texts)}


def _validate_layout(fig, tracker):
    try:
        return _ORIGINAL_VALIDATE(fig, tracker)
    except AssertionError as exc:
        return _fallback_font_layout(exc, fig)


def _save_figure(fig, output_dir, basename, tracker, *, panel_count, row_count, extra=None):
    _style_figure(fig, basename)
    try:
        geometry = _strict_geometry_check(fig, basename)
    except AssertionError as exc:
        geometry = _fallback_font_layout(exc, fig)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = base.OUTPUT_STEMS[basename]
    png_path = output_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=240, facecolor=fig.get_facecolor())
    metrics = dict(_ORIGINAL_SAVE(fig, output_dir, basename, tracker,
                                 panel_count=panel_count, row_count=row_count, extra=extra))
    metrics["outputs"]["png"] = png_path.name
    metrics["additional_geometry_checks"] = geometry
    metrics["font_family"] = base.matplotlib.rcParams["font.family"][0]
    metrics["data_sha256"] = _DATA_HASH
    metrics["method_identity_encoding"] = "fixed markers and line styles; hue follows endpoint, not effect sign"
    metrics["scheduled_bound_color"] = "violet fill with violet edge and endcaps"
    for suffix in ("pdf", "svg"):
        metrics[suffix + "_sha256"] = hashlib.sha256((output_dir / f"{stem}.{suffix}").read_bytes()).hexdigest()
    (output_dir / f"{stem}.layout.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return metrics


def generate_all(data_path=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT):
    global _DATA_HASH
    data_path = Path(data_path)
    _DATA_HASH = hashlib.sha256(data_path.read_bytes()).hexdigest()
    _style_configuration()
    metrics = base.generate_all(data_path, output_dir)
    assert hashlib.sha256(data_path.read_bytes()).hexdigest() == _DATA_HASH
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    metrics = generate_all(args.data, args.output_dir)
    print(json.dumps({base.OUTPUT_STEMS[name]: {"svg_sha256": value["svg_sha256"], "pdf_sha256": value["pdf_sha256"]}
                      for name, value in metrics.items()}, sort_keys=True))


if __name__ == "__main__":
    main()

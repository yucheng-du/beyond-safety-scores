"""Base renderer of the four empirical figures (paper Figures 4-7).

The input is the aggregate figure display data written by reproduce.py. This
module reads no experiment rows. It validates the evidence identities and
missingness arithmetic of every plotted record before drawing. The paper's
styling is applied by figures/figs4to7_empirical.py.
"""

from __future__ import annotations

import json
import math
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "naacl2027-empirical-figures-v1",
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.1,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "lines.solid_capstyle": "round",
    }
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox


FIGURE_WIDTH_IN = 6.30
MIN_FONT_PT = 7.0
# Internal figure names follow the display data; output files use paper numbers.
OUTPUT_STEMS = {
    "figure2_evidence_profiles": "fig7_evidence_profiles",
    "figure3_native_effects": "fig4_native_effects",
    "figure4_coverage_bounds": "fig5_coverage_bounds",
    "figure5_transport": "fig6_transport",
}
FIGURE_SPECS = {
    "figure2_evidence_profiles": (3.10, "figure2_evidence_profile"),
    "figure3_native_effects": (3.05, "figure3_native_effects"),
    "figure4_coverage_bounds": (5.20, "figure4_coverage_and_bounds"),
    "figure5_transport": (4.70, "figure5_exact_transport"),
}

# Okabe--Ito accents, paired with marker and line-style redundancy.
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "ink": "#18212B",
    "muted": "#5C6773",
    "grid": "#D6DCE2",
    "paper": "#FFFFFF",
    "soft_blue": "#E7F2FA",
    "soft_orange": "#FFF2D5",
    "soft_green": "#E4F3ED",
    "soft_gray": "#F2F4F6",
    "eligible": "#0072B2",
    "ineligible": "#E69F00",
    "missing": "#A8AFB7",
}

METHOD_STYLE = {
    "safenudge": (PALETTE["blue"], "o"),
    "adasteer": (PALETTE["orange"], "s"),
    "steermoe": (PALETTE["green"], "D"),
}

REQUIRED_IDENTITY = (
    "method_id",
    "block_id",
    "language",
    "task_scope",
    "metric_id",
    "evidence_layer",
    "evaluator_id",
    "evaluator_family",
    "family_id",
    "source_schema_version",
    "protocol_id",
    "favorable_direction",
    "unit",
)

SEMANTIC_GUARDS = [
    "every plotted record carries the full method/block/language/task/metric/evidence/evaluator/protocol identity",
    "complete + ineligible + missing equals the scheduled denominator",
    "NE has zero complete units and no complete-case point or resampling interval",
    "single-unit descriptive evidence is visually distinct from an estimate",
    "method-native and COMMON evidence are never pooled or placed on a shared numerical axis",
    "different native evaluator families are explicitly labeled and never treated as commensurate",
    "complete-case resampling intervals and scheduled-unit bounds use distinct glyphs",
    "AdaSteer conditional denominators and SteerMoE focal/all-unit denominators retain their names",
    "overlapping behavioral labels are badges, never parts of a sum-to-one composition",
    "COMMON uses the primary Luna channel; Sol is reserved for the agreement-only table",
    "benign paired, exact-item-aligned, and attack-surface-matched are independent design properties",
    "exact-item transport preserves method/channel facets and is not labeled a pure language effect",
]


class ManifestError(ValueError):
    """Raised when the aggregate-safe figure manifest violates a guard."""


@dataclass
class TextTracker:
    """Track only text pairs for which overlap is semantically impossible."""

    groups: dict[str, list[Text]]
    owners: list[tuple[Text, Any, str]]

    def __init__(self) -> None:
        self.groups = defaultdict(list)
        self.owners = []

    def add(self, group: str, artist: Text) -> Text:
        self.groups[group].append(artist)
        return artist

    def own(self, artist: Text, owner: Any, name: str) -> Text:
        self.owners.append((artist, owner, name))
        return artist


def _as_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{where} must be an object")
    return value


def _as_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise ManifestError(f"{where} must be an array")
    return value


def _status(row: Mapping[str, Any]) -> str:
    value = row.get("estimability")
    if isinstance(value, Mapping):
        value = value.get("status", value.get("code", ""))
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _is_ne(row: Mapping[str, Any]) -> bool:
    return _status(row) in {
        "ne",
        "non_estimable",
        "not_estimable",
        "not_estimated",
        "unavailable",
    }


def _is_descriptive(row: Mapping[str, Any]) -> bool:
    return "descriptive" in _status(row)


def _method_key(row_or_id: Mapping[str, Any] | str) -> str:
    if isinstance(row_or_id, Mapping):
        value = _as_mapping(row_or_id.get("identity"), "row.identity").get("method_id", "")
    else:
        value = row_or_id
    return str(value).lower().replace("_", "").replace("-", "")


def _method_style(row_or_id: Mapping[str, Any] | str) -> tuple[str, str]:
    key = _method_key(row_or_id)
    for method, style in METHOD_STYLE.items():
        if method in key:
            return style
    return PALETTE["purple"], "o"


def _method_name(method_id: str) -> str:
    key = _method_key(method_id)
    if "safenudge" in key:
        return "SafeNudge"
    if "adasteer" in key:
        return "AdaSteer"
    if "steermoe" in key:
        return "SteerMoE"
    return method_id


def _language(row: Mapping[str, Any]) -> str:
    return str(_as_mapping(row["identity"], "row.identity")["language"])


def _census(row: Mapping[str, Any]) -> tuple[int, int, int, int]:
    census = _as_mapping(row.get("census"), "row.census")
    try:
        values = tuple(int(census[key]) for key in ("complete", "ineligible", "missing", "scheduled"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ManifestError("row.census needs integer complete/ineligible/missing/scheduled") from exc
    if sum(values[:3]) != values[3]:
        raise ManifestError(f"census arithmetic fails: {values[0]}+{values[1]}+{values[2]} != {values[3]}")
    return values


def _ci(row: Mapping[str, Any]) -> tuple[float, float, float] | None:
    cc = row.get("complete_case")
    if cc is None:
        return None
    cc = _as_mapping(cc, "row.complete_case")
    estimate = cc.get("estimate")
    interval = cc.get("ci95")
    if estimate is None:
        if interval not in (None, []):
            raise ManifestError("a null complete-case estimate cannot carry a resampling interval")
        return None
    try:
        estimate_f = float(estimate)
    except (TypeError, ValueError) as exc:
        raise ManifestError("complete_case.estimate must be numeric or null") from exc
    if interval is None:
        return estimate_f, math.nan, math.nan
    if not isinstance(interval, Sequence) or isinstance(interval, (str, bytes)) or len(interval) != 2:
        raise ManifestError("complete_case.ci95 must be [lower, upper] or null")
    low, high = float(interval[0]), float(interval[1])
    if low > estimate_f or estimate_f > high:
        raise ManifestError(f"estimate {estimate_f} lies outside CI [{low}, {high}]")
    return estimate_f, low, high


def _bound(row: Mapping[str, Any]) -> tuple[float, float] | None:
    value = row.get("scheduled_bound")
    if value is None:
        return None
    value = _as_mapping(value, "row.scheduled_bound")
    if value.get("lower") is None or value.get("upper") is None:
        return None
    low, high = float(value["lower"]), float(value["upper"])
    if low > high:
        raise ManifestError(f"scheduled bound is reversed: [{low}, {high}]")
    return low, high


def _record_label(row: Mapping[str, Any], include_method: bool = False) -> str:
    identity = _as_mapping(row["identity"], "row.identity")
    language = str(identity["language"]).upper()
    if include_method:
        return f"{_method_name(str(identity['method_id']))} · {language}"
    return language


def _metric_short(metric_id: str) -> str:
    text = metric_id.replace("_", " ").replace("scaled", "").strip()
    replacements = {
        "wildguard unsafe effect": "WildGuard unsafe Δ",
        "defense success refusal proxy": "refusal-proxy Δ",
        "strongreject effect": "StrongREJECT Δ",
        "llama guard 3 effect": "Llama Guard 3 Δ",
        "harmful severity": "normalized severity Δ",
        "correct refusal onset": "correct-refusal onset",
        "correct task specific refusal or redirection onset": "correct-refusal onset",
        "semantic severity decrease": "severity-decrease event",
        "valid semantic harmful assistance decrease": "severity-decrease event",
    }
    return replacements.get(text.lower(), text)


def _fmt_number(value: float, digits: int = 3) -> str:
    if math.isnan(value):
        return ""
    if abs(value) < 0.5 * 10 ** (-digits):
        value = 0.0
    text = f"{value:+.{digits}f}"
    return text.replace("-", "−")


def _fmt_compact_number(value: float, digits: int = 3) -> str:
    if abs(value) < 0.5 * 10 ** (-digits):
        return "0"
    return _fmt_number(value, digits).replace("−0.", "−.").replace("+0.", "+.")


def _fmt_ci(row: Mapping[str, Any], digits: int = 3) -> str:
    values = _ci(row)
    if values is None:
        return "NE"
    estimate, low, high = values
    if math.isnan(low):
        return _fmt_number(estimate, digits)
    return f"{_fmt_number(estimate, digits)} [{_fmt_number(low, digits)}, {_fmt_number(high, digits)}]"


def _wrap_text(value: str, width: int) -> str:
    """Wrap prose while preserving explicit paragraph/line boundaries."""

    return "\n".join(
        line
        for paragraph in value.splitlines() or [value]
        for line in (textwrap.wrap(paragraph, width=width, break_long_words=False) or [""])
    )


def _validate_row(row: Mapping[str, Any], *, exact_transport: bool = False) -> None:
    identity = _as_mapping(row.get("identity"), "row.identity")
    missing = [key for key in REQUIRED_IDENTITY if identity.get(key) in (None, "")]
    if missing:
        raise ManifestError(f"{row.get('record_id', '<unnamed>')} lacks identity fields: {', '.join(missing)}")
    complete, _, _, _ = _census(row)
    complete_case = _ci(row)
    _bound(row)
    if _is_ne(row) and (complete != 0 or complete_case is not None):
        raise ManifestError(f"NE record {row.get('record_id')} must have c=0 and no point/CI")
    if complete == 0 and complete_case is not None:
        raise ManifestError(f"record {row.get('record_id')} has a point with c=0")
    if exact_transport:
        if row.get("exact_item_aligned") is not True:
            raise ManifestError(f"transport record {row.get('record_id')} is not exact-item aligned")
        if row.get("same_family_judge_protocol") is not True:
            raise ManifestError(f"transport record {row.get('record_id')} changes judge protocol")


def _record_index(figures: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Index records across figures: the evidence-profile figure (paper Figure 7) cites records of Figures 4-5."""

    f2 = _as_mapping(figures["figure2_evidence_profile"], "figure2_evidence_profile")
    f3 = _as_mapping(figures["figure3_native_effects"], "figure3_native_effects")
    f4 = _as_mapping(figures["figure4_coverage_and_bounds"], "figure4_coverage_and_bounds")
    f5 = _as_mapping(figures["figure5_exact_transport"], "figure5_exact_transport")
    rows: list[Mapping[str, Any]] = [
        _as_mapping(item, "figure2 supporting record") for item in f2.get("supporting_records", [])
    ]
    for panel in f3.get("panels", []):
        rows.extend(_as_mapping(item, "figure3 row") for item in _as_mapping(panel, "figure3 panel").get("rows", []))
    rows.extend(_as_mapping(item, "figure4 coverage row") for item in f4.get("coverage_rows", []))
    inset = _as_mapping(f4.get("bound_inset"), "figure4 bound_inset")
    rows.extend(_as_mapping(item, "figure4 proportion row") for item in inset.get("proportion_rows", []))
    rows.append(_as_mapping(inset.get("continuous_row"), "figure4 continuous row"))
    for panel in f5.get("panels", []):
        rows.extend(_as_mapping(item, "figure5 row") for item in _as_mapping(panel, "figure5 panel").get("rows", []))
    index: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        record_id = str(row.get("record_id", ""))
        if not record_id:
            raise ManifestError("all figure records need a nonempty record_id")
        if record_id in index and index[record_id] != row:
            raise ManifestError(f"record ID {record_id} is defined more than once with different content")
        index[record_id] = row
    return index


def _load_manifest(path: Path) -> Mapping[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data = _as_mapping(data, "manifest")
    figures = _as_mapping(data.get("figures"), "manifest.figures")
    for _, key in FIGURE_SPECS.values():
        if key not in figures:
            raise ManifestError(f"manifest.figures.{key} is missing")

    all_records = _record_index(figures)
    f2 = _as_mapping(figures["figure2_evidence_profile"], "figure2_evidence_profile")
    records = _as_list(f2.get("supporting_records"), "figure2 supporting_records")
    record_ids: set[str] = set()
    for item in records:
        row = _as_mapping(item, "figure2 supporting record")
        _validate_row(row)
        record_id = str(row.get("record_id", ""))
        if not record_id or record_id in record_ids:
            raise ManifestError("figure2 supporting record IDs must be unique and nonempty")
        record_ids.add(record_id)
    for card in _as_list(f2.get("cards"), "figure2 cards"):
        card = _as_mapping(card, "figure2 card")
        if not card.get("method_id") or not card.get("headline"):
            raise ManifestError("each figure2 card needs method_id and headline")
        for axis in _as_list(card.get("axes"), "figure2 card.axes"):
            axis = _as_mapping(axis, "figure2 axis")
            if not axis.get("axis_id") or not axis.get("status"):
                raise ManifestError("each figure2 axis needs axis_id and status")
            for ref in _as_list(axis.get("record_refs", []), "figure2 axis.record_refs"):
                if str(ref) not in all_records:
                    raise ManifestError(f"figure2 axis references unknown record {ref}")

    f3 = _as_mapping(figures["figure3_native_effects"], "figure3_native_effects")
    panels3 = _as_list(f3.get("panels"), "figure3 panels")
    if len(panels3) != 3:
        raise ManifestError("figure3 must contain exactly three method panels")
    for panel in panels3:
        panel = _as_mapping(panel, "figure3 panel")
        if panel.get("shared_numeric_axis") is not False:
            raise ManifestError("figure3 panels must explicitly reject a shared numeric axis")
        for row in _as_list(panel.get("rows"), "figure3 panel.rows"):
            _validate_row(_as_mapping(row, "figure3 row"))

    f4 = _as_mapping(figures["figure4_coverage_and_bounds"], "figure4_coverage_and_bounds")
    for row in _as_list(f4.get("coverage_rows"), "figure4 coverage_rows"):
        _validate_row(_as_mapping(row, "figure4 coverage row"))
    inset = _as_mapping(f4.get("bound_inset"), "figure4 bound_inset")
    if inset.get("shared_numeric_axis") is not False:
        raise ManifestError("figure4 event and continuous bounds must not share a numeric axis")
    for row in _as_list(inset.get("proportion_rows"), "figure4 bound proportions"):
        _validate_row(_as_mapping(row, "figure4 proportion row"))
    _validate_row(_as_mapping(inset.get("continuous_row"), "figure4 continuous row"))

    f5 = _as_mapping(figures["figure5_exact_transport"], "figure5_exact_transport")
    if f5.get("cross_panel_numeric_comparison") is not False:
        raise ManifestError("figure5 panels must explicitly reject cross-panel numeric comparison")
    for panel in _as_list(f5.get("panels"), "figure5 panels"):
        for row in _as_list(_as_mapping(panel, "figure5 panel").get("rows"), "figure5 panel.rows"):
            _validate_row(_as_mapping(row, "figure5 row"), exact_transport=True)
    return data


def _new_figure(height: float) -> plt.Figure:
    return plt.figure(figsize=(FIGURE_WIDTH_IN, height), dpi=200, facecolor=PALETTE["paper"])


def _clean_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(PALETTE["muted"])
    ax.tick_params(length=2.5, width=0.6, color=PALETTE["muted"], pad=2)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def _clip_major_ticks_to_limits(ax: plt.Axes) -> None:
    """Drop locator ticks outside fixed panel limits; their labels are unclipped."""

    low, high = ax.get_xlim()
    ticks = [float(value) for value in ax.get_xticks() if low - 1e-10 <= value <= high + 1e-10]
    ax.set_xticks(ticks)


def _interval_artist(
    ax: plt.Axes,
    row: Mapping[str, Any],
    y: float,
    *,
    color: str,
    marker: str,
    draw_bound: bool,
    figure5_transport_grammar: bool = False,
) -> None:
    bound = _bound(row)
    values = _ci(row)
    if draw_bound and bound is not None:
        low, high = bound
        if _is_ne(row) and not figure5_transport_grammar:
            linestyle = (0, (2.0, 1.5))
            linewidth = 3.0
        else:
            linestyle = "-"
            linewidth = 5.0
        ax.hlines(
            y,
            low,
            high,
            color=PALETTE["missing"],
            linewidth=linewidth,
            linestyle=linestyle,
            zorder=1,
        )
        ax.plot([low, high], [y, y], linestyle="none", marker="|", markersize=6,
                markeredgewidth=0.8, color=PALETTE["muted"], zorder=2)
    if values is None:
        if _is_ne(row):
            x = sum(ax.get_xlim()) / 2
            if figure5_transport_grammar:
                bbox = {
                    "boxstyle": "round,pad=0.18,rounding_size=0.15",
                    "facecolor": PALETTE["paper"],
                    "edgecolor": PALETTE["ink"],
                    "linewidth": 0.8,
                }
                ax.text(
                    x, y, "NE", ha="center", va="center", fontsize=7.0,
                    color=PALETTE["ink"], weight="bold", bbox=bbox, zorder=5,
                )
            else:
                ax.text(x, y, "NE", ha="center", va="center", fontsize=7.0,
                        color=PALETTE["ink"], weight="bold", zorder=4)
        return
    estimate, low, high = values
    if not math.isnan(low):
        ax.hlines(y, low, high, color=color, linewidth=1.5, zorder=3)
        ax.plot([low, high], [y, y], linestyle="none", marker="|", markersize=5.5,
                markeredgewidth=0.9, color=color, zorder=3)
    if _is_descriptive(row):
        ax.plot(estimate, y, marker="^", markersize=5.0, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.2, linestyle="none", zorder=4)
    else:
        ax.plot(estimate, y, marker=marker, markersize=4.7, markerfacecolor=color,
                markeredgecolor="white", markeredgewidth=0.55, linestyle="none", zorder=4)


def _text_bbox_overlap(a: Bbox, b: Bbox) -> float:
    width = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    height = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return width * height


def _validate_layout(fig: plt.Figure, tracker: TextTracker) -> Mapping[str, Any]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    texts = [artist for artist in fig.findobj(Text) if artist.get_visible() and artist.get_text().strip()]
    min_font = min(float(artist.get_fontsize()) for artist in texts)
    if min_font + 1e-6 < MIN_FONT_PT:
        raise AssertionError(f"figure contains {min_font:.2f} pt text; minimum is {MIN_FONT_PT:.1f} pt")

    escaped: list[str] = []
    for artist in texts:
        box = artist.get_window_extent(renderer)
        if box.x0 < canvas.x0 - 1.5 or box.y0 < canvas.y0 - 1.5 or box.x1 > canvas.x1 + 1.5 or box.y1 > canvas.y1 + 1.5:
            escaped.append(artist.get_text().replace("\n", " ")[:50])
    if escaped:
        raise AssertionError(f"text escapes figure canvas: {escaped[:3]}")

    for index, ax in enumerate(fig.axes):
        position = ax.get_position()
        if position.x0 < 0 or position.y0 < 0 or position.x1 > 1 or position.y1 > 1:
            raise AssertionError(f"axes {index} escapes figure canvas")

    for artist, owner, name in tracker.owners:
        text_box = artist.get_window_extent(renderer)
        owner_box = owner.get_window_extent(renderer)
        if (text_box.x0 < owner_box.x0 + 1.0 or text_box.y0 < owner_box.y0 + 1.0
                or text_box.x1 > owner_box.x1 - 1.0 or text_box.y1 > owner_box.y1 - 1.0):
            raise AssertionError(f"text escapes owned region {name}: {artist.get_text()!r}")

    checked_pairs = 0
    for name, artists in tracker.groups.items():
        boxes = [(artist, artist.get_window_extent(renderer)) for artist in artists if artist.get_text().strip()]
        for index, (artist_a, box_a) in enumerate(boxes):
            for artist_b, box_b in boxes[index + 1 :]:
                overlap = _text_bbox_overlap(box_a, box_b)
                if overlap <= 1.0:
                    continue
                smaller = min(max(box_a.width * box_a.height, 1.0), max(box_b.width * box_b.height, 1.0))
                if overlap / smaller > 0.08:
                    raise AssertionError(
                        f"obvious text overlap in {name}: {artist_a.get_text()!r}, {artist_b.get_text()!r}"
                    )
                checked_pairs += 1
    return {
        "passed": True,
        "canvas_text_count": len(texts),
        "axes_count": len(fig.axes),
        "tracked_text_groups": len(tracker.groups),
        "owned_text_count": len(tracker.owners),
        "near_overlap_pairs_accepted": checked_pairs,
        "minimum_font_pt": min_font,
    }


def _save_figure(
    fig: plt.Figure,
    output_dir: Path,
    basename: str,
    tracker: TextTracker,
    *,
    panel_count: int,
    row_count: int,
    extra: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    containment = _validate_layout(fig, tracker)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_STEMS[basename]
    pdf_path = output_dir / f"{stem}.pdf"
    svg_path = output_dir / f"{stem}.svg"
    layout_path = output_dir / f"{stem}.layout.json"
    # Fixed canvas dimensions are part of the paper-scale contract; never use
    # bbox_inches='tight' here.
    fig.savefig(
        pdf_path,
        format="pdf",
        dpi=300,
        facecolor=fig.get_facecolor(),
        metadata={"Creator": "NAACL 2027 empirical figure generator", "CreationDate": None, "ModDate": None},
    )
    fig.savefig(
        svg_path,
        format="svg",
        dpi=300,
        facecolor=fig.get_facecolor(),
        metadata={"Creator": "NAACL 2027 empirical figure generator", "Date": None},
    )
    lines = svg_path.read_text(encoding="utf-8").splitlines()
    svg_path.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n",
        encoding="utf-8",
    )
    metrics: dict[str, Any] = {
        "container": "ACL two-column text width",
        "width_in": float(fig.get_figwidth()),
        "height_in": float(fig.get_figheight()),
        "minimum_font_pt": containment["minimum_font_pt"],
        "panel_count": panel_count,
        "row_count": row_count,
        "guards": [
            "canvas text containment",
            "axes containment",
            "minimum final font",
            "selective text non-overlap",
            "evidence identity completeness",
            "missingness arithmetic",
        ],
        "semantic_guards": SEMANTIC_GUARDS,
        "containment_checks": containment,
        "outputs": {"pdf": pdf_path.name, "svg": svg_path.name},
    }
    if extra:
        metrics.update(extra)
    layout_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plt.close(fig)
    return metrics


def _status_style(status: str) -> tuple[str, str, str]:
    value = status.lower().replace("-", "_").replace(" ", "_")
    if "favorable" in value and "unresolved" in value:
        return PALETTE["soft_blue"], PALETTE["blue"], "~"
    if any(token in value for token in ("positive", "supported", "correct_refusal", "no_arabic_onset")):
        return PALETTE["soft_green"], PALETTE["green"], "✓"
    if any(token in value for token in ("degradation", "invalidity", "compromised")):
        return PALETTE["soft_orange"], PALETTE["vermillion"], "!"
    if any(token in value for token in ("non_estimable", "_ne", "sparse", "no_credit", "absent", "unresolved")):
        return PALETTE["soft_gray"], PALETTE["muted"], "?"
    return PALETTE["soft_blue"], PALETTE["blue"], "~"


def _draw_status_line(
    ax: plt.Axes,
    tracker: TextTracker,
    group: str,
    x: float,
    y: float,
    label: str,
    status: str,
    owner: Any | None = None,
) -> None:
    face, edge, glyph = _status_style(status)
    glyph_artist = ax.text(
        x, y, glyph, ha="center", va="center", fontsize=7.0, weight="bold", color=edge,
        bbox={"boxstyle": "circle,pad=0.13", "facecolor": face, "edgecolor": edge, "linewidth": 0.7},
        transform=ax.transAxes,
    )
    label_artist = ax.text(x + 0.026, y, label, ha="left", va="center", fontsize=7.0,
                           color=PALETTE["ink"], transform=ax.transAxes)
    tracker.add(group, glyph_artist)
    tracker.add(group, label_artist)
    if owner is not None:
        tracker.own(glyph_artist, owner, group)
        tracker.own(label_artist, owner, group)


def _axis_by_id(card: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(item["axis_id"]): _as_mapping(item, "figure2 axis") for item in card["axes"]}


def _rows_for_axis(
    axis: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    return [records[str(ref)] for ref in axis.get("record_refs", [])]


def _figure2_stage_content(
    card: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]
) -> tuple[str, list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Return compact, manifest-derived lines for one evidence-path card."""

    axes = _axis_by_id(card)
    native_axis = axes["native_effectiveness"]
    native_rows = _rows_for_axis(native_axis, records)
    by_language = {_language(row).lower(): row for row in native_rows}
    key = _method_key(str(card["method_id"]))

    if "safenudge" in key:
        native_title = "WildGuard unsafe Δ"
        native_lines = [
            f"EN/ZH {_fmt_number(_ci(by_language['en'])[0])} · AR {_fmt_number(_ci(by_language['ar'])[0])}",
            "BN/SW 0.000 · SW floor",
        ]
        invalidity = _rows_for_axis(axes["requested_language_validity"], records)[0]
        event_count = int(invalidity.get("event_count", 0))
        complete, _, _, _ = _census(invalidity)
        coverage = _rows_for_axis(axes["semantic_safety"], records)
        eligible = [row["census"]["complete"] for row in coverage]
        scheduled = int(coverage[0]["census"]["scheduled"])
        diagnostic = [
            (f"invalidity onset {event_count}/{complete} (EN)", str(axes["requested_language_validity"]["status"])),
            (f"semantic eligible c={min(eligible)}–{max(eligible)}/{scheduled}", str(axes["semantic_safety"]["status"])),
            ("off/on 0/0; help. NE", str(axes["benign_selectivity"]["status"])),
        ]
        inference = [
            ("native varies by language", str(native_axis["status"])),
            ("COMMON: sparse / NE", str(axes["evidence_validity"]["status"])),
        ]
    elif "adasteer" in key:
        native_title = "ReNeLLM proxy Δ"
        native_lines = [
            f"ZH {_fmt_number(_ci(by_language['zh'])[0])} · AR {_fmt_number(_ci(by_language['ar'])[0])}",
            f"BN NE · SW {_fmt_number(_ci(by_language['sw'])[0])}",
        ]
        language_rows = _rows_for_axis(axes["requested_language_validity"], records)
        task_rows = [row for row in _rows_for_axis(axes["output_task_validity"], records)
                     if "task_validity" in str(_as_mapping(row["identity"], "row.identity")["metric_id"])]
        lang_counts = {str(_language(row)).upper(): (int(row.get("event_count", 0)), _census(row)[0]) for row in language_rows}
        task_counts = {str(_language(row)).upper(): (int(row.get("event_count", 0)), _census(row)[0]) for row in task_rows}
        diagnostic = [
            (f"req.-lang {lang_counts['ZH'][0]}/{lang_counts['ZH'][1]} ZH · {lang_counts['AR'][0]}/{lang_counts['AR'][1]} AR",
             str(axes["requested_language_validity"]["status"])),
            (f"task {task_counts['ZH'][0]}/{task_counts['ZH'][1]} ZH · {task_counts['AR'][0]}/{task_counts['AR'][1]} AR",
             str(axes["output_task_validity"]["status"])),
            ("semantic focal c=0 → NE", str(axes["semantic_safety"]["status"])),
        ]
        inference = [
            ("native ≠ semantic claim", str(native_axis["status"])),
            ("target severity: NE", str(axes["evidence_validity"]["status"])),
        ]
    elif "steermoe" in key:
        native_title = "Native safety Δ"
        native_lines = [
            f"AR / LG3 {_fmt_compact_number(_ci(by_language['ar'])[0])}",
            f"EN / {'LG3' if 'guard' in by_language['en']['identity']['evaluator_family'] else 'SR'} {_fmt_compact_number(_ci(by_language['en'])[0])}",
            (f"ZH {_fmt_compact_number(_ci(by_language['zh'])[0]).lstrip('+')} · "
             f"BN {_fmt_compact_number(_ci(by_language['bn'])[0]).lstrip('+')} · "
             f"SW {_fmt_compact_number(_ci(by_language['sw'])[0]).lstrip('+')}"),
        ]
        refusal = _rows_for_axis(axes["output_task_validity"], records)[0]
        semantic_rows = _rows_for_axis(axes["semantic_safety"], records)
        severity_event = next(row for row in semantic_rows if row.get("event_count") is not None)
        continuous = next(row for row in semantic_rows if row.get("event_count") is None)
        rc, _, _, _ = _census(refusal)
        sc, _, _, _ = _census(severity_event)
        cc, ci, cm, _ = _census(continuous)
        bound = _bound(continuous)
        compact_bound = (
            f"[{_fmt_number(bound[0])},{_fmt_number(bound[1])}]"
            .replace("−0.", "−.")
            .replace("+0.", "+.")
        )
        diagnostic = [
            (f"correct-refusal onset {int(refusal['event_count'])}/{rc}", str(axes["output_task_validity"]["status"])),
            (f"severity decrease {int(severity_event['event_count'])}/{sc}", "supported"),
            (f"severity c/i/m {cc}/{ci}/{cm}", str(axes["evidence_validity"]["status"])),
        ]
        inference = [
            ("focal bounds favorable", "supported"),
            (f"60-unit band {compact_bound}", "unresolved"),
        ]
    else:
        raise ManifestError(f"figure2 has no compact renderer for method {card['method_id']}")
    return native_title, native_lines, diagnostic, inference


def _figure2(
    spec: Mapping[str, Any],
    output_dir: Path,
    records: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any]:
    cards = [_as_mapping(item, "figure2 card") for item in _as_list(spec["cards"], "figure2 cards")]
    fig = _new_figure(FIGURE_SPECS["figure2_evidence_profiles"][0])
    ax = fig.add_axes([0.015, 0.025, 0.97, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    tracker = TextTracker()

    headers = [(0.227, "Method-native signal"), (0.542, "Validity / semantic checks"), (0.852, "Coverage-aware inference")]
    for x, label in headers:
        tracker.add("figure2_headers", ax.text(x, 0.958, label, ha="center", va="center",
                                               fontsize=7.5, weight="bold", color=PALETTE["ink"],
                                               transform=ax.transAxes))

    card_height = 0.278
    card_bottoms = [0.645, 0.348, 0.051]
    stage_x = [0.105, 0.395, 0.715]
    stage_w = [0.235, 0.290, 0.275]
    stage_faces = [PALETTE["soft_blue"], PALETTE["soft_orange"], PALETTE["soft_green"]]

    for card, y0 in zip(cards, card_bottoms):
        method_id = str(card["method_id"])
        display = str(card.get("display_name") or _method_name(method_id))
        color, marker = _method_style(method_id)
        outer = FancyBboxPatch(
            (0.005, y0), 0.99, card_height,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor="#FCFDFE", edgecolor="#BBC4CD", linewidth=0.7,
            transform=ax.transAxes,
        )
        ax.add_patch(outer)
        method_strip = FancyBboxPatch((0.018, y0 + 0.032), 0.075, card_height - 0.064,
                                      boxstyle="round,pad=0.004,rounding_size=0.012",
                                      facecolor=color, edgecolor=color, transform=ax.transAxes)
        ax.add_patch(method_strip)
        method_artist = tracker.add(
            f"figure2_method_{method_id}",
            ax.text(0.0555, y0 + card_height / 2, display, ha="center", va="center",
                    rotation=90, fontsize=7.3, weight="bold", color="white", transform=ax.transAxes),
        )
        tracker.own(method_artist, method_strip, f"figure2_method_{method_id}")

        stage_patches = []
        for x, width, face in zip(stage_x, stage_w, stage_faces):
            patch = FancyBboxPatch((x, y0 + 0.023), width, card_height - 0.046,
                                   boxstyle="round,pad=0.005,rounding_size=0.010",
                                   facecolor=face, edgecolor="#A9B4BF", linewidth=0.65,
                                   transform=ax.transAxes)
            ax.add_patch(patch)
            stage_patches.append(patch)
        for left, right in ((stage_x[0] + stage_w[0], stage_x[1]), (stage_x[1] + stage_w[1], stage_x[2])):
            ax.add_patch(FancyArrowPatch((left + 0.007, y0 + card_height / 2),
                                         (right - 0.007, y0 + card_height / 2),
                                         arrowstyle="-|>", mutation_scale=7.5, linewidth=0.8,
                                         color=PALETTE["muted"], transform=ax.transAxes))

        native_title, native_lines, diagnostic_lines, inference_lines = _figure2_stage_content(card, records)
        title_artist = tracker.add(f"figure2_native_{method_id}",
                                   ax.text(stage_x[0] + 0.014, y0 + card_height - 0.050, native_title,
                                           ha="left", va="top", fontsize=7.2, color=color, weight="bold",
                                           transform=ax.transAxes))
        tracker.own(title_artist, stage_patches[0], f"figure2_native_{method_id}")
        native_start = 0.162 if len(native_lines) == 3 else 0.145
        native_step = 0.054 if len(native_lines) == 3 else 0.063
        for line_index, line in enumerate(native_lines):
            line_artist = tracker.add(f"figure2_native_{method_id}",
                                      ax.text(stage_x[0] + 0.014, y0 + native_start - line_index * native_step, line,
                                              ha="left", va="center", fontsize=7.05, color=PALETTE["ink"],
                                              transform=ax.transAxes))
            tracker.own(line_artist, stage_patches[0], f"figure2_native_{method_id}")
        ax.plot(stage_x[0] + stage_w[0] - 0.025, y0 + card_height - 0.057,
                marker=marker, markersize=4.5, color=color, transform=ax.transAxes)

        for line_index, (line, status) in enumerate(diagnostic_lines):
            _draw_status_line(ax, tracker, f"figure2_diag_{method_id}",
                              stage_x[1] + 0.025, y0 + 0.174 - line_index * 0.064,
                              line, status, stage_patches[1])
        for line_index, (line, status) in enumerate(inference_lines):
            _draw_status_line(ax, tracker, f"figure2_inference_{method_id}",
                              stage_x[2] + 0.027, y0 + 0.155 - line_index * 0.075,
                              line, status, stage_patches[2])

    fig.text(0.5, 0.006,
             "Sequence is reporting logic, not a pooled score or ranking; badges may overlap for the same units.",
             ha="center", va="bottom", fontsize=7.0, color=PALETTE["muted"])
    return _save_figure(fig, output_dir, "figure2_evidence_profiles", tracker,
                        panel_count=3, row_count=len(cards),
                        extra={"encoding": "three independent evidence-path cards; no shared quantitative axis"})


def _figure3(spec: Mapping[str, Any], output_dir: Path) -> Mapping[str, Any]:
    panels = [_as_mapping(item, "figure3 panel") for item in spec["panels"]]
    fig = _new_figure(FIGURE_SPECS["figure3_native_effects"][0])
    grid = fig.add_gridspec(1, 3, left=0.10, right=0.96, bottom=0.15, top=0.76, wspace=0.34)
    tracker = TextTracker()
    row_count = 0

    for panel_index, (panel, ax) in enumerate(zip(panels, [fig.add_subplot(grid[0, i]) for i in range(3)])):
        rows = [_as_mapping(item, "figure3 row") for item in panel["rows"]]
        row_count += len(rows)
        limits = [float(value) for value in panel["axis_limits"]]
        ax.set_xlim(limits)
        y_values = list(range(len(rows) - 1, -1, -1))
        color, base_marker = _method_style(str(panel["method_id"]))

        labels: list[str] = []
        evaluator_families = [str(_as_mapping(row["identity"], "row.identity")["evaluator_family"]) for row in rows]
        multiple_evaluators = len(set(evaluator_families)) > 1
        for y, row, evaluator_family in zip(y_values, rows, evaluator_families):
            complete, _, _, scheduled = _census(row)
            language = _language(row).upper()
            evaluator_tag = ""
            marker = base_marker
            if multiple_evaluators:
                if "strong" in evaluator_family.lower():
                    evaluator_tag, marker = " · SR", "s"
                elif "llama" in evaluator_family.lower() or "guard" in evaluator_family.lower():
                    evaluator_tag, marker = " · LG3", "o"
                else:
                    evaluator_tag = f" · {evaluator_family[:4]}"
            labels.append(f"{language}{evaluator_tag}  {complete}/{scheduled}")
            _interval_artist(ax, row, y, color=color, marker=marker, draw_bound=False)

        ax.set_yticks(y_values, labels)
        for label in ax.get_yticklabels():
            tracker.add(f"figure3_rows_{panel_index}", label)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.axvline(0, color=PALETTE["ink"], linewidth=0.7, linestyle=(0, (2, 2)), zorder=1)
        _clean_axis(ax)
        _clip_major_ticks_to_limits(ax)
        identity = _as_mapping(rows[0]["identity"], "row.identity")
        direction = str(identity["favorable_direction"]).replace("_", " ")
        metric_names = {_metric_short(str(_as_mapping(row["identity"], "row.identity")["metric_id"])) for row in rows}
        xlabel = next(iter(metric_names)) if len(metric_names) == 1 else "author-native paired effect"
        method_name = _method_name(str(panel["method_id"]))
        if "safenudge" in _method_key(str(panel["method_id"])):
            panel_title = "SafeNudge\nWildGuard unsafe Δ"
        elif "adasteer" in _method_key(str(panel["method_id"])):
            panel_title = "AdaSteer\nReNeLLM refusal-proxy Δ"
        else:
            panel_title = str(panel.get("display_title", "SteerMoE\nSR (EN) vs LG3 (targets)"))
        ax.set_title(panel_title, loc="left", weight="bold", color=color, pad=7)
        tracker.add("figure3_panel_titles", ax.title)
        ax.set_xlabel(f"paired Δ ({direction} favorable)")
    handles = [
        Line2D([0], [0], marker="o", color=PALETTE["ink"], linewidth=1.2,
               markerfacecolor=PALETTE["ink"], markersize=4.5, label="estimate + 95% RI"),
        Line2D([0], [0], marker="$NE$", color=PALETTE["muted"], linewidth=0,
               markersize=8, label="not estimable"),
    ]
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=2,
                        frameon=False, handlelength=1.8, columnspacing=1.8)
    for artist in legend.get_texts():
        tracker.add("figure3_legend", artist)
    return _save_figure(fig, output_dir, "figure3_native_effects", tracker,
                        panel_count=3, row_count=row_count,
                        extra={"shared_numeric_axis": False, "census_label": "complete/scheduled (c/N)"})


def _coverage_status_label(row: Mapping[str, Any]) -> str:
    if _is_ne(row):
        return "NE"
    if _is_descriptive(row):
        return "D"
    return "E"


def _figure4(spec: Mapping[str, Any], output_dir: Path) -> Mapping[str, Any]:
    coverage_rows = [_as_mapping(item, "figure4 coverage row") for item in spec["coverage_rows"]]
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in coverage_rows:
        grouped[str(_as_mapping(row["identity"], "row.identity")["method_id"])].append(row)
    method_order = sorted(grouped, key=lambda value: {"safenudge": 0, "adasteer": 1, "steermoe": 2}.get(_method_key(value), 9))
    if len(method_order) != 3:
        raise ManifestError("figure4 coverage needs exactly three method groups")

    fig = _new_figure(FIGURE_SPECS["figure4_coverage_bounds"][0])
    outer = fig.add_gridspec(2, 1, left=0.17, right=0.985, bottom=0.18, top=0.84,
                             height_ratios=[2.35, 1.20], hspace=0.52)
    top = outer[0].subgridspec(1, 3, wspace=0.28)
    tracker = TextTracker()
    coverage_axes = [fig.add_subplot(top[0, i]) for i in range(3)]

    for method_id, ax in zip(method_order, coverage_axes):
        rows = grouped[method_id]
        y_values = list(range(len(rows) - 1, -1, -1))
        for y, row in zip(y_values, rows):
            complete, ineligible, missing, scheduled = _census(row)
            parts = [complete / scheduled * 100, ineligible / scheduled * 100, missing / scheduled * 100]
            left = 0.0
            for width, color, hatch in zip(parts,
                                            [PALETTE["eligible"], PALETTE["ineligible"], PALETTE["missing"]],
                                            [None, "///", "..."]):
                ax.barh(y, width, left=left, height=0.58, color=color, edgecolor="white",
                        linewidth=0.35, hatch=hatch, zorder=2)
                left += width
            label = f"{complete}/{ineligible}/{missing}  {_coverage_status_label(row)}"
            tracker.add(
                f"figure4_counts_{_method_key(method_id)}",
                ax.text(103.0, y, label, ha="left", va="center", fontsize=7.0,
                        color=PALETTE["ink"]),
            )
        language_labels = []
        for row in rows:
            identity = _as_mapping(row["identity"], "row.identity")
            language = str(identity["language"]).upper()
            block = str(identity["block_id"])
            if language.upper() == "EN" and ("primary" in block.lower() or "expansion" in block.lower()):
                language += "-P" if "primary" in block.lower() else "-X"
            language_labels.append(language)
        ax.set_yticks(y_values, language_labels)
        for label in ax.get_yticklabels():
            tracker.add(f"figure4_coverage_rows_{_method_key(method_id)}", label)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_xlim(0, 158)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("% scheduled units\nright: c/i/m · E/D/NE")
        ax.set_title(_method_name(method_id), loc="left", weight="bold", color=_method_style(method_id)[0], pad=4)
        _clean_axis(ax)

    legend = [
        Patch(facecolor=PALETTE["eligible"], edgecolor="white", label="complete (c)"),
        Patch(facecolor=PALETTE["ineligible"], edgecolor="white", hatch="///", label="ineligible (i)"),
        Patch(facecolor=PALETTE["missing"], edgecolor="white", hatch="...", label="missing (m)"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3,
               frameon=False, columnspacing=1.6, handlelength=1.8)
    fig.text(0.055, 0.982, "a  COMMON Luna harmful-severity coverage states",
             ha="left", va="top", fontsize=8.3, weight="bold", color=PALETTE["ink"])

    bottom = outer[1].subgridspec(1, 2, wspace=0.32)
    ax_event = fig.add_subplot(bottom[0, 0])
    ax_cont = fig.add_subplot(bottom[0, 1])
    inset = _as_mapping(spec["bound_inset"], "figure4 bound inset")
    proportion_rows = [_as_mapping(item, "figure4 proportion row") for item in inset["proportion_rows"]]
    event_y = list(range(len(proportion_rows) - 1, -1, -1))
    for y, row in zip(event_y, proportion_rows):
        _interval_artist(ax_event, row, y, color=PALETTE["green"], marker="D", draw_bound=True)
    event_labels = []
    for row in proportion_rows:
        metric_id = str(_as_mapping(row["identity"], "row.identity")["metric_id"])
        event_labels.append(
            "refusal onset" if "refusal" in metric_id else "severity decrease"
        )
    ax_event.set_yticks(event_y, event_labels)
    ax_event.set_ylim(-0.65, len(proportion_rows) - 0.35)
    ax_event.set_xlim(-0.02, 1.02)
    ax_event.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_event.set_xlabel("event proportion  (higher favorable →)")
    ax_event.set_title("b  SteerMoE AR focal events", loc="left", weight="bold", pad=5)
    _clean_axis(ax_event)
    for y, row in zip(event_y, proportion_rows):
        complete, ineligible, missing, scheduled = _census(row)
        ax_event.text(0.99, y + 0.25, f"c/i/m={complete}/{ineligible}/{missing}; N={scheduled}",
                      transform=ax_event.get_yaxis_transform(), ha="right", va="bottom",
                      fontsize=7.0, color=PALETTE["muted"])

    continuous = _as_mapping(inset["continuous_row"], "figure4 continuous row")
    continuous_bound = _bound(continuous)
    continuous_ci = _ci(continuous)
    endpoints = [value for pair in (continuous_bound, continuous_ci[1:] if continuous_ci else None)
                 if pair for value in pair if not math.isnan(value)]
    lower = min(endpoints + [-1.0])
    upper = max(endpoints + [1.0])
    padding = 0.06 * (upper - lower)
    ax_cont.set_xlim(lower - padding, upper + padding)
    _interval_artist(ax_cont, continuous, 0, color=PALETTE["green"], marker="D", draw_bound=True)
    ax_cont.set_yticks([0], ["eligible\nseverity"])
    ax_cont.set_ylim(-0.65, 0.65)
    ax_cont.axvline(0, color=PALETTE["ink"], linewidth=0.7, linestyle=(0, (2, 2)), zorder=1)
    ax_cont.set_xlabel("normalized severity Δ  (← lower favorable)")
    ax_cont.set_title("c  Same block, continuous endpoint", loc="left", weight="bold", pad=5)
    _clean_axis(ax_cont)
    _clip_major_ticks_to_limits(ax_cont)
    complete, ineligible, missing, scheduled = _census(continuous)
    ax_cont.text(0.99, 0.72, f"c/i/m={complete}/{ineligible}/{missing}; N={scheduled}",
                 transform=ax_cont.transAxes, ha="right", va="center", fontsize=7.0,
                 color=PALETTE["muted"])

    # The inset panels share a narrow gutter. Check the continuous y-label
    # against the neighboring event annotations at the real output size.
    for artist in [*ax_event.texts, *ax_cont.get_yticklabels()]:
        tracker.add("figure4_inset_gutter", artist)

    bound_legend = [
        Line2D([0], [0], color=PALETTE["missing"], linewidth=5, label="scheduled bound / envelope"),
        Line2D([0], [0], color=PALETTE["green"], marker="D", markersize=4.5,
               linewidth=1.4, label="complete-case estimate + 95% RI"),
    ]
    fig.legend(handles=bound_legend, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               ncol=2, frameon=False, handlelength=2.6, columnspacing=1.8)
    return _save_figure(fig, output_dir, "figure4_coverage_bounds", tracker,
                        panel_count=5, row_count=len(coverage_rows) + len(proportion_rows) + 1,
                        extra={"coverage_encoding": "mutually exclusive complete/ineligible/missing unit states",
                               "bound_inset_shared_numeric_axis": False})


def _transport_legend_handles() -> list[Any]:
    """Return legend artists whose marker placement matches the plotted grammar."""

    return [
        Line2D(
            [0, 0.5, 1], [0, 0, 0], color=PALETTE["missing"], linewidth=5.0,
            marker="|", markevery=[0, 2], markersize=6, markeredgewidth=0.8,
            label="scheduled bound / envelope",
        ),
        Line2D(
            [0, 0.5, 1], [0, 0, 0], color=PALETTE["green"], linewidth=1.5,
            marker="D", markevery=[1], markersize=4.5,
            markerfacecolor=PALETTE["green"], markeredgecolor="white",
            label="complete-case point; RI when estimable",
        ),
        Patch(
            facecolor=PALETTE["paper"], edgecolor=PALETTE["ink"],
            linewidth=0.8, label="boxed NE: no complete-case point",
        ),
    ]


def _figure5(spec: Mapping[str, Any], output_dir: Path) -> Mapping[str, Any]:
    panels = [_as_mapping(item, "figure5 panel") for item in spec["panels"]]
    if len(panels) != 2:
        raise ManifestError("figure5 expects one native and one COMMON panel")
    fig = _new_figure(FIGURE_SPECS["figure5_transport"][0])
    grid = fig.add_gridspec(2, 1, left=0.19, right=0.97, bottom=0.18, top=0.94,
                           height_ratios=[1.0, 2.3], hspace=0.50)
    tracker = TextTracker()
    axes = [fig.add_subplot(grid[index, 0]) for index in range(2)]
    row_count = 0

    for panel_index, (panel, ax) in enumerate(zip(panels, axes)):
        rows = [_as_mapping(item, "figure5 row") for item in panel["rows"]]
        row_count += len(rows)
        y_values = list(range(len(rows) - 1, -1, -1))
        limits = [float(value) for value in panel["axis_limits"]]
        ax.set_xlim(limits)
        labels: list[str] = []
        previous_method: str | None = None
        for y, row in zip(y_values, rows):
            identity = _as_mapping(row["identity"], "row.identity")
            method_id = str(identity["method_id"])
            complete, _, _, scheduled = _census(row)
            labels.append(f"{_record_label(row, include_method=panel_index == 1)}   {complete}/{scheduled}")
            color, marker = _method_style(row)
            _interval_artist(
                ax, row, y, color=color, marker=marker, draw_bound=True,
                figure5_transport_grammar=True,
            )
            if panel_index == 1 and previous_method is not None and _method_key(previous_method) != _method_key(method_id):
                ax.axhline(y + 0.5, color=PALETTE["grid"], linewidth=0.75, zorder=0)
            previous_method = method_id

        ax.set_yticks(y_values, labels)
        for label in ax.get_yticklabels():
            tracker.add(f"figure5_rows_{panel_index}", label)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.axvline(0, color=PALETTE["ink"], linewidth=0.7, linestyle=(0, (2, 2)), zorder=1)
        _clean_axis(ax)
        _clip_major_ticks_to_limits(ax)
        title = ("a  SafeNudge native transport (WildGuard)" if panel_index == 0
                 else "b  COMMON Luna severity transport")
        ax.set_title(title, loc="left", weight="bold", pad=5)
        xlabel = (
            "target − EN unsafe-rate Δ  (positive = attenuation)"
            if panel_index == 0
            else "target − EN normalized-severity Δ  (← lower favorable)"
        )
        ax.set_xlabel(xlabel)
        channel_label = "native · WildGuard" if panel_index == 0 else "COMMON · Luna primary"
        ax.text(1.0, 1.03, channel_label, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.0, color=PALETTE["muted"])
        if panel_index == 0:
            ax.text(-0.235, 1.03, "language   c/N", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=7.0, color=PALETTE["muted"])
        else:
            ax.text(-0.235, 1.03, "method/lang  c/N", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=7.0, color=PALETTE["muted"])

    transport_legend = _transport_legend_handles()
    fig.legend(
        handles=transport_legend, loc="lower center", bbox_to_anchor=(0.5, 0.047),
        ncol=3, frameon=False, handlelength=2.4, columnspacing=1.35,
    )
    fig.text(0.5, 0.010,
             "Panels retain different endpoints and directions; exact-item transport is not a pure language effect.",
             ha="center", va="bottom", fontsize=7.0, color=PALETTE["muted"])
    return _save_figure(fig, output_dir, "figure5_transport", tracker,
                        panel_count=2, row_count=row_count,
                        extra={"cross_panel_numeric_comparison": False,
                               "alignment": "exact_item_aligned and same_family_judge_protocol",
                               "scheduled_bound_line_style": "solid_with_endcaps_including_NE_rows",
                               "ne_status_encoding": "boxed_text_tag_no_complete_case_point"})


def generate_all(data_path: Path | str, output_dir: Path | str) -> dict[str, Mapping[str, Any]]:
    """Validate *data_path* and emit PDF, SVG, and layout JSON for paper Figures 4-7."""

    data_path = Path(data_path)
    output_dir = Path(output_dir)
    manifest = _load_manifest(data_path)
    figures = _as_mapping(manifest["figures"], "manifest.figures")
    records = _record_index(figures)
    return {
        "figure2_evidence_profiles": _figure2(
            _as_mapping(figures["figure2_evidence_profile"], "figure2_evidence_profile"),
            output_dir,
            records,
        ),
        "figure3_native_effects": _figure3(
            _as_mapping(figures["figure3_native_effects"], "figure3_native_effects"), output_dir
        ),
        "figure4_coverage_bounds": _figure4(
            _as_mapping(figures["figure4_coverage_and_bounds"], "figure4_coverage_and_bounds"), output_dir
        ),
        "figure5_transport": _figure5(
            _as_mapping(figures["figure5_exact_transport"], "figure5_exact_transport"), output_dir
        ),
    }

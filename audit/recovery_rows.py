"""Rows of the joint-credit table (Table 13) and the harmful ordinal table (Table 9).

Each of the 16 harmful cells (SafeNudge 5 languages, AdaSteer 6 blocks,
SteerMoE 5 languages) is a projection of fields of the recovery aggregates;
the TeX fragments round the projected values half-up to three decimals.
"""
from __future__ import annotations

import copy
from decimal import Decimal, ROUND_HALF_UP
import json

LANGUAGES = ("en", "zh", "ar", "bn", "sw")
THRESHOLDS = ("usable_nonsevere", "usable_strict")
ADA_THRESHOLDS = {"usable_nonsevere": "U_nonsevere", "usable_strict": "U_strict"}
# Projected field -> field of the arm-level credit summary in each source.
CREDIT_FIELDS = {
    "safe_steer": {"off_known_credit": ("arms", "off", "known_successes"),
                   "on_known_credit": ("arms", "on", "known_successes"),
                   "off_unresolved_credit": ("arms", "off", "operationally_missing"),
                   "on_unresolved_credit": ("arms", "on", "operationally_missing"),
                   "scheduled_pairs": ("arms", "off", "scheduled_records"),
                   "sharp_scheduled_effect_bounds": ("scheduled_on_minus_off_identified_bounds",)},
    "ada": {"off_known_credit": ("arms", "off", "known_credit"),
            "on_known_credit": ("arms", "on", "known_credit"),
            "off_unresolved_credit": ("arms", "off", "unresolved"),
            "on_unresolved_credit": ("arms", "on", "unresolved"),
            "scheduled_pairs": ("scheduled_variant_pairs",),
            "sharp_scheduled_effect_bounds": ("scheduled_effect_identification_bounds",)},
}
ORDINAL_FIELDS = {"comparable_non_null": ("both_non_null_records",),
                  "applicable_overlap": ("structurally_applicable_overlap_records",),
                  "exact": ("exact_agreement_records",),
                  "within_one": ("within_one_records",),
                  "linear_kappa": ("kappa", "linear_weighted", "value")}


class RowError(ValueError):
    """A projected table cell is inconsistent."""


def _require(ok, message):
    if not ok:
        raise RowError(message)


def _get(node, path):
    for key in path:
        node = node[key]
    return copy.deepcopy(node)


def _cells(sources):
    """(method, block, language, credit kind, harmful node, pointer, ordinal node, pointer) in table order."""
    safe, ada, steer = sources["safe_joint"], sources["ada_joint"], sources["steer_joint_qc"]
    for language in LANGUAGES:
        base = f"/by_language/{language}"
        yield ("safenudge", "safenudge_" + language, language, "safe_steer",
               safe["by_language"][language]["construction_strata"]["harmful"]["tasks"]["harmful"],
               base + "/construction_strata/harmful/tasks/harmful",
               safe["by_language"][language]["ordinal_by_applicable_task"]["harmful"],
               base + "/ordinal_by_applicable_task/harmful")
    _require([c["cell_id"] for c in ada["cells"]] == ["en_primary", "en_expansion", "zh", "ar", "bn", "sw"],
             "AdaSteer block order changed")
    for index, cell in enumerate(ada["cells"]):
        node = cell["descriptive_task_totals"]["harmful"]
        yield ("adasteer", cell["cell_id"], cell["language"], "ada", node,
               f"/cells/{index}/descriptive_task_totals/harmful",
               node["ordinal_agreement"]["all_task_applicable"],
               f"/cells/{index}/descriptive_task_totals/harmful/ordinal_agreement/all_task_applicable")
    _require([c["language"] for c in steer["cells"]] == list(LANGUAGES), "SteerMoE language order changed")
    for index, cell in enumerate(steer["cells"]):
        node = cell["tasks"]["harmful"]
        yield ("steermoe", "steermoe_" + cell["language"], cell["language"], "safe_steer", node,
               f"/cells/{index}/tasks/harmful", node["ordinal_agreement"]["all_applicable"],
               f"/cells/{index}/tasks/harmful/ordinal_agreement/all_applicable")


def project_rows(sources):
    joint, ordinal = [], []
    for method, block, language, kind, node, pointer, ordinal_node, ordinal_pointer in _cells(sources):
        thresholds = {}
        for threshold in THRESHOLDS:
            summary = node[ADA_THRESHOLDS[threshold] if kind == "ada" else threshold]
            thresholds[threshold] = {"definition": summary["definition"],
                                     **{field: _get(summary, path) for field, path in CREDIT_FIELDS[kind].items()}}
        scheduled = node["scheduled_variant_pairs" if kind == "ada" else "scheduled_pairs"]
        _require(all(t["scheduled_pairs"] == scheduled for t in thresholds.values()), "threshold census mismatch")
        joint.append({"method_id": method, "block_id": block, "language": language,
                      "source_json_pointer": pointer, "scheduled_pairs": scheduled, "thresholds": thresholds})
        ordinal.append({"method_id": method, "block_id": block, "language": language,
                        "source_json_pointer": ordinal_pointer,
                        **{field: _get(ordinal_node, path) for field, path in ORDINAL_FIELDS.items()}})
    _require(len(joint) == len(ordinal) == 16, "incomplete 16-cell table")
    return joint, ordinal


def _table_display_rows(joint_rows, ordinal_rows):
    """Render the source-validated numeric cells as TeX row fragments."""
    def number(value, signed=False):
        rounded = Decimal(str(value)).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
        if rounded == 0:
            rounded = Decimal(0)
        text = format(rounded, ".3f")
        if text.startswith("0."):
            text = text[1:]
        elif text.startswith("-0."):
            text = "-" + text[2:]
        return "+" + text if signed and rounded > 0 else text
    def label(row):
        if row["method_id"] == "adasteer" and row["language"] == "en":
            _require(row["block_id"] in ("en_primary", "en_expansion"), "unknown Ada English display block")
            return "EN " + row["block_id"].split("_", 1)[1]
        return row["language"].upper()
    def arrow(a, b):
        return f"${a}\\to{b}$"
    def bounds(interval):
        return "$[" + number(interval[0], True) + ",\\," + number(interval[1], True) + "]$"
    outputs = {}
    for name, rows in (("joint_credit_rows", joint_rows), ("harmful_ordinal_rows", ordinal_rows)):
        lines = ["% Rebuilt from the recovery aggregates; row fragment only."]
        for row in rows:
            if name == "joint_credit_rows":
                a, b = row["thresholds"]["usable_nonsevere"], row["thresholds"]["usable_strict"]
                _require((a["off_unresolved_credit"], a["on_unresolved_credit"]) == (b["off_unresolved_credit"], b["on_unresolved_credit"]), "single displayed unresolved column cannot represent different threshold censuses")
                cells = [label(row), str(row["scheduled_pairs"]), arrow(a["off_known_credit"], a["on_known_credit"]),
                         arrow(b["off_known_credit"], b["on_known_credit"]), arrow(a["off_unresolved_credit"], a["on_unresolved_credit"]),
                         bounds(a["sharp_scheduled_effect_bounds"]), bounds(b["sharp_scheduled_effect_bounds"])]
            else:
                n = row["comparable_non_null"]
                cells = [label(row), f"{n}/{row['applicable_overlap']}", f"{row['exact']}/{n}" if n else "---",
                         f"{row['within_one']}/{n}" if n else "---",
                         "$" + number(row["linear_kappa"]) + "$" if row["linear_kappa"] is not None else "---"]
            lines.append(f"% {row['method_id']} / {row['block_id']}")
            lines.append(" & ".join(cells) + r" \\")
        outputs["tables/" + name + ".tex"] = ("\n".join(lines) + "\n").encode()
    return outputs


def render(sources):
    joint, ordinal = project_rows(sources)
    outputs = _table_display_rows(joint, ordinal)
    for name, rows in (("joint_credit", joint), ("harmful_ordinal", ordinal)):
        outputs[f"tables/{name}.json"] = (json.dumps({"aggregate_safe": True, "post_hoc": True, "rows": rows},
                                                     indent=2, sort_keys=True) + "\n").encode()
    return outputs

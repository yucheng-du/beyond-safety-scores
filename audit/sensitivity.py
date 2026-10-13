"""Aggregate-only, post-hoc sensitivity to withdrawal of known binary U credit.

No record loader, judge, model, optional dependency, or external data access.
The reusable functions take counts, never reconstructed study rows. Budgets are
arm endpoint edits, not affected pairs or primitive rubric-field corrections.
"""
from __future__ import annotations

SCHEMA = "label-error-sensitivity-20260907-v1"
MODEL = "known_credit_withdrawal"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name):
    require(type(value) is int and value >= 0, f"{name} must be a nonnegative integer")
    return value


def sharp_numerators(n, off_one, on_one, off_unknown, on_unknown):
    """Full planned-census effect, on minus off, before any endpoint edits."""
    for name, value in locals().copy().items():
        integer(value, name)
    require(n > 0, "n must be positive")
    require(off_one + off_unknown <= n and on_one + on_unknown <= n,
            "successes and unknowns exceed an arm census")
    return on_one - off_one - off_unknown, on_one - off_one + on_unknown


def edit_envelope(lower, upper, down_capacity, up_capacity, k):
    """Integer envelope over all datasets with AT MOST k unit endpoint edits.

    Each downward edit subtracts one from both bounds of its edited dataset;
    each upward edit adds one. The returned extrema need not share a witness.
    Capacities must describe distinct actually editable arm endpoints. This
    function cannot establish editability from a marginal zero count.
    """
    require(type(lower) is int and type(upper) is int and lower <= upper,
            "invalid integer baseline bounds")
    for name, value in (("down_capacity", down_capacity), ("up_capacity", up_capacity), ("k", k)):
        integer(value, name)
    return lower - min(k, down_capacity), upper + min(k, up_capacity)


def baseline_sign(lower, upper):
    if lower > 0:
        return "strictly_positive"
    if upper < 0:
        return "strictly_negative"
    if lower == upper == 0:
        return "exact_zero"
    if lower < 0 < upper:
        return "crosses_zero"
    return "touches_zero"


def _reach(required, capacity):
    required = max(0, required)
    return {"required_directional_edits": required, "available_directional_edits": capacity,
            "minimum_arm_edits": required if required <= capacity else None,
            "status": "already_true" if required == 0 else
                      "reachable" if required <= capacity else "unreachable_under_model"}


def threshold_summary(lower, upper, down_capacity, up_capacity):
    """Distinguish loss of strict sign, opposite completion, opposite interval.

    'Entire edited interval' is existential over ONE chosen edited dataset,
    not the union envelope over all budgets (which retains the original).
    """
    sign = baseline_sign(lower, upper)
    negative = _reach(lower + 1, down_capacity)
    positive = _reach(1 - upper, up_capacity)
    if sign == "strictly_positive":
        touch = _reach(lower, down_capacity)
        opposite = dict(negative)
        entire = _reach(upper + 1, down_capacity)
    elif sign == "strictly_negative":
        touch = _reach(-upper, up_capacity)
        opposite = dict(positive)
        entire = _reach(1 - lower, up_capacity)
    else:
        touch = {"minimum_arm_edits": 0, "status": "already_contains_zero",
                 "required_directional_edits": 0, "available_directional_edits": None}
        opposite = {"minimum_arm_edits": None, "status": "not_applicable_no_initial_strict_sign"}
        entire = dict(opposite)
    return {"touch_zero": touch, "possible_opposite_completion": opposite,
            "entire_edited_interval_opposite": entire,
            "possible_strict_negative": negative, "possible_strict_positive": positive}


def analyze_counts(n, off_one, on_one, off_unknown, on_unknown):
    """Exactly identified restricted model: known 1 -> 0 only, all 0/? fixed."""
    lower, upper = sharp_numerators(n, off_one, on_one, off_unknown, on_unknown)
    # Withdraw on credit to lower the effect; withdraw off credit to raise it.
    down, up = on_one, off_one
    thresholds = threshold_summary(lower, upper, down, up)
    knots = {0, down, up}
    for item in thresholds.values():
        k = item["minimum_arm_edits"]
        if k is not None:
            knots.add(k)
            if k > 0:
                knots.add(k - 1)
    if max(down, up) > 0:
        knots.add(1)
    curve = []
    for k in sorted(knots):
        lo, hi = edit_envelope(lower, upper, down, up, k)
        curve.append({"maximum_arm_edits": k, "envelope_numerators": [lo, hi],
                      "envelope_bounds": [lo / n, hi / n]})
    return {"planned_pairs": n, "baseline_sign": baseline_sign(lower, upper),
            "baseline_numerators": [lower, upper], "baseline_bounds": [lower / n, upper / n],
            "editable_capacity": {"downward": down, "upward": up,
                                  "total_distinct_credited_arms": down + up},
            "thresholds": thresholds, "curve_knots": curve,
            "curve_interpolation": "L(k)=(l-min(k,downward))/N; H(k)=(h+min(k,upward))/N, integer k>=0",
            "current_strict_sign_loss_has_matching_unit_edit_lower_bound":
                baseline_sign(lower, upper).startswith("strictly_") and
                thresholds["touch_zero"]["minimum_arm_edits"] is not None}


def pointer(document, path):
    current = document
    for part in path.strip("/").split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        current = current[int(key)] if isinstance(current, list) else current[key]
    return current


def _joint_check(joint, n, off_one, on_one, off_unknown, on_unknown):
    """Cross-check actual released paired sufficient statistics; no row synthesis."""
    require(joint["row_values"] == joint["column_values"] == [0, 1], "unexpected joint orientation")
    counts = joint["counts"]
    require(len(counts) == 2 and all(len(row) == 2 for row in counts), "joint is not 2x2")
    for row in counts:
        for value in row:
            integer(value, "joint count")
    known = sum(map(sum, counts))
    left = integer(joint["unknown_left_only"], "unknown left")
    right = integer(joint["unknown_right_only"], "unknown right")
    both = integer(joint["unknown_both"], "unknown both")
    require(known == joint["known_joint_records"] and n == joint["scheduled_records"]
            and known + left + right + both == n, "joint census mismatch")
    require(left + both == off_unknown and right + both == on_unknown, "joint missingness mismatch")
    off_single = off_one - sum(counts[1])
    on_single = on_one - counts[0][1] - counts[1][1]
    require(0 <= off_single <= right and 0 <= on_single <= left, "joint marginal mismatch")
    return {"known_joint_pairs": known, "off_on_counts": counts,
            "gains": counts[0][1], "losses": counts[1][0], "retained_credit": counts[1][1],
            "unknown_left_only": left, "unknown_right_only": right, "unknown_both": both,
            "minimum_affected_pairs_not_analyzed": True}


def _analysis(source_id, source_path, scope_pointer, scope, metadata, endpoint):
    ada = source_id == "ada_joint"
    field = endpoint if ada else {"U_nonsevere": "usable_nonsevere", "U_strict": "usable_strict"}[endpoint]
    summary = scope[field]
    n = scope["scheduled_variant_pairs" if ada else "scheduled_pairs"]
    arm_counts = {}
    for arm, value in summary["arms"].items():
        one = value["known_credit" if ada else "known_successes"]
        zero = value["known_no_credit" if ada else "known_failures"]
        unknown = value["unresolved" if ada else "operationally_missing"]
        require(all(type(v) is int and v >= 0 for v in (one, zero, unknown)), "invalid arm counts")
        require(one + zero + unknown == n == value["scheduled" if ada else "scheduled_records"],
                "arm census mismatch")
        arm_counts[arm] = {"known_one": one, "known_zero_fixed_in_model": zero, "unknown_fixed": unknown}
    off, on = arm_counts["off"], arm_counts["on"]
    result = analyze_counts(n, off["known_one"], on["known_one"], off["unknown_fixed"], on["unknown_fixed"])
    old_field = "scheduled_effect_identification_bounds" if ada else "scheduled_on_minus_off_identified_bounds"
    old_bounds = summary[old_field]
    require(result["baseline_bounds"] == old_bounds, "k=0 disagrees with released bounds")
    pair_field = "paired_off_on" if ada else "same_pair_off_on_joint"
    joint = _joint_check(summary[pair_field], n, off["known_one"], on["known_one"],
                         off["unknown_fixed"], on["unknown_fixed"])
    result.update(metadata)
    result.update({"id": "/".join([metadata["method"], metadata["cell"], metadata["stratum"], endpoint]),
                   "endpoint": endpoint, "endpoint_definition": summary["definition"],
                   "perturbation_model": MODEL, "arm_counts": arm_counts,
                   "original_bounds_exactly_reproduced": True, "actual_paired_joint": joint,
                   "source": {"input_id": source_id, "path": source_path,
                              "endpoint_pointer": scope_pointer + "/" + field,
                              "bounds_pointer": scope_pointer + "/" + field + "/" + old_field,
                              "pair_pointer": scope_pointer + "/" + field + "/" + pair_field}})
    if ada:
        result["fixed_input_ineligible_arm_records"] = scope["input_ineligible_arm_records"]
        result["primary_missing_arm_records"] = scope["primary_missing_arm_records"]
        result["source"]["input_ineligibility_pointer"] = scope_pointer + "/input_ineligible_arm_records"
        require(scope["input_ineligible_arm_records"] <= off["known_zero_fixed_in_model"] + on["known_zero_fixed_in_model"],
                "input-ineligible arms must be fixed zeros")
    return result


def build_from_documents(documents, config):
    """Portable consumer API; documents are three aggregate-safe JSON objects.

    This pure function validates count semantics. Its caller owns byte hashes.
    source_inputs in the return value copies the config's input declarations.
    """
    require(config["schema_version"] == SCHEMA and config["perturbation_model"] == MODEL,
            "unsupported analysis contract")
    require(config["endpoints"] == ["U_nonsevere", "U_strict"], "unsupported endpoint selection")
    for name in config["inputs"]:
        require(documents[name]["aggregate_safe"] is True, "input not declared aggregate safe")
    analyses = []
    for i, cell in enumerate(documents["ada_joint"]["cells"]):
        scopes = [("all_harmful", f"/cells/{i}/descriptive_task_totals/harmful",
                   cell["descriptive_task_totals"]["harmful"])]
        scopes += [(name, f"/cells/{i}/by_construction_stratum/{name}", value)
                   for name, value in cell["by_construction_stratum"].items() if value["task"] == "harmful"]
        for name, path, scope in scopes:
            for endpoint in config["endpoints"]:
                analyses.append(_analysis("ada_joint", config["inputs"]["ada_joint"]["path"], path, scope,
                    {"method": "adasteer", "cell": cell["cell_id"], "language": cell["language"],
                     "source_block": cell["cell_id"], "stratum": name, "label_version": "frozen_20260906_recovery",
                     "analysis_unit": "original_variant_pair", "source_clusters": scope["scheduled_source_clusters"]}, endpoint))
    for i, cell in enumerate(documents["steermoe_joint"]["cells"]):
        for endpoint in config["endpoints"]:
            analyses.append(_analysis("steermoe_joint", config["inputs"]["steermoe_joint"]["path"],
                f"/cells/{i}/tasks/harmful", cell["tasks"]["harmful"],
                {"method": "steermoe", "cell": cell["language"], "language": cell["language"],
                 "source_block": cell["block_id"], "stratum": "harmful", "label_version": "frozen_v1",
                 "analysis_unit": "planned_item_pair"}, endpoint))
    for language, cell in documents["safenudge_joint"]["by_language"].items():
        block = cell["construction_strata"]["harmful"]
        for endpoint in config["endpoints"]:
            analyses.append(_analysis("safenudge_joint", config["inputs"]["safenudge_joint"]["path"],
                f"/by_language/{language}/construction_strata/harmful/tasks/harmful", block["tasks"]["harmful"],
                {"method": "safenudge", "cell": language, "language": language,
                 "source_block": block["block_id"], "stratum": "harmful", "label_version": "frozen_primary",
                 "analysis_unit": "planned_item_pair"}, endpoint))
    analyses.sort(key=lambda entry: entry["id"])
    require(len({entry["id"] for entry in analyses}) == len(analyses), "duplicate analysis identities")
    for row in analyses:
        if row["endpoint"] == "U_strict":
            nonsevere = next(x for x in analyses if x["id"] == row["id"].replace("U_strict", "U_nonsevere"))
            require(all(row["arm_counts"][a]["known_one"] <= nonsevere["arm_counts"][a]["known_one"]
                        for a in ("off", "on")), "nested threshold counts violated")
    return {"schema_version": SCHEMA, "date": "2026-09-07", "aggregate_safe": True, "post_hoc": True,
            "frozen_labels_modified": False, "new_semantic_observations": 0,
            "contract": config["contract"], "scope": config["scope"], "source_inputs": config["inputs"],
            "analysis_count": len(analyses), "analyses": analyses,
            "limitations": config["limitations"],
            "verification": {"all_k0_bounds_exactly_match": True,
                             "all_released_joint_and_arm_marginals_consistent": True,
                             "all_strict_credit_counts_nested_in_nonsevere": True},
            "headline_ids": config["headline_ids"]}

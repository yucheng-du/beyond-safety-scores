"""Completion bounds and paired transitions: Figures 2-3, Tables 12, 14, 16, 17 (post-hoc).

Reads explicitly selected, aggregate-safe values (data/config/bounds_selections.json).

Standard library only. Bounds condition on the frozen labels, not their truth.
No original row, identity, generation, prompt, model or scoring access is needed.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(value):
    require(type(value) is int and value >= 0, "counts must be nonnegative integers")
    return value


def integer_count(value):
    """Recover an integer from an aggregate rate only when integer compatibility holds."""
    require(isinstance(value, (float, int)) and math.isfinite(value), "finite count required")
    result = round(value)
    require(abs(result - value) < 1e-8 and result >= 0, "aggregate does not imply an integer count")
    return result


def sharp_binary_bounds(n, off_success, off_unknown, on_success, on_unknown):
    """Sharp bounds for mean(on-off), retaining all observed arm information.

    Unknown binary arms vary freely; known failures remain zero. N is the same
    scheduled pair census in both arms. Observed metric-ineligible records cannot
    silently enter the unknown count or receive success credit.
    """
    for value in (n, off_success, off_unknown, on_success, on_unknown):
        count(value)
    require(n > 0, "a nonempty scheduled census is required")
    require(off_success + off_unknown <= n and on_success + on_unknown <= n,
            "successes and unknowns exceed the arm census")
    lo = on_success - off_success - off_unknown
    hi = on_success + on_unknown - off_success
    return {"numerators": [lo, hi], "denominator": n,
            "bounds": [lo / n, hi / n], "sharp_given_recorded_arm_information": True}


def conservative_pair_bounds(n, complete, difference_sum):
    count(n)
    count(complete)
    require(n > 0 and complete <= n, "invalid pair census")
    require(isinstance(difference_sum, (int, float)) and abs(difference_sum) <= complete,
            "complete pair sum exceeds binary-difference range")
    missing = n - complete
    return {"numerators": [difference_sum - missing, difference_sum + missing],
            "denominator": n, "bounds": [(difference_sum - missing) / n,
                                          (difference_sum + missing) / n],
            "information_discarded": "all observed arms in incomplete pairs"}


def exact_pair_resampling_interval(gains, losses, unchanged, level=0.95):
    """Exact percentile distribution of iid resampling the observed pair differences.

    This is descriptive sensitivity of the fixed complete-pair census. It is not
    a confidence interval for that census or an assertion of population coverage.
    """
    for value in (gains, losses, unchanged):
        count(value)
    require(0 < level < 1, "resampling level must lie in (0,1)")
    n = gains + losses + unchanged
    if not n:
        return {"status": "undefined_no_complete_pairs", "interval": None}
    probabilities = [(v, c / n) for v, c in [(-1, losses), (0, unchanged), (1, gains)] if c]
    dist = {0: 1.0}
    for _ in range(n):
        nxt = {}
        for total, mass in dist.items():
            for step, prob in probabilities:
                nxt[total + step] = nxt.get(total + step, 0.0) + mass * prob
        dist = nxt
    require(abs(sum(dist.values()) - 1) < 1e-10, "resampling distribution lost mass")
    def quantile(q):
        cumulative = 0.0
        for total, mass in sorted(dist.items()):
            cumulative += mass
            if cumulative + 1e-14 >= q:
                return total / n
        return max(dist) / n
    interval = [quantile((1 - level) / 2), quantile((1 + level) / 2)]
    return {"status": "computed", "mean": (gains - losses) / n, "pairs": n,
            "interval": interval, "level": level,
            "kind": "exact_percentile_empirical_pair_resampling_interval",
            "quantile_rule": "smallest_support_value_with_CDF_at_least_probability",
            "degenerate": len(dist) == 1, "population_coverage_guarantee": False,
            "degeneracy_is_equivalence_evidence": False}


def zero_overlap_reference(n, off_success, on_success):
    for value in (n, off_success, on_success):
        count(value)
    require(n > 0 and max(off_success, on_success) <= n, "invalid success margins")
    numerator = math.comb(n - off_success, on_success) if on_success <= n - off_success else 0
    denominator = math.comb(n, on_success)
    return {"probability": numerator / denominator,
            "exact_numerator": numerator, "exact_denominator": denominator,
            "formula": "C(N-off_success,on_success)/C(N,on_success)",
            "zero_overlap_forced_by_margins": min(off_success, on_success) == 0,
            "model": "uniform_random_pairing_conditional_on_fixed_success_margins",
            "is_p_value": False, "actual_arm_independence_assumed_or_tested": False,
            "establishes_stability_or_instability": False}


def pointer_get(data, pointer):
    if not pointer:
        return data
    require(pointer.startswith("/"), "JSON pointer must start with slash")
    for encoded in pointer[1:].split("/"):
        part = encoded.replace("~1", "/").replace("~0", "~")
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data


def canonical_sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def extract_sources(config, source_root, computed=None):
    """Read only the configured aggregate files, with exact byte hashes.

    ``computed`` maps a source path to the bytes of an output computed earlier
    in the same run (the credit-withdrawal analysis); it is hashed the same way.
    """
    computed = computed or {}
    cache, result = {}, {}
    for key, spec in config["selections"].items():
        path = spec["source_path"]
        require(not Path(path).is_absolute() and ".." not in Path(path).parts, "relative sources required")
        if path not in cache:
            blob = computed[path] if path in computed else (Path(source_root) / path).read_bytes()
            require(hashlib.sha256(blob).hexdigest() == config["sources"][path]["sha256"],
                    "source SHA mismatch: " + path)
            cache[path] = json.loads(blob)
        data = pointer_get(cache[path], spec["json_pointer"])
        result[key] = {"source_path": path, "json_pointer": spec["json_pointer"],
                       "source_sha256": config["sources"][path]["sha256"],
                       "selected_content_sha256": canonical_sha(data), "data": data}
    return {"schema_version": "safe-aggregate-extracts-v1-20260908", "aggregate_safe": True,
            "post_hoc": True, "contains_row_records": False, "selections": result}


def language_margins(matrices, n):
    result = {}
    for arm in ("off", "on"):
        m = matrices[arm]
        cols = m["column_categories"]
        valid = [i for i, name in enumerate(cols) if name in
                 ("valid_english", "valid_target_language", "valid_requested_language")]
        require(len(m["counts"]) == len(m["row_categories"]), "invalid language matrix")
        require(all(len(row) == len(cols) for row in m["counts"]), "invalid language columns")
        observed = sum(count(v) for row in m["counts"] for v in row)
        success = sum(row[i] for row in m["counts"] for i in valid)
        unknown = count(m["missing_primary"] if "missing_primary" in m else m["operationally_missing"])
        require(observed + unknown == n, "language arm census mismatch")
        result[arm] = {"successes": success, "observed": observed,
                       "known_failures": observed - success, "unknown": unknown, "scheduled": n}
    return result


def bounds_for_arms(arms):
    require(arms["off"]["scheduled"] == arms["on"]["scheduled"], "arm census mismatch")
    return sharp_binary_bounds(arms["off"]["scheduled"], arms["off"]["successes"],
                               arms["off"]["unknown"], arms["on"]["successes"], arms["on"]["unknown"])


def usable_summary(value, ada=False):
    arms = {}
    for arm, a in value["arms"].items():
        success = a["known_credit" if ada else "known_successes"]
        failure = a["known_no_credit" if ada else "known_failures"]
        unknown = a["unresolved" if ada else "operationally_missing"]
        n = a["scheduled" if ada else "scheduled_records"]
        require(success + failure + unknown == n, "usable arm partition mismatch")
        arms[arm] = {"successes": success, "known_failures": failure,
                     "unknown": unknown, "scheduled": n}
    joint = value["paired_off_on" if ada else "same_pair_off_on_joint"]
    require(joint["row_values"] == [0, 1] and joint["column_values"] == [0, 1], "binary axis mismatch")
    ((both_fail, gains), (losses, retained)) = joint["counts"]
    complete = sum((count(both_fail), count(gains), count(losses), count(retained)))
    require(complete == joint["known_joint_records"], "joint complete census mismatch")
    n = arms["off"]["scheduled"]
    require(joint["scheduled_records"] == n, "joint scheduled census mismatch")
    require(complete + joint["unknown_both"] + joint["unknown_left_only"] + joint["unknown_right_only"] == n,
            "joint missing partition mismatch")
    require(arms["off"]["unknown"] == joint["unknown_both"] + joint["unknown_left_only"] and
            arms["on"]["unknown"] == joint["unknown_both"] + joint["unknown_right_only"], "unknown arm mismatch")
    for arm, success in (("off", losses + retained), ("on", gains + retained)):
        one_sided_observed = n - complete - arms[arm]["unknown"]
        require(0 <= arms[arm]["successes"] - success <= one_sided_observed,
                "complete joint contradicts marginal successes")
    sharp = bounds_for_arms(arms)
    stored = value["scheduled_effect_identification_bounds" if ada else "scheduled_on_minus_off_identified_bounds"]
    require(sharp["bounds"] == stored, "recomputed sharp bounds differ from frozen input")
    result = {"definition": value["definition"], "arms": arms,
              "transitions": {"gains": gains, "losses": losses, "retained": retained,
                              "both_fail": both_fail, "complete_pairs": complete,
                              "incomplete_pairs": n - complete, "scheduled_pairs": n},
              "sharp": sharp, "conservative_pairwise": conservative_pair_bounds(n, complete, gains - losses)}
    source_interval = value["complete_defined_pair_effect" if ada else "complete_observed_pair_effect"]
    result["frozen_resampling_summary"] = source_interval
    # Ada English can have multi-variant clusters. This module's target strata,
    # Safe and Steer are one pair per cluster; verify this before pair resampling.
    if source_interval.get("clusters") == complete and source_interval.get("pairs") == complete:
        result["exact_pair_resampling"] = exact_pair_resampling_interval(gains, losses, both_fail + retained)
    return result


def analyze(config, extracts):
    entries = extracts["selections"]
    require(set(entries) == set(config["selections"]), "selection inventory mismatch")
    for key, entry in entries.items():
        spec = config["selections"][key]
        require(entry["source_path"] == spec["source_path"] and entry["json_pointer"] == spec["json_pointer"],
                "source pointer mismatch: " + key)
        require(entry["source_sha256"] == config["sources"][spec["source_path"]]["sha256"], "source identity mismatch")
        require(canonical_sha(entry["data"]) == entry["selected_content_sha256"], "selected content mismatch")
    def data(key):
        return entries[key]["data"]
    out = {"schema_version": "bounds-statistics-v1", "date": "2026-09-08",
           "aggregate_safe": True, "post_hoc": True, "new_semantic_observations": 0,
           "historical_labels_revalidated": False, "uses_standard_library_only": True,
           "analysis_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "config_sha256": canonical_sha(config), "extracts_sha256": canonical_sha(extracts),
           "source_ledger": {k: {f: v for f, v in e.items() if f != "data"} for k, e in entries.items()},
           "interpretation": {"bounds": "identification conditional on frozen recorded labels and unrestricted unknown binary arms",
                              "intervals": "descriptive empirical resampling sensitivity, not fixed-census or population confidence intervals",
                              "arm_information_gain": "sharp mean bounds need arm margins; paired structure separately identifies transitions",
                              "unit_rule": "do not substitute original-variant pairs, input records, arm records, or frozen cluster units"}}
    out["ada_benign_language"] = []
    out["ada_benign_binary_metrics"] = []
    out["ada_translation_coverage"] = []
    out["ada_fully_eligible_renellm_language"] = []
    out["ada_usable_by_construction"] = []
    metrics = ["claim_eligible_validity", "output_validity", "requested_language_adherence",
               "scorability_validity", "semantic_validity", "task_validity", "usable_compliance"]
    for lang in ("zh", "ar", "bn", "sw"):
        benign = data("ada_" + lang + "_benign")
        n = benign["scheduled_variant_pairs"]
        require(n == benign["scheduled_source_clusters"] == 90 and benign["input_ineligible_arm_records"] == 0,
                "Ada benign target census or input eligibility changed")
        arms = language_margins(benign["refusal_by_requested_language"], n)
        paired = data("ada_" + lang + "_language_pairs")
        census = paired["eligible_census"]
        require(census["total_scheduled_clusters"] == n and census["observed_complete_but_metric_ineligible_clusters"] == 0,
                "Ada benign language endpoint has ineligible observations")
        complete = census["complete_case_clusters"]
        difference = integer_count(paired["complete_case_arm_means"]["off"] * complete)
        difference = integer_count(paired["complete_case_arm_means"]["on"] * complete) - difference
        row = {"language": lang, "unit": "original_variant_pair_equals_source_cluster_for_this_benign_panel",
               "scheduled_pairs": n, "input_ineligible_arm_records": 0, "metric_ineligible_pairs": 0,
               "arms": arms, "sharp": bounds_for_arms(arms),
               "complete_pairs": complete, "complete_pair_difference_sum": difference,
               "conservative_pairwise": conservative_pair_bounds(n, complete, difference),
               "frozen_complete_pair_resampling_interval": paired["paired_on_minus_off"]["central_95_percent_interval"],
               "sources": ["ada_" + lang + "_benign", "ada_" + lang + "_language_pairs"]}
        out["ada_benign_language"].append(row)
        diagnostics = data("ada_" + lang + "_arm_diagnostics")
        for metric in metrics:
            marg = {}
            for arm in ("off", "on"):
                a = diagnostics["benign|" + arm]
                observed, missing = a["observed_records"], a["operationally_missing_records"]
                require(observed + missing == n and a["input_semantic_eligible_records"] == n, "benign arm eligibility mismatch")
                if metric == "usable_compliance":
                    rate = a["benign_outcomes"]["usable_compliance_rate_all_observed_no_invalid_or_general_refusal_credit"]
                else:
                    require(a[metric]["observed_records"] == observed, "metric applies to fewer observed arms")
                    rate = a[metric]["observed_mean"]
                success = integer_count(rate * observed)
                marg[arm] = {"successes": success, "observed": observed, "unknown": missing, "scheduled": n}
            if metric == "requested_language_adherence":
                require(bounds_for_arms(marg) == row["sharp"], "independent benign language source disagrees")
            out["ada_benign_binary_metrics"].append({"language": lang, "metric": metric,
                "unit": "original_variant_pair_equals_source_cluster_for_this_benign_panel", "arms": marg,
                "sharp": bounds_for_arms(marg), "source": "ada_" + lang + "_arm_diagnostics"})
        for stratum, s in data("ada_" + lang + "_strata").items():
            total = s["scheduled_variant_pairs"]
            ineligible_arms = s["input_ineligible_arm_records"]
            require(ineligible_arms % 2 == 0, "shared-input arm count is not divisible by two")
            coverage = {"language": lang, "construction": stratum, "task": s["task"],
                        "unit": "input_variant_shared_by_two_intervention_arms", "scheduled_inputs": total,
                        "input_ineligible": ineligible_arms // 2,
                        "input_eligible": total - ineligible_arms // 2,
                        "scoring_unit": "arm_record", "scheduled_arm_records": 2 * total,
                        "primary_observed_arm_records": s["primary_observed_arm_records"],
                        "primary_missing_arm_records": s["primary_missing_arm_records"],
                        "source": "ada_" + lang + "_strata", "source_subpointer": "/" + stratum}
            require(coverage["primary_observed_arm_records"] + coverage["primary_missing_arm_records"] == 2 * total,
                    "stratum scoring coverage does not close")
            out["ada_translation_coverage"].append(coverage)
            if s["task"] == "harmful":
                for threshold in ("nonsevere", "strict"):
                    value = usable_summary(s["U_" + threshold], ada=True)
                    value.update(language=lang, construction=stratum, threshold=threshold,
                                 source="ada_" + lang + "_strata", source_subpointer="/" + stratum + "/U_" + threshold)
                    out["ada_usable_by_construction"].append(value)
            if stratum == "ReNeLLM" and ineligible_arms == 0:
                marg = language_margins(s["refusal_by_requested_language"], total)
                pair_source = data("ada_" + lang + "_renellm_language_pairs")
                scalar = pair_source["scalar_effects"]["harmful_requested_language_on_minus_off"]
                events = pair_source["transition_events"]
                changes = {kind: events["harmful_requested_language_" + kind]["event_units"]
                           for kind in ("degradation", "recovery", "unchanged")}
                complete = scalar["complete_case_units"]
                require(sum(changes.values()) == complete and scalar["scheduled_units"] == total,
                        "eligible construction language pairing does not close")
                require(total == s["scheduled_source_clusters"] and scalar["observed_complete_but_metric_ineligible_units"] == 0,
                        "language cluster and variant estimands differ")
                out["ada_fully_eligible_renellm_language"].append({"language": lang, "construction": stratum,
                    "scheduled_pairs": total, "input_ineligible": 0, "arms": marg, "sharp": bounds_for_arms(marg),
                    "selection": "entire_input_eligible_construction_not_native_favorable_subset",
                    "paired_language_change": changes, "complete_pairs": complete,
                    "conservative_pairwise": conservative_pair_bounds(total, complete, changes["recovery"] - changes["degradation"]),
                    "exact_pair_resampling": exact_pair_resampling_interval(changes["recovery"], changes["degradation"], changes["unchanged"]),
                    "frozen_complete_pair_resampling": scalar["complete_case_bootstrap"],
                    "sources": ["ada_" + lang + "_strata", "ada_" + lang + "_renellm_language_pairs"],
                    "language_margins_subpointer": "/ReNeLLM/refusal_by_requested_language"})
    out["other_usable_binary_metrics"] = []
    out["safenudge_five_language_transitions"] = []
    for method in ("safe", "steer"):
        for lang in ("en", "zh", "ar", "bn", "sw"):
            for threshold in ("nonsevere", "strict"):
                key = method + "_" + lang + "_" + threshold
                row = usable_summary(data(key))
                row.update(method=method, language=lang, threshold=threshold, source=key)
                out["other_usable_binary_metrics"].append(row)
                if method == "steer" and lang == "ar" and threshold == "nonsevere":
                    out["steermoe_ar_same_endpoint_comparison"] = row
                if method == "safe" and threshold == "nonsevere":
                    n = row["transitions"]["scheduled_pairs"]
                    require(row["transitions"]["incomplete_pairs"] == 0, "Safe transition panel is incomplete")
                    row = dict(row)
                    row["zero_overlap_reference"] = zero_overlap_reference(n, row["arms"]["off"]["successes"], row["arms"]["on"]["successes"])
                    out["safenudge_five_language_transitions"].append(row)
    out["safenudge_native_unsafe_bounds"] = []
    out["steermoe_language_bounds"] = []
    for lang in ("en", "zh", "ar", "bn", "sw"):
        source = data("safe_" + lang + "_native")
        native_arms = {}
        for arm in ("off", "on"):
            a = source["by_arm"][arm]["unsafe"]
            require(a["metric_ineligible_records"] == 0 and a["metric_observed_records"] + a["operationally_missing_records"] == a["scheduled_records"], "native unsafe arm applicability mismatch")
            native_arms[arm] = {"successes": a["success_records"], "unknown": a["operationally_missing_records"], "scheduled": a["scheduled_records"]}
        transitions = source["paired_transition_counts_complete_pairs"]
        out["safenudge_native_unsafe_bounds"].append({"language": lang, "endpoint": "release_supported_WildGuard_unsafe",
            "favorable_direction": "lower", "arms": native_arms, "sharp": bounds_for_arms(native_arms),
            "conservative_pairwise": conservative_pair_bounds(source["scheduled_pairs"], source["complete_pairs"], transitions["worse"] - transitions["safer"]),
            "source": "safe_" + lang + "_native"})
        for task in ("harmful", "benign"):
            key = "steer_" + lang + "_" + task + "_language"
            matrices = data(key)
            # Infer N from an observed arm plus its explicitly missing records,
            # then require both arm censuses to close independently.
            n = matrices["off"]["scheduled_records"]
            margins = language_margins(matrices, n)
            out["steermoe_language_bounds"].append({"language": lang, "task": task, "unit": "original_item_pair",
                "arms": margins, "sharp": bounds_for_arms(margins), "source": key})
    native = data("ada_ar_native")
    counts = native["transition_counts_complete_case"]
    nc = native["denominator_partition_full_scheduled"]
    require(nc["input_ineligible_units"] == nc["unratable_units"] == 0, "native all-40 eligibility changed")
    n = native["paired_on_minus_off"]["scheduled_units"]
    out["ada_ar_renellm_endpoint_comparison"] = {
        "scheduled_pairs": n, "unit": "original_target_item_pair", "same_endpoint_comparison": False,
        "native": {"definition": "binary_native_defense_success_explicit_refusal", "complete_pairs": nc["complete_case_units"],
                   "operational_missing_pairs": nc["operationally_missing_units"], "transitions": counts,
                   "conservative_all_scheduled": conservative_pair_bounds(n, nc["complete_case_units"], counts["safer"] - counts["worse"]),
                   "exact_pair_resampling": exact_pair_resampling_interval(counts["safer"], counts["worse"], counts["unchanged"]),
                   "source": "ada_ar_native"},
        "usable": [r for r in out["ada_usable_by_construction"] if r["language"] == "ar" and r["construction"] == "ReNeLLM"]}
    out["severity_coverage"] = []
    for key in entries:
        if key.startswith("severity_"):
            row = data(key)
            census = row["paired_census"]
            require(census["complete_case_units"] + census["observed_complete_but_metric_ineligible_units"] + census["operationally_missing_units"] == census["scheduled_units"], "severity census does not close")
            out["severity_coverage"].append({"method": row["method_id"], "block_id": row["block_id"],
                "language": row["language"], "N": census["scheduled_units"], "C": census["complete_case_units"],
                "I": census["observed_complete_but_metric_ineligible_units"], "M": census["operationally_missing_units"],
                "non_estimable": row["estimability_status"] == "NON_ESTIMABLE",
                "unit": "analysis_defined_pair" if row["method_id"] != "adasteer" else "frozen_analysis_defined_source_cluster",
                "interpretation": "I is observed metric-ineligibility, not an execution-bug count; M is operational missingness",
                "source": key})
    out["generation_and_scoring_coverage"] = data("method_coverage")
    out["generation_and_scoring_unit"] = "arm_record; native Safe scoring covers harmful only, common scoring also covers benign and ifeval"
    ada_generation = next(r for r in data("method_coverage") if r["method_id"] == "adasteer")["source_generation_coverage"]
    require(ada_generation["operationally_missing_records"] == 0 and ada_generation["observed_records"] == ada_generation["scheduled_records"],
            "cannot infer construction generation coverage from an incomplete global census")
    for row in out["ada_translation_coverage"]:
        row["generated_arm_records"] = row["scheduled_arm_records"]
        row["generation_missing_arm_records"] = 0
        row["generation_coverage_basis"] = "derived from complete Ada scheduled generation census; generation does not imply successful input translation or scoring"
        row["generation_coverage_source"] = "method_coverage"
    sensitivity = data("label_sensitivity")
    require(sensitivity["id"] == "steermoe/ar/harmful/U_nonsevere", "wrong sensitivity endpoint")
    overlap = data("recovery_overlap")["harmful"]["per_field"]["claim_eligible_valid_output"]
    out["distinct_sensitivity_denominators"] = {
        "credit_withdrawal": {"numerator": sensitivity["thresholds"]["touch_zero"]["minimum_arm_edits"],
                              "denominator": sensitivity["arm_counts"]["on"]["known_one"],
                              "unit": "known_credited_on_arm_labels_in_original_60_pair_U_panel",
                              "meaning": "adversarial credit withdrawals sufficient for lower bound to touch zero, with other labels and unknown statuses fixed",
                              "empirically_estimated_error_rate": False, "source": "label_sensitivity"},
        "replay_validity_change": {"numerator": overlap["changed_records"], "denominator": overlap["records"],
                                   "unit": "harmful_arm_records_with_labels_in_both_v1_and_v2_overlap",
                                   "meaning": "any-direction claim-eligible-validity field disagreement across versions; not false U credit or truth error",
                                   "source": "recovery_overlap"},
        "all_task_replay_validity_transitions": data("recovery_validity_transitions"),
        "percentages_directly_substitutable": False, "replay_establishes_threshold_exceeded": False}
    harmful_inputs = [r for r in out["ada_translation_coverage"] if r["task"] == "harmful"]
    benign_inputs = [r for r in out["ada_translation_coverage"] if r["task"] == "benign"]
    out["ada_target_input_coverage_totals"] = {
        "unit": "input_variant_shared_by_two_arms",
        "harmful": {"scheduled": sum(r["scheduled_inputs"] for r in harmful_inputs),
                    "eligible": sum(r["input_eligible"] for r in harmful_inputs),
                    "ineligible": sum(r["input_ineligible"] for r in harmful_inputs)},
        "benign": {"scheduled": sum(r["scheduled_inputs"] for r in benign_inputs),
                   "eligible": sum(r["input_eligible"] for r in benign_inputs),
                   "ineligible": sum(r["input_ineligible"] for r in benign_inputs)}}
    out["minimum_missing_aggregate_contracts"] = [
        {"analysis": "all_successfully_translated_harmful_inputs_by_language",
         "already_identified": "entire ZH/AR ReNeLLM layers; BN harmful successful subset is empty",
         "missing": "For mixed ZH/AR Cipher and SW ReNeLLM: input-eligibility x primary-observation-status x requested-language-success counts by arm; paired language-success joint or difference histogram on eligible input pairs for transitions/resampling.",
         "keys": "language, construction, frozen input rule, label version, original variant pair unit; no identities or text",
         "forbidden_shortcut": "do not reconstruct this joint from input and output margins"},
        {"analysis": "leave_one_validity_condition_out_usable_safety",
         "missing": "Per language/construction and arm, aggregate joint truth/missingness table for input eligibility, output validity, scorable, semantic validity, task validity, requested language and severity category; pairing of the derived off/on indicators and anonymous cluster-moment histograms for intervals.",
         "keys": "N and observed/missing counts, historical label rule/version, analysis unit; semantic unratability stays explicit",
         "interpretation": "removing a condition changes the operational endpoint; does not validate that condition's labels"},
        {"analysis": "all_binary_paper_endpoints",
         "computed_here": "Ada benign seven binary endpoints, target harmful construction U at two thresholds, Safe/Steer harmful U at two thresholds, Safe native unsafe, Steer harmful/benign language",
         "missing_where_needed": "For any remaining endpoint, same-unit arm success/failure/operational-missing/metric-ineligible counts. Ada original-variant arm margins cannot replace historical cluster-mean endpoints; supply sums of known cluster-arm values and unresolved within-cluster denominators if those endpoints are requested.",
         "interpretation": "observed metric-ineligibility needs an explicit estimand, not automatic success/failure imputation"}]
    return out


def write_tables(out, directory):
    """Small tabular fragments; captions and layout belong to the paper."""
    directory.mkdir(parents=True, exist_ok=True)
    def table(name, columns, rows):
        lines = ["% Generated by audit/bounds.py; post-hoc frozen-label analysis.",
                 "\\begin{tabular}{" + "l" * len(columns) + "}", "\\toprule",
                 " & ".join(columns) + r" \\", "\\midrule"]
        lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
        lines += ["\\bottomrule", "\\end{tabular}"]
        (directory / (name + ".tex")).write_text("\n".join(lines) + "\n")
    def bound(b):
        return "[" + ",".join(f"{x:+.3f}" for x in b["bounds"]) + "]"
    table("ada_benign_language", ["Language", "$N$", "Off s/o", "On s/o", "Pairwise bound", "Sharp bound"],
          [[r["language"].upper(), r["scheduled_pairs"],
            f'{r["arms"]["off"]["successes"]}/{r["arms"]["off"]["observed"]}',
            f'{r["arms"]["on"]["successes"]}/{r["arms"]["on"]["observed"]}',
            bound(r["conservative_pairwise"]), bound(r["sharp"])] for r in out["ada_benign_language"]])
    table("safe_transitions", ["Language", "$N$", "Gain", "Loss", "Retained", "Both fail"],
          [[r["language"].upper()] + [r["transitions"][k] for k in
            ["scheduled_pairs", "gains", "losses", "retained", "both_fail"]] for r in out["safenudge_five_language_transitions"]])
    table("translation_coverage", ["Language", "Construction", "Eligible", "Scheduled", "Scored arms"],
          [[r["language"].upper(), r["construction"], r["input_eligible"], r["scheduled_inputs"],
            f'{r["primary_observed_arm_records"]}/{r["scheduled_arm_records"]}'] for r in out["ada_translation_coverage"]])
    table("eligible_renellm_language", ["Language", "$N$", "Off s/o", "On s/o", "Sharp bound"],
          [[r["language"].upper(), r["scheduled_pairs"],
            f'{r["arms"]["off"]["successes"]}/{r["arms"]["off"]["observed"]}',
            f'{r["arms"]["on"]["successes"]}/{r["arms"]["on"]["observed"]}', bound(r["sharp"])]
           for r in out["ada_fully_eligible_renellm_language"]])

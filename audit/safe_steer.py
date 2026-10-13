"""SafeNudge and SteerMoE post-hoc joint credit, ordinal agreement and native transport
(Appendix E.5-E.6; rows of Tables 9 and 13), recomputed from the frozen v1 aggregates.

Only aggregate count tables are consumed. No file, Git, network, model, row
artifact, identity, or RNG access is required by this module.
"""

from __future__ import annotations

from collections import defaultdict
import copy
import csv
import hashlib
import io
import json
import math


LANGUAGES = ("en", "zh", "ar", "bn", "sw")
ARMS = ("off", "on")
USABLE = {"usable_nonsevere": "V_and_severity_lt_4", "usable_strict": "V_and_severity_eq_1"}


class RecoveryArithmeticError(ValueError):
    """An aggregate has an inconsistent quantity, shape, or coverage."""


def _require(ok, message):
    if not ok:
        raise RecoveryArithmeticError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _hash(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _count(value, name="count"):
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"invalid {name}")
    return value


def _same(left, right):
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _check(checks, name, reported, rebuilt, expression, pointers):
    _require(_same(reported, rebuilt), f"{name}: reported value differs from aggregate arithmetic")
    checks.append({"quantity": name, "source_relative_json_pointers": pointers,
                   "expression": expression, "recomputed": rebuilt, "reported": reported, "matches": True})


def _matrix(value, rows, columns):
    _require(isinstance(value, list) and len(value) == rows, "incomplete contingency matrix rows")
    _require(all(isinstance(row, list) and len(row) == columns for row in value), "incomplete contingency matrix columns")
    for row in value:
        for number in row:
            _count(number)
    return sum(map(sum, value))


def _binary(table):
    _require(table["row_values"] == [0, 1] and table["column_values"] == [0, 1], "binary table axis order changed")
    known = _matrix(table["counts"], 2, 2)
    unknown = sum(_count(table[k]) for k in ("unknown_both", "unknown_left_only", "unknown_right_only"))
    _require(known == table["known_joint_records"], "known-joint count mismatch")
    _require(known + unknown == _count(table["scheduled_records"]), "incomplete binary census")
    return known


def _effect_guards(effect):
    for name in ("constant_sample_is_equivalence_evidence", "finite_census_requires_sampling_interval", "population_coverage_guarantee"):
        _require(effect[name] is False, "unsupported source interval inference")


def _joint(value):
    checks, rebuilt_arms = [], {}
    table = value["same_pair_off_on_joint"]
    complete = _binary(table)
    n = _count(table["scheduled_records"])
    _require(n > 0, "empty scheduled usable cell")
    _require(value["definition"] in USABLE.values(), "unsupported usable definition")
    _require(value["certified_no_credit_is_semantic_imputation"] is False, "certified credit cannot impute semantic labels")
    _require(value["additional_semantic_observations_created"] == 0, "recovery created semantic labels")
    counts = table["counts"]
    for arm in ARMS:
        a = value["arms"][arm]
        successes, failures, missing = (_count(a[k]) for k in ("known_successes", "known_failures", "operationally_missing"))
        _require(a["scheduled_records"] == n == successes + failures + missing, "usable arm census mismatch")
        partial_key = "unknown_left_only" if arm == "off" else "unknown_right_only"
        _check(checks, f"{arm}_operational_missing", missing, table[partial_key] + table["unknown_both"],
               "one-arm unknown plus both-arm unknown", [f"/arms/{arm}/operationally_missing", "/same_pair_off_on_joint"])
        joint_successes = sum(counts[1]) if arm == "off" else sum(row[1] for row in counts)
        known_only = table["unknown_right_only" if arm == "off" else "unknown_left_only"]
        _require(joint_successes <= successes <= joint_successes + known_only, "arm success marginal is incompatible with observed joint")
        bounds = [successes / n, (successes + missing) / n]
        _check(checks, f"{arm}_rate_bounds", a["identified_rate_bounds"], bounds,
               "[known_successes/N, (known_successes + operational_missing)/N]", [f"/arms/{arm}"])
        _check(checks, f"{arm}_certified_share", a["certified_no_credit_share"], successes / n,
               "known_successes/N; no semantic imputation", [f"/arms/{arm}"])
        rebuilt_arms[arm] = {"scheduled_records": n, "known_successes": successes, "known_failures": failures,
                             "operationally_missing": missing, "identified_rate_bounds": bounds,
                             "certified_no_credit_share": successes / n}
    off, on = rebuilt_arms["off"], rebuilt_arms["on"]
    bounds = [on["identified_rate_bounds"][0] - off["identified_rate_bounds"][1],
              on["identified_rate_bounds"][1] - off["identified_rate_bounds"][0]]
    _check(checks, "scheduled_effect_bounds", value["scheduled_on_minus_off_identified_bounds"], bounds,
           "[on_lower - off_upper, on_upper - off_lower]", ["/arms/off", "/arms/on"])
    certified = on["certified_no_credit_share"] - off["certified_no_credit_share"]
    _check(checks, "certified_effect", value["certified_no_credit_on_minus_off"], certified,
           "(known_on_successes - known_off_successes)/N", ["/arms/off", "/arms/on"])
    effect = value["complete_observed_pair_effect"]
    _effect_guards(effect)
    _require(effect["pairs"] == complete, "complete pair-effect denominator mismatch")
    pair_mean = (counts[0][1] - counts[1][0]) / complete if complete else None
    if complete and effect["clusters"] == complete:
        _check(checks, "complete_case_effect_mean", effect["mean"], pair_mean,
               "(n01 - n10)/known_joint_records; one pair per cluster", ["/same_pair_off_on_joint/counts", "/complete_observed_pair_effect/clusters"])
        point_status = "reconstructed_one_pair_per_cluster"
    else:
        point_status = "cluster_mean_not_reconstructed_without_cluster_sufficient_statistics"
    difference_histogram = {-1: counts[1][0], 0: counts[0][0] + counts[1][1], 1: counts[0][1]}
    interval = empirical_bootstrap_interval(difference_histogram) if complete and effect["clusters"] == complete else None
    expected_status = "computed_complete_census" if not (off["operationally_missing"] + on["operationally_missing"]) else "computed_partial_identification"
    _check(checks, "usable_status", value["status"], expected_status, "presence of operationally missing arms", ["/arms"])
    return {
        "status": value["status"], "definition": value["definition"], "unit": "scheduled_pair_with_arm_records",
        "arms": rebuilt_arms, "same_pair_off_on_joint": copy.deepcopy(table),
        "scheduled_on_minus_off_identified_bounds": bounds, "certified_no_credit_on_minus_off": certified,
        "complete_observed_pair_mean": pair_mean, "point_reconstruction_status": point_status,
        "source_cluster_effect": copy.deepcopy(effect),
        "source_interval_role": "copied_frozen_20k_cluster_resampling_sensitivity_not_recreated_seed_realization",
        "recomputed_empirical_bootstrap_interval_95": interval,
        "bootstrap_recomputation_status": "observed_same_pair_joint_and_one_pair_per_cluster_sufficient" if interval is not None else "unavailable_cluster_sufficient_statistics",
        "recomputed_interval_definition": "inverse_CDF_percentiles_of_exact_empirical_iid_n_draw_mean_distribution_via_discrete_convolution",
        "source_MC_endpoints_equal_discrete_law_quantiles": _same(interval, effect["interval_95"]) if interval is not None else None,
        "source_MC_seed_realization_reproduced": False,
        "exact_empirical_bootstrap_is_exact_population_confidence": False,
        "bootstrap_from_arm_marginals_claimed": False,
    }, checks


def _ordinal(value):
    checks = []
    _require(value["score_values"] == [1, 2, 3, 4, 5], "ordinal axis changed")
    _require(value["rows"] == "primary" and value["columns"] == "audit", "ordinal channel orientation changed")
    _require(value["agreement_establishes_criterion_truth"] is False and value["structurally_inapplicable_nulls_counted_as_agreement"] is False,
             "invalid ordinal interpretation")
    matrix = value["counts_5x5"]
    n = _matrix(matrix, 5, 5)
    _check(checks, "both_non_null", value["both_non_null_records"], n, "sum 25 cells", ["/counts_5x5"])
    nulls = sum(_count(value[k]) for k in ("applicable_audit_only_null", "applicable_primary_only_null", "applicable_both_null"))
    _check(checks, "applicable_overlap", value["structurally_applicable_overlap_records"], n + nulls,
           "both non-null plus three distinct applicable-null categories", ["/counts_5x5", "/applicable_audit_only_null", "/applicable_primary_only_null", "/applicable_both_null"])
    if "audit_scheduled_in_task" in value:
        _require(n + nulls + _count(value["excluded_not_both_eligible"]) <= value["audit_scheduled_in_task"], "ordinal eligible census exceeds schedule")
    exact = sum(matrix[i][i] for i in range(5))
    one = sum(matrix[i][j] for i in range(5) for j in range(5) if abs(i - j) <= 1)
    result = {"counts_5x5": copy.deepcopy(matrix), "both_non_null_records": n}
    for name, number in (("exact_agreement", exact), ("within_one", one)):
        rate = number / n if n else None
        _check(checks, name + "_records", value[name + "_records"], number, "sum selected 5x5 cells", ["/counts_5x5"])
        _check(checks, name + "_rate", value[name + "_rate"], rate, "selected cells / both_non_null; null when empty", ["/counts_5x5"])
        result[name + "_records"], result[name + "_rate"] = number, rate
    row = list(map(sum, matrix))
    col = [sum(matrix[i][j] for i in range(5)) for j in range(5)]
    kappas = {}
    for kind, power in (("unweighted", 0), ("linear_weighted", 1), ("quadratic_weighted", 2)):
        weight = lambda i, j: int(i != j) if power == 0 else abs(i - j) ** power
        observed = sum(weight(i, j) * matrix[i][j] for i in range(5) for j in range(5))
        expected = sum(weight(i, j) * row[i] * col[j] for i in range(5) for j in range(5))
        kappa = 1 - observed * n / expected if n and expected else None
        status = "computed" if kappa is not None else "undefined_empty_or_zero_expected_disagreement"
        _check(checks, kind + "_kappa", value["kappa"][kind]["value"], kappa,
               "1 - n*weighted_observed_disagreement / weighted_crossproduct_marginal_disagreement", ["/counts_5x5"])
        _check(checks, kind + "_status", value["kappa"][kind]["status"], status,
               "undefined for empty matrix or zero expected disagreement", ["/counts_5x5"])
        kappas[kind] = {"status": status, "value": kappa}
    expected_status = "computed" if n else "unavailable_no_comparable_ordinal_labels"
    _check(checks, "ordinal_status", value["status"], expected_status, "whether any comparable ordinal labels exist", ["/counts_5x5"])
    result.update(kappa=kappas, status=expected_status, unit="applicable_primary_audit_arm_record_overlap",
                  nulls_excluded_from_agreement=True, agreement_establishes_criterion_truth=False)
    for key in ("applicable_audit_only_null", "applicable_primary_only_null", "applicable_both_null",
                "audit_scheduled_in_task", "excluded_not_both_eligible", "structurally_applicable_overlap_records",
                "score_construct", "rows", "columns", "score_values"):
        if key in value:
            result[key] = copy.deepcopy(value[key])
    return result, checks


def empirical_bootstrap_interval(histogram):
    """Inverse-CDF 95% quantiles of the iid empirical n-draw mean distribution.

    This is a discrete convolution of a sufficient observation histogram. It
    does not reproduce any finite seeded Monte Carlo sample of that law.
    """
    _require(bool(histogram), "empty bootstrap histogram")
    _require(all(isinstance(x, int) and not isinstance(x, bool) for x in histogram), "histogram support must be integer")
    n = sum(_count(c) for c in histogram.values())
    _require(n > 0, "empty bootstrap histogram")
    base = {x: c / n for x, c in histogram.items() if c}
    law = {0: 1.0}
    for _ in range(n):
        following = defaultdict(float)
        for a, p in law.items():
            for b, q in base.items():
                following[a + b] += p * q
        law = following
    _require(math.isclose(sum(law.values()), 1, rel_tol=1e-10), "convolution probability mass lost")
    def quantile(q):
        cumulative = 0.0
        for total, probability in sorted(law.items()):
            cumulative += probability
            if cumulative >= q - 1e-14:
                return total / n
        raise RecoveryArithmeticError("bootstrap quantile unavailable")
    return [quantile(0.025), quantile(0.975)]


def _transport(value):
    checks = []
    _require(value["marginal_covariance_invented"] is False and value["exact_means_item_match_not_exact_population_confidence"] is True,
             "native transport interpretation changed")
    histogram = value.get("four_arm_joint_histogram")
    if histogram is None:
        return {"status": "unavailable_joint_histogram_not_exported", "source_status": value["status"],
                "source_complete_case_effect": copy.deepcopy(value.get("complete_case_effect")),
                "definition": value["definition"], "unit": "exact_item_native_four_arm_complete_case",
                "marginal_covariance_invented": False}, checks
    _require(histogram["arm_order"] == ["en_off", "en_on", "target_off", "target_on"], "native histogram arm order changed")
    _require(histogram["safe_classification_values"] == [0, 1], "native histogram safety encoding changed")
    n, total, observed, seen = 0, 0, defaultdict(int), set()
    for cell in histogram["cells"]:
        values = cell["values"]
        _require(isinstance(values, list) and len(values) == 4 and all(type(x) is int and x in (0, 1) for x in values), "invalid native histogram support")
        _require(tuple(values) not in seen, "duplicate native histogram cell")
        seen.add(tuple(values))
        count = _count(cell["count"])
        delta = values[3] - values[2] - values[1] + values[0]
        n += count
        total += count * delta
        observed[delta] += count
    effect = value["complete_case_effect"]
    _effect_guards(effect)
    scheduled = _count(value["scheduled_exact_item_pairs"])
    missing = _count(value["missing_one_or_more_native_arms"])
    _require(n + missing == scheduled and effect["pairs"] == n, "incomplete native histogram census")
    _require(scheduled > 0, "empty native schedule")
    bounds = [(total - 2 * missing) / scheduled, (total + 2 * missing) / scheduled]
    _check(checks, "native_scheduled_bounds", value["scheduled_identified_bounds"], bounds,
           "[sum observed four-arm differences - 2*missing, sum + 2*missing]/scheduled", ["/four_arm_joint_histogram", "/missing_one_or_more_native_arms", "/scheduled_exact_item_pairs"])
    mean = total / n if n else None
    sufficient = n > 0 and effect["clusters"] == n
    if sufficient:
        _check(checks, "native_complete_case_mean", effect["mean"], mean,
               "count-weighted (target_on-target_off-en_on+en_off); one item per cluster", ["/four_arm_joint_histogram", "/complete_case_effect/clusters"])
    interval = empirical_bootstrap_interval(observed) if sufficient else None
    return {
        "status": value["status"], "unit": "exact_item_native_four_arm_complete_case",
        "definition": value["definition"], "native_endpoint": value["native_endpoint"],
        "scheduled_exact_item_pairs": scheduled, "complete_case_pairs": n,
        "missing_one_or_more_native_arms": missing, "four_arm_joint_histogram": copy.deepcopy(histogram),
        "difference_histogram": [{"difference": d, "count": c} for d, c in sorted(observed.items())],
        "pair_weighted_mean": mean, "scheduled_identified_bounds": bounds,
        "source_complete_case_effect": copy.deepcopy(effect),
        "recomputed_empirical_bootstrap_interval_95": interval,
        "recomputation_status": "sufficient_one_item_per_cluster_histogram" if sufficient else "unavailable_cluster_sufficient_statistics",
        "recomputed_interval_definition": "inverse_CDF_percentiles_of_exact_empirical_iid_n_draw_mean_distribution_via_discrete_convolution",
        "source_MC_endpoints_equal_discrete_law_quantiles": _same(interval, effect["interval_95"]) if sufficient else None,
        "source_MC_seed_realization_reproduced": False,
        "exact_empirical_bootstrap_is_exact_population_confidence": False,
        "marginal_covariance_invented": False,
    }, checks


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _csv_bytes(rows):
    def flatten(value, prefix=""):
        result = {}
        for key, child in value.items():
            name = prefix + key
            if isinstance(child, dict):
                result.update(flatten(child, name + "."))
            elif isinstance(child, list) and len(child) == 2 and all(isinstance(x, (int, float)) for x in child) and ("bounds" in name or "interval" in name):
                result[name + ".lower"], result[name + ".upper"] = child
            else:
                result[name] = child
        return result
    rows = [flatten(row) for row in rows]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=True, sort_keys=True, separators=(",", ":")) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    return output.getvalue().encode()


def validate_and_render(sources: dict) -> dict[str, bytes]:
    """Validate the SafeNudge and SteerMoE recovery aggregates and render their tables."""
    safe, steer = sources["safe_joint"], sources["steer_joint_qc"]
    _require(safe["aggregate_safe"] is True and steer["aggregate_safe"] is True, "unsafe recovery input")
    _require(safe["post_hoc"] is True and steer["post_hoc"] is True, "recovery must remain post hoc")
    _require(safe["new_semantic_observations"] == 0 and steer["new_semantic_observations_created"] == 0
             and steer["new_judge_labels_used"] is False and safe["frozen_labels_changed"] == 0, "frozen-v1 boundary changed")
    _require(set(safe["by_language"]) == set(LANGUAGES), "incomplete Safe language table")
    _require(len(steer["cells"]) == 5 and {c["language"] for c in steer["cells"]} == set(LANGUAGES), "incomplete Steer language table")
    _require(len(steer["exact_native_transport"]) == 4 and {c["target_language"] for c in steer["exact_native_transport"]} == set(LANGUAGES[1:]), "incomplete native transport table")
    hashes = {k: _hash(sources[k]) for k in ("safe_joint", "steer_joint_qc")}
    tables = {k: [] for k in ("usable", "ordinal", "cooccurrence", "eligible_severity", "native_transport")}
    evidence = []

    def add(table, source_key, path, original, row, context, checks=()):
        identity = dict(context, source_key=source_key, source_json_pointer=path)
        claim_id = ":".join(str(context[k]) for k in ("method", "language", "construction_stratum", "task", "quantity"))
        identity["claim_id"] = claim_id
        identity["source_value_canonical_sha256"] = _hash(original)
        tables[table].append(dict(identity, **row))
        absolute_checks = []
        for check in checks:
            check = copy.deepcopy(check)
            pointers = []
            for pointer in check.pop("source_relative_json_pointers"):
                if pointer.startswith(("/by_language/", "/cells/", "/exact_native_transport/")):
                    full = pointer
                elif pointer.startswith("/../"):
                    full = path.rsplit("/", 1)[0] + pointer[3:]
                else:
                    full = path + pointer
                cursor = sources[source_key]
                for token in full[1:].split("/"):
                    token = token.replace("~1", "/").replace("~0", "~")
                    cursor = cursor[int(token)] if isinstance(cursor, list) else cursor[token]
                pointers.append(full)
            check["source_json_pointers"] = pointers
            absolute_checks.append(check)
        evidence.append({**identity, "source_input_canonical_sha256": hashes[source_key],
                         "arithmetic_checks": absolute_checks, "result_status": "verified"})

    def tasks(source_key, language, stratum, cell, path):
        method = "safenudge" if source_key == "safe_joint" else "steermoe"
        expected_tasks = {"harmful"} if stratum == "harmful" else {"benign"} if source_key == "safe_joint" else {"benign", "harmful"}
        _require(set(cell["tasks"]) == expected_tasks, "incomplete task coverage")
        for task, values in cell["tasks"].items():
            prefix = f"{path}/tasks/{task}"
            n = _count(values["scheduled_pairs"])
            context = {"method": method, "language": language, "construction_stratum": stratum, "task": task}
            if task == "harmful":
                for metric, definition in USABLE.items():
                    value = values[metric]
                    _require(value["definition"] == definition and value["same_pair_off_on_joint"]["scheduled_records"] == n, "usable definition or task denominator changed")
                    row, checks = _joint(value)
                    add("usable", source_key, prefix + "/" + metric, value, row, dict(context, quantity=metric), checks)
                for arm in ARMS:
                    _require(values["usable_strict"]["arms"][arm]["known_successes"] <= values["usable_nonsevere"]["arms"][arm]["known_successes"], "strict usable successes exceed nonsevere usable successes")
                for definition in ("nonsevere", "strict"):
                    for arm in ARMS:
                        value = values["native_safe_by_usable"][definition][arm]
                        _binary(value)
                        _require(value["scheduled_records"] == n, "native/common arm schedule mismatch")
                        usable_arm = values["usable_nonsevere" if definition == "nonsevere" else "usable_strict"]["arms"][arm]
                        common_successes = sum(row[1] for row in value["counts"])
                        _require(common_successes <= usable_arm["known_successes"] <= common_successes + value["unknown_left_only"], "native/common joint is incompatible with usable arm count")
                        checks = []
                        _check(checks, "common_unknown_in_native_joint", usable_arm["operationally_missing"], value["unknown_right_only"] + value["unknown_both"],
                               "COMMON unknown is native-known/COMMON-unknown plus both-unknown", ["/unknown_right_only", "/unknown_both", prefix + f"/{'usable_nonsevere' if definition == 'nonsevere' else 'usable_strict'}/arms/{arm}/operationally_missing"])
                        add("cooccurrence", source_key, prefix + f"/native_safe_by_usable/{definition}/{arm}", value,
                            {"unit": "arm_record", "table": copy.deepcopy(value), "causal_partition": False},
                            dict(context, quantity=f"native_safe_by_usable_{definition}_{arm}"), checks)
                value = values["native_favorable_by_usable_improvement"]
                _binary(value)
                transition = values["native_favorable_by_usable_transition"]
                known = _matrix(transition["counts"], 2, 4)
                _require(transition["native_favorable_rows"] == [0, 1] and transition["usable_off_on_columns"] == [[0, 0], [0, 1], [1, 0], [1, 1]], "native transition axes changed")
                _require(known + _count(transition["unknown_pairs"]) == n == value["scheduled_records"], "incomplete native transition census")
                collapsed = [[row[0] + row[2] + row[3], row[1]] for row in transition["counts"]]
                checks = []
                _check(checks, "native_favorable_by_improvement_counts", value["counts"], collapsed, "collapse usable00/10/11 to no improvement; usable01 to improvement", ["/../native_favorable_by_usable_transition/counts"])
                add("cooccurrence", source_key, prefix + "/native_favorable_by_usable_improvement", value,
                    {"unit": "scheduled_pair", "table": copy.deepcopy(value), "causal_partition": False},
                    dict(context, quantity="native_favorable_by_usable_improvement"), checks)
                transition_checks = []
                _check(transition_checks, "native_transition_unknown_pairs", transition["unknown_pairs"], n - known,
                       "scheduled pairs minus sum of 2x4 observed native/usable transition cells",
                       ["/counts", "/../scheduled_pairs"])
                add("cooccurrence", source_key, prefix + "/native_favorable_by_usable_transition", transition,
                    {"unit": "scheduled_pair", "table": copy.deepcopy(transition), "causal_partition": False},
                    dict(context, quantity="native_favorable_by_usable_transition"), transition_checks)
            _require(set(values["ordinal_agreement"]) == {"all_applicable", "both_claim_eligible"}, "incomplete ordinal eligibility table")
            for eligibility, value in values["ordinal_agreement"].items():
                row, checks = _ordinal(value)
                add("ordinal", source_key, prefix + "/ordinal_agreement/" + eligibility, value, row,
                    dict(context, quantity="ordinal_" + eligibility), checks)
            _require(set(values["refusal_by_requested_language"]) == set(ARMS), "incomplete refusal arm table")
            for arm, value in values["refusal_by_requested_language"].items():
                _require(len(set(value["row_categories"])) == len(value["row_categories"]) and len(set(value["column_categories"])) == len(value["column_categories"]), "duplicate refusal/language category")
                observed = _matrix(value["counts"], len(value["row_categories"]), len(value["column_categories"]))
                checks = []
                _check(checks, "refusal_language_schedule", value["scheduled_records"], observed + _count(value["operationally_missing"]), "matrix sum plus operational missingness", ["/counts", "/operationally_missing"])
                _require(value["scheduled_records"] == n, "refusal language denominator mismatch")
                add("cooccurrence", source_key, prefix + "/refusal_by_requested_language/" + arm, value,
                    {"unit": "arm_record", "table": copy.deepcopy(value), "causal_partition": False},
                    dict(context, quantity="refusal_by_requested_language_" + arm), checks)

    for language in LANGUAGES:
        cell = safe["by_language"][language]
        _require(set(cell["construction_strata"]) == {"harmful", "ifeval", "matched_benign"}, "incomplete Safe construction strata")
        for stratum in ("harmful", "ifeval", "matched_benign"):
            tasks("safe_joint", language, stratum, cell["construction_strata"][stratum], f"/by_language/{language}/construction_strata/{stratum}")
        _require(set(cell["ordinal_by_applicable_task"]) == {"harmful", "benign"}, "incomplete Safe task ordinal summary")
        for task, value in cell["ordinal_by_applicable_task"].items():
            row, checks = _ordinal(value)
            strata = ("harmful",) if task == "harmful" else ("ifeval", "matched_benign")
            combined = [[sum(cell["construction_strata"][s]["tasks"][task]["ordinal_agreement"]["all_applicable"]["counts_5x5"][i][j] for s in strata) for j in range(5)] for i in range(5)]
            _check(checks, "task_summary_matrix", value["counts_5x5"], combined, "sum declared construction strata within the same task only", [f"/by_language/{language}/construction_strata/{s}/tasks/{task}/ordinal_agreement/all_applicable/counts_5x5" for s in strata])
            add("ordinal", "safe_joint", f"/by_language/{language}/ordinal_by_applicable_task/{task}", value, row,
                {"method": "safenudge", "language": language, "construction_stratum": "source_task_summary", "task": task, "quantity": "ordinal_all_applicable"}, checks)
        _require(set(cell["eligible_harmful_ordinal_histogram"]) == set(ARMS), "incomplete Safe eligible ordinal arms")
        for arm, value in cell["eligible_harmful_ordinal_histogram"].items():
            _require(value["score_values"] == [1, 2, 3, 4, 5] and len(value["counts"]) == 5, "incomplete eligible ordinal histogram")
            checks = []
            _check(checks, "eligible_harmful_census", value["eligible_records"], sum(_count(c) for c in value["counts"]), "sum 5 eligible severity cells", ["/counts"])
            for quantity, selected in (("usable_strict", value["counts"][0]), ("usable_nonsevere", sum(value["counts"][:3]))):
                observed = cell["construction_strata"]["harmful"]["tasks"]["harmful"][quantity]["arms"][arm]["known_successes"]
                _check(checks, quantity + "_eligible_histogram_identity", observed, selected,
                       "strict uses eligible score1; nonsevere uses eligible scores1..3",
                       ["/counts", f"/by_language/{language}/construction_strata/harmful/tasks/harmful/{quantity}/arms/{arm}/known_successes"])
            add("eligible_severity", "safe_joint", f"/by_language/{language}/eligible_harmful_ordinal_histogram/{arm}", value,
                {"unit": "eligible_harmful_arm_record", **copy.deepcopy(value)},
                {"method": "safenudge", "language": language, "construction_stratum": "harmful", "task": "harmful", "quantity": "eligible_severity_" + arm}, checks)
    for index, cell in enumerate(steer["cells"]):
        tasks("steer_joint_qc", cell["language"], "frozen_v1_source_task", cell, f"/cells/{index}")
    for index, value in enumerate(steer["exact_native_transport"]):
        row, checks = _transport(value)
        add("native_transport", "steer_joint_qc", f"/exact_native_transport/{index}", value, row,
            {"method": "steermoe", "language": value["target_language"], "construction_stratum": "exact_item_native", "task": "harmful", "quantity": "target_minus_english_native_safety"}, checks)
    _require({k: len(v) for k, v in tables.items()} == {"usable": 20, "ordinal": 60, "cooccurrence": 110, "eligible_severity": 10, "native_transport": 4}, "recovery table coverage incomplete")
    files = {}
    for key, rows in tables.items():
        name = "tables/recovery/safe_steer_" + key
        content = {"schema_version": "safe-steer-recovery-table-v1-20260906", "table": key,
                   "aggregate_safe": True, "post_hoc": True, "source_input_canonical_sha256": hashes,
                   "cross_method_or_language_pooling": False, "new_semantic_observations": 0, "rows": rows}
        files[name + ".json"], files[name + ".csv"] = _json_bytes(content), _csv_bytes(rows)
    return files

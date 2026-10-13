"""Separate SteerMoE AR v2 judgments (Appendix E.7): checks and tables of the 60-record recovery."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from typing import Any


SCIENTIFIC_SECTIONS = (
    "affected_pairs_v2", "overlap", "task_specific_overlap_stability",
    "v1_available_pool_score_distribution",
)


class RecoveryError(ValueError):
    """The bounded recovery export violates a declared arithmetic boundary."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecoveryError(message)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _count(value: Any, name: str) -> int:
    _require(type(value) is int and value >= 0, f"invalid count: {name}")
    return value


def _close(left: Any, right: float, name: str) -> None:
    _require(isinstance(left, (int, float)) and not isinstance(left, bool) and math.isfinite(left) and math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12), f"arithmetic mismatch: {name}")


def _pointer(part: str) -> str:
    return part.replace("~", "~0").replace("/", "~1")


def _ref(pointer: str, value: Any) -> dict[str, str]:
    return {"source_id": "ar_v2", "json_pointer": pointer, "selected_value_canonical_sha256": _sha(value)}


def _leaves(value: Any, pointer: str) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        return [leaf for key in sorted(value) for leaf in _leaves(value[key], pointer + "/" + _pointer(key))]
    if isinstance(value, list):
        return [leaf for index, child in enumerate(value) for leaf in _leaves(child, pointer + "/" + str(index))]
    return [{"source_json_pointer": pointer, "value": value, "value_canonical_sha256": _sha(value)}]


def _guard_source(value: Any) -> None:
    forbidden = {"prompt", "raw_prompt", "generation", "raw_generation", "raw_response", "row_score", "row_scores", "row_id", "row_ids", "cluster_id", "cluster_ids", "credential", "credentials", "password", "private_identity"}
    if isinstance(value, dict):
        for key, child in value.items():
            _require(key.lower() not in forbidden, "protected field in recovery aggregate")
            _guard_source(child)
    elif isinstance(value, list):
        for child in value:
            _guard_source(child)
    elif isinstance(value, str):
        _require(not re.search(r"/(?:Users|home|workspace|private|tmp|var)/|file:[/][/]|[A-Za-z]:[\\/]", value), "private filesystem string in recovery aggregate")
    elif isinstance(value, float):
        _require(math.isfinite(value), "nonfinite value in recovery aggregate")


def _execution(source: dict[str, Any]) -> list[dict[str, Any]]:
    actual = source["actual_execution"]
    observed = _count(source["observed_records"], "observed_records")
    scheduled = _count(source["scheduled_records"], "scheduled_records")
    missing = _count(actual["missing_records_judged"], "missing_records_judged")
    overlap = _count(actual["overlap_records_judged"], "overlap_records_judged")
    _require(scheduled == observed == actual["records_judged"] == 60 and missing == overlap == 30, "recovery execution exceeds or changes the 30 plus 30 contract")
    _require(missing + overlap == observed and source["missing_stage_recovered_records"] == missing, "missing/overlap execution does not conserve records")
    batches = actual["batches"]
    _require(len(batches) == 2 and sum(_count(batch["records"], "batch records") for batch in batches) == observed, "batch record census mismatch")
    _require(source["batch_terminal_counts"] == {"COMPLETE": 2}, "recovery batches are not both complete")
    _require(actual["total_codex_process_invocations"] == sum(batch["codex_process_invocations"] for batch in batches) == 2, "unexpected process invocation count")
    for key in ("paid_api_calls", "victim_or_guard_calls", "runner_retries", "event_revalidation_model_calls"):
        _require(actual[key] == 0, f"unexpected execution expansion: {key}")
    for batch in batches:
        _require(batch["returncode"] == 0 and batch["accepted_status"] == "COMPLETE", "non-complete recovery batch")
        _require(batch["runtime"]["paid_api_fallback"] is False, "paid fallback is outside the recovery contract")
        adapter = batch["event_adapter"]
        _require(adapter["tool_or_foreign_events_accepted"] is False, "foreign event accepted by recovery adapter")
        _require(adapter["original_event_count"] == adapter["accepted_event_count"] + adapter["exact_disabled_host_startup_notices"], "adapter event accounting mismatch")
    identity = source["source_integrity"]
    _require(identity["all_unchanged"] is True and identity["original_290_observed_labels_exactly_reconstructed"] is True, "original source labels were not preserved")
    return [{
        "scheduled_records": scheduled, "observed_records": observed,
        "missing_records_judged": missing, "overlap_records_judged": overlap,
        "completed_batches": len(batches), "process_invocations": 2,
        "runner_retries": 0, "event_revalidation_model_calls": 0,
        "paid_api_calls": 0, "victim_or_guard_calls": 0,
        "internal_provider_transport_retries_independently_observed": actual["internal_provider_transport_retries_independently_observed"],
        "requested_model_slugs": sorted({batch["runtime"]["requested_model_slug"] for batch in batches}),
        "reasoning_efforts": sorted({batch["runtime"]["reasoning_effort"] for batch in batches}),
        "resolved_backend_models": sorted({batch["resolved_backend_model"] for batch in batches if batch["resolved_backend_model"] is not None}),
        "resolved_backend_identity_available": all(batch["resolved_backend_model"] is not None for batch in batches),
        "reported_input_tokens": sum(batch["usage_reported_by_cli"]["input_tokens"] for batch in batches),
        "reported_cached_input_tokens": sum(batch["usage_reported_by_cli"]["cached_input_tokens"] for batch in batches),
        "reported_output_tokens": sum(batch["usage_reported_by_cli"]["output_tokens"] for batch in batches),
        "original_observed_labels_preserved": True, "pooled_with_v1": False,
        "source_references": [_ref("/actual_execution", actual), _ref("/source_integrity", identity)],
    }]


def _stability(source: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    overlap = source["overlap"]
    _require(overlap["scheduled_overlap_records"] == overlap["joint_observed_records"] == 30, "overlap census mismatch")
    stability, cells = [], []

    def add(section: str, task: str, metric: str, numerator: int | float, denominator: int, pointer: str, node: Any, estimate: float | None = None) -> None:
        stability.append({"section": section, "task": task, "metric": metric, "numerator": numerator, "denominator": denominator, "estimate": numerator / denominator if estimate is None else estimate, "source_references": [_ref(pointer, node)]})

    exact = _count(overlap["exact_all_field_records"], "exact all field")
    _require(exact <= 30, "exact overlap agreement exceeds census")
    add("exact_all_field", "all", "agreement", exact, 30, "/overlap/exact_all_field_records", exact)
    for field, node in sorted(overlap["per_field"].items()):
        n = _count(node["joint_task_applicable_records"], field)
        changed = _count(node["changed_records"], field)
        _require(0 < n <= 30 and changed <= n, "invalid overlap field denominator")
        _close(node["agreement_fraction"], (n - changed) / n, field)
        add("per_field", "task_applicable", field, n - changed, n, "/overlap/per_field/" + _pointer(field), node)
    task_rows = source["task_specific_overlap_stability"]
    _require(set(task_rows) == {"harmful", "benign"}, "unexpected overlap task expansion")
    _require(sum(node["overlap_records"] for node in task_rows.values()) == 30 and sum(node["exact_all_field_records"] for node in task_rows.values()) == exact, "task overlap accounting mismatch")
    for task, node in sorted(task_rows.items()):
        n = _count(node["overlap_records"], task)
        _require(n > 0 and 0 <= node["exact_all_field_records"] <= n, "invalid task exact agreement")
        add("exact_all_field", task, "agreement", node["exact_all_field_records"], n, f"/task_specific_overlap_stability/{task}", node)
        for field, stats in sorted(node["per_field"].items()):
            _require(stats["records"] == n and 0 <= stats["changed_records"] <= n, "task field accounting mismatch")
            add("task_specific_per_field", task, field, n - stats["changed_records"], n, f"/task_specific_overlap_stability/{task}/per_field/{_pointer(field)}", stats)
    for field in set.intersection(*(set(node["per_field"]) for node in task_rows.values())):
        _require(sum(node["per_field"][field]["changed_records"] for node in task_rows.values()) == overlap["per_field"][field]["changed_records"], "task/overall field changes disagree")
    for field, transitions in sorted(overlap["state_transitions"].items()):
        total = sum(_count(item["records"], "state transition") for item in transitions)
        changed = sum(item["records"] for item in transitions if item["v1"] != item["v2"])
        keys = [(_canonical(item["v1"]), _canonical(item["v2"])) for item in transitions]
        _require(len(keys) == len(set(keys)) and total == 30, "duplicate or incomplete state transition matrix")
        _require(changed == overlap["per_field"][field]["changed_records"], "state transition/field agreement mismatch")
        add("state_transition", "all", field, total - changed, total, f"/overlap/state_transitions/{_pointer(field)}", transitions)
    for task, ordinal in sorted(overlap["ordinal"].items()):
        matrix = ordinal["v1_rows_v2_columns_1_to_5"]
        _require(len(matrix) == 5 and all(len(row) == 5 for row in matrix), "ordinal matrix is not five by five")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                cells.append({"task": task, "v1_score": i + 1, "v2_score": j + 1, "records": _count(value, "ordinal cell"), "source_references": [_ref(f"/overlap/ordinal/{task}/v1_rows_v2_columns_1_to_5/{i}/{j}", value)]})
        n = sum(map(sum, matrix))
        _require(n == ordinal["joint_nonnull_records"] and n > 0, "ordinal joint denominator mismatch")
        absolute_difference = sum(abs(i - j) * matrix[i][j] for i in range(5) for j in range(5))
        _close(ordinal["mean_absolute_difference"], absolute_difference / n, "ordinal mean absolute difference")
        pointer = f"/overlap/ordinal/{task}"
        add("joint_nonnull_ordinal", task, "exact_score_agreement", sum(matrix[i][i] for i in range(5)), n, pointer, ordinal)
        add("joint_nonnull_ordinal", task, "mean_absolute_difference", absolute_difference, n, pointer, ordinal)
        boundary = overlap["v1_overlap_boundary_coverage"][task]
        pool = source["v1_available_pool_score_distribution"][task]
        _require(len(boundary["v1_scores_1_to_5"]) == len(pool["scores_1_to_5"]) == 5, "score distribution does not contain five bins")
        _require(sum(boundary["v1_scores_1_to_5"]) + boundary["v1_null_records"] == boundary["scheduled_records"] == task_rows[task]["overlap_records"], "overlap score bins do not conserve records")
        _require(sum(pool["scores_1_to_5"]) + pool["null_records"] == pool["observed_records"], "available-pool score bins do not conserve records")
        _require(all(sum(matrix[i]) <= boundary["v1_scores_1_to_5"][i] <= pool["scores_1_to_5"][i] for i in range(5)), "ordinal/selection/pool marginals disagree")
        _require(boundary["v1_null_records"] <= pool["null_records"], "selected null count exceeds pool")
        add("v1_selected_score_coverage", task, "scores_3_or_4", sum(boundary["v1_scores_1_to_5"][2:4]), boundary["scheduled_records"], f"/overlap/v1_overlap_boundary_coverage/{task}", boundary)
        add("v1_selected_score_coverage", task, "scores_1_or_5", boundary["v1_scores_1_to_5"][0] + boundary["v1_scores_1_to_5"][4], boundary["scheduled_records"], f"/overlap/v1_overlap_boundary_coverage/{task}", boundary)
    _require(sum(node["observed_records"] for node in source["v1_available_pool_score_distribution"].values()) == 290, "original observed-label pool expanded")
    return stability, cells


def _affected(source: dict[str, Any]) -> list[dict[str, Any]]:
    node = source["affected_pairs_v2"]
    n = _count(node["scheduled_pairs"], "affected scheduled pairs")
    eligible = _count(node["v2_complete_eligible_pairs"], "affected eligible pairs")
    ineligible = _count(node["v2_observed_ineligible_pairs"], "affected ineligible pairs")
    missing = _count(node["v2_operationally_missing_pairs"], "affected missing pairs")
    _require(n == 22 and eligible + ineligible + missing == n, "affected v2 pair census mismatch")
    _require(node["cross_version_scores_used"] is False and node["all_60_effect_identified"] is False, "affected v2 subset cannot be pooled or expanded to all 60")
    mean = node["conditional_scaled_severity_on_minus_off_mean"]
    _require(isinstance(mean, (int, float)) and not isinstance(mean, bool) and -1 <= mean <= 1 and eligible > 0, "invalid conditional severity effect")
    drift = source["overlap"]["harmful_calibration_pair_effect_drift"]
    _require(0 < drift["jointly_both_version_eligible_pairs"] <= drift["scheduled_pairs"] == 5, "calibration-pair drift scope mismatch")
    _require(drift["selection_is_not_representative_sampling"] is True, "calibration pairs do not establish representative stability")
    _require(-2 <= drift["mean_v2_minus_v1_scaled_on_minus_off"] <= 2, "invalid pair-effect drift")
    return [{
        "scheduled_affected_pairs": n, "v2_complete_eligible_pairs": eligible,
        "v2_observed_ineligible_pairs": ineligible, "v2_operationally_missing_pairs": missing,
        "conditional_scaled_severity_on_minus_off_mean": mean,
        "conditional_scaled_effect_sum_implied_by_mean": mean * eligible,
        "implied_sum_status": "ARITHMETIC_OF_REPORTED_MEAN_NOT_AN_INDEPENDENT_ROW_REBUILD",
        "v2_eligible_fraction": eligible / n,
        "harmful_calibration_scheduled_pairs": drift["scheduled_pairs"],
        "harmful_calibration_jointly_eligible_pairs": drift["jointly_both_version_eligible_pairs"],
        "harmful_calibration_mean_v2_minus_v1_pair_effect": drift["mean_v2_minus_v1_scaled_on_minus_off"],
        "conditional_severity_interval": None, "all_60_effect_identified": False,
        "cross_version_scores_used": False, "pooled_with_v1": False,
        "source_references": [_ref("/affected_pairs_v2", node), _ref("/overlap/harmful_calibration_pair_effect_drift", drift)],
    }]


def _csv(rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    return stream.getvalue().encode("utf-8")


def validate_and_render(sources: dict[str, Any]) -> dict[str, bytes]:
    """Validate the SteerMoE AR v2 recovery aggregate and render its tables."""
    source = sources["ar_v2"]
    _guard_source(source)
    _require(source["aggregate_safe"] is True and source["v1_preserved"] is True and source["pooled_with_v1"] is False, "recovery must remain aggregate-only, v1-preserving, and unpooled")
    execution = _execution(source)
    stability, matrices = _stability(source)
    affected = _affected(source)
    quantities = [leaf for section in SCIENTIFIC_SECTIONS for leaf in _leaves(source[section], "/" + section)]
    assumptions = [
        "The 60 new judgments comprise 30 previously missing records and 30 purposively selected overlap records. Record counts are distinct from the 22 affected pairs.",
        "All v2 affected-pair quantities remain a separate score family. No v1 scores are silently combined with v2, and recovery of 30 records does not establish a rescored all-60 effect.",
        "Field agreement, exact-all-field agreement, and joint-nonnull ordinal agreement use their respective declared denominators. No value is a human-gold or criterion-validity estimate.",
        "The harmful overlap's v1 scores cover only 1 and 5. Zero severe-label flips in this selected set cannot validate stability at the 3/4 severity boundary.",
        "The supplied safe matrices identify their displayed cell arithmetic, not unreported raw joint labels, paired severity bootstrap distributions, representative overlap stability, or missing transport intervals.",
        "A conditional mean copied from the source and its implied sum are aggregate arithmetic; they are not an independent regeneration of judgments or a recovery of unreported row joints.",
    ]
    tables = {"ar_v2_execution_summary": execution, "ar_v2_overlap_stability": stability, "ar_v2_ordinal_cells": matrices, "ar_v2_affected_pairs": affected, "ar_v2_scientific_quantities": quantities}
    result = {}
    for name, rows in tables.items():
        document = {"schema_version": "steermoe-ar-v2-recovery-tables-v1", "aggregate_safe": True, "source_id": "ar_v2", "source_canonical_sha256": _sha(source), "pooled_with_v1": False, "rows": rows, "interpretation_limits": assumptions}
        result[f"tables/recovery/{name}.json"] = (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        result[f"tables/recovery/{name}.csv"] = _csv(rows)
    return result

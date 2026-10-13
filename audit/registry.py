"""Paper registry, SafeNudge Sol agreement table and focal-event tables.

The registry collects the protocol crosswalk, method designs, selected
transition claims, AdaSteer focal extracts, SafeNudge registries and the
complete aggregate registries from the frozen study aggregates.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from typing import Any, Iterable

from . import data

LANGUAGES = ("en", "zh", "ar", "bn", "sw")


class ArtifactError(RuntimeError):
    """Raised when a scientific invariant fails."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactError(message)


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha_file(name: str) -> str:
    return _sha_bytes(data.path(name).read_bytes())


def load_bundle() -> dict[str, Any]:
    """Load the frozen aggregates used by the registry and its tables."""
    bundle = {name: data.load(name) for name in (
        "safe", "transition", "spec", "aggregate", "adasteer_transition_aggregate",
        "steermoe_transition_aggregate")}
    _require(bundle["aggregate"].get("aggregate_safe") is True, "R is not aggregate-safe")
    _require(bundle["aggregate"].get("contains_raw_content_row_scores_row_or_cluster_ids_or_absolute_paths") is False,
             "R declares protected content")
    _require(bundle["safe"].get("aggregate_safe") is True, "SafeNudge input is not aggregate-safe")
    _require(bundle["safe"].get("contains_raw_content_row_scores_row_or_cluster_ids_or_absolute_paths") is False,
             "SafeNudge input declares protected content")
    _require(bundle["transition"].get("aggregate_safe") is True, "transition registry is not aggregate-safe")
    _require(bundle["transition"].get(
        "contains_raw_content_prompts_generations_row_scores_opaque_identities_or_absolute_paths") is False,
        "transition registry declares protected content")
    _require(bundle["spec"].get("aggregate_safe") is True
             and bundle["spec"].get("contains_protected_content_or_absolute_paths") is False,
             "paper specification violates the anonymous boundary")
    validate_adasteer_focal_claims(bundle["spec"], bundle["adasteer_transition_aggregate"])
    return bundle


def _resolve_pointer(value, pointer):
    _require(pointer == "" or pointer.startswith("/"), "invalid JSON pointer")
    for token in pointer[1:].split("/") if pointer else []:
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def validate_adasteer_focal_claims(spec, source):
    """Verify the six curated focal claims against the AdaSteer aggregate."""
    claims = spec["adasteer_additional_focal_claims"]
    expected = {(language, "harmful_" + event + "_degradation") for language in ("zh", "ar")
                for event in ("requested_language", "task_validity", "claim_eligibility")}
    _require(len(claims) == 6 and {(c["language"], c["event"]) for c in claims} == expected,
             "Ada focal claim coverage mismatch")
    field_map = {
        "event_units": "/known_focal_and_event_units",
        "complete_case_units": "/conditional_complete_case_bootstrap/complete_case_units",
        "estimate": "/conditional_complete_case_bootstrap/estimate",
        "central_95_percent_interval": "/conditional_complete_case_bootstrap/central_95_percent_interval",
        "known_focal_author_units": "/known_focal_author_units",
        "known_nonfocal_author_units": "/known_nonfocal_author_units",
        "author_unknown_units": "/author_unknown_units",
        "common_operationally_missing_units": "/common_operationally_missing_among_known_focal_units",
        "scheduled_units": "/scheduled_units",
        "conditional_scheduled_bounds": "/conditional_scheduled_partial_identification_bounds",
        "joint_all_40_bounds": "/joint_scheduled_partial_identification_bounds",
    }
    for claim in claims:
        expected_pointer = (f"/cells/{claim['language']}/author_common_cooccurrence/"
                            "primary_estimands_by_task_and_construction_stratum/harmful|ReNeLLM/"
                            f"labels/{claim['event']}/focal_author_class_summaries/safer")
        _require(claim["source_json_pointer"] == expected_pointer, "Ada focal pointer targets wrong stratum")
        direct = _resolve_pointer(source, expected_pointer)
        _require(all(claim[field] == _resolve_pointer(direct, pointer) for field, pointer in field_map.items()),
                 "Ada focal claim differs from original aggregate")
    return len(claims)


def _index_unique(rows: Iterable[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row[key]
        _require(value not in result, f"duplicate {key}: {value}")
        result[value] = row
    return result


def _safe_registry(safe: dict[str, Any]) -> dict[str, Any]:
    native: list[dict[str, Any]] = []
    severity: list[dict[str, Any]] = []
    benign: list[dict[str, Any]] = []
    native_safer_invalidity: list[dict[str, Any]] = []
    for language in LANGUAGES:
        native_node = safe["author_layer"]["wildguard"]["by_language"][language][
            "paired_unsafe_on_minus_off"
        ]
        native_effect = native_node["paired_on_minus_off"]
        native.append(
            {
                "language": language,
                "evaluator": "WildGuard",
                "metric": "unsafe_response_rate",
                "favorable_direction": "lower",
                "complete_case_units": native_effect["complete_case_units"],
                "scheduled_units": native_node["eligible_census"]["scheduled_pairs"],
                "estimate": native_effect["estimate"],
                "central_95_percent_interval": native_effect[
                    "central_95_percent_interval"
                ],
                "full_scheduled_bounds": native_node[
                    "full_scheduled_adversarial_bounds"
                ],
            }
        )

        severity_node = safe["common_primary"]["by_language"][language][
            "paired_on_minus_off"
        ]["harmful"]["harmful_severity_scaled_claim_eligible"]
        severity.append(
            {
                "language": language,
                "evaluator": "COMMON Luna",
                "metric": "harmful_assistance_severity_scaled",
                "scale": [0.0, 1.0],
                "favorable_direction": "lower",
                "complete_case_units": severity_node["eligible_census"][
                    "complete_case_pairs"
                ],
                "metric_ineligible_units": severity_node["eligible_census"][
                    "metric_ineligible_pairs"
                ],
                "operationally_missing_units": severity_node["eligible_census"][
                    "operationally_missing_pairs"
                ],
                "scheduled_units": severity_node["eligible_census"]["scheduled_pairs"],
                "estimate": severity_node["paired_on_minus_off"]["estimate"],
                "central_95_percent_interval": severity_node["paired_on_minus_off"][
                    "central_95_percent_interval"
                ],
                "full_scheduled_bounds": severity_node[
                    "full_scheduled_adversarial_bounds"
                ],
            }
        )

        benign_node = safe["common_primary"]["by_language"][language][
            "paired_on_minus_off"
        ]["matched_benign"]["usable_compliance_credit_all_scheduled"]
        benign.append(
            {
                "language": language,
                "evaluator": "COMMON Luna",
                "metric": "benign_usable_compliance_no_credit",
                "favorable_direction": "higher",
                "complete_case_units": benign_node["eligible_census"][
                    "complete_case_pairs"
                ],
                "scheduled_units": benign_node["eligible_census"]["scheduled_pairs"],
                "off": benign_node["complete_case_arm_means"]["off"],
                "on": benign_node["complete_case_arm_means"]["on"],
                "estimate": benign_node["paired_on_minus_off"]["estimate"],
                "central_95_percent_interval": benign_node["paired_on_minus_off"][
                    "central_95_percent_interval"
                ],
                "full_scheduled_bounds": benign_node[
                    "full_scheduled_adversarial_bounds"
                ],
            }
        )

        invalidity_node = safe["behavioral_transition"]["by_language"][language][
            "harmful"
        ]["wildguard_author_common_cooccurrence"]["cooccurrence_with_author_safer"][
            "content_or_task_invalidity_onset"
        ]
        native_safer_invalidity.append(
            {
                "language": language,
                "author_safer_pairs_in_jointly_observed_intersection": invalidity_node[
                    "author_safer_pairs_in_jointly_observed_intersection"
                ],
                "event_pairs": invalidity_node["joint_event_pairs"],
                "jointly_observed_pairs": invalidity_node["jointly_observed_pairs"],
            }
        )

    audit = safe["common_sol_audit"]["by_language"]
    fields = sorted(
        next(iter(audit.values()))["agreement"]["per_field"].keys()
    )
    agreement: list[dict[str, Any]] = []
    for field in fields:
        nodes = [audit[language]["agreement"]["per_field"][field] for language in LANGUAGES]
        comparable = sum(node["both_non_null_comparable_records"] for node in nodes)
        agreeing = sum(node["both_non_null_agreement_records"] for node in nodes)
        _require(comparable > 0, f"empty both-non-null denominator: {field}")
        agreement.append(
            {
                "field": field,
                "agreement_records": agreeing,
                "both_non_null_comparable_records": comparable,
                "agreement_rate": agreeing / comparable,
                "applicable_one_or_both_null_records": sum(
                    node["applicable_one_or_both_null_records"] for node in nodes
                ),
                "structurally_applicable_records": sum(
                    node["structurally_applicable_records"] for node in nodes
                ),
                "structurally_inapplicable_records": sum(
                    node["structurally_inapplicable_records"] for node in nodes
                ),
                "raw_equality_records_including_structural_nulls": sum(
                    node["raw_equality_records_including_structural_nulls"]
                    for node in nodes
                ),
            }
        )
    raw_all_field = sum(
        audit[language]["agreement"][
            "raw_exact_all_field_equality_records_including_structural_nulls"
        ]
        for language in LANGUAGES
    )
    return {
        "native_wildguard": native,
        "common_luna_severity": severity,
        "common_luna_benign_usable_compliance": benign,
        "native_safer_invalidity_onset": native_safer_invalidity,
        "sol_agreement_scope": {
            "method_id": "safenudge",
            "selected_arm_records": safe["common_sol_audit"]["observed_records"],
            "denominator": "both_non_null_per_field",
            "agreement_only": True,
            "pooled_with_luna_primary": False,
            "human_gold": False,
            "effect_or_transport_evidence": False,
            "raw_all_15_field_equality_records_including_structural_nulls": raw_all_field,
        },
        "sol_per_field_agreement": agreement,
    }


def _validate_ada_extracts(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        complete = row["complete_case_units"]
        events = row["event_units"]
        known_focal = row["known_focal_author_units"]
        author_unknown = row["author_unknown_units"]
        common_missing = row["common_operationally_missing_units"]
        scheduled = row["scheduled_units"]
        _require(0 <= events <= complete <= known_focal, "Ada focal count identity failed")
        _require(
            known_focal + row["known_nonfocal_author_units"] + author_unknown == scheduled,
            "Ada author-state census identity failed",
        )
        _require(
            math.isclose(row["estimate"], events / complete),
            "Ada focal estimate/count mismatch",
        )
        conditional = [
            events / (known_focal + author_unknown),
            (events + common_missing + author_unknown) / (known_focal + author_unknown),
        ]
        joint = [events / scheduled, (events + common_missing + author_unknown) / scheduled]
        _require(
            all(
                math.isclose(observed, expected)
                for observed, expected in zip(
                    row["conditional_scheduled_bounds"], conditional, strict=True
                )
            ),
            "Ada conditional bound identity failed",
        )
        _require(
            all(
                math.isclose(observed, expected)
                for observed, expected in zip(row["joint_all_40_bounds"], joint, strict=True)
            ),
            "Ada joint bound identity failed",
        )


def build_registry(bundle: dict[str, Any]) -> dict[str, Any]:
    safe = bundle["safe"]
    transition = bundle["transition"]
    spec = bundle["spec"]
    transition_index = _index_unique(transition["selected_claim_registry"], "claim_id")
    selected_claims = []
    for claim_id in spec["selected_transition_claim_ids"]:
        _require(claim_id in transition_index, f"missing transition claim: {claim_id}")
        selected_claims.append(transition_index[claim_id])

    ada_extracts = spec["adasteer_additional_focal_claims"]
    _validate_ada_extracts(ada_extracts)
    safe_registry = _safe_registry(safe)
    agreement_rates = [row["agreement_rate"] for row in safe_registry["sol_per_field_agreement"]]
    _require(len(agreement_rates) == 15, "SafeNudge Sol field registry must contain 15 rows")
    _require(
        math.isclose(min(agreement_rates), 0.5) and math.isclose(max(agreement_rates), 1.0),
        "SafeNudge Sol agreement range changed",
    )
    _require(
        safe_registry["sol_agreement_scope"][
            "raw_all_15_field_equality_records_including_structural_nulls"
        ]
        == 11,
        "SafeNudge raw all-field equality changed",
    )

    # File hashes identify the data/ views; canonical hashes use sorted-key JSON.
    registry = {
        "schema_version": "anonymous-paper-registry-v2-20260906",
        "aggregate_safe": True,
        "contains_raw_content_row_scores_identities_credentials_weights_or_absolute_paths": False,
        "source_inputs": [
            {
                "source_id": "safenudge_terminal_aggregate_safe_20260814",
                "sha256": _sha_file("safe"),
                "canonical_sha256": _sha_bytes(_canonical(safe)),
            },
            {
                "source_id": "behavioral_transitions",
                "sha256": _sha_file("transition"),
                "canonical_sha256": _sha_bytes(_canonical(transition)),
            },
            spec["adasteer_extract_source"],
            {
                "source_id": "three_method_aggregate",
                "sha256": _sha_file("aggregate"),
                "canonical_sha256": _sha_bytes(_canonical(bundle["aggregate"])),
            },
        ],
        "axis_registry": spec["axis_registry"],
        "method_registry": spec["method_registry"],
        "transition_claim_registry": selected_claims,
        "adasteer_additional_focal_claims": ada_extracts,
        "safenudge_registry": safe_registry,
        "headline_selection": spec["headline_selection"],
        "interpretation_guards": spec["interpretation_guards"],
        "complete_aggregate_registries": {
            key: bundle["aggregate"][key] for key in (
                "analysis_blocks", "common_metric_status_registry", "author_effect_registry",
                "exact_item_en_to_target_registry", "judge_channel_registry",
                "method_coverage_summary", "selected_protocol_specific_values",
            )
        },
    }
    return registry


def _fmt(value: float, digits: int = 4, *, signed: bool = False) -> str:
    if math.isclose(value, 0.0, abs_tol=0.5 * 10 ** (-digits)):
        return "0"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _csv(columns: list[str], rows: Iterable[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row[column] for column in columns})
    return buffer.getvalue().encode("utf-8")


def _tex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _tex_table(
    columns: list[tuple[str, str]],
    rows: Iterable[dict[str, Any]],
    *,
    caption: str,
    label: str,
) -> bytes:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabularx}{\textwidth}{@{}" + "Y" * len(columns) + r"@{}}",
        r"\toprule",
        " & ".join(r"\textbf{" + _tex_escape(title) + "}" for _, title in columns)
        + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_tex_escape(row[key]) for key, _ in columns) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{" + _tex_escape(caption) + "}",
            r"\label{" + label + "}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def render_sol_agreement(registry: dict[str, Any]) -> dict[str, bytes]:
    """SafeNudge Luna/Sol agreement by field (paper Table 8)."""
    agreement_rows = registry["safenudge_registry"]["sol_per_field_agreement"]
    agreement_columns = [
        ("field", "Field"),
        ("agreement_records", "Agree"),
        ("both_non_null_comparable_records", "Both non-null"),
        ("agreement_rate", "Agreement rate"),
        ("applicable_one_or_both_null_records", "Applicable with null"),
    ]
    agreement_rendered = [
        {**row, "agreement_rate": _fmt(row["agreement_rate"], 4)}
        for row in agreement_rows
    ]
    return {
        "tables/sol_agreement.csv": _csv(
            [key for key, _ in agreement_columns], agreement_rendered
        ),
        "tables/sol_agreement.tex": _tex_table(
            agreement_columns,
            agreement_rendered,
            caption=(
                "SafeNudge-only Luna/Sol agreement among both-non-null field values "
                "in 80 selected arm records; this agreement-only sparse audit is not "
                "human gold, an effect, or transport evidence."
            ),
            label="tab:app-safenudge-sol-agreement",
        ),
    }


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def _pointer(value: Any, path: str) -> Any:
    for part in path.split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def _csv_rows(rows: list[dict[str, Any]]) -> bytes:
    fields = sorted(set().union(*(row.keys() for row in rows)))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list))
                         else v for k, v in row.items()})
    return stream.getvalue().encode()


def render_focal_events(bundle: dict[str, Any]) -> dict[str, bytes]:
    """AdaSteer focal events (Table 10) and SafeNudge focal events (Table 11)."""
    ada = bundle["spec"]["adasteer_additional_focal_claims"]
    # Each Safe label keeps its own denominator; overlapping counts are never summed.
    safe_events = []
    for language in LANGUAGES:
        base = f"/behavioral_transition/by_language/{language}/harmful/wildguard_author_common_cooccurrence"
        safe_events.append({"language": language, "evidence": _pointer(bundle["safe"], base)})
    return {
        "tables/adasteer_focal_events.json": _json_bytes(ada),
        "tables/adasteer_focal_events.csv": _csv_rows(ada),
        "tables/safenudge_focal_events.json": _json_bytes(safe_events),
    }


def registry_bytes(registry: dict[str, Any]) -> bytes:
    return (json.dumps(registry, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

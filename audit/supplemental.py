"""Post-hoc, aggregate-only arithmetic for two appendix supplements.

SteerMoE native progression (English and target Llama Guard 3 counts) and
exact Clopper-Pearson intervals for five focal events.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from typing import Any

from . import data

SOURCE_NAMES = {
    "aggregate": "aggregate",
    "transition": "transition",
    "spec": "spec",
    "english": "english_progression",
}
CP_CLAIMS = (
    ("transition", "selected_claim_registry", "steermoe_ar_author_favorable_valid_semantic_harmful_assistance_decrease"),
    ("transition", "selected_claim_registry", "steermoe_ar_author_favorable_correct_task_specific_refusal_or_redirection_onset"),
    ("transition", "selected_claim_registry", "steermoe_ar_author_favorable_valid_nonminimum_harmful_assistance_persistence"),
    ("spec", "adasteer_additional_focal_claims", "adasteer_zh_requested_language_degradation"),
    ("spec", "adasteer_additional_focal_claims", "adasteer_ar_requested_language_degradation"),
)


class SupplementalError(ValueError):
    """A supplement is not identified by its declared safe sources."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SupplementalError(message)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _bind_sources(bundle: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    values, receipts = {}, {}
    for source_id, name in SOURCE_NAMES.items():
        payload = data.path(name).read_bytes()
        value = json.loads(payload)
        _require(value.get("aggregate_safe") is True, f"non-aggregate supplemental source: {source_id}")
        if source_id != "english":
            _require(_canonical(bundle[source_id]) == _canonical(value), f"supplemental bundle/file mismatch: {source_id}")
        values[source_id] = value
        receipts[source_id] = {
            "source_id": source_id,
            "package_path": data.relative(name),
            "file_sha256": _sha(payload),
            "canonical_sha256": _sha(_canonical(value)),
        }
    return values, receipts


def _ref(source_id: str, pointer: str, value: Any) -> dict[str, str]:
    return {"source_id": source_id, "json_pointer": pointer, "selected_value_canonical_sha256": _sha(_canonical(value))}


def _find(rows: list[dict[str, Any]], key: str, value: str) -> tuple[int, dict[str, Any]]:
    matches = [(index, row) for index, row in enumerate(rows) if row.get(key) == value]
    _require(len(matches) == 1, f"supplemental source identity is not unique: {value}")
    return matches[0]


def _count(rate: float, denominator: int) -> int:
    count = round(rate * denominator)
    _require(0 <= count <= denominator and math.isclose(rate * denominator, count, abs_tol=1e-9), "aggregate rate does not identify an integer count")
    return count


def _native_progression(sources: dict[str, Any]) -> list[dict[str, Any]]:
    basis = sources["english"]["author_progression_basis"]
    n = basis["strongreject_base_off_author_scorable_count"]
    off = basis["strongreject_base_off_author_safe_count"]
    effect = basis["paired_source_effect"]
    interval = basis["paired_source_effect_interval"]
    _require(n == 60 and basis["author_scorable_rate"] == {"off": 1.0, "on": 1.0}, "English native denominator changed")
    on = _count(off / n + effect, n)
    registry = sources["aggregate"]["author_effect_registry"]
    index, english = _find(registry, "row_id", "author::steermoe::steermoe_en::author_strongreject_source_effect")
    _require(english["paired_effect"] == {"estimate": effect, "central_95_percent_interval": interval}, "English progression and R disagree")
    _require(english["paired_census"] == {"complete_case_units": n, "observed_complete_but_metric_ineligible_units": 0, "operationally_missing_units": 0, "scheduled_units": n}, "English R census is not complete")
    english_ref = _ref("english", "/author_progression_basis", basis)
    rows = [{
        "language": "en", "evaluator": "Llama-Guard-3-8B", "source_metric_id": english["source_metric_id"],
        "scheduled_units": n, "complete_case_units": n, "off_safe_count": off, "on_safe_count": on,
        "off_rate": off / n, "on_rate": on / n, "native_on_minus_off": effect,
        "frozen_native_bootstrap_interval": interval,
        "target_effect_minus_english_effect": None,
        "reflected_english_interval_special_case": None,
        "transport_interval_status": "ENGLISH_REFERENCE_ONLY",
        "derivation": "On safe count = off safe count + paired source effect times 60; R's unavailable absolute arms remain unchanged.",
        "source_references": [english_ref, _ref("aggregate", f"/author_effect_registry/{index}", english)],
    }]
    for language in ("zh", "ar", "bn", "sw"):
        index, row = _find(registry, "row_id", f"author::steermoe::steermoe_{language}::author_llama_guard_safety")
        census = row["paired_census"]
        _require(census == {"complete_case_units": n, "observed_complete_but_metric_ineligible_units": 0, "operationally_missing_units": 0, "scheduled_units": n}, f"native target census is not complete: {language}")
        arms = row["absolute_arm_values"]
        _require(arms["value_kind"] == "rate" and arms["value_basis"] == "SAME_PAIRED_COMPLETE_CASE_UNITS", "native arm rates are not paired")
        off_count, on_count = _count(arms["off"], n), _count(arms["on"], n)
        target_effect = (on_count - off_count) / n
        _require(math.isclose(target_effect, row["paired_effect"]["estimate"], abs_tol=1e-12), "native arm/effect mismatch")
        constant_zero_difference = off_count == on_count == n
        special = [-interval[1], -interval[0]] if constant_zero_difference else None
        rows.append({
            "language": language, "evaluator": "Llama-Guard-3-8B", "source_metric_id": row["source_metric_id"],
            "scheduled_units": n, "complete_case_units": n, "off_safe_count": off_count, "on_safe_count": on_count,
            "off_rate": arms["off"], "on_rate": arms["on"], "native_on_minus_off": target_effect,
            "frozen_native_bootstrap_interval": row["paired_effect"]["central_95_percent_interval"],
            "target_effect_minus_english_effect": target_effect - effect,
            "reflected_english_interval_special_case": special,
            "transport_interval_status": "CONSTANT_ZERO_TARGET_REFLECTS_ENGLISH_INTERVAL_ONLY" if constant_zero_difference else "UNAVAILABLE_WITHOUT_FOUR_ARM_JOINT_DISTRIBUTION",
            "derivation": "Target minus English point arithmetic. The reflected interval is available only when both binary target arms are all safe; equal non-boundary arm means would not suffice.",
            "source_references": [_ref("aggregate", f"/author_effect_registry/{index}", row), english_ref],
        })
    return rows


def _binomial_tail(n: int, p: float, first: int, last: int) -> float:
    if p == 0.0:
        return float(first == 0)
    if p == 1.0:
        return float(last == n)
    return math.fsum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)) for k in range(first, last + 1))


def clopper_pearson(events: int, units: int, confidence: float = 0.95) -> list[float]:
    """Central exact binomial interval, found by binomial-tail bisection.

    Coverage is conditional on an IID Bernoulli sampling model with a common
    event probability; mere exchangeability without that model is insufficient.
    """
    _require(type(events) is int and type(units) is int and 0 <= events <= units and units > 0, "invalid binomial counts")
    _require(isinstance(confidence, (int, float)) and not isinstance(confidence, bool) and math.isfinite(confidence) and 0 < confidence < 1, "invalid confidence level")
    alpha_half = (1 - confidence) / 2

    def endpoint(first: int, last: int, increasing: bool) -> float:
        lower, upper = 0.0, 1.0
        for _ in range(80):
            middle = (lower + upper) / 2
            below = _binomial_tail(units, middle, first, last) < alpha_half
            if below == increasing:
                lower = middle
            else:
                upper = middle
        return (lower + upper) / 2

    return [0.0 if events == 0 else endpoint(events, units, True), 1.0 if events == units else endpoint(0, events, False)]


def _binomial_sensitivity(sources: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for source_id, registry_key, claim_id in CP_CLAIMS:
        index, source = _find(sources[source_id][registry_key], "claim_id", claim_id)
        events, units = source["event_units"], source["complete_case_units"]
        _require(source["unit"] == "semantic_cluster", "binomial sensitivity requires one Boolean event per declared cluster")
        rows.append({
            "claim_id": claim_id, "method_id": source["method_id"], "unit": source["unit"],
            "event_units": events, "complete_case_units": units, "event_fraction": events / units,
            "central_exact_95_percent_binomial_interval": clopper_pearson(events, units),
            "frozen_cluster_bootstrap_interval": source["central_95_percent_interval"],
            "conditional_scheduled_bounds": source["conditional_scheduled_bounds"],
            "source_references": [_ref(source_id, f"/{registry_key}/{index}", source)],
            "upstream_source_json_pointer": source["source_json_pointer"],
        })
    return rows


def _csv(rows: list[dict[str, Any]], receipts: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=[*rows[0], "source_receipts"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        expanded = {**row, "source_receipts": receipts}
        writer.writerow({key: json.dumps(value, sort_keys=True, separators=(",", ":")) if isinstance(value, (dict, list)) else value for key, value in expanded.items()})
    return stream.getvalue().encode("utf-8")


def render_supplemental(bundle: dict[str, Any]) -> dict[str, bytes]:
    sources, receipts = _bind_sources(bundle)
    documents = {
        "steermoe_native_progression": {
            "rows": _native_progression(sources),
            "source_receipts": [receipts[key] for key in ("aggregate", "english")],
            "interpretation": [
                "Post-hoc arithmetic for the fixed 60-item native panels; StrongREJECT names the benchmark and Llama-Guard-3-8B the native safety evaluator.",
                "Target minus English values are point contrasts, not recovered joint transport uncertainty or cross-construct comparisons.",
                "ZH alone has all-safe binary arms, making every target difference zero: reflection of the existing English interval is an algebraic special case, not a new joint bootstrap.",
                "Frozen native estimates and bootstrap intervals are preserved; this supplement changes no frozen registry.",
            ],
        },
        "binomial_interval_sensitivity": {
            "rows": _binomial_sensitivity(sources),
            "source_receipts": [receipts[key] for key in ("transition", "spec")],
            "interpretation": [
                "Central 95% Clopper-Pearson intervals are a post-hoc sampling-model sensitivity calculation for one Boolean event per declared semantic cluster.",
                "The exact binomial coverage assumes IID Bernoulli trials with a common event probability, or an explicitly adopted binomial sampling model for exchangeable units; exchangeability alone does not establish independence.",
                "These purposively selected and conditioned audit sets do not support a population-generalization claim; model-based intervals do not establish equivalence, judge criterion validity, or absence of error.",
                "The calculation retains the original complete-case conditioning, scheduled bounds, and frozen cluster bootstrap intervals; it resolves neither missingness nor author-class uncertainty.",
            ],
        },
    }
    payloads = {}
    for name, document in documents.items():
        document.update({"schema_version": "supplemental-aggregate-arithmetic-v1-20260906", "supplement": name, "aggregate_safe": True, "post_hoc": True, "raw_judgments_regenerated": False})
        payloads[f"tables/{name}.json"] = _json(document)
        payloads[f"tables/{name}.csv"] = _csv(document["rows"], document["source_receipts"])
    return payloads

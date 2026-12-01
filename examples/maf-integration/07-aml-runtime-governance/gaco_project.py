"""Project long-running context loss from a small number of measured runs.

This module is advisory.  It executes only the requested short sample and a
bounded threshold sweep.  The long horizon is extrapolated from those
measurements; synthesized accumulated history is an accelerated proxy for
elapsed operation, not a claim that months of production traffic were run.

The public API intentionally returns dictionaries so its output can be stored
beside the existing GACO reports and rendered without importing dataclasses.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping

import gaco
from gaco_longrun import GrowthObservation, LinearGrowthFit, fit_linear_growth
from instrumentation import Harness, HarnessConfigError, case_json_for, load_harness, run_case
from longrun_demo import classify_mechanism, required_finding, synthesize_accumulated_context


def _model_record(trace: list[dict[str, Any]]) -> dict[str, Any]:
    records = [
        record for record in trace
        if record.get("model_call") and record.get("assembled_tokens") is not None
    ]
    if not records:
        raise HarnessConfigError(
            "GACO projection needs a model-call trace record with assembled_tokens"
        )
    return max(records, key=lambda record: int(record["assembled_tokens"]))


def _fit(values: list[tuple[int, float]]) -> LinearGrowthFit:
    """Reuse the existing confidence-bounded linear fitter for any measured series."""

    observations = [
        GrowthObservation(index, value, 0, 0, True)  # type: ignore[arg-type]
        for index, value in values
    ]
    return fit_linear_growth(observations)


def _fit_report(fit: LinearGrowthFit, slope_name: str) -> dict[str, Any]:
    report = asdict(fit)
    report[slope_name] = report.pop("tokens_per_run")
    report[f"{slope_name}_range"] = report.pop("slope_interval")
    return report


def _projection_settings(harness: Harness) -> dict[str, Any]:
    configured = harness.config.get("gaco_projection", {})
    demo = harness.config.get("longrun_demo", {})
    missing = [key for key in ("cadence_days", "start_date") if key not in demo]
    if missing:
        raise HarnessConfigError(
            "harness.longrun_demo is missing " + ", ".join(missing)
        )
    placement = str(configured.get("placement", "overflowed"))
    if placement not in {"recent_end", "buried_mid", "overflowed"}:
        raise HarnessConfigError(
            "harness.gaco_projection.placement must be recent_end, buried_mid, or overflowed"
        )
    maximum = configured.get("maximum_accumulated_tokens")
    if maximum is None:
        maximum = demo.get("degradation", {}).get("max_aged_tokens")
    if maximum is None:
        maximum = harness.model["advertised_window"]
    return {
        "placement": placement,
        "depth": configured.get("depth", demo.get("degradation", {}).get("depth")),
        "maximum_accumulated_tokens": int(maximum),
        "resolution": max(1, int(
            configured.get("resolution")
            or harness.config.get("sizing", {}).get("resolution")
            or 1
        )),
    }


def _synthesize(
    size_tokens: int,
    finding: Mapping[str, Any],
    harness: Harness,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if settings["placement"] == "buried_mid" and settings.get("depth") is not None:
        kwargs["depth"] = float(settings["depth"])
    return synthesize_accumulated_context(
        max(0, int(size_tokens)),
        finding,
        str(settings["placement"]),
        harness=harness,
        **kwargs,
    )


def _starting_note_tokens(
    finding: Mapping[str, Any],
    harness: Harness,
    settings: Mapping[str, Any],
) -> int:
    """Measure one synthesized retained note with the customer's tokenizer."""

    one_note = _synthesize(1, finding, harness, settings)
    tokens = int(one_note["tokens"])
    if tokens <= 0:
        raise HarnessConfigError("the synthesized one-run accumulated note has no tokens")
    return tokens


def measure_growth(
    case_json: Mapping[str, Any],
    n_runs: int,
    *,
    harness: Harness | None = None,
) -> dict[str, Any]:
    """Measure occupied-context and call-time growth over a small number of runs.

    Each call is a real ``run_case`` execution.  Its retained history is
    synthesized at one measured note per prior run so the long horizon need not
    be executed.  A poor or undersized sample is reported as such by the shared
    fitter; no line is treated as reliable merely because one can be computed.
    """

    if isinstance(n_runs, bool) or int(n_runs) <= 0:
        raise ValueError("n_runs must be a positive integer")
    n_runs = int(n_runs)
    harness = harness or load_harness(case_json)
    return _measure_growth_at_window(
        case_json, n_runs, int(harness.model["current_window"]), harness
    )


def _measure_growth_at_window(
    case_json: Mapping[str, Any],
    n_runs: int,
    window: int,
    harness: Harness,
) -> dict[str, Any]:
    """Implementation shared by the public measurement and ``project``."""

    finding = required_finding(case_json, harness)
    settings = _projection_settings(harness)
    note_tokens = _starting_note_tokens(finding, harness, settings)

    observations: list[dict[str, Any]] = []
    for run_index in range(1, n_runs + 1):
        context = _synthesize(run_index * note_tokens, finding, harness, settings)
        state = {
            "before_finding": context["before_finding"],
            "after_finding": context["after_finding"],
        }
        started = time.perf_counter()
        trace, verdict = run_case(case_json, window, state, harness=harness)
        elapsed = time.perf_counter() - started
        record = _model_record(trace)
        observations.append({
            "run_index": run_index,
            "history_tokens": int(context["tokens"]),
            "history_notes": int(context["runs"]),
            "occupied_tokens": int(record["assembled_tokens"]),
            "processed_tokens": (
                int(record["processed_tokens"])
                if record.get("processed_tokens") is not None else None
            ),
            "wall_clock_seconds": elapsed,
            "passed": bool(verdict.get("passed")),
            "category": verdict.get("category"),
        })

    token_fit = _fit([(item["run_index"], item["occupied_tokens"]) for item in observations])
    seconds_fit = _fit([(item["run_index"], item["wall_clock_seconds"]) for item in observations])
    return {
        "sample_runs": n_runs,
        "window": window,
        "placement": settings["placement"],
        "measured_note_tokens": note_tokens,
        "observations": observations,
        "occupied_context_fit": _fit_report(token_fit, "tokens_per_run"),
        "wall_clock_fit": _fit_report(seconds_fit, "seconds_per_run"),
        "all_sample_runs_passed": all(item["passed"] for item in observations),
        "notes": [
            f"These are {n_runs} real pipeline/model calls with measured wall-clock time.",
            "Retained history is synthesized from neutral per-run notes and tokenized by the customer "
            "harness; it is an accelerated state proxy, not elapsed production time.",
            f"Occupied-context fit: {token_fit.quality}.",
            f"Call-time fit: {seconds_fit.quality}.",
        ],
    }


def _detected_mechanism(
    trace: list[dict[str, Any]],
    verdict: Mapping[str, Any],
    finding_id: str,
) -> str:
    mechanism = classify_mechanism(trace, finding_id)
    if mechanism != "indeterminate":
        return mechanism
    for record in trace:
        if not record.get("model_call"):
            continue
        assembled, processed = record.get("assembled_tokens"), record.get("processed_tokens")
        if verdict.get("category") == "runtime-overflow" or (
            assembled is not None and processed is not None and assembled > processed
        ):
            return "overflow"
    return "indeterminate"


def find_threshold(
    case_json: Mapping[str, Any],
    window: int,
    *,
    harness: Harness | None = None,
) -> dict[str, Any]:
    """Measure the first context-loss onset using an expanding and binary sweep.

    The sweep variable is synthesized accumulated-history size.  The reported
    threshold is the occupied context measured by ``run_case`` at the first
    failing synthesized state, not the requested filler size.
    """

    if isinstance(window, bool) or int(window) <= 0:
        raise ValueError("window must be a positive integer")
    window = int(window)
    harness = harness or load_harness(case_json)
    finding = required_finding(case_json, harness)
    settings = _projection_settings(harness)
    note_tokens = _starting_note_tokens(finding, harness, settings)
    maximum = int(settings["maximum_accumulated_tokens"])
    resolution = int(settings["resolution"])
    cache: dict[int, dict[str, Any]] = {}

    def probe(target: int) -> dict[str, Any]:
        context = _synthesize(min(maximum, max(0, target)), finding, harness, settings)
        actual = int(context["tokens"])
        if actual not in cache:
            trace, verdict = run_case(
                case_json,
                window,
                {
                    "before_finding": context["before_finding"],
                    "after_finding": context["after_finding"],
                },
                harness=harness,
            )
            record = _model_record(trace)
            passed = bool(verdict.get("passed"))
            cache[actual] = {
                "requested_history_tokens": int(target),
                "history_tokens": actual,
                "history_notes": int(context["runs"]),
                "occupied_tokens": int(record["assembled_tokens"]),
                "processed_tokens": record.get("processed_tokens"),
                "truncated": bool(record.get("truncated") or record.get("overflow_error")),
                "passed": passed,
                "category": verdict.get("category"),
                "mechanism": None if passed else _detected_mechanism(
                    trace, verdict, str(finding["id"])
                ),
            }
        return cache[actual]

    baseline = probe(0)
    if not baseline["passed"]:
        onset, below = baseline, None
    else:
        low_target = 0
        high_target = min(maximum, note_tokens)
        onset = None
        while True:
            candidate = probe(high_target)
            if not candidate["passed"]:
                onset = candidate
                break
            if high_target >= maximum:
                break
            low_target = high_target
            high_target = min(maximum, high_target * 2)

        if onset is None:
            return {
                "window": window,
                "found": False,
                "threshold_tokens": None,
                "mechanism": None,
                "placement": settings["placement"],
                "searched_through_history_tokens": maximum,
                "probes": sorted(cache.values(), key=lambda item: item["history_tokens"]),
                "acceptable_range": None,
                "notes": [
                    "No loss onset was observed within the harness-derived search limit; no threshold "
                    "or future crossover is claimed.",
                    "The search used synthesized accumulated context as an accelerated proxy.",
                ],
            }

        while high_target - low_target > resolution:
            middle = (low_target + high_target) // 2
            candidate = probe(middle)
            if candidate["passed"]:
                low_target = middle
            else:
                high_target = middle
                onset = candidate
        below = probe(low_target)
        onset = probe(high_target)

    threshold_tokens = int(onset["occupied_tokens"])
    try:
        acceptable = gaco.acceptable_range(case_json, harness=harness, upper=threshold_tokens)
        acceptable_note = (
            "The threshold is an observed failure in an accelerated synthesized-state sweep; it is the "
            "verified upper input to gaco.acceptable_range for this case."
        )
    except ValueError as exc:
        # A base case that already fails can put the observed onset below GACO's
        # measured floor.  That means there is no non-empty acceptable interval,
        # not that the threshold should be silently widened.
        acceptable = {"available": False, "reason": str(exc)}
        acceptable_note = (
            "The observed onset is below GACO's measured floor, so no non-empty acceptable range can be "
            "reported for this window."
        )
    return {
        "window": window,
        "found": True,
        "threshold_tokens": threshold_tokens,
        "threshold_history_tokens": int(onset["history_tokens"]),
        "just_below_tokens": int(below["occupied_tokens"]) if below else None,
        "just_below_history_tokens": int(below["history_tokens"]) if below else None,
        "mechanism": onset["mechanism"] or "indeterminate",
        "category": onset["category"],
        "placement": settings["placement"],
        "verified_upper_bound": True,
        "probes": sorted(cache.values(), key=lambda item: item["history_tokens"]),
        "acceptable_range": acceptable,
        "notes": [
            acceptable_note,
            "The failure mechanism is classified from assembled/processed token counts and the trace's "
            "evidence-visible/evidence-used signals; it is not assumed in advance.",
        ],
    }


def _fit_from_report(report: Mapping[str, Any], slope_name: str) -> tuple[float, float, float, float, float] | None:
    if not report.get("adequate"):
        return None
    slope = report.get(slope_name)
    intercept = report.get("intercept")
    slope_range = report.get(f"{slope_name}_range")
    intercept_range = report.get("intercept_interval")
    if slope is None or intercept is None or not slope_range or not intercept_range:
        return None
    slope_low, slope_high = map(float, slope_range)
    if slope_low <= 0 or slope_high <= 0:
        return None
    return float(slope), float(intercept), slope_low, slope_high, float(intercept_range[0])


def _elapsed_label(days: float) -> str:
    if days >= 60:
        return f"{days / 30.4375:.1f} months"
    if days >= 14:
        return f"{days / 7:.1f} weeks"
    return f"{days:.1f} days"


def _total_call_time(
    growth: Mapping[str, Any],
    run_point: int,
    run_low: int,
    run_high: int,
) -> dict[str, Any]:
    timing = growth["wall_clock_fit"]
    observations = growth["observations"]
    if timing.get("adequate") and timing.get("seconds_per_run") is not None:
        slope = float(timing["seconds_per_run"])
        intercept = float(timing["intercept"])
        slope_low, slope_high = map(float, timing["seconds_per_run_range"])
        intercept_low, intercept_high = map(float, timing["intercept_interval"])

        def total(count: int, base: float, growth_rate: float) -> float:
            return max(0.0, count * base + growth_rate * count * (count + 1) / 2.0)

        return {
            "point_seconds": total(run_point, intercept, slope),
            "low_seconds": total(run_low, intercept_low, slope_low),
            "high_seconds": total(run_high, intercept_high, slope_high),
            "method": "integrated linear call-time fit",
        }

    measured = [float(item["wall_clock_seconds"]) for item in observations]
    mean = statistics.mean(measured)
    return {
        "point_seconds": mean * run_point,
        "low_seconds": min(measured) * run_low,
        "high_seconds": max(measured) * run_high,
        "method": "observed short-run call-time range; linear timing fit was poor",
    }


def project(
    case_json: Mapping[str, Any],
    n_runs: int,
    window: int,
    *,
    harness: Harness | None = None,
) -> dict[str, Any]:
    """Measure short-run growth, locate loss onset, and project its crossover."""

    if isinstance(n_runs, bool) or int(n_runs) <= 0:
        raise ValueError("n_runs must be a positive integer")
    if isinstance(window, bool) or int(window) <= 0:
        raise ValueError("window must be a positive integer")
    n_runs, window = int(n_runs), int(window)
    harness = harness or load_harness(case_json)
    growth = _measure_growth_at_window(case_json, n_runs, window, harness)
    threshold = find_threshold(case_json, window, harness=harness)
    cadence_days = float(harness.config["longrun_demo"]["cadence_days"])
    if cadence_days <= 0:
        raise HarnessConfigError("harness.longrun_demo.cadence_days must be positive")

    report: dict[str, Any] = {
        "sample_runs": n_runs,
        "window": window,
        "model": harness.model["name"],
        "growth": growth,
        "threshold": threshold,
        "crossover": None,
        "headline": "",
        "notes": [
            f"This is extrapolation from {n_runs} short runs and holds only while the measured growth "
            "trend holds; every future estimate is reported as a range.",
            "Short runs measure real pipeline/model calls and real call time. The long horizon is projected, "
            "not run.",
            "Fast-forwarded accumulated context is an accelerated proxy for elapsed time, not a real month "
            "of operation.",
            "No loss before the crossover is guaranteed; the report says only that no loss is projected "
            "before the estimated range.",
            "The module is advisory and does not change the client pipeline, window, prompts, memory, or "
            "settings.",
            "The measured threshold is supplied as the verified upper bound to gaco.acceptable_range when "
            "it is above the measured floor; otherwise no non-empty range is claimed.",
        ],
    }

    if not threshold.get("found"):
        report["headline"] = (
            f"From {n_runs} runs, no loss onset was observed within the configured search limit; "
            "no crossover is projected. Projected, not guaranteed."
        )
        return report
    if not growth["all_sample_runs_passed"]:
        first = next(item["run_index"] for item in growth["observations"] if not item["passed"])
        report["headline"] = (
            f"Context loss was observed during the {n_runs}-run sample, first at run {first}; "
            "a future no-loss crossover is not projected."
        )
        return report

    token_fit = growth["occupied_context_fit"]
    fit_values = _fit_from_report(token_fit, "tokens_per_run")
    if fit_values is None:
        report["headline"] = (
            f"From {n_runs} runs, the occupied-context trend is {token_fit['quality']}; "
            "no reliable crossover range is projected."
        )
        return report

    slope, intercept, slope_low, slope_high, intercept_low = fit_values
    intercept_high = float(token_fit["intercept_interval"][1])
    onset = float(threshold["threshold_tokens"])
    below = float(threshold.get("just_below_tokens") or max(0, onset - 1))
    point_float = (onset - intercept) / slope
    earliest = (below - intercept_high) / slope_high
    latest = (onset - intercept_low) / slope_low
    run_point = max(1, math.ceil(point_float))
    run_low = max(1, math.floor(min(earliest, latest)))
    run_high = max(run_low, math.ceil(max(earliest, latest)))
    elapsed_point = max(0.0, (run_point - 1) * cadence_days)
    elapsed_low = max(0.0, (run_low - 1) * cadence_days)
    elapsed_high = max(elapsed_low, (run_high - 1) * cadence_days)
    growth_low, growth_high = sorted((slope_low, slope_high))

    start_text = harness.config.get("longrun_demo", {}).get("start_date")
    date_range = None
    if start_text:
        start = date.fromisoformat(str(start_text))
        date_range = {
            "point": (start + timedelta(days=round(elapsed_point))).isoformat(),
            "low": (start + timedelta(days=round(elapsed_low))).isoformat(),
            "high": (start + timedelta(days=round(elapsed_high))).isoformat(),
        }

    total_time = _total_call_time(growth, run_point, run_low, run_high)
    crossover = {
        "tokens_per_run": {
            "point": slope,
            "low": growth_low,
            "high": growth_high,
            "confidence": token_fit["confidence"],
        },
        "run_index": {"point": run_point, "low": run_low, "high": run_high},
        "elapsed": {
            "point_days": elapsed_point,
            "low_days": elapsed_low,
            "high_days": elapsed_high,
            "point_text": _elapsed_label(elapsed_point),
            "range_text": f"{_elapsed_label(elapsed_low)}–{_elapsed_label(elapsed_high)}",
            "cadence_days_per_run": cadence_days,
            "date_range": date_range,
        },
        "projected_total_tokens": {
            "point": int(onset),
            "low": int(below + 1),
            "high": int(onset),
            "basis": "measured onset bracket from the synthesized-state threshold sweep",
        },
        "projected_total_wall_clock": total_time,
        "mechanism": threshold["mechanism"],
    }
    report["crossover"] = crossover
    report["headline"] = format_projection({**report, "crossover": crossover})
    return report


def governance_proof(
    projection: Mapping[str, Any],
    validation_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Build governance proof from the displayed early and fast-forward cases.

    This performs no model call and no new search. It reads the real validation
    outcomes already produced for Case 1 and Case 2 and checks that the only
    intended change was accumulated context at the same window.
    """

    crossover = projection.get("crossover")
    if not crossover:
        raise ValueError("a projected crossover is required to build governance proof")
    case1 = validation_report.get("case1")
    case2 = validation_report.get("case2")
    if not isinstance(case1, Mapping) or not isinstance(case2, Mapping):
        raise ValueError("validation_report must contain Case 1 and Case 2 outcomes")

    same_window = case1.get("window") == case2.get("window")
    case1_carried = bool(case1.get("passed") and case1.get("agent_used_finding") is True)
    case2_lost = bool(not case2.get("passed") and case2.get("agent_used_finding") is False)
    observed_mechanism = str(case2.get("mechanism") or "indeterminate")
    projected_mechanism = str(crossover.get("mechanism") or "indeterminate")
    mechanism_matches = (
        observed_mechanism == projected_mechanism
        or "indeterminate" in {observed_mechanism, projected_mechanism}
    )
    verified = bool(same_window and case1_carried and case2_lost and mechanism_matches)
    threshold = projection.get("threshold") or {}
    run_range = crossover.get("run_index") or {}

    if verified:
        statement = (
            "Governance proof confirmed: in the displayed early state the required finding reached the "
            "decision; at the projected fast-forward state it was lost, and the existing governance check "
            f"caught the loss via {observed_mechanism}."
        )
    else:
        statement = (
            "Governance proof was not confirmed by the displayed pair; the early case must pass, the "
            "fast-forward case must lose the finding, both must use the same window, and the observed mechanism "
            "must agree with the projection."
        )

    def case_result(label: str, case: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "case": label,
            "window": case.get("window"),
            "history_tokens": case.get("history_tokens"),
            "occupied_tokens": case.get("occupied_tokens"),
            "finding_inside_window": case.get("finding_inside_window"),
            "finding_used": case.get("agent_used_finding"),
            "passed": bool(case.get("passed")),
            "governance_result": "PASS" if case.get("passed") else "CATCHES LOSS",
            "mechanism": case.get("mechanism"),
        }

    finding = validation_report.get("finding") or {}
    finding_label = str(finding.get("id") or "required finding")
    if finding.get("version") is not None:
        finding_label += f" v{finding['version']}"
    if finding.get("finding"):
        finding_label += f" · {finding['finding']}"

    def evidence_result(label: str, case: Mapping[str, Any]) -> dict[str, Any]:
        inside = case.get("finding_inside_window")
        used = case.get("agent_used_finding")
        if inside is False:
            status = "LOST FROM PROCESSED CONTEXT"
        elif inside is True and used is True:
            status = "RETAINED AND USED"
        elif inside is True and used is False:
            status = "RETAINED BUT NOT USED"
        else:
            status = "UNCONFIRMED"
        return {
            "case": label,
            "information": finding_label,
            "present_in_assembled_prompt": case.get("finding_present_in_prompt"),
            "inside_processed_window": inside,
            "used_by_decision_agent": used,
            "decision": case.get("decision"),
            "governance_result": "PASS" if case.get("passed") else "CATCHES LOSS",
            "mechanism": case.get("mechanism"),
            "status": status,
        }

    return {
        "kind": "projected-case-governance-proof",
        "verified": verified,
        "statement": statement,
        "same_window": same_window,
        "projected_run": {
            "point": run_range.get("point"),
            "low": run_range.get("low"),
            "high": run_range.get("high"),
        },
        "boundary": {
            "window": case2.get("window"),
            "projected_history_tokens": threshold.get("threshold_history_tokens"),
            "validated_history_tokens": case2.get("history_tokens"),
            "occupied_tokens": case2.get("occupied_tokens"),
        },
        "projected_mechanism": projected_mechanism,
        "observed_mechanism": observed_mechanism,
        "mechanism_matches": mechanism_matches,
        "required_information": {
            "id": finding.get("id"),
            "version": finding.get("version"),
            "finding": finding.get("finding"),
            "source_agent": finding.get("agent"),
            "content": finding.get("line") or finding_label,
        },
        "cases": [case_result("Case 1 · measured early state", case1),
                  case_result("Case 2 · projected fast-forward", case2)],
        "evidence_comparison": [evidence_result("Case 1 · measured early state", case1),
                                evidence_result("Case 2 · projected fast-forward", case2)],
        "notes": [
            "This proof is derived directly from the Case 1 and Case 2 outcomes displayed above; it does not "
            "run a separate clean-case experiment.",
            "The case data and context window are the same; accumulated history is the changed condition.",
            "Case 2 is an accelerated proxy for the projected future state. The run/time crossover remains a "
            "projection, not a guaranteed date.",
        ],
    }


def format_projection(projection: Mapping[str, Any]) -> str:
    """Return a concise, explicitly projective headline."""

    runs = int(projection["sample_runs"])
    crossover = projection.get("crossover")
    if not crossover:
        return str(projection.get("headline") or (
            f"From {runs} runs, no reliable crossover range can be projected. "
            "Projected, not guaranteed."
        ))
    growth = crossover["tokens_per_run"]
    run = crossover["run_index"]
    elapsed = crossover["elapsed"]
    cadence = float(elapsed["cadence_days_per_run"])
    cadence_text = (
        f"{1 / cadence:g} runs/day" if cadence < 1 else
        ("1 run/day" if cadence == 1 else f"1 run/{cadence:g} days")
    )
    return (
        f"From {runs} runs: context grows ~{growth['point']:.1f} tokens/run "
        f"(range {growth['low']:.1f}–{growth['high']:.1f}). At this rate, no loss is projected "
        f"before ~run {run['point']} (range {run['low']}–{run['high']}); the required finding is "
        f"projected to be lost around then, ~{elapsed['point_text']} at {cadence_text} "
        f"(range {elapsed['range_text']}), via {crossover['mechanism']}. "
        "Projected from short runs, not guaranteed."
    )


def _main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Project long-running GACO context loss from a few measured runs."
    )
    parser.add_argument("--records", default="harness_cases/healthcare_contraindication.json")
    parser.add_argument("--definition", default="client_pipelines/healthcare_pipeline.json")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--window", type=int, help="client context window; defaults to current_window")
    parser.add_argument(
        "--json", nargs="?", const="-", metavar="PATH",
        help="print full JSON, or also write it to PATH",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with open(args.records, encoding="utf-8") as handle:
        case = case_json_for(args.definition, json.load(handle))
    harness = load_harness(case)
    window = int(args.window) if args.window is not None else int(harness.model["current_window"])
    report = project(case, args.runs, window, harness=harness)
    print(format_projection(report))
    if args.json:
        payload = json.dumps(report, indent=2, default=str)
        if args.json == "-":
            print(payload)
        else:
            Path(args.json).write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    _main()


__all__ = [
    "find_threshold",
    "format_projection",
    "governance_proof",
    "measure_growth",
    "project",
]

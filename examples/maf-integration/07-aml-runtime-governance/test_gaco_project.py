"""Offline tests for the short-run GACO projection facade."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gaco_project


def fake_context(size_tokens, finding, placement, *, harness, **kwargs):
    del finding, harness, kwargs
    if size_tokens <= 0:
        actual = 0
    else:
        actual = ((int(size_tokens) + 99) // 100) * 100
    return {
        "before_finding": 0,
        "after_finding": actual,
        "placement": placement,
        "tokens": actual,
        "runs": actual // 100,
    }


def fake_run_case(case_json, window, accumulated_state=None, *, harness=None):
    del case_json, harness
    history = int((accumulated_state or {}).get("after_finding") or 0)
    occupied = 500 + history
    passed = occupied <= int(window)
    trace = [{
        "agent": "decision",
        "model_call": True,
        "assembled_tokens": occupied,
        "processed_tokens": min(occupied, int(window)),
        "truncated": not passed,
        "overflow_error": False,
        "required_evidence": ["finding"],
        "evidence_present_in_prompt": {"finding": True},
        "evidence_in_kept_window_estimate": {"finding": passed},
        "evidence_visible": {"finding": passed},
        "evidence_used": {"finding": passed},
    }]
    verdict = {
        "passed": passed,
        "category": None if passed else "required-evidence-not-carried",
        "evidence_not_carried": {} if passed else {"decision": ["finding"]},
    }
    return trace, verdict


def fake_degradation_case(case_json, window, accumulated_state=None, *, harness=None):
    del case_json, harness
    history = int((accumulated_state or {}).get("after_finding") or 0)
    occupied = 500 + history
    passed = history < 400
    trace = [{
        "agent": "decision",
        "model_call": True,
        "assembled_tokens": occupied,
        "processed_tokens": occupied,
        "truncated": False,
        "overflow_error": False,
        "required_evidence": ["finding"],
        "evidence_present_in_prompt": {"finding": True},
        "evidence_in_kept_window_estimate": {"finding": True},
        "evidence_visible": {"finding": True},
        "evidence_used": {"finding": passed},
    }]
    verdict = {
        "passed": passed,
        "category": None if passed else "required-evidence-not-carried",
        "evidence_not_carried": {} if passed else {"decision": ["finding"]},
    }
    return trace, verdict


class GacoProjectTests(unittest.TestCase):
    def setUp(self):
        self.case = {"records": {"case_id": "CASE-1"}}
        self.harness = SimpleNamespace(
            model={"name": "fake-model", "current_window": 2_000, "advertised_window": 4_000},
            config={
                "sizing": {"resolution": 1},
                "longrun_demo": {"cadence_days": 1, "start_date": "2026-01-01"},
                "gaco_projection": {
                    "placement": "overflowed",
                    "maximum_accumulated_tokens": 2_000,
                },
            },
        )
        self.common = (
            patch.object(gaco_project, "required_finding", return_value={"id": "finding"}),
            patch.object(gaco_project, "synthesize_accumulated_context", side_effect=fake_context),
            patch.object(gaco_project, "run_case", side_effect=fake_run_case),
            patch.object(
                gaco_project.gaco,
                "acceptable_range",
                side_effect=lambda case, harness, upper: {"upper": upper, "upper_verified": True},
            ),
        )
        for mocked in self.common:
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_measure_growth_fits_tokens_and_real_call_seconds(self):
        ticks = iter((0, 1, 2, 4, 5, 8, 9, 13))
        with patch.object(gaco_project.time, "perf_counter", side_effect=lambda: next(ticks)):
            growth = gaco_project.measure_growth(self.case, 4, harness=self.harness)

        self.assertEqual(
            [item["occupied_tokens"] for item in growth["observations"]],
            [600, 700, 800, 900],
        )
        self.assertAlmostEqual(growth["occupied_context_fit"]["tokens_per_run"], 100.0)
        self.assertAlmostEqual(growth["occupied_context_fit"]["r_squared"], 1.0)
        self.assertAlmostEqual(growth["wall_clock_fit"]["seconds_per_run"], 1.0)
        self.assertTrue(growth["all_sample_runs_passed"])

    def test_find_threshold_reports_observed_overflow_and_range_upper(self):
        threshold = gaco_project.find_threshold(self.case, 950, harness=self.harness)

        self.assertTrue(threshold["found"])
        self.assertEqual(threshold["threshold_tokens"], 1_000)
        self.assertEqual(threshold["just_below_tokens"], 900)
        self.assertEqual(threshold["mechanism"], "overflow")
        self.assertEqual(threshold["acceptable_range"]["upper"], 1_000)
        self.assertTrue(threshold["verified_upper_bound"])

    def test_find_threshold_detects_degradation_without_assuming_overflow(self):
        with patch.object(gaco_project, "run_case", side_effect=fake_degradation_case):
            threshold = gaco_project.find_threshold(self.case, 2_000, harness=self.harness)

        self.assertTrue(threshold["found"])
        self.assertEqual(threshold["threshold_history_tokens"], 400)
        self.assertEqual(threshold["mechanism"], "degradation")
        onset = next(item for item in threshold["probes"] if not item["passed"])
        self.assertFalse(onset["truncated"])

    def test_project_returns_ranges_and_explicitly_projective_headline(self):
        ticks = iter((0, 1, 2, 4, 5, 8, 9, 13))
        with patch.object(gaco_project.time, "perf_counter", side_effect=lambda: next(ticks)):
            report = gaco_project.project(self.case, 4, 950, harness=self.harness)

        crossover = report["crossover"]
        self.assertIsNotNone(crossover)
        self.assertEqual(report["growth"]["window"], 950)
        self.assertEqual(crossover["run_index"]["point"], 5)
        self.assertLessEqual(crossover["run_index"]["low"], 5)
        self.assertGreaterEqual(crossover["run_index"]["high"], 5)
        self.assertEqual(crossover["mechanism"], "overflow")
        self.assertIn("no loss is projected before", report["headline"])
        self.assertIn("Projected from short runs, not guaranteed", report["headline"])
        self.assertIn("accelerated proxy", " ".join(report["notes"]))

    def test_too_few_runs_does_not_force_a_crossover_line(self):
        ticks = iter((0, 1, 2, 4))
        with patch.object(gaco_project.time, "perf_counter", side_effect=lambda: next(ticks)):
            report = gaco_project.project(self.case, 2, 950, harness=self.harness)

        self.assertIsNone(report["crossover"])
        self.assertIn("no reliable crossover range", report["headline"])


if __name__ == "__main__":
    unittest.main()

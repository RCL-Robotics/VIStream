#!/usr/bin/env python3

import unittest

from validate_async_inference_log import GENERIC_RUNTIME_ERROR, validate_log_text


class ValidateAsyncInferenceLogTest(unittest.TestCase):
    def test_accepts_capacity_one_handoff_and_stale_drop(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=10 current_seq=11 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=submit source=1.200000 current=1.300000 source_seq=12 current_seq=13 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=2
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=10 current_seq=13 lag_optimizer_frames=3 age_sec=0.300000 service_sec=0.150000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
[OPT-PC-ASYNC] event=inflight_stale source=1.200000 current=1.800000 source_seq=12 current_seq=18 lag_optimizer_frames=6 age_sec=0.600000 reason=optimizer_frame_lag action=drain_without_injection
[OPT-PC-ASYNC] event=complete source=1.200000 current=1.800000 source_seq=12 current_seq=18 lag_optimizer_frames=6 age_sec=0.600000 service_sec=0.500000 status=dropped reason=optimizer_frame_lag completed_total=2 applied_total=1 klt_only_total=0 dropped_total=1
"""
        summary = validate_log_text(text)
        self.assertTrue(summary["valid"], summary["errors"])
        self.assertEqual(summary["submitted"], 2)
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(summary["accepted_lag_frames_max"], 3)

    def test_rejects_an_applied_result_outside_freshness_limit(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.600000 source_seq=1 current_seq=6 lag_optimizer_frames=5 age_sec=0.600000 service_sec=0.200000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertTrue(any("accepted completion lag" in error for error in summary["errors"]))
        self.assertTrue(any("accepted completion age" in error for error in summary["errors"]))

    def test_accepts_inclusive_completion_freshness_boundaries(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=10 current_seq=11 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.500000 source_seq=10 current_seq=14 lag_optimizer_frames=4 age_sec=0.500000 service_sec=0.400000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
"""
        summary = validate_log_text(text)
        self.assertTrue(summary["valid"], summary["errors"])
        self.assertEqual(summary["accepted_lag_frames_max"], 4)
        self.assertEqual(summary["accepted_age_seconds_max"], 0.5)

    def test_rejects_duplicate_completion_and_reset_failure(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=1 current_seq=4 lag_optimizer_frames=3 age_sec=0.300000 service_sec=0.200000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.400000 source_seq=1 current_seq=5 lag_optimizer_frames=4 age_sec=0.400000 service_sec=0.300000 status=applied reason=model_observation_recorded completed_total=2 applied_total=2 klt_only_total=0 dropped_total=0
[FF3D-STREAM]: reset barrier epoch=2 timed out after 10.00s; client remains closed
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertTrue(any("duplicate completion" in error for error in summary["errors"]))
        self.assertTrue(any("reset barrier failure" in error for error in summary["errors"]))

    def test_requires_at_least_one_applied_result_by_default(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.600000 source_seq=1 current_seq=6 lag_optimizer_frames=5 age_sec=0.600000 service_sec=0.200000 status=dropped reason=optimizer_frame_lag completed_total=1 applied_total=0 klt_only_total=0 dropped_total=1
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertIn("no asynchronous inference result was applied", summary["errors"])
        self.assertTrue(validate_log_text(text, require_applied=False)["valid"])

    def test_rejects_counter_and_frame_geometry_mismatches(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=3 lag_optimizer_frames=1 age_sec=0.200000 submitted_total=7
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=9 current_seq=4 lag_optimizer_frames=3 age_sec=0.300000 service_sec=0.200000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertTrue(any("current_seq-source_seq" in error for error in summary["errors"]))
        self.assertTrue(any("current-source" in error for error in summary["errors"]))
        self.assertTrue(any("does not match submit source_seq" in error for error in summary["errors"]))
        self.assertTrue(any("observed event total" in error for error in summary["errors"]))

    def test_rejects_stale_event_without_capacity_one_owner(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=inflight_stale source=2.000000 current=2.500000 source_seq=2 current_seq=7 lag_optimizer_frames=5 age_sec=0.500000 reason=optimizer_frame_lag action=drain_without_injection
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=1 current_seq=4 lag_optimizer_frames=3 age_sec=0.300000 service_sec=0.200000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertTrue(any("not the active capacity-one owner" in error for error in summary["errors"]))

    def test_runtime_severity_ignores_metric_error_labels(self):
        self.assertTrue(GENERIC_RUNTIME_ERROR.search("[ERROR] runtime failed"))
        for line in ("mean error: 0.01", "Reprojection Error: 0.2"):
            self.assertIsNone(GENERIC_RUNTIME_ERROR.search(line))

    def test_rejects_stale_outstanding_request_without_terminal(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=1 current_seq=4 lag_optimizer_frames=3 age_sec=0.300000 service_sec=0.200000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
[OPT-PC-ASYNC] event=submit source=2.000000 current=2.100000 source_seq=10 current_seq=11 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=2
[OPT-PC-ASYNC] event=inflight_stale source=2.000000 current=2.500000 source_seq=10 current_seq=15 lag_optimizer_frames=5 age_sec=0.500000 reason=optimizer_frame_lag action=drain_without_injection
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertTrue(
            any("never reached a terminal" in error for error in summary["errors"])
        )

    def test_rejects_explicit_server_terminal_failure(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[FF3D-STREAM]: keyframe 1.000000 reached a failed/incomplete server terminal
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=1 current_seq=4 lag_optimizer_frames=3 age_sec=0.300000 service_sec=0.200000 status=dropped reason=transport_incomplete completed_total=1 applied_total=0 klt_only_total=0 dropped_total=1
"""
        summary = validate_log_text(text, require_applied=False)
        self.assertFalse(summary["valid"])
        self.assertTrue(
            any("transport failure" in error for error in summary["errors"])
        )

    def test_rejects_transport_watchdog_expiry(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[FF3D-STREAM]: keyframe 1.000000 still pending after 10.00s (submitted once)
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.600000 source_seq=1 current_seq=6 lag_optimizer_frames=5 age_sec=0.600000 service_sec=10.000000 status=dropped reason=transport_incomplete completed_total=1 applied_total=0 klt_only_total=0 dropped_total=1
"""
        summary = validate_log_text(text, require_applied=False)
        self.assertFalse(summary["valid"])
        self.assertTrue(
            any("transport failure" in error for error in summary["errors"])
        )

    def test_rejects_structured_apply_and_transport_failure_reasons(self):
        for reason in (
            "apply_failed",
            "missing_manager_owner",
            "timestamp_mismatch",
            "transport_incomplete",
        ):
            with self.subTest(reason=reason):
                text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=1 current_seq=3 lag_optimizer_frames=2 age_sec=0.300000 service_sec=0.200000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
[OPT-PC-ASYNC] event=submit source=2.000000 current=2.100000 source_seq=4 current_seq=5 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=2
[OPT-PC-ASYNC] event=complete source=2.000000 current=2.300000 source_seq=4 current_seq=6 lag_optimizer_frames=2 age_sec=0.300000 service_sec=0.200000 status=dropped reason={reason} completed_total=2 applied_total=1 klt_only_total=0 dropped_total=1
""".format(reason=reason)
                summary = validate_log_text(text)
                self.assertFalse(summary["valid"])
                self.assertTrue(
                    any(
                        "failure reason" in error for error in summary["errors"]
                    )
                )

    def test_rejects_unexpected_status_reason_mapping(self):
        text = """
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=1 current_seq=3 lag_optimizer_frames=2 age_sec=0.300000 service_sec=0.200000 status=applied reason=optimizer_frame_lag completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertTrue(
            any("unexpected reason" in error for error in summary["errors"])
        )

    def test_rejects_generic_runtime_error_severity(self):
        text = """
[ERROR] arbitrary model protocol failure
[OPT-PC-ASYNC] event=submit source=1.000000 current=1.100000 source_seq=1 current_seq=2 lag_optimizer_frames=1 age_sec=0.100000 submitted_total=1
[OPT-PC-ASYNC] event=complete source=1.000000 current=1.300000 source_seq=1 current_seq=3 lag_optimizer_frames=2 age_sec=0.300000 service_sec=0.200000 status=applied reason=model_observation_recorded completed_total=1 applied_total=1 klt_only_total=0 dropped_total=0
"""
        summary = validate_log_text(text)
        self.assertFalse(summary["valid"])
        self.assertTrue(
            any("runtime error severity" in error for error in summary["errors"])
        )


if __name__ == "__main__":
    unittest.main()

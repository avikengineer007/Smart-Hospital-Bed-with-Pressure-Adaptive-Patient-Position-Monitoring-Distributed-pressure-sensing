"""Tests for Phase 6: End-to-end integration demo."""

from src.main import run_demo


def test_end_to_end_demo_meets_acceptance_targets():
    report = run_demo()
    assert report["feature_accuracy_unseen"] >= 90.0
    assert report["cnn_accuracy_unseen"] >= 90.0
    for pos, pct in report["peak_pressure_reduction_pct"].items():
        assert pct > 0.0, f"Expected positive pressure reduction for {pos}"
    assert all(report["fault_safe_state_verified"].values())

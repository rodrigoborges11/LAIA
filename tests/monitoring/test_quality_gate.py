"""Tests for quality gate logic (unit tests without MLflow)."""

from unittest.mock import MagicMock, patch

import mlflow

from monitoring.quality_gate import (
    ABSOLUTE_MIN,
    CV_MIN,
    REGRESSION_TOLERANCE,
    SEVERE_MIN,
    evaluate_gate,
    get_cv_fold_metrics,
)


class MockRun:
    def __init__(self, metrics: dict):
        self.data = MagicMock()
        self.data.metrics = metrics


class MockClient:
    def __init__(self, runs: dict, versions: list):
        self._runs = runs
        self._versions = versions

    def get_run(self, run_id: str):
        return self._runs.get(run_id)

    def get_model_version_by_alias(self, model_name: str, alias: str):
        # Look for a version with this alias
        for v in self._versions:
            if alias == "production" and v.version == "1":
                return v
            if alias == "staging" and v.version == "2":
                return v
        raise mlflow.exceptions.MlflowException(f"Alias {alias} not found")

    def search_model_versions(self, filter_string: str):
        return self._versions


def test_evaluate_gate_passes_all_checks():
    """All checks pass with good metrics and CV folds (1-indexed)."""
    run_id = "test_run"
    mock_run = MockRun(
        {
            "test_macro_f1": 0.38,
            "test_f1_severe_delay": 0.20,
            "cv_fold_1_macro_f1": 0.35,
            "cv_fold_2_macro_f1": 0.36,
            "cv_fold_3_macro_f1": 0.34,
            "cv_fold_4_macro_f1": 0.35,
            "cv_fold_5_macro_f1": 0.36,
        }
    )
    mock_prod_run = MockRun({"test_macro_f1": 0.37})
    mock_versions = [
        MagicMock(version="1", run_id="prod_run"),
        MagicMock(version="2", run_id="test_run"),
    ]
    client = MockClient(
        {"test_run": mock_run, "prod_run": mock_prod_run}, mock_versions
    )

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is True
    assert result.checks["absolute_min"][0] is True
    assert result.checks["no_regression"][0] is True
    assert result.checks["severe_min"][0] is True
    assert result.checks["cv_stability"][0] is True


def test_evaluate_gate_fails_absolute_min():
    """Fails when macro_f1 below absolute minimum."""
    run_id = "test_run"
    mock_run = MockRun(
        {
            "macro_f1": 0.30,  # Below 0.35
            "f1_severe_delay": 0.20,
        }
    )
    client = MockClient({"test_run": mock_run}, [])

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is False
    assert result.checks["absolute_min"][0] is False
    assert "0.3000" in result.checks["absolute_min"][1]


def test_evaluate_gate_fails_severe_min():
    """Fails when severe class F1 too low."""
    run_id = "test_run"
    mock_run = MockRun(
        {
            "macro_f1": 0.38,
            "f1_severe_delay": 0.10,  # Below 0.15
        }
    )
    client = MockClient({"test_run": mock_run}, [])

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is False
    assert result.checks["severe_min"][0] is False


def test_evaluate_gate_fails_regression():
    """Fails when macro_f1 regresses vs production."""
    run_id = "test_run"
    mock_run = MockRun(
        {
            "macro_f1": 0.35,  # production is 0.37, so 0.35 < 0.37 - 0.01 = 0.36
            "f1_severe_delay": 0.20,
        }
    )
    mock_prod_run = MockRun({"macro_f1": 0.37})
    mock_versions = [
        MagicMock(version="1", run_id="prod_run"),
        MagicMock(version="2", run_id="test_run"),
    ]
    client = MockClient(
        {"test_run": mock_run, "prod_run": mock_prod_run}, mock_versions
    )

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is False
    assert result.checks["no_regression"][0] is False


def test_evaluate_gate_fails_cv_stability():
    """Fails when a CV fold is below minimum."""
    run_id = "test_run"
    mock_run = MockRun(
        {
            "macro_f1": 0.38,
            "f1_severe_delay": 0.20,
            "cv_fold_0_macro_f1": 0.35,
            "cv_fold_1_macro_f1": 0.30,  # Below 0.32
            "cv_fold_2_macro_f1": 0.36,
        }
    )
    client = MockClient({"test_run": mock_run}, [])

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is False
    assert result.checks["cv_stability"][0] is False


def test_evaluate_gate_no_production_model_fails_without_cv():
    """Fails when no production model AND no CV folds (CV is required)."""
    run_id = "test_run"
    mock_run = MockRun(
        {
            "test_macro_f1": 0.38,
            "test_f1_severe_delay": 0.20,
        }
    )
    client = MockClient({"test_run": mock_run}, [])

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is False
    assert result.checks["no_regression"][0] is True
    assert result.checks["cv_stability"][0] is False
    assert "No CV folds logged" in result.checks["cv_stability"][1]


def test_evaluate_gate_no_cv_folds_fails():
    """Fails when no CV folds logged (CV is required)."""
    run_id = "test_run"
    mock_run = MockRun(
        {
            "test_macro_f1": 0.38,
            "test_f1_severe_delay": 0.20,
            # No cv_fold_* metrics
        }
    )
    client = MockClient({"test_run": mock_run}, [])

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is False
    assert result.checks["cv_stability"][0] is False
    assert "No CV folds logged" in result.checks["cv_stability"][1]


def test_get_cv_fold_metrics():
    """Extract CV fold metrics correctly."""
    mock_run = MockRun(
        {
            "cv_fold_0_macro_f1": 0.35,
            "cv_fold_1_macro_f1": 0.36,
            "cv_fold_2_macro_f1": 0.34,
            "macro_f1": 0.38,
        }
    )
    client = MockClient({"test_run": mock_run}, [])

    folds = get_cv_fold_metrics("test_run", client)

    assert folds == [0.34, 0.35, 0.36]  # Sorted


def test_evaluate_gate_final_model_uses_test_metrics():
    """Final model run uses test_macro_f1 and test_f1_severe_delay with 5 CV folds."""
    run_id = "final_run"
    mock_run = MockRun(
        {
            "test_macro_f1": 0.38,  # Final model evaluated on test
            "test_f1_severe_delay": 0.18,
            "cv_fold_1_macro_f1": 0.35,
            "cv_fold_2_macro_f1": 0.36,
            "cv_fold_3_macro_f1": 0.34,
            "cv_fold_4_macro_f1": 0.35,
            "cv_fold_5_macro_f1": 0.36,
        }
    )
    # Production also has test_ metrics
    mock_prod_run = MockRun({"test_macro_f1": 0.37})
    mock_versions = [
        MagicMock(version="1", run_id="prod_run"),
        MagicMock(version="2", run_id="final_run"),
    ]
    client = MockClient(
        {"final_run": mock_run, "prod_run": mock_prod_run}, mock_versions
    )

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is True
    # Check it used test_ metrics
    assert "test_macro_f1" in result.checks["absolute_min"][1]
    assert "test_f1_severe_delay" in result.checks["severe_min"][1]
    assert "test_macro_f1" in result.checks["no_regression"][1]


def test_evaluate_gate_final_model_vs_regular_production():
    """Final model (test_*) vs production with regular macro_f1.

    Candidate has test_macro_f1 but production has macro_f1 ->
    re-evaluate production on candidate's test set.
    If re-evaluation fails (no real MLflow), fall back to skipping.
    """
    run_id = "final_run"
    mock_run = MockRun(
        {
            "test_macro_f1": 0.38,
            "test_f1_severe_delay": 0.18,
            "cv_fold_1_macro_f1": 0.35,
            "cv_fold_2_macro_f1": 0.36,
            "cv_fold_3_macro_f1": 0.34,
            "cv_fold_4_macro_f1": 0.35,
            "cv_fold_5_macro_f1": 0.36,
        }
    )
    # Production has regular macro_f1 (not test_)
    mock_prod_run = MockRun({"macro_f1": 0.37})
    mock_versions = [
        MagicMock(version="1", run_id="prod_run"),
        MagicMock(version="2", run_id="final_run"),
    ]
    client = MockClient(
        {"final_run": mock_run, "prod_run": mock_prod_run}, mock_versions
    )

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is True
    # New behavior: tries to re-evaluate production on test set.
    # Falls back to skipping with a warning message.
    assert "Skipping regression check" in result.checks["no_regression"][1]
    assert (
        "could not evaluate production on test set" in result.checks["no_regression"][1]
    )


def test_evaluate_gate_final_model_fails_absolute_min():
    """Final model fails if test_macro_f1 below threshold."""
    run_id = "final_run"
    mock_run = MockRun(
        {
            "test_macro_f1": 0.30,  # Below 0.35
            "test_f1_severe_delay": 0.18,
        }
    )
    client = MockClient({"final_run": mock_run}, [])

    result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is False
    assert result.checks["absolute_min"][0] is False
    assert "test_macro_f1=0.3000" in result.checks["absolute_min"][1]


def test_threshold_constants():
    """Verify threshold constants match plan."""
    assert ABSOLUTE_MIN == 0.35
    assert REGRESSION_TOLERANCE == 0.01
    assert SEVERE_MIN == 0.15
    assert CV_MIN == 0.32


def test_evaluate_gate_final_model_vs_regular_production_success():
    """Final model vs production with macro_f1 -> re-evaluation succeeds.

    Mocks evaluate_production_on_test_set directly to return controlled
    production metrics (~0.38 macro_f1, ~0.25 severe). Candidate gets 0.39
    macro_f1, 0.30 severe -> passes (0.39 > 0.38 - 0.01, 0.30 > 0.25 - 0.01).
    """
    run_id = "final_run"
    mock_run = MockRun(
        {
            "test_macro_f1": 0.39,
            "test_f1_severe_delay": 0.30,
            "cv_fold_1_macro_f1": 0.35,
            "cv_fold_2_macro_f1": 0.36,
            "cv_fold_3_macro_f1": 0.34,
            "cv_fold_4_macro_f1": 0.35,
            "cv_fold_5_macro_f1": 0.36,
        }
    )
    # Production has regular macro_f1 (not test_) - v4 trained on 2022 only
    mock_prod_run = MockRun({"macro_f1": 0.37})
    mock_versions = [
        MagicMock(version="1", run_id="prod_run"),
        MagicMock(version="2", run_id="final_run"),
    ]
    client = MockClient(
        {"final_run": mock_run, "prod_run": mock_prod_run}, mock_versions
    )

    with patch(
        "monitoring.quality_gate.evaluate_production_on_test_set",
        return_value=(0.38, 0.25, None),
    ):
        result = evaluate_gate(run_id, client, "flight-delay-classifier")

    assert result.passed is True
    # Re-evaluation succeeded -> compare with production's test_macro_f1
    assert "production(test_macro_f1" in result.checks["no_regression"][1]
    # Severe delay also checked on re-evaluated production
    assert "no_regression_severe" in result.checks
    assert result.checks["no_regression_severe"][0] is True

"""Quality gate for automated promotion to staging.

Checks if a training run meets the criteria for automatic promotion to staging:
- test_macro_f1 > ABSOLUTE_MIN (0.35)
- test_macro_f1 > current_production_test_macro_f1 - REGRESSION_TOLERANCE (0.01)
- test_f1_severe_delay > SEVERE_MIN (0.15)
- ALL CV folds macro_f1 > CV_MIN (0.32) — REQUIRED, not optional

Usage:
    python -m monitoring.quality_gate <run_id> [--promote]

Environment:
    MLFLOW_TRACKING_URI: MLflow server URI
    MLFLOW_MODEL_NAME: registered model name (default: flight-delay-classifier)
"""

import argparse
import os
import sys
from typing import NamedTuple

import mlflow
from mlflow.tracking import MlflowClient

# Quality gate thresholds
ABSOLUTE_MIN = 0.35
REGRESSION_TOLERANCE = 0.01
SEVERE_MIN = 0.15
CV_MIN = 0.32


class GateResult(NamedTuple):
    passed: bool
    checks: dict[str, tuple[bool, str]]


def get_run_metrics(run_id: str, client: MlflowClient) -> dict[str, float]:
    """Fetch metrics from a run."""
    run = client.get_run(run_id)
    return run.data.metrics


def get_cv_fold_metrics(run_id: str, client: MlflowClient) -> list[float]:
    """Extract CV fold macro-F1 metrics from a run.

    Expected metric names: cv_fold_1_macro_f1, cv_fold_2_macro_f1, ...
    """
    run = client.get_run(run_id)
    folds = []
    for k, v in run.data.metrics.items():
        if k.startswith("cv_fold_") and k.endswith("_macro_f1"):
            folds.append(float(v))
    return sorted(folds)


def _get_primary_macro_f1(metrics: dict[str, float]) -> tuple[float, str]:
    """Get the primary macro-F1 for evaluation.

    Uses test_macro_f1 for final model runs (trained on 2022+2023,
    evaluated on test jul-dec 2023), falls back to macro_f1 for regular
    runs with validation (jan-jun 2023). Returns (value, metric_name).
    """
    if "test_macro_f1" in metrics:
        return metrics["test_macro_f1"], "test_macro_f1"
    return metrics.get("macro_f1", 0.0), "macro_f1"


def _get_primary_severe_f1(metrics: dict[str, float]) -> tuple[float, str]:
    """Get the primary severe-delay F1 for evaluation.

    Uses test_f1_severe_delay for final model runs,
    falls back to f1_severe_delay for regular runs.
    Returns (value, metric_name).
    """
    if "test_f1_severe_delay" in metrics:
        return metrics["test_f1_severe_delay"], "test_f1_severe_delay"
    return metrics.get("f1_severe_delay", 0.0), "f1_severe_delay"


def get_production_primary_macro_f1(
    client: MlflowClient, model_name: str
) -> tuple[float | None, str | None]:
    """Get primary macro-F1 of current production model.

    Tries test_macro_f1 first (for final models), then macro_f1.
    Returns (value, metric_name) or (None, None).
    Only catches MlflowException (alias not found); other errors bubble up.
    """
    try:
        prod_version = client.get_model_version_by_alias(model_name, "production")
        prod_run = client.get_run(prod_version.run_id)
        prod_metrics = prod_run.data.metrics
        if "test_macro_f1" in prod_metrics:
            return prod_metrics["test_macro_f1"], "test_macro_f1"
        if "macro_f1" in prod_metrics:
            return prod_metrics["macro_f1"], "macro_f1"
        return None, None
    except mlflow.exceptions.MlflowException:
        return None, None


def evaluate_gate(
    run_id: str,
    client: MlflowClient,
    model_name: str,
) -> GateResult:
    """Evaluate all quality gate checks."""
    metrics = get_run_metrics(run_id, client)
    cv_folds = get_cv_fold_metrics(run_id, client)
    prod_f1, prod_metric = get_production_primary_macro_f1(client, model_name)

    # Detect if this is a final-model run (evaluated on test set)
    run_macro_f1, run_metric = _get_primary_macro_f1(metrics)
    run_severe_f1, severe_metric = _get_primary_severe_f1(metrics)

    checks = {}

    # 1. Absolute minimum
    checks["absolute_min"] = (
        run_macro_f1 > ABSOLUTE_MIN,
        f"{run_metric}={run_macro_f1:.4f} > {ABSOLUTE_MIN}",
    )

    # 2. No significant regression vs production
    # Only compare same metric type: test_macro_f1 vs test_macro_f1,
    # or macro_f1 vs macro_f1
    if prod_f1 is not None and prod_metric == run_metric:
        msg = (
            f"{run_metric}={run_macro_f1:.4f} > "
            f"production({prod_metric}={prod_f1:.4f}) - {REGRESSION_TOLERANCE}"
        )
        checks["no_regression"] = (
            run_macro_f1 > prod_f1 - REGRESSION_TOLERANCE,
            msg,
        )
    elif prod_f1 is not None:
        # Different metric types (e.g., run has test_macro_f1,
        # production has macro_f1)
        checks["no_regression"] = (
            True,
            "Skipping regression check: run uses "
            f"{run_metric}, production has {prod_metric} "
            "(different metric types)",
        )
    else:
        checks["no_regression"] = (
            True,
            "No production model yet, skipping regression check",
        )

    # 3. Severe class not collapsing
    checks["severe_min"] = (
        run_severe_f1 > SEVERE_MIN,
        f"{severe_metric}={run_severe_f1:.4f} > {SEVERE_MIN}",
    )

    # 4. All CV folds above minimum — REQUIRED, not optional
    if cv_folds:
        min_fold = min(cv_folds)
        folds_str = ", ".join(f"{f:.4f}" for f in cv_folds)
        msg = f"min CV fold macro_f1={min_fold:.4f} > {CV_MIN} (folds: [{folds_str}])"
        checks["cv_stability"] = (min_fold > CV_MIN, msg)
    else:
        # Run without CV should fail the gate
        msg = (
            "No CV folds logged (missing cv_fold_1_macro_f1 "
            "... cv_fold_5_macro_f1). Run with --cv flag."
        )
        checks["cv_stability"] = (False, msg)

    passed = all(v[0] for v in checks.values())
    return GateResult(passed=passed, checks=checks)


def print_result(result: GateResult) -> None:
    """Print human-readable gate result."""
    status = "✅ PASSED" if result.passed else "❌ FAILED"
    print(f"\nQuality Gate: {status}")
    print("-" * 60)
    for name, (check_passed, details) in result.checks.items():
        icon = "✓" if check_passed else "✗"
        print(f"  {icon} {name}: {details}")
    print("-" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quality gate for staging promotion")
    parser.add_argument("run_id", help="MLflow run ID to evaluate")
    parser.add_argument(
        "--promote",
        action="store_true",
        help="If gate passes, promote this run's model to staging alias",
    )
    parser.add_argument(
        "--model-name",
        default=os.getenv("MLFLOW_MODEL_NAME", "flight-delay-classifier"),
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://10.17.0.236:5000"),
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)

    print(f"Evaluating quality gate for run {args.run_id}...")
    result = evaluate_gate(args.run_id, client, args.model_name)
    print_result(result)

    if not result.passed:
        return 1

    if args.promote:
        _ = client.get_run(args.run_id)  # Verify run exists
        # Find the version registered from this run
        versions = client.search_model_versions(f"name='{args.model_name}'")
        target_version = None
        for v in versions:
            if v.run_id == args.run_id:
                target_version = v.version
                break
        if target_version is None:
            print(f"ERROR: No model version found for run {args.run_id}")
            return 1

        client.set_registered_model_alias(
            name=args.model_name, alias="staging", version=target_version
        )
        print(f"✅ Promoted {args.model_name} version {target_version} to 'staging'")

    return 0


if __name__ == "__main__":
    sys.exit(main())

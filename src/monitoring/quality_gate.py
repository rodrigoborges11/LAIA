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
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score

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


def _load_test_data(data_path: str, test_start: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load the test split from the data file.

    Returns (X_test, y_test) where X_test has the raw input columns
    and y_test has the target.
    """
    from pipeline.data import make_target, temporal_split
    from pipeline.features import INPUT_COLUMNS

    df = pd.read_parquet(data_path)
    _, _, test = temporal_split(df, test_start=test_start)

    X_test = test[INPUT_COLUMNS].copy()
    y_test = make_target(test["ARR_DELAY"])

    return X_test, y_test


def evaluate_production_on_test_set(
    client: MlflowClient,
    model_name: str,
    data_path: str,
    test_start: str,
) -> tuple[float | None, float | None, str | None]:
    """Evaluate the production model on the test set.

    Returns (test_macro_f1, test_f1_severe_delay, error_message).
    If the production model doesn't exist or cannot be loaded,
    returns (None, None, error_message).
    """
    try:
        # Get production model version
        prod_version = client.get_model_version_by_alias(model_name, "production")
        prod_model_uri = f"models:/{prod_version.name}/{prod_version.version}"

        # Load the production model
        prod_model = mlflow.sklearn.load_model(prod_model_uri)

        # Load test data
        X_test, y_test = _load_test_data(data_path, test_start)

        # Predict
        y_pred = prod_model.predict(X_test)

        # Calculate metrics
        macro_f1 = float(
            f1_score(
                y_test,
                y_pred,
                average="macro",
                labels=["on_time", "moderate_delay", "severe_delay"],
                zero_division=0,
            )
        )

        # Per-class F1 for severe_delay
        per_class = f1_score(
            y_test,
            y_pred,
            labels=["on_time", "moderate_delay", "severe_delay"],
            average=None,
            zero_division=0,
        )
        severe_f1 = float(per_class[2])  # severe_delay is index 2

        return macro_f1, severe_f1, None

    except mlflow.exceptions.MlflowException as e:
        return None, None, f"No production model: {e}"
    except Exception as e:
        return None, None, f"Failed to evaluate production on test set: {e}"


def evaluate_gate(
    run_id: str,
    client: MlflowClient,
    model_name: str,
    data_path: str | None = None,
    test_start: str = "2023-07-01",
) -> GateResult:
    """Evaluate all quality gate checks."""
    metrics = get_run_metrics(run_id, client)
    cv_folds = get_cv_fold_metrics(run_id, client)

    # Detect if this is a final-model run (evaluated on test set)
    run_macro_f1, run_metric = _get_primary_macro_f1(metrics)
    run_severe_f1, severe_metric = _get_primary_severe_f1(metrics)

    checks = {}

    # 1. Absolute minimum
    checks["absolute_min"] = (
        run_macro_f1 > ABSOLUTE_MIN,
        f"{run_metric}={run_macro_f1:.4f} > {ABSOLUTE_MIN}",
    )

    # Get production model info
    prod_f1, prod_metric = get_production_primary_macro_f1(client, model_name)

    # 2. No significant regression vs production
    # If candidate has test_macro_f1 but production has macro_f1 (not test_macro_f1),
    # re-evaluate production on the candidate's test set.
    # This is valid for the first --final run (v4 has only macro_f1 from val set).
    # If production already has test_macro_f1 (CT case: both have test_ metrics
    # on different periods), we compare directly — re-evaluation would be in-sample.
    if (
        prod_f1 is not None
        and prod_metric == "test_macro_f1"
        and "test_macro_f1" in metrics
    ):
        # Both have test_macro_f1 — direct comparison (CT case or two final models)
        msg = (
            f"test_macro_f1={metrics['test_macro_f1']:.4f} > "
            f"production(test_macro_f1={prod_f1:.4f}) - {REGRESSION_TOLERANCE}"
        )
        checks["no_regression"] = (
            metrics["test_macro_f1"] > prod_f1 - REGRESSION_TOLERANCE,
            msg,
        )
    elif (
        "test_macro_f1" in metrics and prod_f1 is not None and prod_metric == "macro_f1"
    ):
        # Candidate has test_macro_f1 but production has macro_f1 (from val set).
        # Re-evaluate production on candidate's test set (valid for v4 vs first final)
        resolved_data_path = data_path or "data/processed/flights.parquet"

        prod_macro_f1, prod_severe_f1, error = evaluate_production_on_test_set(
            client, model_name, resolved_data_path, test_start
        )

        if prod_macro_f1 is not None:
            msg = (
                f"test_macro_f1={metrics['test_macro_f1']:.4f} > "
                f"production(test_macro_f1={prod_macro_f1:.4f}) "
                f"- {REGRESSION_TOLERANCE}"
            )
            checks["no_regression"] = (
                metrics["test_macro_f1"] > prod_macro_f1 - REGRESSION_TOLERANCE,
                msg,
            )
            # Also check severe delay on the same test set
            if "test_f1_severe_delay" in metrics:
                run_severe = metrics["test_f1_severe_delay"]
                msg = (
                    f"test_f1_severe_delay={run_severe:.4f} > "
                    f"production(test_f1_severe_delay={prod_severe_f1:.4f}) "
                    f"- {REGRESSION_TOLERANCE}"
                )
                checks["no_regression_severe"] = (
                    run_severe > prod_severe_f1 - REGRESSION_TOLERANCE,
                    msg,
                )
        else:
            # Fallback: skip regression check with warning
            msg = (
                "Skipping regression check: could not evaluate production on test set "
                f"({error}). Production has macro_f1={prod_f1:.4f}, "
                "candidate has test_macro_f1."
            )
            checks["no_regression"] = (True, msg)
    elif prod_f1 is not None and prod_metric == run_metric:
        # Same metric type (both macro_f1 or both test_macro_f1)
        msg = (
            f"{run_metric}={run_macro_f1:.4f} > "
            f"production({prod_metric}={prod_f1:.4f}) - {REGRESSION_TOLERANCE}"
        )
        checks["no_regression"] = (
            run_macro_f1 > prod_f1 - REGRESSION_TOLERANCE,
            msg,
        )
    elif prod_f1 is not None:
        # Different metric types, no test_macro_f1 in candidate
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
    # Use test_f1_severe_delay if available, else fallback
    if "test_f1_severe_delay" in metrics:
        run_severe_f1 = metrics["test_f1_severe_delay"]
        severe_metric = "test_f1_severe_delay"
    else:
        run_severe_f1 = metrics.get("f1_severe_delay", 0.0)
        severe_metric = "f1_severe_delay"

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
    parser.add_argument(
        "--data-path",
        default=os.getenv("DATA_PATH", "data/processed/flights.parquet"),
        help="Path to processed parquet for re-evaluating production model",
    )
    parser.add_argument(
        "--test-start",
        default="2023-07-01",
        help="Test split start date (default: 2023-07-01)",
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)

    print(f"Evaluating quality gate for run {args.run_id}...")
    result = evaluate_gate(
        args.run_id, client, args.model_name, args.data_path, args.test_start
    )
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

"""Quality gate for automated promotion to staging.

Checks if a training run meets the criteria for automatic promotion to staging:
- macro_f1 > ABSOLUTE_MIN (0.35)
- macro_f1 > current_production_macro_f1 - REGRESSION_TOLERANCE (0.01)
- f1_severe > SEVERE_MIN (0.15)
- ALL CV folds macro_f1 > CV_MIN (0.32)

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

    Expected metric names: cv_fold_0_macro_f1, cv_fold_1_macro_f1, ...
    """
    run = client.get_run(run_id)
    folds = []
    for k, v in run.data.metrics.items():
        if k.startswith("cv_fold_") and k.endswith("_macro_f1"):
            folds.append(float(v))
    return sorted(folds)


def get_current_production_macro_f1(
    client: MlflowClient, model_name: str
) -> float | None:
    """Get macro-F1 of current production model, if any."""
    try:
        prod_version = client.get_model_version_by_alias(model_name, "production")
        prod_run = client.get_run(prod_version.run_id)
        return prod_run.data.metrics.get("macro_f1")
    except Exception:
        return None


def evaluate_gate(
    run_id: str,
    client: MlflowClient,
    model_name: str,
) -> GateResult:
    """Evaluate all quality gate checks."""
    metrics = get_run_metrics(run_id, client)
    cv_folds = get_cv_fold_metrics(run_id, client)
    prod_f1 = get_current_production_macro_f1(client, model_name)

    checks = {}

    # 1. Absolute minimum
    macro_f1 = metrics.get("macro_f1", 0.0)
    checks["absolute_min"] = (
        macro_f1 > ABSOLUTE_MIN,
        f"macro_f1={macro_f1:.4f} > {ABSOLUTE_MIN}",
    )

    # 2. No significant regression vs production
    if prod_f1 is not None:
        msg = (
            f"macro_f1={macro_f1:.4f} > "
            f"production({prod_f1:.4f}) - {REGRESSION_TOLERANCE}"
        )
        checks["no_regression"] = (
            macro_f1 > prod_f1 - REGRESSION_TOLERANCE,
            msg,
        )
    else:
        checks["no_regression"] = (
            True,
            "No production model yet, skipping regression check",
        )

    # 3. Severe class not collapsing
    f1_severe = metrics.get("f1_severe_delay", 0.0)
    checks["severe_min"] = (
        f1_severe > SEVERE_MIN,
        f"f1_severe_delay={f1_severe:.4f} > {SEVERE_MIN}",
    )

    # 4. All CV folds above minimum
    if cv_folds:
        min_fold = min(cv_folds)
        folds_str = ", ".join(f"{f:.4f}" for f in cv_folds)
        msg = f"min CV fold macro_f1={min_fold:.4f} > {CV_MIN} (folds: [{folds_str}])"
        checks["cv_stability"] = (min_fold > CV_MIN, msg)
    else:
        checks["cv_stability"] = (
            True,
            "No CV folds logged, skipping stability check",
        )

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
        default=os.getenv("MLFLOW_TRACKING_URI", "http://10.17.0.204:5000"),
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

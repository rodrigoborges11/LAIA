"""Subgroup metrics computation for monitoring.

Computes macro-F1 per carrier (OP_UNIQUE_CARRIER) and per origin airport (ORIGIN)
from the monitoring Postgres tables. Results logged to MLflow and exposed
as Prometheus metrics via textfile collector.
"""

import os

import pandas as pd
from sklearn.metrics import f1_score
from sqlalchemy import create_engine, text

from monitoring.schema import DEFAULT_DSN

# Top-N thresholds for explicit tracking (rest aggregated as "other")
TOP_CARRIERS = 10
TOP_ORIGINS = 20


def get_db_connection():
    """Create database connection from env or default."""
    dsn = os.getenv("MONITORING_DSN", DEFAULT_DSN)
    return create_engine(dsn, future=True)


def load_predictions_labels(
    engine,
    mode: str = "live",
    hours: int = 24,
    min_samples_per_group: int = 10,
) -> pd.DataFrame:
    """Load predictions joined with labels for a time window."""
    query = text("""
        SELECT
            v.request_id,
            v.flight_index,
            v.mode,
            v.predicted_class,
            v.carrier,
            v.origin,
            v.true_class
        FROM monitoring.prediction_vs_label v
        WHERE v.mode = :mode
          AND v.predicted_at >= NOW() - make_interval(hours => :hours)
          AND v.true_class IS NOT NULL
    """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"mode": mode, "hours": hours})
    return df


def compute_subgroup_f1(
    df: pd.DataFrame,
    group_col: str,
    top_n: int,
    min_samples: int = 10,
) -> dict[str, float]:
    """Compute macro-F1 per subgroup value.

    Args:
        df: DataFrame with predicted_class, true_class, and group_col
        group_col: Column to group by (e.g., 'carrier', 'origin')
        top_n: Number of top groups by volume to track explicitly
        min_samples: Minimum samples required to compute F1

    Returns:
        Dict mapping subgroup_value -> macro_f1 (or "other" for aggregated)
    """
    if df.empty:
        return {}

    # Get top-N groups by volume
    group_counts = df[group_col].value_counts()
    explicit_groups = set(group_counts.head(top_n).index)

    # Assign "other" to low-volume groups
    group_labels = df[group_col].where(df[group_col].isin(explicit_groups), "other")

    results = {}
    for group_val, group_df in df.groupby(group_labels):
        if len(group_df) < min_samples:
            continue
        f1 = f1_score(
            group_df["true_class"],
            group_df["predicted_class"],
            labels=["on_time", "moderate_delay", "severe_delay"],
            average="macro",
            zero_division=0,
        )
        results[f"subgroup.{group_col}.{group_val}.macro_f1"] = float(f1)

    return results


def compute_overall_macro_f1(df: pd.DataFrame) -> float:
    """Compute overall macro-F1."""
    if df.empty:
        return 0.0
    return float(
        f1_score(
            df["true_class"],
            df["predicted_class"],
            labels=["on_time", "moderate_delay", "severe_delay"],
            average="macro",
            zero_division=0,
        )
    )


def compute_all_metrics(
    mode: str = "live",
    hours: int = 24,
    min_samples: int = 10,
) -> dict[str, float]:
    """Compute all monitoring metrics.

    Returns dict with:
    - macro_f1: overall
    - subgroup.carrier.<carrier>.macro_f1
    - subgroup.origin.<origin>.macro_f1
    - subgroup.other.macro_f1 (aggregated low-volume groups)
    """
    engine = get_db_connection()
    df = load_predictions_labels(
        engine, mode=mode, hours=hours, min_samples_per_group=min_samples
    )

    metrics = {"macro_f1": compute_overall_macro_f1(df)}

    # Per-carrier
    carrier_metrics = compute_subgroup_f1(df, "carrier", TOP_CARRIERS, min_samples)
    metrics.update(carrier_metrics)

    # Per-origin
    origin_metrics = compute_subgroup_f1(df, "origin", TOP_ORIGINS, min_samples)
    metrics.update(origin_metrics)

    return metrics


def log_subgroup_metrics_to_mlflow(
    run_id: str,
    mode: str = "live",
    hours: int = 24,
    tracking_uri: str | None = None,
) -> dict[str, float]:
    """Compute and log subgroup metrics to an existing MLflow run."""
    import mlflow

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    metrics = compute_all_metrics(mode=mode, hours=hours)

    with mlflow.start_run(run_id=run_id):
        for key, value in metrics.items():
            mlflow.log_metric(key, value)

    return metrics


def write_prometheus_textfile(
    metrics: dict[str, float],
    output_path: str = "/var/lib/prometheus/textfile_collector/laia_monitoring.prom",
) -> None:
    """Write metrics in Prometheus textfile format."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    lines = []
    for key, value in metrics.items():
        # Sanitize metric name for Prometheus
        metric_name = key.replace(".", "_").replace("-", "_")
        lines.append(f"{metric_name} {value:.6f}")
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    """CLI entry point: compute metrics and write Prometheus textfile."""
    import argparse

    parser = argparse.ArgumentParser(description="Compute subgroup metrics")
    parser.add_argument("--mode", default="live", choices=["live", "sandbox"])
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument(
        "--output",
        default="/var/lib/prometheus/textfile_collector/laia_monitoring.prom",
    )
    parser.add_argument("--log-to-mlflow", action="store_true")
    parser.add_argument("--run-id", help="MLflow run ID to log metrics to")
    args = parser.parse_args()

    metrics = compute_all_metrics(mode=args.mode, hours=args.hours)
    write_prometheus_textfile(metrics, args.output)
    print(f"Wrote {len(metrics)} metrics to {args.output}")

    if args.log_to_mlflow and args.run_id:
        log_subgroup_metrics_to_mlflow(args.run_id, mode=args.mode, hours=args.hours)
        print(f"Logged subgroup metrics to MLflow run {args.run_id}")


if __name__ == "__main__":
    main()

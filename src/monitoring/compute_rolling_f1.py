"""Compute rolling macro-F1 (24h + 6h) for Prometheus monitoring.

Reads predictions and labels from Postgres, computes:
- Overall macro-F1 (24h window, live mode)
- Overall macro-F1 (6h window, live mode)
- Per-carrier macro-F1 (top-10, 24h)
- Per-origin macro-F1 (top-20, 24h)

Writes results to Prometheus textfile collector directory.
"""

import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from monitoring.schema import DEFAULT_DSN
from monitoring.subgroup_metrics import (
    TOP_CARRIERS,
    TOP_ORIGINS,
    compute_overall_macro_f1,
    compute_subgroup_f1,
    load_predictions_labels,
)

DEFAULT_OUTPUT_DIR = "/var/lib/prometheus/textfile_collector"


def get_metrics_for_window(
    df: pd.DataFrame,
    window_name: str,
) -> dict[str, float]:
    """Compute all metrics for a single time window."""
    if df.empty:
        return {
            f"rolling_macro_f1_{window_name}": 0.0,
        }

    metrics = {f"rolling_macro_f1_{window_name}": compute_overall_macro_f1(df)}

    carrier_metrics = compute_subgroup_f1(df, "carrier", TOP_CARRIERS)
    for k, v in carrier_metrics.items():
        metrics[f"{k}_{window_name}"] = v

    origin_metrics = compute_subgroup_f1(df, "origin", TOP_ORIGINS)
    for k, v in origin_metrics.items():
        metrics[f"{k}_{window_name}"] = v

    return metrics


def get_predictions_count(df: pd.DataFrame, window_name: str) -> dict[str, float]:
    """Get prediction counts by class for a window."""
    if df.empty:
        return {
            f"predictions_total_{window_name}": 0,
            f"predictions_on_time_{window_name}": 0,
            f"predictions_moderate_delay_{window_name}": 0,
            f"predictions_severe_delay_{window_name}": 0,
        }

    counts = df["predicted_class"].value_counts()
    return {
        f"predictions_total_{window_name}": int(len(df)),
        f"predictions_on_time_{window_name}": int(counts.get("on_time", 0)),
        f"predictions_moderate_delay_{window_name}": int(
            counts.get("moderate_delay", 0)
        ),
        f"predictions_severe_delay_{window_name}": int(counts.get("severe_delay", 0)),
    }


def compute_all_rolling_metrics(engine, mode: str = "live") -> dict[str, float]:
    """Compute all rolling metrics for 24h and 6h windows."""
    df_24h = load_predictions_labels(engine, mode=mode, hours=24)
    df_6h = load_predictions_labels(engine, mode=mode, hours=6)

    metrics = {}
    metrics.update(get_metrics_for_window(df_24h, "24h"))
    metrics.update(get_metrics_for_window(df_6h, "6h"))
    metrics.update(get_predictions_count(df_24h, "24h"))
    metrics.update(get_predictions_count(df_6h, "6h"))

    return metrics


def write_prometheus_textfile(
    metrics: dict[str, float],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    filename: str = "laia_rolling_f1.prom",
) -> None:
    """Write metrics in Prometheus textfile format."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / filename

    lines = []
    for key, value in metrics.items():
        # Sanitize for Prometheus: dots -> underscores, hyphens -> underscores
        metric_name = key.replace(".", "_").replace("-", "_")
        if isinstance(value, (int, float)):
            lines.append(f"{metric_name} {value:.6f}")

    # Atomic write: write to temp, then rename
    temp_path = output_path.with_suffix(".tmp")
    with open(temp_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    temp_path.rename(output_path)

    print(f"Wrote {len(lines)} metrics to {output_path}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute rolling macro-F1 for Prometheus"
    )
    parser.add_argument("--mode", default="live", choices=["live", "sandbox"])
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dsn", help="Postgres DSN (overrides env)")
    args = parser.parse_args()

    dsn = args.dsn or os.getenv("MONITORING_DSN", DEFAULT_DSN)
    engine = create_engine(dsn, future=True)

    try:
        metrics = compute_all_rolling_metrics(engine, mode=args.mode)
        write_prometheus_textfile(metrics, args.output_dir)
        return 0
    except Exception as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    exit(main())

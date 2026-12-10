#!/usr/bin/env python
"""Generate subgroup heatmap: F1 per carrier × F1 per origin.

Reads the monitoring database, computes macro-F1 per carrier and per origin
over the last 24h (live mode), and saves a heatmap PNG.

Usage:
    python -m monitoring.plot_heatmap --output heatmap.png --hours 24
    python -m monitoring.plot_heatmap --output heatmap.png --hours 6 --mode live
    python -m monitoring.plot_heatmap --run-id <mlflow_run_id> --output heatmap.png
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sqlalchemy import create_engine

from monitoring.subgroup_metrics import (
    TOP_CARRIERS,
    TOP_ORIGINS,
    compute_subgroup_f1,
    load_predictions_labels,
)


def fetch_mlflow_metrics(
    run_id: str, tracking_uri: str | None = None
) -> dict[str, float]:
    """Fetch subgroup metrics from an MLflow run.

    Returns dict with keys:
    - subgroup.carrier.<carrier>.macro_f1
    - subgroup.origin.<origin>.macro_f1
    """
    import mlflow

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)

    metrics = {}
    for key, value in run.data.metrics.items():
        if key.startswith("subgroup.carrier.") or key.startswith("subgroup.origin."):
            metrics[key] = float(value)

    return metrics


def _flat_dict_to_metrics(
    flat: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Convert flat dict {subgroup.carrier.AA.macro_f1: v, ...}
    to carrier/origin dicts."""
    carrier_metrics = {
        k.replace("subgroup.carrier.", "").replace(".macro_f1", ""): v
        for k, v in flat.items()
        if k.startswith("subgroup.carrier.")
    }
    origin_metrics = {
        k.replace("subgroup.origin.", "").replace(".macro_f1", ""): v
        for k, v in flat.items()
        if k.startswith("subgroup.origin.")
    }
    return carrier_metrics, origin_metrics


def plot_heatmap(
    carrier_metrics: dict[str, float],
    origin_metrics: dict[str, float],
    output_path: Path,
    hours: int,
    title_suffix: str = "",
) -> None:
    """Plot two heatmaps side by side using matplotlib only (no seaborn)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Carrier heatmap
    if carrier_metrics:
        carriers = list(carrier_metrics.keys())
        values = np.array([carrier_metrics[c] for c in carriers]).reshape(1, -1)
        im1 = ax1.imshow(values, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax1.set_xticks(range(len(carriers)))
        ax1.set_xticklabels(carriers, rotation=45, ha="right", fontsize=9)
        ax1.set_yticks([0])
        ax1.set_yticklabels(["F1"])
        for i, v in enumerate(carrier_metrics.values()):
            ax1.text(i, 0, f"{v:.3f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im1, ax=ax1, label="Macro-F1")
        ax1.set_title(f"Macro-F1 by Carrier (top {TOP_CARRIERS} + other{title_suffix})")

    # Origin heatmap
    if origin_metrics:
        origins = list(origin_metrics.keys())
        values = np.array([origin_metrics[o] for o in origins]).reshape(1, -1)
        im2 = ax2.imshow(values, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax2.set_xticks(range(len(origins)))
        ax2.set_xticklabels(origins, rotation=45, ha="right", fontsize=8)
        ax2.set_yticks([0])
        ax2.set_yticklabels(["F1"])
        for i, v in enumerate(origin_metrics.values()):
            ax2.text(i, 0, f"{v:.3f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im2, ax=ax2, label="Macro-F1")
        ax2.set_title(f"Macro-F1 by Origin (top {TOP_ORIGINS} + other{title_suffix})")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Heatmap saved to {output_path}")


def main() -> int:
    p = argparse.ArgumentParser(description="Generate subgroup F1 heatmap")
    p.add_argument("--mode", default="live", choices=["live", "sandbox"])
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--output", default="heatmap.png")
    p.add_argument("--dsn", help="Postgres DSN (overrides env)")
    p.add_argument("--run-id", help="MLflow run ID to fetch subgroup metrics from")
    p.add_argument("--tracking-uri", help="MLflow tracking URI (overrides env)")
    args = p.parse_args()

    # If --run-id provided, fetch from MLflow
    if args.run_id:
        try:
            flat_metrics = fetch_mlflow_metrics(args.run_id, args.tracking_uri)
            if not flat_metrics:
                print(
                    f"No subgroup metrics found in MLflow run {args.run_id}",
                    file=sys.stderr,
                )
                return 1
            carrier_metrics, origin_metrics = _flat_dict_to_metrics(flat_metrics)
            title_suffix = f", test set (run {args.run_id[:8]})"
        except Exception as e:
            print(f"ERROR fetching from MLflow: {e}", file=sys.stderr)
            return 1
    else:
        # Fallback to Postgres (live mode)
        dsn = args.dsn or os.getenv("MONITORING_DSN")
        if not dsn:
            print(
                "MONITORING_DSN not set (required when --run-id not provided)",
                file=sys.stderr,
            )
            return 1

        engine = create_engine(dsn, future=True)

        try:
            df = load_predictions_labels(engine, mode=args.mode, hours=args.hours)
            flat_metrics = compute_subgroup_f1(df, "carrier", TOP_CARRIERS)
            flat_metrics |= compute_subgroup_f1(df, "origin", TOP_ORIGINS)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1

        carrier_metrics, origin_metrics = _flat_dict_to_metrics(flat_metrics)
        title_suffix = f", last {args.hours}h"

    if not carrier_metrics and not origin_metrics:
        print("No subgroup metrics found, nothing to plot")
        return 0

    plot_heatmap(
        carrier_metrics, origin_metrics, Path(args.output), args.hours, title_suffix
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

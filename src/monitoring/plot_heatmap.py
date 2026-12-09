#!/usr/bin/env python
"""Generate subgroup heatmap: F1 per carrier × F1 per origin.

Reads the monitoring database, computes macro-F1 per carrier and per origin
over the last 24h (live mode), and saves a heatmap PNG.

Usage:
    python -m monitoring.plot_heatmap --output heatmap.png --hours 24
    python -m monitoring.plot_heatmap --output heatmap.png --hours 6 --mode live
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sqlalchemy import Engine, create_engine, text

TOP_CARRIERS = 10
TOP_ORIGINS = 20
MIN_SAMPLES = 10
CLASSES = ["on_time", "moderate_delay", "severe_delay"]


def get_db_engine(dsn: str | None = None) -> "Engine":
    dsn = dsn or os.getenv("MONITORING_DSN")
    if not dsn:
        raise RuntimeError("MONITORING_DSN environment variable not set")
    return create_engine(dsn, future=True)


def load_predictions_labels(
    engine,
    mode: str = "live",
    hours: int = 24,
) -> pd.DataFrame:
    """Load predictions joined with labels for a time window."""
    query = text("""
        SELECT
            v.carrier,
            v.origin,
            v.predicted_class,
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
) -> pd.DataFrame:
    """Compute macro-F1 per subgroup value, returns DataFrame with group and F1."""
    if df.empty:
        return pd.DataFrame(columns=[group_col, "macro_f1", "count"])

    group_counts = df[group_col].value_counts()
    explicit_groups = set(group_counts.head(top_n).index)
    group_labels = df[group_col].where(df[group_col].isin(explicit_groups), "other")

    results = []
    for group_val, group_df in df.groupby(group_labels):
        if len(group_df) < min_samples:
            continue
        from sklearn.metrics import f1_score

        f1 = f1_score(
            group_df["true_class"],
            group_df["predicted_class"],
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )
        results.append(
            {
                group_col: group_val,
                "macro_f1": float(f1),
                "count": len(group_df),
            }
        )
    return pd.DataFrame(results)


def plot_heatmap(
    carrier_df: pd.DataFrame,
    origin_df: pd.DataFrame,
    output_path: Path,
    hours: int,
) -> None:
    """Plot two heatmaps side by side: carrier F1 and origin F1."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Carrier heatmap
    if not carrier_df.empty:
        carrier_pivot = carrier_df.set_index("carrier")["macro_f1"]
        carrier_pivot = carrier_pivot.sort_values(ascending=False)
        sns.heatmap(
            carrier_pivot.to_frame().T,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "Macro-F1"},
            ax=ax1,
        )
        ax1.set_title(
            f"Macro-F1 by Carrier (top {TOP_CARRIERS} + other, last {hours}h)"
        )
        ax1.set_xlabel("")
        ax1.set_ylabel("")

    # Origin heatmap
    if not origin_df.empty:
        origin_pivot = origin_df.set_index("origin")["macro_f1"]
        origin_pivot = origin_pivot.sort_values(ascending=False)
        sns.heatmap(
            origin_pivot.to_frame().T,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "Macro-F1"},
            ax=ax2,
        )
        ax2.set_title(f"Macro-F1 by Origin (top {TOP_ORIGINS} + other, last {hours}h)")
        ax2.set_xlabel("")
        ax2.set_ylabel("")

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
    args = p.parse_args()

    dsn = args.dsn or os.getenv("MONITORING_DSN")
    if not dsn:
        print("MONITORING_DSN not set", file=sys.stderr)
        return 1

    engine = create_engine(dsn, future=True)

    try:
        df = load_predictions_labels(engine, mode=args.mode, hours=args.hours)

        carrier_df = compute_subgroup_f1(df, "carrier", TOP_CARRIERS, MIN_SAMPLES)
        origin_df = compute_subgroup_f1(df, "origin", TOP_ORIGINS, MIN_SAMPLES)

        if carrier_df.empty and origin_df.empty:
            print("No data in time window, nothing to plot")
            return 0

        plot_heatmap(carrier_df, origin_df, Path(args.output), args.hours)
        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

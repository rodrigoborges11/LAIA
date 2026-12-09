"""Tests for the subgroup heatmap plotting script."""

from unittest.mock import MagicMock, patch

import pandas as pd

from monitoring.plot_heatmap import (
    load_predictions_labels,
    plot_heatmap,
)
from monitoring.subgroup_metrics import compute_all_metrics


def test_load_predictions_labels():
    """Load predictions from DB."""
    mock_engine = MagicMock()
    mock_conn = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    mock_df = pd.DataFrame(
        {
            "carrier": ["AA", "DL"],
            "origin": ["JFK", "LAX"],
            "predicted_class": ["on_time", "moderate_delay"],
            "true_class": ["on_time", "moderate_delay"],
        }
    )

    with patch("monitoring.subgroup_metrics.pd.read_sql", return_value=mock_df):
        df = load_predictions_labels(mock_engine, mode="live", hours=24)

    assert len(df) == 2
    assert "carrier" in df.columns
    assert "origin" in df.columns
    assert "true_class" in df.columns


def test_compute_all_metrics_perfect_predictions():
    """Compute macro-F1 per carrier correctly with perfect predictions."""
    df = pd.DataFrame(
        {
            "carrier": ["AA"] * 20 + ["DL"] * 20 + ["UA"] * 20,
            "origin": ["JFK"] * 60,
            # Perfect predictions: true_class == predicted_class for all samples
            "predicted_class": (
                ["on_time"] * 7 + ["moderate_delay"] * 7 + ["severe_delay"] * 6
            )
            * 3,
            "true_class": (
                ["on_time"] * 7 + ["moderate_delay"] * 7 + ["severe_delay"] * 6
            )
            * 3,
        }
    )
    with (
        patch("monitoring.subgroup_metrics.load_predictions_labels", return_value=df),
        patch.dict(
            "os.environ", {"MONITORING_DSN": "postgresql://test@localhost/test"}
        ),
    ):
        metrics = compute_all_metrics(mode="live", hours=24)

    carrier_keys = [k for k in metrics if k.startswith("subgroup.carrier.")]
    assert len(carrier_keys) == 3  # 3 carriers, all fit in top_n -> no "other" bucket
    assert all(metrics[k] == 1.0 for k in carrier_keys)


def test_plot_heatmap(tmp_path):
    """Plot heatmap saves file."""
    import matplotlib

    matplotlib.use("Agg")

    carrier_metrics = {
        "AA": 0.38,
        "DL": 0.35,
        "UA": 0.33,
        "other": 0.30,
    }
    origin_metrics = {
        "JFK": 0.37,
        "LAX": 0.34,
        "ORD": 0.32,
        "other": 0.28,
    }
    output_path = tmp_path / "heatmap.png"

    plot_heatmap(carrier_metrics, origin_metrics, output_path, hours=24)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_main_run_id_mode(tmp_path):
    """main() with --run-id fetches from MLflow and saves heatmap."""
    import matplotlib

    matplotlib.use("Agg")

    # Mock MLflow metrics (flat dict with subgroup prefixes)
    mock_flat_metrics = {
        "subgroup.carrier.AA.macro_f1": 0.38,
        "subgroup.carrier.DL.macro_f1": 0.35,
        "subgroup.origin.JFK.macro_f1": 0.37,
        "subgroup.origin.LAX.macro_f1": 0.34,
    }

    import sys

    from monitoring.plot_heatmap import main

    with patch(
        "monitoring.plot_heatmap.fetch_mlflow_metrics", return_value=mock_flat_metrics
    ):
        output_path = tmp_path / "heatmap_runid.png"
        # Simulate CLI args
        sys.argv = [
            "plot_heatmap",
            "--run-id",
            "abc123def456",
            "--output",
            str(output_path),
        ]
        result = main()

    assert result == 0
    assert output_path.exists()
    assert output_path.stat().st_size > 0

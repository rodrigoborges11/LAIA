"""Tests for the subgroup heatmap plotting script."""

from unittest.mock import MagicMock, patch

import pandas as pd

from monitoring.plot_heatmap import (
    compute_subgroup_f1,
    load_predictions_labels,
    plot_heatmap,
)


def test_compute_subgroup_f1():
    """Compute macro-F1 per carrier correctly with perfect predictions."""
    # Perfect predictions -> macro_f1 = 1.0 regardless of class distribution
    df = pd.DataFrame(
        {
            "carrier": ["AA"] * 20 + ["DL"] * 20 + ["UA"] * 20,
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
    result = compute_subgroup_f1(df, "carrier", top_n=10, min_samples=10)

    assert len(result) == 3  # 3 carriers, all fit in top_n -> no "other" bucket
    assert all(r["macro_f1"] == 1.0 for _, r in result.iterrows())
    assert all(r["count"] == 20 for _, r in result.iterrows())


def test_compute_subgroup_f1_other_bucket():
    """Low-volume groups aggregated into 'other'; 'other' kept if >= min_samples."""
    n = 110
    classes = ["on_time", "moderate_delay", "severe_delay"] * (n // 3 + 1)
    df = pd.DataFrame(
        {
            "carrier": ["AA"] * 50 + ["DL"] * 50 + ["ZZ"] * 5 + ["YY"] * 5,
            "predicted_class": classes[:n],
            "true_class": classes[:n],
        }
    )
    # top_n=2: AA, DL -> explicit; ZZ(5), YY(5) -> "other" (10 samples)
    # min_samples=10: "other" has 10 -> KEPT
    result = compute_subgroup_f1(df, "carrier", top_n=2, min_samples=10)

    carrier_names = set(result["carrier"])
    assert "AA" in carrier_names
    assert "DL" in carrier_names
    assert "other" in carrier_names  # ZZ+YY = 10 samples >= min_samples -> kept
    assert len(result) == 3  # AA, DL, other
    # "other" has exactly 10 samples
    other_row = result[result["carrier"] == "other"].iloc[0]
    assert other_row["count"] == 10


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
    import pandas as pd_real

    pd_real.read_sql = MagicMock(return_value=mock_df)

    with patch("monitoring.plot_heatmap.pd.read_sql", return_value=mock_df):
        df = load_predictions_labels(mock_engine, mode="live", hours=24)

    assert len(df) == 2
    assert "carrier" in df.columns
    assert "origin" in df.columns
    assert "true_class" in df.columns


def test_plot_heatmap(tmp_path):
    """Plot heatmap saves file."""
    import matplotlib

    matplotlib.use("Agg")

    carrier_df = pd.DataFrame(
        {
            "carrier": ["AA", "DL", "UA"],
            "macro_f1": [0.38, 0.35, 0.33],
            "count": [20, 20, 20],
        }
    )
    origin_df = pd.DataFrame(
        {
            "origin": ["JFK", "LAX", "ORD"],
            "macro_f1": [0.37, 0.34, 0.32],
            "count": [25, 20, 15],
        }
    )
    output_path = tmp_path / "heatmap.png"

    plot_heatmap(carrier_df, origin_df, output_path, hours=24)

    assert output_path.exists()
    assert output_path.stat().st_size > 0

"""Tests for rolling F1 computation."""

from unittest.mock import MagicMock, patch

import pandas as pd

from monitoring.compute_rolling_f1 import (
    compute_all_rolling_metrics,
    get_metrics_for_window,
    get_predictions_count,
    write_prometheus_textfile,
)


def test_get_metrics_for_window_empty():
    """Return empty dict for empty DataFrame (no metrics written for empty windows)."""
    df = pd.DataFrame(
        {
            "predicted_class": pd.Series(dtype=str),
            "true_class": pd.Series(dtype=str),
            "carrier": pd.Series(dtype=str),
            "origin": pd.Series(dtype=str),
        }
    )
    metrics = get_metrics_for_window(df, "24h")
    assert metrics == {}


def test_get_metrics_for_window_perfect():
    """Return 1.0 for perfect predictions."""
    df = pd.DataFrame(
        {
            "predicted_class": ["on_time", "moderate_delay", "severe_delay"] * 10,
            "true_class": ["on_time", "moderate_delay", "severe_delay"] * 10,
            "carrier": ["AA", "DL"] * 15,
            "origin": ["JFK", "LAX"] * 15,
        }
    )
    metrics = get_metrics_for_window(df, "24h")
    assert metrics["rolling_macro_f1_24h"] == 1.0
    # Should have carrier and origin metrics
    carrier_keys = [k for k in metrics if k.startswith("subgroup.carrier.")]
    origin_keys = [k for k in metrics if k.startswith("subgroup.origin.")]
    assert len(carrier_keys) >= 2
    assert len(origin_keys) >= 2


def test_get_predictions_count():
    """Count predictions by class."""
    df = pd.DataFrame(
        {
            "predicted_class": ["on_time"] * 50
            + ["moderate_delay"] * 30
            + ["severe_delay"] * 20,
            "true_class": ["on_time"] * 100,
            "carrier": ["AA"] * 100,
            "origin": ["JFK"] * 100,
        }
    )
    counts = get_predictions_count(df, "24h")
    assert counts["predictions_total_24h"] == 100
    assert counts["predictions_on_time_24h"] == 50
    assert counts["predictions_moderate_delay_24h"] == 30
    assert counts["predictions_severe_delay_24h"] == 20


def test_get_predictions_count_empty():
    """Return empty dict for empty DataFrame (no metrics written for empty windows)."""
    df = pd.DataFrame(
        {
            "predicted_class": pd.Series(dtype=str),
            "true_class": pd.Series(dtype=str),
            "carrier": pd.Series(dtype=str),
            "origin": pd.Series(dtype=str),
        }
    )
    counts = get_predictions_count(df, "24h")
    assert counts == {}


def test_compute_all_rolling_metrics():
    """Compute metrics for both 24h and 6h windows."""
    # Create mock data for both windows
    df_24h = pd.DataFrame(
        {
            "predicted_class": ["on_time", "moderate_delay", "severe_delay"] * 20,
            "true_class": ["on_time", "moderate_delay", "severe_delay"] * 20,
            "carrier": ["AA", "DL", "UA"] * 20,
            "origin": ["JFK", "LAX", "ORD"] * 20,
            "mode": ["live"] * 60,
        }
    )

    df_6h = pd.DataFrame(
        {
            "predicted_class": ["on_time"] * 15 + ["moderate_delay"] * 15,
            "true_class": ["on_time"] * 15 + ["moderate_delay"] * 15,
            "carrier": ["AA", "DL"] * 15,
            "origin": ["JFK", "LAX"] * 15,
            "mode": ["live"] * 30,
        }
    )

    mock_engine = MagicMock()

    with patch("monitoring.compute_rolling_f1.load_predictions_labels") as mock_load:
        mock_load.side_effect = [df_24h, df_6h]
        metrics = compute_all_rolling_metrics(mock_engine)

    # Check 24h metrics
    assert "rolling_macro_f1_24h" in metrics
    assert metrics["rolling_macro_f1_24h"] == 1.0
    assert "predictions_total_24h" in metrics
    assert metrics["predictions_total_24h"] == 60

    # Check 6h metrics
    assert "rolling_macro_f1_6h" in metrics
    assert "predictions_total_6h" in metrics
    assert metrics["predictions_total_6h"] == 30

    # Carrier/origin metrics for both windows
    carrier_24h = [
        k for k in metrics if k.startswith("subgroup.carrier.") and k.endswith("_24h")
    ]
    carrier_6h = [
        k for k in metrics if k.startswith("subgroup.carrier.") and k.endswith("_6h")
    ]
    assert len(carrier_24h) >= 2
    assert len(carrier_6h) >= 2


def test_write_prometheus_textfile(tmp_path):
    """Write metrics in Prometheus textfile format."""
    metrics = {
        "rolling_macro_f1_24h": 0.38,
        "subgroup_carrier_AA_macro_f1_24h": 0.35,
        "predictions_total_24h": 1000,
    }
    output_dir = tmp_path / "prometheus"
    write_prometheus_textfile(metrics, str(output_dir), "test.prom")

    output_file = output_dir / "test.prom"
    assert output_file.exists()

    content = output_file.read_text()
    assert "rolling_macro_f1_24h 0.380000" in content
    assert "subgroup_carrier_AA_macro_f1_24h 0.350000" in content
    assert "predictions_total_24h 1000.000000" in content


def test_write_prometheus_textfile_atomic(tmp_path):
    """Write is atomic (temp file renamed)."""
    metrics = {"test_metric": 1.0}
    output_dir = tmp_path / "prometheus"
    write_prometheus_textfile(metrics, str(output_dir))

    output_file = output_dir / "laia_rolling_f1.prom"
    assert output_file.exists()
    # No .tmp file should remain
    tmp_files = list(output_dir.glob("*.tmp"))
    assert len(tmp_files) == 0


def test_subgroup_series_has_labels_and_volume():
    from monitoring.compute_rolling_f1 import subgroup_series

    # AA: 60 flights, all wrong; DL: 5 flights, too few for an F1
    df = pd.DataFrame(
        {
            "predicted_class": ["on_time"] * 60 + ["on_time"] * 5,
            "true_class": ["severe_delay"] * 60 + ["on_time"] * 5,
            "carrier": ["AA"] * 60 + ["DL"] * 5,
            "origin": ["JFK"] * 65,
        }
    )

    lines = subgroup_series(df, "24h")

    aa = 'group="carrier",value="AA",window="24h"'
    assert f"laia_subgroup_flights{{{aa}}} 60" in lines
    assert f"laia_subgroup_macro_f1{{{aa}}} 0.000000" in lines
    dl = 'group="carrier",value="DL",window="24h"'
    assert f"laia_subgroup_flights{{{dl}}} 5" in lines
    assert not any(line.startswith(f"laia_subgroup_macro_f1{{{dl}}}") for line in lines)


def test_subgroup_series_empty():
    from monitoring.compute_rolling_f1 import subgroup_series

    assert subgroup_series(pd.DataFrame(columns=["carrier", "origin"]), "24h") == []

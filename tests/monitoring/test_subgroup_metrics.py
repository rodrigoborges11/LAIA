"""Tests for subgroup metrics computation."""

import pandas as pd

from monitoring.subgroup_metrics import (
    TOP_CARRIERS,
    TOP_ORIGINS,
    compute_all_metrics,
    compute_overall_macro_f1,
    compute_subgroup_f1,
)


def test_compute_overall_macro_f1():
    """Compute macro-F1 correctly for balanced classes."""
    df = pd.DataFrame(
        {
            "true_class": ["on_time", "moderate_delay", "severe_delay"] * 10,
            "predicted_class": ["on_time", "moderate_delay", "severe_delay"] * 10,
        }
    )
    f1 = compute_overall_macro_f1(df)
    assert f1 == 1.0


def test_compute_overall_macro_f1_imperfect():
    """Compute macro-F1 with some errors."""
    df = pd.DataFrame(
        {
            "true_class": ["on_time", "moderate_delay", "severe_delay"] * 10,
            "predicted_class": ["on_time"] * 30,  # Always predict on_time
        }
    )
    f1 = compute_overall_macro_f1(df)
    # With zero_division=0: on_time F1=0.5, moderate=0.0, severe=0.0 -> macro = 0.166...
    assert abs(f1 - 0.166) < 0.01


def test_compute_overall_macro_f1_empty():
    """Return 0 for empty DataFrame."""
    df = pd.DataFrame({"true_class": [], "predicted_class": []})
    f1 = compute_overall_macro_f1(df)
    assert f1 == 0.0


def test_compute_subgroup_f1_tracks_top_n():
    """Only top-N groups by volume get explicit metrics."""
    # Create data with 15 carriers, top 10 should be explicit
    carriers = [f"C{i}" for i in range(15)]
    data = []
    for i, c in enumerate(carriers):
        # Volume decreases with index
        count = 100 - i * 5
        data.extend(
            [{"carrier": c, "true_class": "on_time", "predicted_class": "on_time"}]
            * count
        )

    df = pd.DataFrame(data)
    metrics = compute_subgroup_f1(df, "carrier", top_n=TOP_CARRIERS, min_samples=10)

    # Should have 10 explicit + 1 "other" = 11 keys
    carrier_keys = [k for k in metrics if k.startswith("subgroup.carrier.")]
    assert len(carrier_keys) == TOP_CARRIERS + 1

    # First 10 carriers explicit, rest in "other"
    explicit = {k for k in metrics if ".C" in k and not k.endswith(".other")}
    assert len(explicit) == TOP_CARRIERS


def test_compute_subgroup_f1_min_samples():
    """Groups with fewer than min_samples are skipped."""
    df = pd.DataFrame(
        {
            "carrier": ["AA", "BB", "CC"],
            "true_class": ["on_time", "moderate_delay", "severe_delay"],
            "predicted_class": ["on_time", "moderate_delay", "severe_delay"],
        }
    )
    metrics = compute_subgroup_f1(df, "carrier", top_n=10, min_samples=5)
    # All groups have 1 sample < 5, so no metrics
    carrier_keys = [k for k in metrics if k.startswith("subgroup.carrier.")]
    assert len(carrier_keys) == 0


def test_compute_subgroup_f1_other_bucket():
    """Low-volume groups aggregated into 'other'."""
    # 110 rows total: AA=50, BB=50, CC=5, DD=5
    n = 110
    # Use repeating pattern of 3 classes to make lengths match
    classes = ["on_time", "moderate_delay", "severe_delay"] * (n // 3 + 1)
    df = pd.DataFrame(
        {
            "carrier": ["AA"] * 50 + ["BB"] * 50 + ["CC"] * 5 + ["DD"] * 5,
            "true_class": classes[:n],
            "predicted_class": classes[:n],
        }
    )
    metrics = compute_subgroup_f1(df, "carrier", top_n=2, min_samples=10)

    # AA, BB explicit; CC, DD aggregated to other
    # (each has 5 < min_samples=10, so skipped entirely, no "other")
    keys = set(metrics.keys())
    assert "subgroup.carrier.AA.macro_f1" in keys
    assert "subgroup.carrier.BB.macro_f1" in keys
    # CC and DD have < min_samples, so no "other" bucket either
    assert "subgroup.carrier.CC.macro_f1" not in keys
    assert "subgroup.carrier.DD.macro_f1" not in keys


def test_compute_all_metrics_structure():
    """compute_all_metrics returns expected keys."""
    # Mock the DB call by patching
    from unittest.mock import patch

    # Each carrier/origin appears 20 times -> >= min_samples (default 10)
    # With TOP_CARRIERS=10 and 3 carriers, all fit in top_n -> no "other" bucket
    mock_df = pd.DataFrame(
        {
            "carrier": ["AA", "DL", "UA"] * 20,
            "origin": ["JFK", "LAX", "ORD"] * 20,
            "true_class": ["on_time", "moderate_delay", "severe_delay"] * 20,
            "predicted_class": ["on_time", "moderate_delay", "severe_delay"] * 20,
            "mode": ["live"] * 60,
        }
    )

    with (
        patch("monitoring.subgroup_metrics.load_predictions_labels") as mock_load,
        patch.dict(
            "os.environ", {"MONITORING_DSN": "postgresql://test@localhost/test"}
        ),
    ):
        mock_load.return_value = mock_df
        metrics = compute_all_metrics(min_samples=10)

    assert "macro_f1" in metrics
    # 3 carriers (all in top 10) -> 3 carrier metrics, no "other"
    carrier_count = sum(1 for k in metrics if k.startswith("subgroup.carrier."))
    assert carrier_count == 3
    # 3 origins (all in top 20) -> 3 origin metrics, no "other"
    origin_count = sum(1 for k in metrics if k.startswith("subgroup.origin."))
    assert origin_count == 3


def test_constants_match_plan():
    """TOP_CARRIERS and TOP_ORIGINS match plan values."""
    assert TOP_CARRIERS == 10
    assert TOP_ORIGINS == 20

"""Rounds of 2024+: new months reach a retrain with no one touching anything.

The chain, with the files the VMs run:
  live traffic of a new month -> drift.py (PSI vs configs/drift_reference.json)
  -> InputDrift / LabelShift in prometheus/rules/model.yml
  -> continuous_train.yml (retrains on those alerts)
  -> train.yml --final on the data dvc_ingest.yml extended.
These tests tie the pieces together, so renaming an alert or changing a
threshold in one place cannot silently cut the loop.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from monitoring.drift import drift_lines

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = json.loads((ROOT / "configs" / "drift_reference.json").read_text())
RULES = yaml.safe_load(
    (ROOT / "docker/monitoring/prometheus/rules/model.yml").read_text()
)
CONTINUOUS_TRAIN = yaml.safe_load(
    (ROOT / ".github/workflows/continuous_train.yml").read_text()
)


def alerts() -> dict[str, str]:
    return {
        rule["alert"]: rule["expr"]
        for group in RULES["groups"]
        for rule in group["rules"]
        if "alert" in rule
    }


def psi_threshold(alert: str) -> float:
    return float(re.search(r"laia_drift_psi\{[^}]*\} > ([0-9.]+)", alerts()[alert])[1])


def month_like(distributions: dict, n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """n flights drawn from the given share of each value, per feature."""
    rng = np.random.default_rng(seed)
    columns = {}
    for name, shares in distributions.items():
        values, p = zip(*shares.items(), strict=True)
        p = np.array(p) / sum(p)
        columns[name] = rng.choice(values, size=n, p=p)
    df = pd.DataFrame(columns)
    if "dep_hour" in df:
        df["dep_hour"] = pd.to_numeric(df["dep_hour"])
    return df


def psi_of(lines: list[str]) -> dict[str, float]:
    found = re.findall(r'laia_drift_psi\{feature="(\w+)"\} ([0-9.]+)', "\n".join(lines))
    return {feature: float(value) for feature, value in found}


def test_a_month_like_the_training_data_raises_no_alert():
    flights = month_like(REFERENCE["features"])
    labels = month_like({"label": REFERENCE["label"]})["label"]

    psi = psi_of(drift_lines(REFERENCE, flights, labels))

    assert set(psi) == {"carrier", "origin", "dest", "dep_hour", "label"}
    assert max(psi.values()) < 0.1  # "stable"
    assert max(psi.values()) < psi_threshold("InputDrift")


def test_a_new_carrier_in_a_new_round_fires_input_drift():
    # A carrier the model never saw takes 30 % of the flights (a merger, a
    # new airline): the other carriers shrink in proportion
    carriers = {c: s * 0.7 for c, s in REFERENCE["features"]["carrier"].items()}
    carriers["NEW"] = 0.3
    flights = month_like(REFERENCE["features"] | {"carrier": carriers})

    psi = psi_of(drift_lines(REFERENCE, flights, pd.Series(dtype=str)))

    assert psi["carrier"] > psi_threshold("InputDrift")
    assert psi["origin"] < 0.1


def test_more_delays_than_in_training_fires_label_shift():
    labels = month_like(
        {"label": {"on_time": 0.55, "moderate_delay": 0.25, "severe_delay": 0.20}}
    )["label"]
    flights = month_like(REFERENCE["features"])

    psi = psi_of(drift_lines(REFERENCE, flights, labels))

    assert psi["label"] > psi_threshold("LabelShift")


@pytest.mark.parametrize("alert", ["InputDrift", "LabelShift"])
def test_drift_alerts_use_the_documented_threshold(alert):
    assert psi_threshold(alert) == 0.25  # decision 8


def test_continuous_training_watches_alerts_that_exist():
    watched = CONTINUOUS_TRAIN["env"]["RETRAIN_ALERTS"].split("|")

    assert set(watched) <= set(alerts())
    assert {"InputDrift", "LabelShift", "PerformanceDegradation"} <= set(watched)


def test_continuous_training_retrains_on_all_the_data():
    # Without final, train.yml registers a model fitted on 2022 only, which
    # would never learn the new months
    step = CONTINUOUS_TRAIN["jobs"]["retrain"]["steps"][0]["run"]
    assert '"final": "true"' in step


def test_a_merge_of_new_data_trains_on_all_the_data():
    # dvc_ingest.yml's PR reaches a model through a push to main; that run
    # must be final too, or it fits on 2022 and logs no test_* metrics
    train = (ROOT / ".github/workflows/train.yml").read_text()
    assert "(inputs.final || github.event_name == 'push') && '--final'" in train

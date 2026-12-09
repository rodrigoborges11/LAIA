import json

import pandas as pd
import pytest

from monitoring import drift


@pytest.fixture
def reference():
    train = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2023-01-01"] * 4 + ["2023-06-01"] * 4),
            "OP_UNIQUE_CARRIER": ["AA", "AA", "DL", "DL", "AA", "AA", "DL", "DL"],
            "ORIGIN": ["JFK"] * 8,
            "DEST": ["LAX"] * 8,
            "CRS_DEP_TIME": [830, 945, 1310, 1720, 830, 945, 1310, 1720],
            "target": ["on_time"] * 6 + ["moderate_delay", "severe_delay"],
        }
    )
    return drift.build_reference(train)


def live(carriers, n=600):
    return pd.DataFrame(
        {
            "carrier": (carriers * n)[:n],
            "origin": ["JFK"] * n,
            "dest": ["LAX"] * n,
            "dep_hour": ([8, 9, 13, 17] * n)[:n],
        }
    )


def value(lines, name):
    return float(next(line.split()[-1] for line in lines if line.startswith(name)))


def test_reference_profiles_each_feature(reference):
    assert reference["features"]["carrier"] == {"AA": 0.5, "DL": 0.5}
    # dep_hour as in pipeline.features: CRS_DEP_TIME // 100
    assert set(reference["features"]["dep_hour"]) == {"8", "9", "13", "17"}
    assert reference["label"]["on_time"] == 0.75
    json.dumps(reference)  # stored as JSON


def test_same_distribution_has_no_drift(reference):
    lines = drift.drift_lines(reference, live(["AA", "DL"]), pd.Series(dtype=str))

    assert value(lines, 'laia_drift_psi{feature="carrier"}') < 0.01
    assert value(lines, 'laia_drift_psi{feature="dep_hour"}') < 0.01


def test_a_new_carrier_mix_is_drift(reference):
    # Mostly a carrier never seen in training: PSI far above 0.25
    lines = drift.drift_lines(
        reference, live(["ZZ", "ZZ", "ZZ", "AA"]), pd.Series(dtype=str)
    )

    assert value(lines, 'laia_drift_psi{feature="carrier"}') > 0.25
    assert value(lines, 'laia_drift_chi2_pvalue{feature="carrier"}') < 0.01


def test_too_few_flights_write_only_the_counts(reference):
    lines = drift.drift_lines(reference, live(["AA"], n=10), pd.Series(dtype=str))

    assert lines == ["laia_drift_flights_24h 10", "laia_drift_labels_24h 0"]


def test_label_shift(reference):
    labels = pd.Series(["severe_delay"] * 600)

    lines = drift.drift_lines(reference, live(["AA", "DL"]), labels)

    assert value(lines, 'laia_drift_psi{feature="label"}') > 0.25


def test_missing_feature_is_skipped(reference):
    flights = live(["AA", "DL"]).assign(dep_hour=None)

    lines = drift.drift_lines(reference, flights, pd.Series(dtype=str))

    assert not any('feature="dep_hour"' in line for line in lines)


def test_textfile_is_written_whole(tmp_path):
    path = drift.write_textfile(["a 1", "b 2"], str(tmp_path))

    assert path.read_text() == "a 1\nb 2\n"
    assert not list(tmp_path.glob("*.tmp"))


def test_the_committed_reference_matches_the_code():
    ref = json.loads(drift.DEFAULT_REFERENCE.read_text())

    assert set(ref["features"]) == set(drift.FEATURES)
    assert set(ref["label"]) == {"on_time", "moderate_delay", "severe_delay"}

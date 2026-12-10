"""Writes of predictions and labels to the monitoring tables (serving/store.py).

CI has no Postgres, so the tables of monitoring/schema.py are created in
SQLite, with the database attached as schema "monitoring".
"""

import logging
import threading
from datetime import date

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sqlalchemy.ext.compiler import compiles

import serving.app
from monitoring.schema import create_tables
from serving import store
from serving.schemas import FlightRecord

client = TestClient(serving.app.app)


# SQLite only numbers the rows by itself for INTEGER primary keys
@compiles(sa.BigInteger, "sqlite")
def _bigint_as_integer(type_, compiler, **kw):
    return "INTEGER"


FLIGHT = {
    "FL_DATE": "2024-01-08",
    "OP_UNIQUE_CARRIER": "9E",
    "ORIGIN": "LGA",
    "DEST": "OMA",
    "CRS_DEP_TIME": 856,
    "CRS_ARR_TIME": 1135,
    "CRS_ELAPSED_TIME": 219.0,
    "DISTANCE": 1148.0,
}

LABELS_PAYLOAD = {
    "request_id": "req-1",
    "mode": "live",
    "labels": ["on_time", "severe_delay"],
    "outcomes": [
        {"ARR_TIME": 1124, "ARR_DELAY": -11.0, "TAXI_IN": 10.0, "NAS_DELAY": None},
        {"ARR_DELAY": 88.0, "NAS_DELAY": 6.0, "LATE_AIRCRAFT_DELAY": 82.0},
    ],
}


@pytest.fixture
def engine(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'main.db'}")
    monitoring_db = tmp_path / "monitoring.db"

    @sa.event.listens_for(engine, "connect")
    def attach(dbapi_connection, _):
        dbapi_connection.execute(f"ATTACH DATABASE '{monitoring_db}' AS monitoring")

    create_tables(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def monitoring_store(engine):
    s = store.MonitoringStore(engine)
    yield s
    s.close()


@pytest.fixture
def app_store(monitoring_store, monkeypatch, tmp_path):
    monkeypatch.setattr(serving.app, "monitoring_store", monitoring_store)
    monkeypatch.setenv("LABELS_PATH", str(tmp_path / "labels.jsonl"))
    return monitoring_store


def rows(engine, table):
    with engine.connect() as conn:
        result = conn.execute(
            sa.text(f"SELECT * FROM monitoring.{table} ORDER BY flight_index")
        )
        return [dict(r._mapping) for r in result]


def counter(name, table, mode):
    labels = {"table": table, "mode": mode}
    return REGISTRY.get_sample_value(f"{name}_total", labels) or 0.0


# --- rows built from the requests ---


@pytest.mark.parametrize(
    ("crs_dep_time", "hour"),
    [(856, 8), (5, 0), (2359, 23), (2400, 24), (None, None), (2500, None), (-1, None)],
)
def test_dep_hour_is_the_hour_not_hhmm(crs_dep_time, hour):
    assert store.dep_hour(crs_dep_time) == hour


def test_day_of_week_matches_bts():
    assert store.day_of_week(date(2024, 1, 8)) == 1  # Monday
    assert store.day_of_week(date(2024, 1, 14)) == 7  # Sunday
    assert store.day_of_week(None) is None


def test_prediction_rows_one_per_flight_with_the_whole_flight():
    flights = [FlightRecord(**FLIGHT), FlightRecord(**{**FLIGHT, "ORIGIN": None})]

    built = store.prediction_rows(
        "req-1", "live", flights, ["on_time", "severe_delay"], "4"
    )

    assert [r["flight_index"] for r in built] == [0, 1]
    first = built[0]
    assert first["predicted_class"] == "on_time"
    assert (first["carrier"], first["origin"], first["dest"]) == ("9E", "LGA", "OMA")
    assert (first["dep_hour"], first["day_of_week"]) == (8, 1)
    assert first["model_version"] == "4"
    assert first["instance"]["FL_DATE"] == "2024-01-08"
    assert first["instance"]["DISTANCE"] == 1148.0
    assert built[1]["origin"] is None


def test_prediction_rows_need_a_request_id():
    assert (
        store.prediction_rows(None, "live", [FlightRecord(**FLIGHT)], ["on_time"], None)
        == []
    )


def test_prediction_rows_cut_values_to_the_column_sizes():
    flight = FlightRecord(**{**FLIGHT, "OP_UNIQUE_CARRIER": "X" * 50})

    [row] = store.prediction_rows("r" * 100, "m" * 50, [flight], ["on_time"], None)

    assert len(row["request_id"]) == 64
    assert len(row["mode"]) == 20
    assert len(row["carrier"]) == 10


def test_label_rows_from_the_leaderboard_payload():
    first, second = store.label_rows(LABELS_PAYLOAD)

    assert (first["flight_index"], first["true_label"]) == (0, "on_time")
    assert (first["arr_delay"], first["arr_time"], first["taxi_in"]) == (
        -11.0,
        1124,
        10.0,
    )
    assert first["nas_delay"] is None
    assert first["raw_payload"] == LABELS_PAYLOAD["outcomes"][0]
    assert (second["true_label"], second["late_aircraft_delay"]) == (
        "severe_delay",
        82.0,
    )
    assert second["mode"] == "live"


@pytest.mark.parametrize(
    "payload",
    [["a", "list"], {"labels": ["on_time"]}, {"request_id": "", "labels": ["on_time"]}],
)
def test_label_rows_skip_payloads_that_cannot_be_joined(payload):
    assert store.label_rows(payload) == []


def test_label_rows_tolerate_odd_payloads():
    payload = {
        "request_id": "r",
        "labels": ["on_time", "moderate_delay"],
        "outcomes": [{"ARR_DELAY": "not a number", "ARR_TIME": "1124"}],
    }

    first, second = store.label_rows(payload)

    assert (first["arr_delay"], first["arr_time"]) == (None, 1124)
    assert (second["true_label"], second["raw_payload"]) == ("moderate_delay", None)


# --- writes ---


def test_predictions_and_labels_join_on_request_and_flight(engine, monitoring_store):
    flights = [FlightRecord(**FLIGHT), FlightRecord(**FLIGHT)]
    monitoring_store.save_predictions(
        "req-1", "live", flights, ["on_time", "on_time"], "4"
    )
    monitoring_store.save_labels(LABELS_PAYLOAD)
    monitoring_store.flush()

    with engine.connect() as conn:
        joined = conn.execute(
            sa.text(
                "SELECT p.flight_index, p.predicted_class, l.true_label "
                "FROM monitoring.predictions p JOIN monitoring.labels l "
                "USING (request_id, flight_index) ORDER BY p.flight_index"
            )
        ).all()
    assert [tuple(r) for r in joined] == [
        (0, "on_time", "on_time"),
        (1, "on_time", "severe_delay"),
    ]


def test_a_batch_sent_twice_is_stored_once(engine, monitoring_store):
    for _ in range(2):
        monitoring_store.save_predictions(
            "req-1", "live", [FlightRecord(**FLIGHT)], ["on_time"], None
        )
        monitoring_store.save_labels(LABELS_PAYLOAD)
    monitoring_store.flush()

    assert len(rows(engine, "predictions")) == 1
    assert len(rows(engine, "labels")) == 2


def test_orphan_labels_are_kept(engine, monitoring_store):
    # No prediction for this request_id (e.g. the API restarted): decision 10
    monitoring_store.save_labels(LABELS_PAYLOAD)
    monitoring_store.flush()

    assert len(rows(engine, "labels")) == 2


def test_rows_written_are_counted(monitoring_store):
    live = counter("laia_monitoring_rows_written", "predictions", "live")
    sandbox = counter("laia_monitoring_rows_written", "predictions", "sandbox")

    monitoring_store.save_predictions(
        "req-1", "live", [FlightRecord(**FLIGHT)] * 3, ["on_time"] * 3, None
    )
    monitoring_store.save_predictions(
        "req-2", "sandbox", [FlightRecord(**FLIGHT)], ["on_time"], None
    )
    monitoring_store.flush()

    # Split by mode, as laia_flights_classified_total
    assert counter("laia_monitoring_rows_written", "predictions", "live") == live + 3
    assert (
        counter("laia_monitoring_rows_written", "predictions", "sandbox") == sandbox + 1
    )


def test_a_failed_write_is_counted_not_raised(tmp_path):
    # No tables in this database
    broken = store.MonitoringStore(
        sa.create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    )
    before = counter("laia_monitoring_store_errors", "labels", "live")

    broken.save_labels(LABELS_PAYLOAD)
    broken.flush()
    broken.close()

    assert counter("laia_monitoring_store_errors", "labels", "live") == before + 1


def test_database_down_logs_one_line_not_a_traceback(tmp_path, caplog):
    # SQLite cannot open a file in a folder that does not exist
    down = store.MonitoringStore(
        sa.create_engine(f"sqlite:///{tmp_path / 'no' / 'db'}")
    )

    with caplog.at_level(logging.WARNING, logger="serving.store"):
        down.save_labels(LABELS_PAYLOAD)
        down.flush()
    down.close()

    [record] = caplog.records
    assert "database unavailable" in record.getMessage()
    assert "request_id=req-1" in record.getMessage()  # to trace the lost batch
    assert record.exc_info is None


def test_a_failed_write_logs_its_request_id(tmp_path, caplog):
    broken = store.MonitoringStore(
        sa.create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    )

    with caplog.at_level(logging.WARNING, logger="serving.store"):
        broken.save_predictions(
            "req-lost", "live", [FlightRecord(**FLIGHT)], ["on_time"], None
        )
        broken.flush()
    broken.close()

    assert "request_id=req-lost" in caplog.text


def test_batches_are_dropped_when_the_queue_is_full(engine):
    slow = store.MonitoringStore(engine, max_pending=1)
    release = threading.Event()
    before = counter("laia_monitoring_store_dropped", "labels", "live")

    # Holds the only slot
    slow._submit(store.LABELS, "r", "live", lambda: release.wait(5) and [])
    slow.save_labels(LABELS_PAYLOAD)
    release.set()
    slow.close()

    assert counter("laia_monitoring_store_dropped", "labels", "live") == before + 1
    assert rows(engine, "labels") == []


# --- the API ---


def test_classify_stores_its_predictions(engine, app_store):
    response = client.post(
        "/classify",
        json={
            "request_id": "req-api",
            "mode": "sandbox",
            "instances": [FLIGHT, FLIGHT],
        },
    )
    app_store.flush()

    assert response.status_code == 200
    stored = rows(engine, "predictions")
    assert [r["predicted_class"] for r in stored] == response.json()["classifications"]
    assert {r["mode"] for r in stored} == {"sandbox"}


def test_labels_are_stored_in_the_table_and_in_the_jsonl(engine, app_store, tmp_path):
    response = client.post("/labels", json=LABELS_PAYLOAD)
    app_store.flush()

    assert response.status_code == 200
    assert [r["true_label"] for r in rows(engine, "labels")] == [
        "on_time",
        "severe_delay",
    ]
    assert (tmp_path / "labels.jsonl").exists()


def test_classify_answers_when_the_database_fails(tmp_path, monkeypatch):
    broken = store.MonitoringStore(
        sa.create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    )
    monkeypatch.setattr(serving.app, "monitoring_store", broken)

    response = client.post("/classify", json={"request_id": "r", "instances": [FLIGHT]})
    broken.close()

    assert response.status_code == 200


# --- configuration ---


def test_no_store_without_dsn(monkeypatch):
    monkeypatch.delenv("MONITORING_DSN", raising=False)

    assert store.from_env() is None


def test_invalid_dsn_disables_the_store(monkeypatch):
    monkeypatch.setenv("MONITORING_DSN", "not a database url")

    assert store.from_env() is None


def test_the_dsn_password_never_reaches_the_logs(monkeypatch, caplog):
    monkeypatch.setenv(
        "MONITORING_DSN", "postgresql+psycopg://writer:s3cret@localhost:1/db"
    )

    with caplog.at_level(logging.INFO, logger="serving.store"):
        created = store.from_env()
    created.close()

    assert created is not None
    assert "s3cret" not in caplog.text

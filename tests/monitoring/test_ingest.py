"""Live traffic back into the training data, and retention (monitoring/ingest.py).

The tables are created in SQLite, attached as schema "monitoring", and filled
through serving/store.py, the code the API uses, so the test follows a real
flight from /classify and /labels to a training row.
"""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy.ext.compiler import compiles

from monitoring import ingest
from monitoring.schema import create_tables
from pipeline.data import DTYPES
from serving import store
from serving.schemas import FlightRecord


@compiles(sa.BigInteger, "sqlite")
def _bigint_as_integer(type_, compiler, **kw):
    return "INTEGER"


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


@pytest.fixture(autouse=True)
def use_test_engine(engine, monkeypatch):
    """main() reads MONITORING_DSN; here it gets the SQLite engine."""
    monkeypatch.setattr(ingest, "_engine", lambda dsn: engine)


def existing_data() -> pd.DataFrame:
    """Two flights shaped like data/processed/flights.parquet."""
    df = pd.DataFrame(
        {
            "FL_DATE": pd.to_datetime(["2023-12-30", "2023-12-31"]),
            "OP_UNIQUE_CARRIER": ["AA", "9E"],
            "TAIL_NUM": ["N1", "N2"],
            "OP_CARRIER_FL_NUM": [10.0, 20.0],
            "ORIGIN": ["JFK", "LGA"],
            "ORIGIN_STATE_ABR": ["NY", "NY"],
            "DEST": ["LAX", "OMA"],
            "DEST_STATE_ABR": ["CA", "NE"],
            "CRS_DEP_TIME": [900.0, 856.0],
            "CRS_ARR_TIME": [1230.0, 1135.0],
            "CRS_ELAPSED_TIME": [390.0, 219.0],
            "DISTANCE": [2475.0, 1148.0],
            "ARR_DELAY": [-5.0, 70.0],
            "target": ["on_time", "severe_delay"],
        }
    )
    df = df.astype({c: t for c, t in DTYPES.items() if c in df})
    df["target"] = pd.Categorical(
        df["target"], ["on_time", "moderate_delay", "severe_delay"], ordered=True
    )
    df["FL_DATE"] = df["FL_DATE"].astype("datetime64[ms]")
    return df


def flight(**changes) -> FlightRecord:
    base = {
        "FL_DATE": "2024-01-08",
        "OP_UNIQUE_CARRIER": "9E",
        "ORIGIN": "LGA",
        "DEST": "OMA",
        "CRS_DEP_TIME": 856,
        "CRS_ARR_TIME": 1135,
        "CRS_ELAPSED_TIME": 219.0,
        "DISTANCE": 1148.0,
        "OP_CARRIER_FL_NUM": 20,
        "TAIL_NUM": "N2",
    }
    return FlightRecord(**(base | changes))


def send(engine, request_id, flights, delays, mode="live"):
    """/classify then /labels for a batch, through the API's store."""
    s = store.MonitoringStore(engine)
    s.save_predictions(
        request_id, mode, flights, ["on_time"] * len(flights), model_version="4"
    )
    s.save_labels(
        {
            "request_id": request_id,
            "mode": mode,
            "outcomes": [{"ARR_DELAY": d} for d in delays],
        }
    )
    s.close()


def test_training_rows_have_the_columns_and_target_of_the_training_data():
    labelled = pd.DataFrame(
        {
            "instance": [flight().model_dump(mode="json")],
            "arr_delay": [30.0],
            "created_at": [datetime.now(UTC)],
        }
    )
    rows = ingest.training_rows(labelled, {"LGA": "NY", "OMA": "NE"})

    assert list(rows.columns) == ingest.COLUMNS
    row = rows.iloc[0]
    assert row["FL_DATE"] == pd.Timestamp("2024-01-08")
    assert (row["ORIGIN_STATE_ABR"], row["DEST_STATE_ABR"]) == ("NY", "NE")
    assert row["target"] == "moderate_delay"  # 15 <= 30 < 60, as make_target


def test_ingest_appends_live_labelled_flights_once(engine, tmp_path):
    data = tmp_path / "flights.parquet"
    existing_data().to_parquet(data, index=False)
    send(
        engine,
        "live-1",
        [flight(), flight(OP_UNIQUE_CARRIER="WN", OP_CARRIER_FL_NUM=7, ORIGIN="BOS")],
        [-3.0, 95.0],
    )
    send(engine, "sandbox-1", [flight(OP_CARRIER_FL_NUM=99)], [5.0], mode="sandbox")
    send(engine, "live-no-delay", [flight(OP_CARRIER_FL_NUM=55)], [None])

    def run():
        assert ingest.main(["ingest", "--data", str(data), "--min-rows", "1"]) == 0
        return pd.read_parquet(data)

    after = run()
    assert len(after) == 4  # 2 + the 2 live flights with a delay
    new = after[after["FL_DATE"] == "2024-01-08"]
    assert set(new["OP_UNIQUE_CARRIER"].astype(str)) == {"9E", "WN"}
    assert set(new["target"].astype(str)) == {"on_time", "severe_delay"}
    # BOS was never in the training data: no state, but the row is kept
    assert new.loc[new["ORIGIN"] == "BOS", "ORIGIN_STATE_ABR"].isna().all()
    # Same column types (the categories grow with the new carriers and airports)
    assert list(after.dtypes.astype(str)) == list(existing_data().dtypes.astype(str))
    assert after["target"].cat.ordered
    assert after["FL_DATE"].is_monotonic_increasing

    assert len(run()) == 4  # nothing new the second time


def test_ingest_leaves_the_data_alone_below_min_rows(engine, tmp_path):
    data = tmp_path / "flights.parquet"
    existing_data().to_parquet(data, index=False)
    send(engine, "live-1", [flight()], [10.0])

    assert ingest.main(["ingest", "--data", str(data), "--min-rows", "5"]) == 0

    assert len(pd.read_parquet(data)) == 2


def test_retention_exports_only_the_old_rows(engine, tmp_path):
    send(engine, "old", [flight()], [10.0])
    send(engine, "recent", [flight(OP_CARRIER_FL_NUM=21)], [20.0])
    old = datetime.now(UTC) - timedelta(days=120)
    with engine.begin() as conn:
        for table in ("predictions", "labels"):
            conn.execute(
                sa.text(
                    f"UPDATE monitoring.{table} SET created_at = :old "
                    "WHERE request_id = 'old'"
                ),
                {"old": old},
            )
    out = tmp_path / "monitoring"

    assert ingest.main(["retention", "--out-dir", str(out), "--days", "90"]) == 0

    month = old.strftime("%Y-%m")
    predictions = pd.read_parquet(out / f"predictions_{month}.parquet")
    labels = pd.read_parquet(out / f"labels_{month}.parquet")
    assert list(predictions["request_id"]) == ["old"]
    assert list(labels["request_id"]) == ["old"]
    assert "9E" in predictions.loc[0, "instance"]  # the flight, as JSON text
    assert len(list(out.iterdir())) == 2

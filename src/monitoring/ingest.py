"""Live traffic back into the training data, and retention of the tables.

Run by dvc_ingest.yml (on VM1, daily). Closes the loop data -> model -> API
-> labels -> data:

- ingest: the live flights that already have their true delay (prediction
  joined with its label) are turned into training rows, with the columns of
  data/processed/flights.parquet, and appended to it. Flights already in the
  file are skipped, so running it twice adds nothing. dvc_ingest.yml then
  runs `dvc add` + `dvc push` and opens a PR with the new .dvc; merging it
  starts train.yml.
- retention (decision 11): rows older than 90 days in monitoring.predictions
  and monitoring.labels are exported to data/monitoring/<table>_YYYY-MM.parquet
  (versioned with DVC) before the workflow deletes them from Postgres.

The API stores the flight as it reached /classify (predictions.instance);
the states of the airports are not sent, so they come from the training data.
The target is computed from ARR_DELAY with the same rule as the training
data (data.make_target); labels without ARR_DELAY (cancelled, diverted) are
left out, as prepare_data.py leaves them out.

    python -m monitoring.ingest ingest --data data/processed/flights.parquet
    python -m monitoring.ingest retention --out-dir data/monitoring
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from pipeline.data import DTYPES, make_target

# Columns of data/processed/flights.parquet, in order
COLUMNS = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "TAIL_NUM",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "ORIGIN_STATE_ABR",
    "DEST",
    "DEST_STATE_ABR",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "ARR_DELAY",
    "target",
]
# One flight: same day, carrier, flight number and route
KEY = ["FL_DATE", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST"]
# Below this many new flights the data (and the model) are left as they are
MIN_NEW_ROWS = 1000
RETENTION_DAYS = 90

LABELLED_SQL = """
    SELECT p.instance, l.arr_delay, p.created_at
    FROM monitoring.predictions p
    JOIN monitoring.labels l
      ON l.request_id = p.request_id AND l.flight_index = p.flight_index
    WHERE p.mode = 'live' AND p.instance IS NOT NULL AND l.arr_delay IS NOT NULL
"""


def airport_states(df: pd.DataFrame) -> dict[str, str]:
    """Airport -> state, from the training data (the API is not sent it).

    Unique pairs first: on the categorical columns that is cheap, while
    turning 2 x 13M values into strings would take gigabytes on VM1.
    """
    pairs = [
        df[[airport, state]]
        .drop_duplicates()
        .astype(str)
        .set_axis(["airport", "state"], axis=1)
        for airport, state in (
            ("ORIGIN", "ORIGIN_STATE_ABR"),
            ("DEST", "DEST_STATE_ABR"),
        )
    ]
    pairs = pd.concat(pairs).drop_duplicates("airport")
    return pairs.set_index("airport")["state"].to_dict()


def training_rows(labelled: pd.DataFrame, states: dict[str, str]) -> pd.DataFrame:
    """Live flights with their label -> rows like flights.parquet."""
    if labelled.empty:
        return pd.DataFrame(columns=COLUMNS)
    instances = labelled["instance"].map(
        lambda v: json.loads(v) if isinstance(v, str) else v
    )
    rows = pd.json_normalize(instances.tolist())
    rows = rows.reindex(columns=COLUMNS)
    rows["FL_DATE"] = pd.to_datetime(rows["FL_DATE"], errors="coerce")
    rows["ORIGIN_STATE_ABR"] = rows["ORIGIN"].map(states)
    rows["DEST_STATE_ABR"] = rows["DEST"].map(states)
    rows["ARR_DELAY"] = pd.to_numeric(labelled["arr_delay"].values, errors="coerce")
    rows["target"] = make_target(rows["ARR_DELAY"])
    # A flight without date or carrier cannot be placed in time nor joined
    rows = rows.dropna(subset=["FL_DATE", "OP_UNIQUE_CARRIER", "ARR_DELAY"])
    return rows.drop_duplicates(KEY, keep="last")


def _key(df: pd.DataFrame) -> pd.Series:
    """Flight identity as text; the flight number as a float in both (the
    parquet has 20.0, the JSON of the API 20)."""
    number = pd.to_numeric(df["OP_CARRIER_FL_NUM"], errors="coerce").astype("float64")
    return (
        df["FL_DATE"].dt.strftime("%Y-%m-%d")
        + "|"
        + df["OP_UNIQUE_CARRIER"].astype(str)
        + "|"
        + number.astype(str)
        + "|"
        + df["ORIGIN"].astype(str)
        + "|"
        + df["DEST"].astype(str)
    )


def append(existing: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """existing + the rows of new that it does not have yet; and how many.

    Only the days of the new rows are compared (13M rows as strings would
    not fit in VM1's memory), and the categories are widened instead of
    turning the whole file into strings.
    """
    if new.empty:
        return existing, 0
    same_days = existing[existing["FL_DATE"].isin(new["FL_DATE"].unique())]
    new = new[~_key(new).isin(set(_key(same_days)))]
    if new.empty:
        return existing, 0
    # existing's categories are widened in place: a copy of 13M rows would
    # double the memory on VM1 (main() reads it just for this)
    new = new.copy()
    for column, dtype in DTYPES.items():
        if column not in existing.columns:
            continue
        if dtype == "category":
            values = new[column].dropna().astype(str).unique()
            categories = existing[column].cat.categories.union(values)
            existing[column] = existing[column].cat.set_categories(categories)
            new[column] = pd.Categorical(new[column], categories=categories)
        else:
            new[column] = new[column].astype(existing[column].dtype)
    target = existing["target"].dtype
    new["target"] = pd.Categorical(
        new["target"].astype(str), categories=target.categories, ordered=True
    )
    new["FL_DATE"] = new["FL_DATE"].astype(existing["FL_DATE"].dtype)
    both = pd.concat([existing, new[existing.columns]], ignore_index=True)
    both = both.sort_values("FL_DATE", kind="stable", ignore_index=True)
    return both, len(new)


def export_old(engine, out_dir: Path, cutoff: datetime) -> dict[str, int]:
    """Rows created before cutoff -> out_dir/<table>_YYYY-MM.parquet.

    A month file that already exists is merged with the new rows, so a month
    split over two runs ends up in one file. Returns rows per table.
    """
    from sqlalchemy import text

    counts = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for table in ("predictions", "labels"):
        sql = text(f"SELECT * FROM monitoring.{table} WHERE created_at < :cutoff")
        with engine.connect() as conn:
            old = pd.read_sql(sql, conn, params={"cutoff": cutoff})
        counts[table] = len(old)
        if old.empty:
            continue
        for column in ("instance", "raw_payload"):
            if column in old:  # JSON columns as text: parquet keeps them as is
                old[column] = old[column].map(
                    lambda v: None if v is None else json.dumps(v)
                )
        month = pd.to_datetime(old["created_at"], utc=True).dt.strftime("%Y-%m")
        for m, part in old.groupby(month):
            path = out_dir / f"{table}_{m}.parquet"
            if path.exists():
                part = pd.concat([pd.read_parquet(path), part]).drop_duplicates("id")
            part.to_parquet(path, index=False)
    return counts


def _engine(dsn: str | None):
    from sqlalchemy import create_engine

    dsn = dsn or os.getenv("MONITORING_DSN")
    if not dsn:
        print("MONITORING_DSN not set", file=sys.stderr)
        sys.exit(1)
    return create_engine(dsn, future=True)


def _output(**values) -> None:
    """key=value lines for $GITHUB_OUTPUT (printed too)."""
    lines = [f"{k}={v}" for k, v in values.items()]
    print("\n".join(lines))
    if path := os.getenv("GITHUB_OUTPUT"):
        with open(path, "a") as f:
            f.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="append labelled live flights")
    ing.add_argument("--data", default="data/processed/flights.parquet")
    ing.add_argument("--min-rows", type=int, default=MIN_NEW_ROWS)
    ing.add_argument("--dsn", help="Postgres DSN (default: MONITORING_DSN)")
    ret = sub.add_parser("retention", help="export rows older than --days")
    ret.add_argument("--out-dir", default="data/monitoring")
    ret.add_argument("--days", type=int, default=RETENTION_DAYS)
    ret.add_argument("--dsn", help="Postgres DSN (default: MONITORING_DSN)")
    args = p.parse_args(argv)

    engine = _engine(args.dsn)
    if args.command == "retention":
        cutoff = datetime.now(UTC) - timedelta(days=args.days)
        counts = export_old(engine, Path(args.out_dir), cutoff)
        _output(
            cutoff=cutoff.isoformat(),
            exported_predictions=counts["predictions"],
            exported_labels=counts["labels"],
        )
        return 0

    from sqlalchemy import text

    with engine.connect() as conn:
        labelled = pd.read_sql(text(LABELLED_SQL), conn)
    existing = pd.read_parquet(args.data)
    new = training_rows(labelled, airport_states(existing))
    merged, added = append(existing, new)
    print(f"{len(labelled)} labelled live flights, {added} not yet in {args.data}")
    if added < args.min_rows:
        print(f"Fewer than {args.min_rows} new flights: data left as it is")
        _output(added=added, changed="false")
        return 0
    merged.to_parquet(args.data, index=False)
    last = merged["FL_DATE"].max().date()
    _output(added=added, changed="true", rows=len(merged), last_date=last)
    return 0


if __name__ == "__main__":
    sys.exit(main())

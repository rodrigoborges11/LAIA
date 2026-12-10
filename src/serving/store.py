"""Writes the predictions and labels of the API to the monitoring tables.

One row per flight in monitoring.predictions (from /classify) and in
monitoring.labels (from /labels), keyed by (request_id, flight_index), so the
view monitoring.prediction_vs_label can join them. The rolling macro-F1, the
subgroup metrics and the drift detection read from there.

The API must answer the leaderboard whatever happens to Postgres, so the
writes never run in the request:

- they go to a single worker thread of their own, not FastAPI's thread pool,
  so a slow database cannot take the threads /classify needs;
- the queue is bounded: when it is full (Postgres down for a while), new
  batches are dropped and counted instead of piling up in memory;
- a failed write is logged and counted in /metrics, never raised.

Without MONITORING_DSN nothing is stored (local runs, tests, CI).
"""

import logging
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import sqlalchemy as sa

from serving import metrics
from serving.schemas import FlightRecord

logger = logging.getLogger(__name__)

# Batches waiting to be written; past this they are dropped (and counted)
MAX_PENDING = 200
# Seconds: a database that does not answer must not hold the queue for long
CONNECT_TIMEOUT = 5
STATEMENT_TIMEOUT_MS = 10_000

# Only the columns the API writes. The tables, the view and the column sizes
# are defined in monitoring/schema.py; values are cut to those sizes here,
# because Postgres rejects the whole insert if one value is too long.
PREDICTIONS = sa.table(
    "predictions",
    sa.column("request_id", sa.String),
    sa.column("flight_index", sa.Integer),
    sa.column("mode", sa.String),
    sa.column("predicted_class", sa.String),
    sa.column("carrier", sa.String),
    sa.column("origin", sa.String),
    sa.column("dest", sa.String),
    sa.column("dep_hour", sa.Integer),
    sa.column("day_of_week", sa.Integer),
    sa.column("model_version", sa.String),
    sa.column("instance", sa.JSON),
    schema="monitoring",
)
LABELS = sa.table(
    "labels",
    sa.column("request_id", sa.String),
    sa.column("flight_index", sa.Integer),
    sa.column("mode", sa.String),
    sa.column("arr_delay", sa.Float),
    sa.column("arr_time", sa.Integer),
    sa.column("taxi_in", sa.Float),
    sa.column("carrier_delay", sa.Float),
    sa.column("weather_delay", sa.Float),
    sa.column("nas_delay", sa.Float),
    sa.column("security_delay", sa.Float),
    sa.column("late_aircraft_delay", sa.Float),
    sa.column("true_label", sa.String),
    sa.column("raw_payload", sa.JSON),
    schema="monitoring",
)

# Outcome field from the leaderboard -> column in monitoring.labels
OUTCOME_COLUMNS = {
    "ARR_DELAY": "arr_delay",
    "TAXI_IN": "taxi_in",
    "CARRIER_DELAY": "carrier_delay",
    "WEATHER_DELAY": "weather_delay",
    "NAS_DELAY": "nas_delay",
    "SECURITY_DELAY": "security_delay",
    "LATE_AIRCRAFT_DELAY": "late_aircraft_delay",
}


def _text(value: object, size: int) -> str | None:
    return None if value is None else str(value)[:size]


def _float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: object) -> int | None:
    number = _float(value)
    return None if number is None or number != number else int(number)


def dep_hour(crs_dep_time: int | None) -> int | None:
    """Scheduled departure hour from HHMM (856 -> 8), computed as in
    pipeline.features and monitoring.drift (CRS_DEP_TIME // 100).

    The drift reference uses the hour, so storing HHMM would read as drift.
    Values outside 0-2400 are not times and give None.
    """
    if crs_dep_time is None or not 0 <= crs_dep_time <= 2400:
        return None
    return crs_dep_time // 100


def day_of_week(fl_date: date | None) -> int | None:
    """1 = Monday ... 7 = Sunday, as the BTS DAY_OF_WEEK column."""
    return None if fl_date is None else fl_date.isoweekday()


def prediction_rows(
    request_id: str | None,
    mode: str | None,
    flights: Sequence[FlightRecord],
    predictions: Sequence[str],
    model_version: str | None,
) -> list[dict]:
    """One row per flight. No rows without request_id: they could never be
    joined with their labels (manual requests)."""
    if not request_id:
        return []
    return [
        {
            "request_id": _text(request_id, 64),
            "flight_index": index,
            "mode": _text(mode, 20),
            "predicted_class": prediction,
            "carrier": _text(flight.OP_UNIQUE_CARRIER, 10),
            "origin": _text(flight.ORIGIN, 10),
            "dest": _text(flight.DEST, 10),
            "dep_hour": dep_hour(flight.CRS_DEP_TIME),
            "day_of_week": day_of_week(flight.FL_DATE),
            "model_version": _text(model_version, 64),
            # The whole flight, so dvc_ingest.yml can turn live traffic
            # back into training rows
            "instance": flight.model_dump(mode="json"),
        }
        for index, (flight, prediction) in enumerate(
            zip(flights, predictions, strict=True)
        )
    ]


def label_rows(payload: object) -> list[dict]:
    """One row per flight of a /labels delivery.

    labels[i] and outcomes[i] belong to flight i of the /classify batch with
    the same request_id. Labels without a matching prediction are kept too
    (decision 10). A payload without request_id or lists gives no rows.
    """
    if not isinstance(payload, dict) or not payload.get("request_id"):
        return []
    labels = payload.get("labels")
    outcomes = payload.get("outcomes")
    labels = labels if isinstance(labels, list) else []
    outcomes = outcomes if isinstance(outcomes, list) else []

    rows = []
    for index in range(max(len(labels), len(outcomes))):
        label = labels[index] if index < len(labels) else None
        outcome = outcomes[index] if index < len(outcomes) else None
        outcome = outcome if isinstance(outcome, dict) else {}
        row = {
            "request_id": _text(payload["request_id"], 64),
            "flight_index": index,
            "mode": _text(payload.get("mode"), 20),
            "arr_time": _int(outcome.get("ARR_TIME")),
            "true_label": _text(label, 20),
            "raw_payload": outcome or None,
        }
        for field, column in OUTCOME_COLUMNS.items():
            row[column] = _float(outcome.get(field))
        rows.append(row)
    return rows


def _insert(engine: sa.Engine, table: sa.TableClause):
    """INSERT ... ON CONFLICT DO NOTHING: a batch sent twice is stored once.

    Needs only the INSERT privilege of the monitoring_writer role.
    """
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:  # sqlite, in the tests
        from sqlalchemy.dialects.sqlite import insert
    return insert(table).on_conflict_do_nothing()


class MonitoringStore:
    def __init__(self, engine: sa.Engine, max_pending: int = MAX_PENDING):
        self.engine = engine
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="monitoring-store"
        )
        self._slots = threading.BoundedSemaphore(max_pending)

    def save_predictions(
        self,
        request_id: str | None,
        mode: str | None,
        flights: Sequence[FlightRecord],
        predictions: Sequence[str],
        model_version: str | None,
    ) -> None:
        """Queues the rows of one /classify batch; returns at once."""
        self._submit(
            PREDICTIONS,
            request_id,
            mode,
            prediction_rows,
            request_id,
            mode,
            list(flights),
            list(predictions),
            model_version,
        )

    def save_labels(self, payload: object) -> None:
        """Queues the rows of one /labels delivery; returns at once."""
        summary = payload if isinstance(payload, dict) else {}
        self._submit(
            LABELS,
            summary.get("request_id"),
            summary.get("mode"),
            label_rows,
            payload,
        )

    def flush(self) -> None:
        """Waits for the queued writes (tests, shutdown)."""
        self._executor.submit(lambda: None).result()

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self.engine.dispose()

    def _submit(
        self,
        table: sa.TableClause,
        request_id: object,
        mode: object,
        build_rows: Callable[..., list[dict]],
        *args,
    ) -> None:
        # request_id goes to the logs, so a lost batch can be traced; the mode
        # label lets the dashboards compare the live flights classified with
        # the live rows stored
        labels = {"table": table.name, "mode": metrics.mode_label(mode)}
        if not self._slots.acquire(blocking=False):
            metrics.MONITORING_STORE_DROPPED.labels(**labels).inc()
            logger.warning(
                "monitoring store: queue full, %s batch request_id=%s dropped",
                table.name,
                request_id,
            )
            return
        try:
            self._executor.submit(
                self._write, table, request_id, labels, build_rows, args
            )
        except RuntimeError:  # executor shut down (API stopping)
            self._slots.release()
            metrics.MONITORING_STORE_DROPPED.labels(**labels).inc()

    def _write(
        self,
        table: sa.TableClause,
        request_id: object,
        labels: dict[str, str],
        build_rows: Callable[..., list[dict]],
        args,
    ) -> None:
        try:
            # Built here, in the worker, to keep the request path free
            rows = build_rows(*args)
            if rows:
                with self.engine.begin() as conn:
                    conn.execute(_insert(self.engine, table), rows)
                metrics.MONITORING_ROWS_WRITTEN.labels(**labels).inc(len(rows))
        except sa.exc.OperationalError as error:
            # Database down or unreachable: one line, not a traceback per batch
            metrics.MONITORING_STORE_ERRORS.labels(**labels).inc()
            logger.warning(
                "monitoring store: database unavailable, %s batch request_id=%s "
                "not stored (%s)",
                table.name,
                request_id,
                str(error.orig).splitlines()[0] if error.orig else type(error).__name__,
            )
        except Exception:
            metrics.MONITORING_STORE_ERRORS.labels(**labels).inc()
            logger.exception(
                "monitoring store: could not write %s batch request_id=%s",
                table.name,
                request_id,
            )
        finally:
            self._slots.release()


def from_env() -> MonitoringStore | None:
    """The store for MONITORING_DSN, or None when it is not set or invalid.

    The DSN carries a password, so it never goes to the logs.
    """
    dsn = os.getenv("MONITORING_DSN")
    if not dsn:
        logger.info("MONITORING_DSN not set: predictions and labels not stored")
        return None
    try:
        url = sa.make_url(dsn)
        connect_args = {}
        if url.get_backend_name() == "postgresql":
            connect_args = {
                "connect_timeout": CONNECT_TIMEOUT,
                "options": f"-c statement_timeout={STATEMENT_TIMEOUT_MS}",
            }
        engine = sa.create_engine(
            url,
            pool_pre_ping=True,  # Postgres restarts do not break the pool
            pool_size=1,
            max_overflow=1,
            connect_args=connect_args,
        )
    except Exception as error:
        logger.warning(
            "MONITORING_DSN is invalid (%s): predictions and labels not stored",
            type(error).__name__,
        )
        return None
    logger.info("Storing predictions and labels in %s", url.render_as_string())
    return MonitoringStore(engine)

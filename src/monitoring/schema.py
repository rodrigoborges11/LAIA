"""Schema definitions for the monitoring Postgres tables.

Run once to initialise the `monitoring` schema:
    python -m monitoring.schema

Tables:
- monitoring.predictions: one row per flight in a /classify batch
- monitoring.labels: ground-truth from /labels endpoint
- monitoring.prediction_vs_label: view joining predictions + labels
"""

import os

import sqlalchemy as sa

DEFAULT_DSN = os.getenv("MONITORING_DSN")


def get_engine(dsn: str | None = None) -> sa.Engine:
    dsn = dsn or os.getenv("MONITORING_DSN")
    if not dsn:
        raise RuntimeError("MONITORING_DSN environment variable not set")
    return sa.create_engine(dsn, future=True)


def create_schema(engine: sa.Engine) -> None:
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS monitoring"))


def create_tables(engine: sa.Engine) -> None:
    meta = sa.MetaData(schema="monitoring")

    sa.Table(
        "predictions",
        meta,
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.String(64), nullable=False, index=True),
        sa.Column("flight_index", sa.Integer, nullable=False),
        sa.Column(
            "mode", sa.String(20), nullable=True, index=True
        ),  # sandbox | live | any
        sa.Column("predicted_class", sa.String(20), nullable=False),
        sa.Column("carrier", sa.String(10), nullable=True, index=True),
        sa.Column("origin", sa.String(10), nullable=True, index=True),
        sa.Column("dest", sa.String(10), nullable=True),
        sa.Column("dep_hour", sa.Integer, nullable=True),
        sa.Column("day_of_week", sa.Integer, nullable=True),
        sa.Column(
            "model_version", sa.String(64), nullable=True
        ),  # for F1 per model version
        # The flight as it reached /classify (FlightRecord.model_dump(mode="json")):
        # dvc_ingest.yml needs FL_DATE, CRS_*_TIME, DISTANCE... to turn live
        # flights + labels back into training rows
        sa.Column("instance", sa.JSON, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "request_id", "flight_index", name="uq_predictions_req_idx"
        ),
    )

    sa.Table(
        "labels",
        meta,
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("request_id", sa.String(64), nullable=False, index=True),
        sa.Column("flight_index", sa.Integer, nullable=False),
        sa.Column("mode", sa.String(20), nullable=True, index=True),
        sa.Column("arr_delay", sa.Float, nullable=True),
        sa.Column(
            "arr_time", sa.Integer, nullable=True
        ),  # leaderboard sends 1124 as int
        sa.Column("taxi_in", sa.Float, nullable=True),
        sa.Column("carrier_delay", sa.Float, nullable=True),
        sa.Column("weather_delay", sa.Float, nullable=True),
        sa.Column("nas_delay", sa.Float, nullable=True),
        sa.Column("security_delay", sa.Float, nullable=True),
        sa.Column("late_aircraft_delay", sa.Float, nullable=True),
        sa.Column(
            "true_label", sa.String(20), nullable=True
        ),  # from leaderboard "labels" field
        sa.Column(
            "raw_payload", sa.JSON, nullable=True
        ),  # full outcomes for future use
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("request_id", "flight_index", name="uq_labels_req_idx"),
    )

    meta.create_all(engine)


def create_view(engine: sa.Engine) -> None:
    ddl = """
    CREATE OR REPLACE VIEW monitoring.prediction_vs_label AS
    SELECT
        p.request_id,
        p.flight_index,
        p.mode,
        p.predicted_class,
        p.carrier,
        p.origin,
        p.dest,
        p.dep_hour,
        p.day_of_week,
        p.model_version,
        l.arr_delay,
        l.arr_time,
        l.true_label,
        CASE
            WHEN l.true_label IS NOT NULL THEN l.true_label
            WHEN l.arr_delay IS NOT NULL THEN
                CASE
                    WHEN l.arr_delay < 15 THEN 'on_time'
                    WHEN l.arr_delay < 60 THEN 'moderate_delay'
                    ELSE 'severe_delay'
                END
            ELSE NULL
        END AS true_class,
        p.created_at AS predicted_at,
        l.created_at AS labeled_at
    FROM monitoring.predictions p
    LEFT JOIN monitoring.labels l
        ON p.request_id = l.request_id
        AND p.flight_index = l.flight_index
    """
    with engine.begin() as conn:
        conn.execute(sa.text(ddl))


def migrate(engine: sa.Engine) -> None:
    """Columns added after the tables were first created (create_all skips
    tables that already exist). Safe to run again."""
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "ALTER TABLE monitoring.predictions "
                "ADD COLUMN IF NOT EXISTS instance JSON"
            )
        )


def main() -> None:
    engine = get_engine()
    create_schema(engine)
    create_tables(engine)
    migrate(engine)
    create_view(engine)
    print("Schema 'monitoring' initialised (predictions, labels, prediction_vs_label)")


if __name__ == "__main__":
    main()

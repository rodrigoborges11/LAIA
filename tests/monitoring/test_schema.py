"""Tests for monitoring schema (require a running Postgres).

Run with: uv run pytest tests/monitoring/test_schema.py -v
"""

import pytest
import sqlalchemy as sa

from monitoring.schema import create_schema, create_tables, create_view, get_engine


@pytest.fixture(scope="module")
def engine():
    """Use the default DSN; tests are skipped if Postgres is not reachable."""
    try:
        eng = get_engine()
        with eng.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
        yield eng
    except Exception as e:
        pytest.skip(f"Postgres not reachable: {e}")


def test_create_schema(engine):
    create_schema(engine)
    with engine.connect() as conn:
        query = (
            "SELECT schema_name "
            "FROM information_schema.schemata "
            "WHERE schema_name = 'monitoring'"
        )
        result = conn.execute(sa.text(query)).fetchone()
    assert result is not None


def test_create_tables(engine):
    create_tables(engine)
    with engine.connect() as conn:
        query = (
            "SELECT table_name "
            "FROM information_schema.tables "
            "WHERE table_schema = 'monitoring' ORDER BY table_name"
        )
        tables = conn.execute(sa.text(query)).fetchall()
    table_names = [r[0] for r in tables]
    assert "predictions" in table_names
    assert "labels" in table_names


def test_predictions_columns(engine):
    with engine.connect() as conn:
        cols = conn.execute(
            sa.text("""
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'monitoring' AND table_name = 'predictions'
                ORDER BY ordinal_position
            """)
        ).fetchall()
    col_names = {c[0] for c in cols}
    expected = {
        "id",
        "request_id",
        "flight_index",
        "mode",
        "predicted_class",
        "carrier",
        "origin",
        "dest",
        "dep_hour",
        "day_of_week",
        "created_at",
    }
    assert expected.issubset(col_names)
    # request_id is String(64) -> character varying in Postgres
    request_id_col = next(c for c in cols if c[0] == "request_id")
    assert request_id_col[1] == "character varying"


def test_labels_columns(engine):
    with engine.connect() as conn:
        cols = conn.execute(
            sa.text("""
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'monitoring' AND table_name = 'labels'
                ORDER BY ordinal_position
            """)
        ).fetchall()
    col_names = {c[0] for c in cols}
    expected = {
        "id",
        "request_id",
        "flight_index",
        "mode",
        "arr_delay",
        "arr_time",
        "taxi_in",
        "carrier_delay",
        "weather_delay",
        "nas_delay",
        "security_delay",
        "late_aircraft_delay",
        "created_at",
    }
    assert expected.issubset(col_names)


def test_prediction_vs_label_view(engine):
    create_view(engine)
    with engine.connect() as conn:
        # View exists
        result = conn.execute(
            sa.text("SELECT 1 FROM monitoring.prediction_vs_label LIMIT 1")
        )
        # Just verify the view can be queried (empty result is fine)
        _ = result.fetchall()


def test_unique_constraints(engine):
    """Verify unique constraints on (request_id, flight_index) exist."""
    with engine.connect() as conn:
        constraints = conn.execute(
            sa.text("""
                SELECT conname, contype
                FROM pg_constraint c
                JOIN pg_namespace n ON n.oid = c.connamespace
                WHERE n.nspname = 'monitoring' AND contype = 'u'
            """)
        ).fetchall()
    constraint_names = {c[0] for c in constraints}
    assert "uq_predictions_req_idx" in constraint_names
    assert "uq_labels_req_idx" in constraint_names


def test_indexes_exist(engine):
    """Verify key indexes exist for query performance."""
    with engine.connect() as conn:
        indexes = conn.execute(
            sa.text("""
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'monitoring'
            """)
        ).fetchall()
    index_names = {i[0] for i in indexes}
    # Primary keys create indexes automatically; check explicit indexes
    assert any("request_id" in name for name in index_names)
    assert any("mode" in name for name in index_names)


def test_predictions_keep_the_whole_flight(engine):
    # dvc_ingest.yml rebuilds training rows from it; migrate() adds it to
    # tables created before the column existed
    from monitoring.schema import migrate

    create_tables(engine)
    migrate(engine)
    migrate(engine)  # twice: safe to run again
    with engine.connect() as conn:
        columns = {
            r[0]
            for r in conn.execute(
                sa.text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'monitoring' AND table_name = 'predictions'"
                )
            )
        }
    assert "instance" in columns

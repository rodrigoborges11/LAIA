"""Input and label drift of the live traffic against the training data.

Every hour (rolling_f1.yml, on VM2) this compares the live flights of the last
24 h in monitoring.predictions with a profile of the training data, and writes
the result for Prometheus (node-exporter textfile collector):

- PSI (Population Stability Index) per feature: carrier, origin, destination
  and scheduled departure hour. Rule of thumb: < 0.1 stable, 0.1-0.25 some
  shift, > 0.25 drift (the alert threshold, decision 8).
- Chi-squared p-value for the categorical ones. With thousands of flights a
  day almost any difference is "significant", so it is shown, not alerted on;
  PSI measures how big the shift is.
- PSI of the true labels that arrived on /labels (label shift: more delays
  than in training means the model's class balance is off).
- The production model's offline macro-F1 (from MLflow), so the dashboard and
  the alerts can compare it with the live rolling macro-F1 (compute_rolling_f1).

Day of week and month are left out on purpose: a 24 h window holds one or two
days of one month, so they would always look drifted against a whole year.

    python -m monitoring.drift reference --data data/processed/flights.parquet
    python -m monitoring.drift compute --output-dir /textfile
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

DEFAULT_REFERENCE = (
    Path(__file__).resolve().parents[2] / "configs" / "drift_reference.json"
)
DEFAULT_OUTPUT_DIR = "/var/lib/prometheus/textfile_collector"

# Monitoring column -> training column
FEATURES = {
    "carrier": "OP_UNIQUE_CARRIER",
    "origin": "ORIGIN",
    "dest": "DEST",
    "dep_hour": "CRS_DEP_TIME",
}
CATEGORICAL = ("carrier", "origin", "dest")
# Airports beyond the busiest ones share one "other" bin: with ~370 of them a
# day of traffic leaves most bins nearly empty, and PSI would just be noise
TOP_AIRPORTS = 30
# Below this many live flights in 24 h the result is noise; nothing is written
MIN_FLIGHTS = 500
MIN_LABELS = 500
OTHER = "other"
EPS = 1e-4


def dep_hour(crs_dep_time: pd.Series) -> pd.Series:
    """Scheduled departure hour, as in pipeline.features (CRS_DEP_TIME // 100)."""
    return (pd.to_numeric(crs_dep_time) // 100).astype("Int64")


def distribution(values: pd.Series, keep: list[str] | None = None) -> dict[str, float]:
    """Share of each value; with keep, everything else goes into "other"."""
    values = values.dropna().astype(str)
    if keep is not None:
        values = values.where(values.isin(keep), OTHER)
    return {k: float(v) for k, v in values.value_counts(normalize=True).items()}


def build_reference(df: pd.DataFrame) -> dict:
    """Profile of the training data: the share of each bin per feature."""
    features = {}
    for name, column in FEATURES.items():
        values = dep_hour(df[column]) if name == "dep_hour" else df[column]
        keep = None
        if name in ("origin", "dest"):
            keep = list(values.value_counts().head(TOP_AIRPORTS).index.astype(str))
        features[name] = distribution(values, keep)
    return {
        "n_flights": len(df),
        "date_range": [
            str(df["FL_DATE"].min().date()),
            str(df["FL_DATE"].max().date()),
        ],
        "features": features,
        "label": distribution(df["target"]),
    }


def align(
    reference: dict[str, float], live: pd.Series
) -> tuple[list[float], list[int]]:
    """Live counts in the reference's bins; unseen values go to "other"."""
    live = live.dropna().astype(str)
    if OTHER in reference:
        live = live.where(live.isin(reference.keys()), OTHER)
    counts = live.value_counts()
    bins = sorted(set(reference) | set(counts.index))
    expected = [reference.get(b, 0.0) for b in bins]
    observed = [int(counts.get(b, 0)) for b in bins]
    return expected, observed


def psi(expected: list[float], observed: list[int]) -> float:
    """Population Stability Index; empty bins get EPS so the log stays finite."""
    total = sum(observed)
    value = 0.0
    for e, o in zip(expected, observed, strict=True):
        e = max(e, EPS)
        a = max(o / total, EPS)
        value += (a - e) * math.log(a / e)
    return value


def chi2_pvalue(expected: list[float], observed: list[int]) -> float:
    from scipy.stats import chisquare

    total = sum(observed)
    floor = [max(e, EPS) for e in expected]
    scale = sum(floor)
    f_exp = [total * e / scale for e in floor]
    return float(chisquare(observed, f_exp).pvalue)


def drift_lines(reference: dict, flights: pd.DataFrame, labels: pd.Series) -> list[str]:
    """Prometheus lines for the live window; empty features are skipped."""
    lines = [
        f"laia_drift_flights_24h {len(flights)}",
        f"laia_drift_labels_24h {len(labels)}",
    ]
    if len(flights) >= MIN_FLIGHTS:
        for name, ref in reference["features"].items():
            if name not in flights or flights[name].notna().sum() == 0:
                continue
            values = flights[name]
            if name == "dep_hour":
                values = pd.to_numeric(values).astype("Int64")
            expected, observed = align(ref, values)
            lines.append(
                f'laia_drift_psi{{feature="{name}"}} {psi(expected, observed):.6f}'
            )
            if name in CATEGORICAL:
                p = chi2_pvalue(expected, observed)
                lines.append(f'laia_drift_chi2_pvalue{{feature="{name}"}} {p:.6g}')
    if len(labels) >= MIN_LABELS:
        expected, observed = align(reference["label"], labels)
        lines.append(f'laia_drift_psi{{feature="label"}} {psi(expected, observed):.6f}')
    return lines


def load_live(engine, hours: int = 24) -> tuple[pd.DataFrame, pd.Series]:
    """Live flights (inputs) and the true labels that arrived for them."""
    from sqlalchemy import text

    window = {"hours": hours}
    flights_sql = text("""
        SELECT carrier, origin, dest, dep_hour
        FROM monitoring.predictions
        WHERE mode = 'live' AND created_at >= NOW() - make_interval(hours => :hours)
    """)
    labels_sql = text("""
        SELECT true_class
        FROM monitoring.prediction_vs_label
        WHERE mode = 'live' AND true_class IS NOT NULL
          AND predicted_at >= NOW() - make_interval(hours => :hours)
    """)
    with engine.connect() as conn:
        flights = pd.read_sql(flights_sql, conn, params=window)
        labels = pd.read_sql(labels_sql, conn, params=window)["true_class"]
    return flights, labels


def baseline_macro_f1() -> float | None:
    """Offline macro-F1 of the model in production (test set if logged)."""
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return None
    from mlflow.tracking import MlflowClient

    from common.promotion import METRICS, model_info

    name = os.getenv("MLFLOW_MODEL_NAME", "flight-delay-classifier")
    info = model_info(MlflowClient(), name, alias="production")
    if info is None:
        return None
    return next((info.metrics[m] for m in METRICS if m in info.metrics), None)


def write_textfile(
    lines: list[str], output_dir: str, filename: str = "laia_drift.prom"
) -> Path:
    path = Path(output_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.rename(path)  # atomic: node-exporter never reads half a file
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    ref = sub.add_parser("reference", help="profile the training data")
    ref.add_argument("--data", default="data/processed/flights.parquet")
    ref.add_argument("--out", default=str(DEFAULT_REFERENCE))

    comp = sub.add_parser("compute", help="drift of the last 24 h of live traffic")
    comp.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    comp.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    comp.add_argument("--dsn", help="Postgres DSN (default: MONITORING_DSN)")
    args = p.parse_args(argv)

    if args.command == "reference":
        columns = ["FL_DATE", "target", *FEATURES.values()]
        reference = build_reference(pd.read_parquet(args.data, columns=columns))
        Path(args.out).write_text(
            json.dumps(reference, indent=1, sort_keys=True) + "\n"
        )
        print(f"Reference of {reference['n_flights']} flights written to {args.out}")
        return 0

    from sqlalchemy import create_engine

    dsn = args.dsn or os.getenv("MONITORING_DSN")
    if not dsn:
        print("MONITORING_DSN not set", file=sys.stderr)
        return 1
    reference = json.loads(Path(args.reference).read_text())
    flights, labels = load_live(create_engine(dsn, future=True))
    lines = drift_lines(reference, flights, labels)

    try:
        baseline = baseline_macro_f1()
    except Exception as e:  # MLflow down must not stop the drift metrics
        print(f"Baseline macro-F1 not read: {e}", file=sys.stderr)
        baseline = None
    if baseline is not None:
        lines.append(f"laia_model_baseline_macro_f1 {baseline:.6f}")
    lines.append(f"laia_drift_last_run_timestamp_seconds {int(time.time())}")

    path = write_textfile(lines, args.output_dir)
    print(f"{len(flights)} live flights, {len(labels)} labels; wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

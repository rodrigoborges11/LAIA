"""Prometheus metrics of the API, split by the leaderboard's mode.

Latency, request counts and HTTP status codes come from the instrumentator in
app.py. The counters here add what it cannot see: how many flights were
classified, as which class, and how many label deliveries arrived, each
labelled with the mode of the request. Only mode="live" is production traffic;
dashboards and alerts must filter on it, so the sandbox flights (January
2024, sent every few minutes) never mix with the live ones.
"""

from prometheus_client import Counter

from serving.schemas import KNOWN_MODES

# Mode label for a request with no mode or an unexpected one (e.g. manual
# tests). Keeping the label to three values bounds the number of series.
OTHER_MODE = "other"

CLASSIFY_REQUESTS = Counter(
    "laia_classify_requests",
    "Batches answered by /classify, by mode",
    ["mode"],
)
FLIGHTS_CLASSIFIED = Counter(
    "laia_flights_classified",
    "Flights classified by /classify, by mode and predicted class",
    ["mode", "prediction"],
)
LABELS_RECEIVED = Counter(
    "laia_labels_received",
    "Deliveries received by /labels, by mode",
    ["mode"],
)
LABELS_STORE_ERRORS = Counter(
    "laia_labels_store_errors",
    "Label deliveries that could not be stored",
)

# Writes to the monitoring tables in Postgres (serving/store.py), by table and
# mode, to compare with laia_flights_classified_total{mode}
MONITORING_ROWS_WRITTEN = Counter(
    "laia_monitoring_rows_written",
    "Rows sent to the monitoring tables, by table and mode (repeats are skipped there)",
    ["table", "mode"],
)
MONITORING_STORE_ERRORS = Counter(
    "laia_monitoring_store_errors",
    "Batches that could not be written to the monitoring tables, by table and mode",
    ["table", "mode"],
)
MONITORING_STORE_DROPPED = Counter(
    "laia_monitoring_store_dropped",
    "Batches dropped because the write queue was full, by table and mode",
    ["table", "mode"],
)


def mode_label(mode: object) -> str:
    """Maps a request's mode to sandbox, live or other."""
    return mode if mode in KNOWN_MODES else OTHER_MODE


def record_classify(mode: object, predictions: list[str]) -> None:
    label = mode_label(mode)
    CLASSIFY_REQUESTS.labels(mode=label).inc()
    for prediction in set(predictions):
        FLIGHTS_CLASSIFIED.labels(mode=label, prediction=prediction).inc(
            predictions.count(prediction)
        )


def record_labels(mode: object) -> None:
    LABELS_RECEIVED.labels(mode=mode_label(mode)).inc()

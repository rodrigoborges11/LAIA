"""Storage for the true outcomes the leaderboard sends to POST /labels.

Provisional: each payload is appended as one JSON line to a local file until
the monitoring tables in Postgres are ready. The payload is stored as it
arrives, with the time it was received, so nothing is lost while its exact
format is still being confirmed.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_LABELS_PATH = "/tmp/laia/labels.jsonl"


def labels_path() -> Path:
    return Path(os.getenv("LABELS_PATH", DEFAULT_LABELS_PATH))


def save_labels(payload: object, path: Path | None = None) -> None:
    """Appends one labels payload to the JSONL file. Raises on I/O errors."""
    path = path or labels_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"received_at": datetime.now(UTC).isoformat(), "payload": payload}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

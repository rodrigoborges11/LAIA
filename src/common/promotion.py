"""Decides whether the staging model goes to production on its own.

Decision 9 (revised 7 Dec): after the staging container passes the contract
tests, staging goes to production on its own only if

- staging beats production by more than MIN_GAIN on the same metric
  (test_macro_f1, the July-December 2023 test set; macro_f1 until the final
  runs log the test metrics), and
- there is no active alert on production.

When staging and production are the same model version, only the code or the
image changed: the contract tests are the check, and it goes too. Anything
else keeps production as it is. To promote anyway (fresher data, a leakage
fix), run the Promote workflow by hand with `force`; only people with write
access can, and the run records who.

    python -m common.promotion   # prints auto=true|false and the reason
"""

import argparse
import json
import os
import sys
import urllib.request
from typing import NamedTuple

MIN_GAIN = 0.005
# Preferred first: the test metrics are what decision 9 compares
METRICS = ("test_macro_f1", "macro_f1")


class ModelInfo(NamedTuple):
    version: str
    metrics: dict[str, float]


class Decision(NamedTuple):
    auto: bool
    reason: str


def decide(
    staging: ModelInfo,
    production: ModelInfo | None,
    active_alerts: int | None,
    min_gain: float = MIN_GAIN,
) -> Decision:
    """active_alerts is None when there is no Alertmanager to ask yet."""
    if active_alerts:
        return Decision(False, f"{active_alerts} active alert(s) on production")
    alerts = (
        "alerts not checked (no Alertmanager)"
        if active_alerts is None
        else "no active alerts"
    )

    if production is None:
        return Decision(True, f"no production model yet; {alerts}")
    if staging.version == production.version:
        return Decision(
            True,
            f"same model (version {staging.version}), only code or image "
            f"changed; {alerts}",
        )

    metric = next(
        (m for m in METRICS if m in staging.metrics and m in production.metrics),
        None,
    )
    if metric is None:
        return Decision(False, f"no metric in common to compare ({', '.join(METRICS)})")

    s, p = staging.metrics[metric], production.metrics[metric]
    comparison = (
        f"{metric}: staging v{staging.version}={s:.4f}, "
        f"production v{production.version}={p:.4f}, needs > {p + min_gain:.4f}"
    )
    if s > p + min_gain:
        return Decision(True, f"{comparison}; {alerts}")
    return Decision(False, comparison)


def model_info(
    client, model_name: str, alias: str | None = None, version: str | None = None
) -> ModelInfo | None:
    """The model under an alias, or a given registry version."""
    from mlflow.exceptions import MlflowException

    try:
        if version is not None:
            mv = client.get_model_version(model_name, version)
        else:
            mv = client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None
    metrics = client.get_run(mv.run_id).data.metrics
    return ModelInfo(str(mv.version), dict(metrics))


def count_active_alerts(alertmanager_url: str | None) -> int | None:
    """Active, unsilenced alerts; None when no Alertmanager is configured."""
    if not alertmanager_url:
        return None
    url = (
        alertmanager_url.rstrip("/")
        + "/api/v2/alerts?active=true&silenced=false&inhibited=false"
    )
    with urllib.request.urlopen(url, timeout=10) as r:
        return len(json.load(r))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-name",
        default=os.getenv("MLFLOW_MODEL_NAME", "flight-delay-classifier"),
    )
    p.add_argument(
        "--alertmanager-url",
        default=os.getenv("ALERTMANAGER_URL"),
        help="e.g. http://10.17.0.240:9093; without it alerts are not checked",
    )
    p.add_argument(
        "--candidate-version",
        help="registry version baked into the staging image "
        "(model/registered_version.txt); without it, the @staging alias",
    )
    args = p.parse_args(argv)

    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    staging = model_info(
        client, args.model_name, alias="staging", version=args.candidate_version
    )
    if staging is None:
        print(f"No candidate model to promote in '{args.model_name}'", file=sys.stderr)
        return 1
    production = model_info(client, args.model_name, alias="production")
    decision = decide(staging, production, count_active_alerts(args.alertmanager_url))

    print(f"auto={'true' if decision.auto else 'false'}")
    print(f"staging_version={staging.version}")
    print(f"reason={decision.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

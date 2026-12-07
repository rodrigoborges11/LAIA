#!/usr/bin/env python3
"""Reset workflow for an MLflow experiment with stale artifact location.

Use this script to rename or delete an existing experiment and optionally
recreate it with the same name. Recreating against a server started with
--serve-artifacts lets MLflow assign a proxied artifact location.
"""

import argparse
import os
from datetime import UTC, datetime

import mlflow
from mlflow.tracking import MlflowClient

DEFAULT_TRACKING_URI = "http://10.17.0.236:5000"
DEFAULT_EXPERIMENT_NAME = "flight-delay-severity"


def _now_suffix() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rename/delete an old MLflow experiment and optionally recreate it "
            "with the original name."
        )
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        help="MLflow tracking URI.",
    )
    parser.add_argument(
        "--name",
        default=os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME),
        help="Target experiment name.",
    )

    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--delete",
        action="store_true",
        help="Soft-delete the existing experiment.",
    )
    action.add_argument(
        "--rename",
        action="store_true",
        help="Rename the existing experiment.",
    )

    parser.add_argument(
        "--new-name",
        help=("New name used with --rename. Defaults to <name>-legacy-<timestamp>."),
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the experiment with the original --name.",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)

    experiment = client.get_experiment_by_name(args.name)
    if experiment is None:
        print(f"Experiment '{args.name}' does not exist. Nothing to reset.")
    else:
        if args.delete:
            client.delete_experiment(experiment.experiment_id)
            print(f"Deleted experiment '{args.name}' (id={experiment.experiment_id}).")
        elif args.rename:
            new_name = args.new_name or f"{args.name}-legacy-{_now_suffix()}"
            if client.get_experiment_by_name(new_name) is not None:
                raise ValueError(
                    f"Cannot rename to '{new_name}': an experiment with this "
                    "name already exists."
                )
            client.rename_experiment(experiment.experiment_id, new_name)
            print(
                f"Renamed experiment '{args.name}' to '{new_name}' "
                f"(id={experiment.experiment_id})."
            )

    if args.recreate:
        recreated = client.get_experiment_by_name(args.name)
        if recreated is None:
            experiment_id = client.create_experiment(args.name)
            recreated = client.get_experiment(experiment_id)
        print(
            f"Active experiment '{args.name}' id={recreated.experiment_id}, "
            f"artifact_location={recreated.artifact_location}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

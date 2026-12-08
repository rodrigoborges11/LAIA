"""Downloads a registered model from MLflow into a local folder.

The serving image copies model/ into /app/model, so the CI build runs this
before docker build:

    uv run python scripts/download_model.py --alias production --dst model
"""

import argparse
import os
import shutil
from pathlib import Path

import mlflow

DEFAULT_TRACKING_URI = "http://10.17.0.236:5000"
VERSION_FILE = "registered_version.txt"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-name",
        default=os.getenv("MLFLOW_MODEL_NAME", "flight-delay-classifier"),
    )
    p.add_argument("--alias", default="production")
    p.add_argument("--dst", default="model", help="folder to put the model in")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    uri = f"models:/{args.model_name}@{args.alias}"

    dst = Path(args.dst)
    # Keep .gitkeep so the folder stays in the repository
    for item in dst.glob("*"):
        if item.name != ".gitkeep":
            shutil.rmtree(item) if item.is_dir() else item.unlink()
    dst.mkdir(parents=True, exist_ok=True)

    mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(dst))
    if not (dst / "MLmodel").exists():
        raise SystemExit(f"{uri} was downloaded but {dst}/MLmodel is missing")

    # Which registry version is baked into the image: promote.yml reads it, so
    # it compares and promotes that version, not whatever the alias points at
    # by then
    version = mlflow.MlflowClient().get_model_version_by_alias(
        args.model_name, args.alias
    )
    (dst / VERSION_FILE).write_text(f"{version.version}\n")
    print(f"{uri} (version {version.version}) -> {dst}/")


if __name__ == "__main__":
    main()

import argparse
import os

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def promote_model(
    from_alias: str | None = None,
    to_alias: str | None = None,
    model_name: str | None = None,
    version: int | None = None,
) -> None:
    """Promove modelo no MLflow Registry via Aliases."""
    from_alias = from_alias or os.getenv("FROM_ALIAS")
    to_alias = to_alias or os.getenv("TO_ALIAS")
    fallback_name = os.getenv("MODEL_NAME", "flight-delay-classifier")
    model_name = model_name or os.getenv("MLFLOW_MODEL_NAME", fallback_name)
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://10.17.0.204:5000")

    if not to_alias:
        raise EnvironmentError(
            "Falta definir a variável de ambiente: TO_ALIAS (ou --to-alias)"
        )
    if not model_name:
        raise EnvironmentError(
            "Falta definir a variável de ambiente: MLFLOW_MODEL_NAME"
        )

    print(f"Connecting to MLflow at {mlflow_uri}")
    client = MlflowClient(tracking_uri=mlflow_uri)

    if version is None:
        if not from_alias:
            raise EnvironmentError(
                "Falta definir a variável: FROM_ALIAS (ou --from-alias/version)"
            )
        try:
            model_version_obj = client.get_model_version_by_alias(
                model_name, from_alias
            )
            target_version = model_version_obj.version
            print(
                f"Found {model_name} version {target_version} under alias "
                f"'{from_alias}'"
            )
        except MlflowException as exc:
            raise RuntimeError(
                f"No model tagged with alias '{from_alias}' found for "
                f"'{model_name}'. MLflow error: {exc}"
            ) from exc
    else:
        target_version = str(version)

    client.set_registered_model_alias(
        name=model_name, alias=to_alias, version=target_version
    )
    print(f"Promoted {model_name} version {target_version} to '{to_alias}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Promote MLflow model version via aliases"
    )
    parser.add_argument("--from-alias", default=None)
    parser.add_argument("--to-alias", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--version", type=int, default=None)

    args = parser.parse_args()
    promote_model(
        from_alias=args.from_alias,
        to_alias=args.to_alias,
        model_name=args.model_name,
        version=args.version,
    )

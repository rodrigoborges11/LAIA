import argparse
import os

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

DEFAULT_TRACKING_URI = "http://10.17.0.204:5000"


def _is_missing_model_resource(exc: MlflowException) -> bool:
    """Detecta recurso ausente no registry do MLflow sem confundir outros erros."""
    error_code = getattr(exc, "error_code", None)
    if error_code == "RESOURCE_DOES_NOT_EXIST":
        return True
    message = str(exc).lower()
    return any(
        token in message
        for token in (
            "resource does not exist",
            "no model tagged",
            "no model version",
            "not found",
        )
    )


def list_model_aliases(
    model_name: str | None = None,
    tracking_uri: str | None = None,
) -> list[dict[str, list[str] | str]]:
    """Lista versões atuais do modelo e aliases atribuídos no MLflow Registry."""
    model_name = model_name or os.getenv("MLFLOW_MODEL_NAME", "flight-delay-classifier")
    mlflow_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    client = MlflowClient(tracking_uri=mlflow_uri)

    entries: list[dict[str, list[str] | str]] = []
    versions = client.search_model_versions(f"name='{model_name}'")

    for model_version in versions:
        version = str(getattr(model_version, "version", ""))
        aliases = getattr(model_version, "aliases", []) or []
        if not aliases:
            try:
                version_details = client.get_model_version(model_name, version)
                aliases = getattr(version_details, "aliases", []) or []
            except MlflowException:
                aliases = []
        entries.append({"version": version, "aliases": list(aliases)})

    return entries


def promote_model(
    from_alias: str | None = None,
    to_alias: str | None = None,
    model_name: str | None = None,
    version: int | None = None,
) -> None:
    """Promove modelo no MLflow Registry validando integridade de aliases."""
    from_alias = from_alias or os.getenv("FROM_ALIAS")
    to_alias = to_alias or os.getenv("TO_ALIAS")
    model_name = model_name or os.getenv("MLFLOW_MODEL_NAME", "flight-delay-classifier")
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)

    if not to_alias:
        raise ValueError("Variável obrigatória em falta: TO_ALIAS")
    if from_alias and from_alias == to_alias:
        raise ValueError(
            f"Origem e destino idênticos ('{from_alias}'). Promoção cancelada."
        )

    print(f"Connecting to MLflow at {mlflow_uri}")
    client = MlflowClient(tracking_uri=mlflow_uri)

    if version is None:
        if not from_alias:
            raise ValueError("Obrigatório fornecer from_alias ou version.")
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
            if _is_missing_model_resource(exc):
                raise RuntimeError(
                    f"Alias '{from_alias}' não existe para o modelo '{model_name}'."
                ) from exc
            raise RuntimeError(f"Erro ao contactar o MLflow: {exc}") from exc
    else:
        target_version = str(version)

    try:
        client.set_registered_model_alias(
            name=model_name, alias=to_alias, version=target_version
        )
        print(f"Promoted {model_name} version {target_version} to '{to_alias}'")
    except MlflowException as exc:
        raise RuntimeError(
            f"Falha ao atribuir o alias '{to_alias}' à versão {target_version} "
            f"do modelo '{model_name}': {exc}"
        ) from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Promote MLflow model version via aliases"
    )
    parser.add_argument("--from-alias", default=None)
    parser.add_argument("--to-alias", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument(
        "--list-aliases",
        action="store_true",
        help="List model versions and aliases in the MLflow registry.",
    )

    args = parser.parse_args()
    if args.list_aliases:
        for entry in list_model_aliases(model_name=args.model_name):
            print(f"version={entry['version']} aliases={entry['aliases']}")
        raise SystemExit(0)

    promote_model(
        from_alias=args.from_alias,
        to_alias=args.to_alias,
        model_name=args.model_name,
        version=args.version,
    )

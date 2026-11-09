import os

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn  # mlflow.sklearn is lazy; import the real module
from mlflow.models import infer_signature

DEFAULT_TRACKING_URI = "http://10.17.0.204:5000"


def _lightgbm_trusted_types() -> list[str]:
    """Tipos explícitos esperados pelo skops para serialização do LightGBM."""
    return [
        "lightgbm.sklearn.LGBMClassifier",
        "lightgbm.basic.Booster",
        "collections.OrderedDict",
    ]


def _is_lightgbm_model(model) -> bool:
    """Deteta se o modelo sendo registado é do tipo LightGBM."""
    model_type = type(model)
    module = getattr(model_type, "__module__", "")
    qualname = getattr(model_type, "__qualname__", "")
    return "lightgbm" in module or "LGBM" in qualname


def _log_model_with_fallback(
    model,
    artifact_path: str,
    signature,
    registered_model_name: str | None,
    skops_trusted_types: list[str] | None = None,
) -> None:
    """Regista o modelo com fallback para o logger nativo do LightGBM."""
    trusted_types = skops_trusted_types or _lightgbm_trusted_types()
    try:
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=artifact_path,
            registered_model_name=registered_model_name,
            signature=signature,
            skops_trusted_types=trusted_types,
        )
        return
    except Exception as exc:
        if not _is_lightgbm_model(model):
            raise RuntimeError(
                "Falha ao registar o modelo no MLflow com o logger do scikit-learn."
            ) from exc

        lightgbm_logger = getattr(mlflow, "lightgbm", None)
        if lightgbm_logger is None or not hasattr(lightgbm_logger, "log_model"):
            raise RuntimeError(
                "Falha ao registar o modelo LightGBM no MLflow e não existe "
                "logger nativo disponível."
            ) from exc

        try:
            lightgbm_logger.log_model(
                lgb_model=model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name,
                signature=signature,
            )
            return
        except Exception as fallback_exc:
            raise RuntimeError(
                "Falha ao registar o modelo LightGBM no MLflow com logger "
                "scikit-learn e logger nativo."
            ) from fallback_exc


def setup_mlflow() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "flight-delay-severity")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_training_run(
    model,
    params: dict,
    metrics: dict,
    figure: plt.Figure | None,
    x_sample,
    y_sample,
    git_sha: str | None = None,
    dvc_data_version: str | None = None,
    split_info: dict | None = None,
    skops_trusted_types: list[str] | None = None,
    register_model: bool = True,
) -> str:
    """Regista hiperparâmetros, métricas e artefactos com rastreabilidade."""
    if x_sample is None or y_sample is None:
        raise ValueError("x_sample e y_sample são obrigatórios para a assinatura.")

    signature = infer_signature(x_sample, y_sample)
    setup_mlflow()

    with mlflow.start_run() as run:
        tags = {
            "git_commit": git_sha or os.getenv("GITHUB_SHA", "local"),
            "dvc_version": dvc_data_version or "dev",
            "triggered_by": os.getenv("GITHUB_ACTOR", os.getenv("USER", "developer")),
        }
        if split_info:
            for k, v in split_info.items():
                tags[f"split.{k}"] = str(v)

        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        if figure is not None:
            mlflow.log_figure(figure, "confusion_matrix.png")
            plt.close(figure)

        model_name = os.getenv(
            "MLFLOW_MODEL_NAME",
            os.getenv("MODEL_NAME", "flight-delay-classifier"),
        )
        reg_name = model_name if register_model else None

        _log_model_with_fallback(
            model=model,
            artifact_path="model",
            signature=signature,
            registered_model_name=reg_name,
            skops_trusted_types=skops_trusted_types,
        )

        return run.info.run_id

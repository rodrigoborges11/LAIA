import os

import matplotlib.pyplot as plt
import mlflow
from mlflow.models import infer_signature

DEFAULT_TRACKING_URI = "http://10.17.0.204:5000"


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
    register_model: bool = True,
    skops_trusted_types: list[str] | None = None,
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

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=reg_name,
            signature=signature,
            skops_trusted_types=[
                "lightgbm.sklearn.LGBMClassifier",
                "lightgbm.basic.Booster",
                "collections.OrderedDict",
            ],
        )

        return run.info.run_id

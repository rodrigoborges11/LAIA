import os

import mlflow
from mlflow.models import infer_signature


def setup_mlflow() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://10.17.0.204:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "flight-delay-severity")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_training_run(
    model,
    params: dict,
    metrics: dict,
    figure,
    x_sample,
    y_sample,
    git_sha: str | None = None,
    dvc_data_version: str | None = None,
    split_info: dict | None = None,
) -> str:
    """Regista parâmetros, métricas, tags de auditoria e artefactos."""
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
            tags.update(split_info)
        mlflow.set_tags(tags)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        if figure:
            mlflow.log_figure(figure, "confusion_matrix.png")

        fallback_name = os.getenv("MODEL_NAME", "flight-delay-classifier")
        model_name = os.getenv("MLFLOW_MODEL_NAME", fallback_name)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=model_name,
            signature=signature,
        )

        return run.info.run_id

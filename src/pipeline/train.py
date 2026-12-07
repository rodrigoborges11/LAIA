"""Treina o baseline (ou a referência) e regista a run no MLflow.

uv run python -m pipeline.train --model dummy
uv run python -m pipeline.train --data data/processed/flights.parquet --register
uv run python -m pipeline.train --experiment feature_ablation --drop DISTANCE
uv run python -m pipeline.train --cv
uv run python -m pipeline.train --cv --hist-features
"""

import argparse
import re
import subprocess
import time
from pathlib import Path

import pandas as pd

from common.metrics import compute_classification_metrics
from common.mlflow_utils import log_training_run
from pipeline.cv import cross_validate
from pipeline.data import temporal_split
from pipeline.features import CATEGORICAL, INPUT_COLUMNS, NUMERIC, fit_columns
from pipeline.model import SKOPS_TRUSTED_TYPES, build_pipeline

# Out of every model since the ablation of 7 Dec. Dropped here and not in
# add_features, so the model already in production keeps working.
ALWAYS_DROP = ["DAY_OF_MONTH"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/processed/dev_sample.parquet")
    p.add_argument("--model", choices=["lightgbm", "dummy"], default="lightgbm")
    p.add_argument("--n-estimators", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=0.1)
    p.add_argument("--num-leaves", type=int, default=63)
    p.add_argument("--val-start", default="2023-01-01")
    p.add_argument("--test-start", default="2023-07-01")
    p.add_argument("--register", action="store_true", help="regista no registry")
    p.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=CATEGORICAL + NUMERIC,
        help="features a tirar além do DAY_OF_MONTH, que sai sempre (ablação), "
        "ex.: --drop DISTANCE",
    )
    p.add_argument(
        "--experiment",
        default="baseline",
        help="nome da comparação, para filtrar no MLflow (params.experiment)",
    )
    p.add_argument(
        "--cv",
        action="store_true",
        help="CV temporal: 5 folds de 30 dias antes de --test-start (métricas cv_*)",
    )
    p.add_argument(
        "--hist-features",
        action="store_true",
        help="features históricas dos 30 dias anteriores (pipeline/history.py)",
    )
    args = p.parse_args(argv)
    args.drop = ALWAYS_DROP + [c for c in args.drop if c not in ALWAYS_DROP]
    return args


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip() or None
    except OSError:  # no git in the image (Docker)
        return None


def dvc_version(data: str) -> str | None:
    """md5 that DVC recorded for the data file, or None if it isn't DVC-tracked.

    It is the version in the .dvc pointer: a local file changed without
    `dvc add` would not match it.
    """
    pointer = Path(f"{data}.dvc")
    if not pointer.exists():  # e.g. dev_sample.parquet
        return None
    match = re.search(r"md5: (\w+)", pointer.read_text())
    return match.group(1) if match else None


def api_like(x: pd.DataFrame) -> pd.DataFrame:
    """Same types the API receives from JSON, for the MLflow signature."""
    # float64, not the Parquet float32: MLflow refuses to downcast JSON numbers.
    x = x.astype({c: "float64" for c in x.select_dtypes("number")})
    x = x.astype({c: str for c in CATEGORICAL})
    return x.assign(FL_DATE=x["FL_DATE"].dt.strftime("%Y-%m-%d"))


def main(argv=None) -> None:
    args = parse_args(argv)
    df = pd.read_parquet(args.data)
    # The test split is only used once, at the end, never for model selection.
    train, val, _ = temporal_split(df, args.val_start, args.test_start)

    params = {}
    if args.model == "lightgbm":
        params = {
            "n_estimators": args.n_estimators,
            "learning_rate": args.learning_rate,
            "num_leaves": args.num_leaves,
        }
    model = build_pipeline(
        args.model, drop=args.drop, hist_features=args.hist_features, **params
    )

    start = time.perf_counter()
    model.fit(train[fit_columns(args.hist_features)], train["target"].astype(str))
    fit_seconds = time.perf_counter() - start

    y_pred = model.predict(val[INPUT_COLUMNS])
    metrics, figure = compute_classification_metrics(val["target"].astype(str), y_pred)
    metrics["fit_seconds"] = fit_seconds
    if args.cv:
        metrics |= cross_validate(
            df,
            args.model,
            drop=args.drop,
            end=args.test_start,
            hist_features=args.hist_features,
            **params,
        )

    sample = api_like(val[INPUT_COLUMNS].head(100))
    run_id = log_training_run(
        model,
        params={
            "model": args.model,
            "data": args.data,
            "features": ",".join(INPUT_COLUMNS),
            "drop": ",".join(args.drop) or "none",
            # A param, not a tag: log_training_run (common/) takes no extra tags.
            "experiment": args.experiment,
            "n_train": len(train),
            "n_val": len(val),
            "cv": args.cv,
            "hist_features": args.hist_features,
            **params,
        },
        metrics=metrics,
        figure=figure,
        x_sample=sample,
        y_sample=model.predict(sample),
        git_sha=git_sha(),
        dvc_data_version=dvc_version(args.data),
        split_info={"val_start": args.val_start, "test_start": args.test_start},
        register_model=args.register,
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
    )
    print(f"run {run_id}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()

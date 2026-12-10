from pathlib import Path

import pandas as pd
import pytest
import skops.io
from sklearn.metrics import f1_score

import pipeline.train
from pipeline.data import CLASSES, temporal_split
from pipeline.features import INPUT_COLUMNS, holiday_days
from pipeline.model import SKOPS_TRUSTED_TYPES, build_pipeline
from pipeline.train import api_like, dvc_version, parse_args

CI_SAMPLE = Path(__file__).parents[1] / "data" / "ci_sample.csv"


def _fit(model, **params):
    df = pd.read_csv(CI_SAMPLE)
    pipe = build_pipeline(model, **params)
    return pipe.fit(df[INPUT_COLUMNS], df["target"]), df


def test_lightgbm_handles_unseen_categories_and_missing_fields():
    pipe, df = _fit("lightgbm", n_estimators=20)
    new = df[INPUT_COLUMNS].head(3).copy()
    new.loc[0, ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]] = ["ZZ", "XXX", "YYY"]
    new.loc[1, ["CRS_DEP_TIME", "DISTANCE", "CRS_ELAPSED_TIME"]] = None
    new.loc[2, "FL_DATE"] = "2025-05-15"
    pred = pipe.predict(new)
    assert len(pred) == 3
    assert set(pred) <= set(CLASSES)


@pytest.mark.parametrize("model", ["lightgbm", "dummy"])
def test_pipeline_loads_back_from_skops_with_trusted_types(model, tmp_path):
    pipe, df = _fit(model, **({"n_estimators": 20} if model == "lightgbm" else {}))
    x = df[INPUT_COLUMNS].head(50)
    path = tmp_path / "model.skops"
    skops.io.dump(pipe, path)
    restored = skops.io.load(path, trusted=SKOPS_TRUSTED_TYPES)
    assert list(restored.predict(x)) == list(pipe.predict(x))


def test_drop_removes_feature_but_keeps_api_input(tmp_path):
    pipe, df = _fit("lightgbm", n_estimators=20, drop=["DISTANCE"])
    assert "DISTANCE" not in pipe[-1].feature_name_
    x = df[INPUT_COLUMNS].head(50)  # same raw columns as without drop
    path = tmp_path / "model.skops"
    skops.io.dump(pipe, path)
    restored = skops.io.load(path, trusted=SKOPS_TRUSTED_TYPES)
    assert list(restored.predict(x)) == list(pipe.predict(x))


def test_signature_sample_uses_json_number_types():
    df = pd.read_csv(CI_SAMPLE, parse_dates=["FL_DATE"])[INPUT_COLUMNS]
    x = api_like(df.astype({"DISTANCE": "float32"}))  # Parquet stores float32
    assert x.select_dtypes("number").dtypes.eq("float64").all()


def test_dvc_version_reads_md5_from_pointer(tmp_path):
    data = tmp_path / "flights.parquet"
    (tmp_path / "flights.parquet.dvc").write_text(
        "outs:\n- md5: 07f5912dd375fc510061ee8b1140a5f8\n  path: flights.parquet\n"
    )
    assert dvc_version(str(data)) == "07f5912dd375fc510061ee8b1140a5f8"
    assert dvc_version(str(tmp_path / "dev_sample.parquet")) is None


def test_dummy_predicts_most_frequent_class():
    pipe, df = _fit("dummy")
    assert set(pipe.predict(df[INPUT_COLUMNS])) == {"on_time"}


def test_models_without_drop_keep_all_features_for_production():
    # The model in production was trained before DAY_OF_MONTH left and was
    # saved with a reference to add_features: the current code must still
    # give it the same 10 features, or /classify breaks after a deploy.
    pipe, df = _fit("lightgbm", n_estimators=20)
    assert "DAY_OF_MONTH" in pipe[-1].feature_name_
    assert len(pipe.predict(df[INPUT_COLUMNS].head(5))) == 5


def test_holiday_days_counts_from_the_nearest_federal_holiday():
    dates = pd.to_datetime(
        pd.Series(["2023-07-04", "2023-07-02", "2023-07-06", "2023-11-21", None])
    )
    # 4 Jul; two days before; two after; two before Thanksgiving (23 Nov); no date
    result = holiday_days(dates)
    assert list(result[:4]) == [0, -2, 2, -2]
    assert pd.isna(result[4])


def test_holidays_adds_one_feature_and_keeps_api_input(tmp_path):
    pipe, df = _fit("lightgbm", n_estimators=20, holidays=True)
    assert "HOLIDAY_DAYS" in pipe[-1].feature_name_
    x = df[INPUT_COLUMNS].head(50)  # same raw columns as without it
    path = tmp_path / "model.skops"
    skops.io.dump(pipe, path)
    restored = skops.io.load(path, trusted=SKOPS_TRUSTED_TYPES)
    assert list(restored.predict(x)) == list(pipe.predict(x))
    # Off by default: models saved before keep their columns
    assert build_pipeline()[0].kw_args is None
    assert parse_args([]).holidays is False


def test_training_defaults_follow_the_ablation_and_the_grid():
    args = parse_args([])
    assert args.drop == ["DAY_OF_MONTH"]  # ablation of 7 Dec
    assert (args.num_leaves, args.learning_rate, args.n_estimators) == (63, 0.1, 500)


def test_drop_adds_to_day_of_month_instead_of_replacing_it():
    # Review of PR #33: --drop DISTANCE alone used to bring DAY_OF_MONTH back.
    assert parse_args(["--drop", "DISTANCE"]).drop == ["DAY_OF_MONTH", "DISTANCE"]
    assert parse_args(["--drop", "DAY_OF_MONTH"]).drop == ["DAY_OF_MONTH"]


def test_final_scores_the_test_once_and_registers_the_model_trained_on_all(
    tmp_path, monkeypatch
):
    df = pd.read_csv(CI_SAMPLE, parse_dates=["FL_DATE"])
    data = tmp_path / "flights.parquet"
    df.to_parquet(data)
    logged, tags = {}, {}
    monkeypatch.setattr(
        pipeline.train, "log_training_run", lambda model, **kw: logged.update(kw)
    )
    monkeypatch.setattr(
        pipeline.train,
        "MlflowClient",
        lambda: type("C", (), {"set_tag": lambda _, r, k, v: tags.update({k: v})})(),
    )

    pipeline.train.main(["--data", str(data), "--final", "--n-estimators", "20"])

    metrics, params = logged["metrics"], logged["params"]
    # Names the quality gate reads; no in-sample validation macro_f1
    assert {"test_macro_f1", "test_f1_severe_delay", "cv_macro_f1_mean"} <= set(metrics)
    assert {f"cv_fold_{k}_macro_f1" for k in range(1, 6)} <= set(metrics)
    assert "macro_f1" not in metrics
    assert params["n_train"] == len(df) and params["final"] and params["cv"]
    assert tags == {"final": "true"}

    # The test score comes from a model that never saw Jul-Dec 2023
    train, val, test = temporal_split(df)
    pipe = build_pipeline(
        "lightgbm",
        drop=["DAY_OF_MONTH"],
        n_estimators=20,
        learning_rate=0.1,
        num_leaves=63,
    )
    pipe.fit(pd.concat([train, val])[INPUT_COLUMNS], pd.concat([train, val])["target"])
    y_pred = pipe.predict(test[INPUT_COLUMNS])
    expected = f1_score(test["target"], y_pred, average="macro")
    assert metrics["test_macro_f1"] == pytest.approx(expected)

    # Subgroups: top 10 carriers and top 20 origins (+ "other"), same test set
    carriers = [k for k in metrics if k.startswith("subgroup.carrier.")]
    origins = [k for k in metrics if k.startswith("subgroup.origin.")]
    assert 0 < len(carriers) <= 11 and 0 < len(origins) <= 21
    top = test["OP_UNIQUE_CARRIER"].value_counts().index[0]
    mask = (test["OP_UNIQUE_CARRIER"] == top).to_numpy()
    expected_top = f1_score(
        test["target"][mask], y_pred[mask], labels=CLASSES, average="macro"
    )
    assert metrics[f"subgroup.carrier.{top}.macro_f1"] == pytest.approx(expected_top)

from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer

from pipeline.features import add_features
from pipeline.history import HistoryFeatures

LIGHTGBM_DEFAULTS = {"class_weight": "balanced", "random_state": 42, "verbose": -1}

# skops (MLflow's default format) refuses to load any type not listed here;
# it matches exact names only, no wildcards.
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "pipeline.features.add_features",
    "pipeline.history.HistoryFeatures",
]


def build_pipeline(
    model: str = "lightgbm",
    drop: list[str] | None = None,
    hist_features: bool = False,
    holidays: bool = False,
    **params,
) -> Pipeline:
    """Raw BTS columns in, delay class out: the single artifact the API loads.

    `drop` lists features to leave out (ablation); the API input is unchanged.
    `hist_features` puts HistoryFeatures first; fit then needs ARR_DELAY too
    (features.fit_columns), predict does not. `holidays` adds HOLIDAY_DAYS.
    """
    if model == "dummy":
        clf = DummyClassifier(strategy="most_frequent")
    else:
        clf = LGBMClassifier(**{**LIGHTGBM_DEFAULTS, **params})
    # kw_args stays None without options, so default pipelines are saved as before.
    kw_args = {"drop": drop} if drop else {}
    if holidays:
        kw_args["holidays"] = True
    features = FunctionTransformer(add_features, kw_args=kw_args or None)
    history = [HistoryFeatures()] if hist_features else []
    return make_pipeline(*history, features, clf)

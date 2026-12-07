from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer

from pipeline.features import add_features

LIGHTGBM_DEFAULTS = {"class_weight": "balanced", "random_state": 42, "verbose": -1}

# skops (MLflow's default format) refuses to load any type not listed here;
# it matches exact names only, no wildcards.
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "pipeline.features.add_features",
]


def build_pipeline(
    model: str = "lightgbm", drop: list[str] | None = None, **params
) -> Pipeline:
    """Raw BTS columns in, delay class out: the single artifact the API loads.

    `drop` lists features to leave out (ablation); the API input is unchanged.
    """
    if model == "dummy":
        clf = DummyClassifier(strategy="most_frequent")
    else:
        clf = LGBMClassifier(**{**LIGHTGBM_DEFAULTS, **params})
    # kw_args stays None without drop, so default pipelines are saved as before.
    kw_args = {"drop": drop} if drop else None
    features = FunctionTransformer(add_features, kw_args=kw_args)
    return make_pipeline(features, clf)

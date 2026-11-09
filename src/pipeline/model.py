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


def build_pipeline(model: str = "lightgbm", **params) -> Pipeline:
    """Raw BTS columns in, delay class out: the single artifact the API loads."""
    if model == "dummy":
        clf = DummyClassifier(strategy="most_frequent")
    else:
        clf = LGBMClassifier(**{**LIGHTGBM_DEFAULTS, **params})
    return make_pipeline(FunctionTransformer(add_features), clf)

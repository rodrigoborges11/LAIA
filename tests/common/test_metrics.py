import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.metrics import CLASSES, compute_classification_metrics

CI_SAMPLE_PATH = Path("tests/data/ci_sample.csv")


def test_metrics_evaluation():
    """Valida cálculo de métricas em amostra real ou fallback sintético."""
    is_ci = os.getenv("CI", "false").lower() == "true"

    if CI_SAMPLE_PATH.exists():
        df = pd.read_csv(CI_SAMPLE_PATH)
        assert "target" in df.columns, "Coluna 'target' obrigatória"
        y_true = df["target"].to_numpy()

        rng = np.random.default_rng(42)
        y_pred = np.copy(y_true)
        noise_size = int(0.15 * len(y_pred))
        noise_idx = rng.choice(len(y_pred), size=noise_size, replace=False)
        y_pred[noise_idx] = rng.choice(CLASSES, size=len(noise_idx))
    else:
        if is_ci:
            pytest.skip("Ficheiro ci_sample.csv não disponível no runner CI.")
        y_true = np.array(["on_time", "moderate_delay", "severe_delay", "on_time"] * 25)
        y_pred = np.array(["on_time", "moderate_delay", "on_time", "on_time"] * 25)

    metrics, fig = compute_classification_metrics(y_true, y_pred)

    for key in (
        "macro_f1",
        "f1_on_time",
        "f1_moderate_delay",
        "f1_severe_delay",
        "accuracy",
    ):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0

    assert fig is not None


def test_metrics_exact_values():
    """Garante que previsões perfeitas geram F1 exatamente igual a 1.0."""
    y = np.array(["on_time", "moderate_delay", "severe_delay"])
    metrics, _ = compute_classification_metrics(y, y)
    assert metrics["macro_f1"] == 1.0
    assert metrics["f1_on_time"] == 1.0
    assert metrics["f1_moderate_delay"] == 1.0
    assert metrics["f1_severe_delay"] == 1.0


def test_metrics_invalid_labels():
    """Garante que labels desconhecidos levantam ValueError imediato."""
    y_true = np.array(["on_time", "valor_desconhecido"])
    y_pred = np.array(["on_time", "on_time"])
    with pytest.raises(ValueError, match="Labels desconhecidos"):
        compute_classification_metrics(y_true, y_pred)

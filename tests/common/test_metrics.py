from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.metrics import CLASSES, compute_classification_metrics

CI_SAMPLE_PATH = Path("tests/data/ci_sample.csv")


def test_metrics_evaluation():
    """Valida cálculo de métricas com dados reais ou fallback sintético."""
    if CI_SAMPLE_PATH.exists():
        print(f"\n[INFO] Ficheiro de dados reais detetado em: {CI_SAMPLE_PATH}")
        df = pd.read_csv(CI_SAMPLE_PATH)

        assert "target" in df.columns, "Coluna 'target' obrigatória"
        y_true = df["target"].to_numpy()

        print(f"[INFO] {len(y_true)} voos carregados da amostra de CI.")
        print(f"[INFO] Distribuição das classes:\n{pd.Series(y_true).value_counts()}")

        np.random.seed(42)
        y_pred = np.copy(y_true)
        noise_size = int(0.15 * len(y_pred))
        noise_idx = np.random.choice(len(y_pred), size=noise_size, replace=False)
        y_pred[noise_idx] = np.random.choice(CLASSES, size=len(noise_idx))

        source_label = "DADOS REAIS (ci_sample.csv)"
    else:
        print(f"\n{'!' * 65}")
        print(f"[AVISO] Ficheiro {CI_SAMPLE_PATH} não encontrado!")
        print("[AVISO] Para gerar os dados de teste reais, corre os passos:")
        print("        1. uv run python scripts/download_data.py")
        print("        2. uv run python scripts/prepare_ci_sample.py")
        print("[AVISO] A prosseguir temporariamente com DADOS SINTÉTICOS.")
        print(f"{'!' * 65}\n")

        y_true = np.array(["on_time", "moderate_delay", "severe_delay", "on_time"] * 25)
        y_pred = np.array(["on_time", "moderate_delay", "on_time", "on_time"] * 25)

        source_label = "DADOS SINTÉTICOS (Fallback)"

    metrics, fig = compute_classification_metrics(y_true, y_pred)

    print(f"\n--- RESULTADOS DAS MÉTRICAS [{source_label}] ---")
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")
    print(f"F1 on_time:        {metrics['f1_on_time']:.4f}")
    print(f"F1 moderate_delay: {metrics['f1_moderate_delay']:.4f}")
    print(f"F1 severe_delay:   {metrics['f1_severe_delay']:.4f}")
    print("---------------------------------------------------\n")

    for key in (
        "macro_f1",
        "f1_on_time",
        "f1_moderate_delay",
        "f1_severe_delay",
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
    """Garante que labels fora do esquema provocam erro imediato."""
    y_true = np.array(["on_time", "invalido"])
    y_pred = np.array(["on_time", "on_time"])
    with pytest.raises(ValueError, match="Labels desconhecidos"):
        compute_classification_metrics(y_true, y_pred)

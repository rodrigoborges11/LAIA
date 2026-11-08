import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

CLASSES = ["on_time", "moderate_delay", "severe_delay"]


def compute_classification_metrics(
    y_true: list[str] | np.ndarray, y_pred: list[str] | np.ndarray
) -> tuple[dict[str, float], plt.Figure]:
    """Calcula macro-F1, F1 por classe e gera a matriz de confusão."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro"))
    per_class_f1 = f1_score(y_true, y_pred, labels=CLASSES, average=None)

    metrics = {
        "macro_f1": macro_f1,
        "f1_on_time": float(per_class_f1[0]),
        "f1_moderate_delay": float(per_class_f1[1]),
        "f1_severe_delay": float(per_class_f1[2]),
    }

    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap="Blues", alpha=0.8)

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), va="center", ha="center", size="medium")

    fig.colorbar(cax)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=15)
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()

    return metrics, fig

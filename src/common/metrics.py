import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

CLASSES = ["on_time", "moderate_delay", "severe_delay"]


def compute_classification_metrics(
    y_true: list[str] | np.ndarray, y_pred: list[str] | np.ndarray
) -> tuple[dict[str, float], plt.Figure]:
    """Calcula macro-F1, F1 por classe, accuracy e gera matriz de confusão."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    allowed = set(CLASSES)
    unknown_true = set(y_true_arr) - allowed
    unknown_pred = set(y_pred_arr) - allowed
    if unknown_true or unknown_pred:
        raise ValueError(
            f"Labels desconhecidos. Esperados: {CLASSES}. "
            f"Em y_true: {unknown_true}, em y_pred: {unknown_pred}"
        )

    macro_f1 = float(
        f1_score(
            y_true_arr,
            y_pred_arr,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )
    )
    per_class_f1 = f1_score(
        y_true_arr,
        y_pred_arr,
        labels=CLASSES,
        average=None,
        zero_division=0,
    )

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))

    metrics = {
        "macro_f1": macro_f1,
        "f1_on_time": float(per_class_f1[0]),
        "f1_moderate_delay": float(per_class_f1[1]),
        "f1_severe_delay": float(per_class_f1[2]),
        "accuracy": accuracy,
    }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=CLASSES)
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

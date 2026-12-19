import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _metrics(labels: np.ndarray, probabilities: np.ndarray, n_classes: int):
    predictions = probabilities.argmax(axis=1)
    labels = labels.astype(np.int64, copy=False)
    one_hot = np.eye(n_classes, dtype=np.float64)[labels]
    if n_classes == 2:
        auroc = roc_auc_score(labels, probabilities[:, 1])
        auprc = average_precision_score(labels, probabilities[:, 1])
    else:
        auroc = roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
        auprc = average_precision_score(one_hot, probabilities, average="macro")
    return {
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "Recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
        "F1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "AUROC": float(auroc),
        "AUPRC": float(auprc),
    }, predictions

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
    auc
)


def calculate_metrics(probs, preds, labels):
    """
    Compute a full metric set for binary classification.
    probs: model positive-class probabilities (np.array)
    preds: thresholded predictions (0 or 1) (np.array)
    labels: ground-truth labels (np.array)
    """
    # Ensure all inputs are flattened numpy arrays
    probs = np.array(probs).flatten()
    preds = np.array(preds).flatten()
    labels = np.array(labels).flatten()

    # Confusion components computed safely for boundary cases
    tp = ((preds == 1) & (labels == 1)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()

    # Core metrics
    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    mcc = matthews_corrcoef(labels, preds)

    # Specificity
    spec = tn / (tn + fp + 1e-8)

    # AUC-ROC
    try:
        auc_roc = roc_auc_score(labels, probs)
    except:
        auc_roc = 0.5

    # AUPRC (Area Under Precision-Recall Curve)
    p, r, _ = precision_recall_curve(labels, probs)
    auprc = auc(r, p)

    return {
        "val_acc": acc,
        "val_precision": precision,
        "val_recall": recall,
        "val_f1": f1,
        "val_mcc": mcc,
        "val_spec": spec,
        "val_auc": auc_roc,
        "val_auprc": auprc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


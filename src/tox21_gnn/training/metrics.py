import torch
import numpy as np
from sklearn.metrics import roc_auc_score

def compute_tox21_metrics(targets, preds):
    """
    Compute mean ROC-AUC across tasks
    Handling both torch.Tensors & numpy arrays safely.
    Skips tasks with invalid or all-NaN labels.
    """
    # --- Convert preds to numpy + apply sigmoid properly ---
    if isinstance(preds, np.ndarray):  # coming from val loop
        preds = 1 / (1 + np.exp(-preds))  # numpy sigmoid
    else:  # torch.Tensor from model
        preds = torch.sigmoid(preds).detach().cpu().numpy()

    # --- Convert targets to numpy ---
    if torch.is_tensor(targets):
        targets = targets.detach().cpu().numpy()

    num_tasks = targets.shape[1]
    aucs = []

    for i in range(num_tasks):
        mask = ~np.isnan(targets[:, i])  # skip all-NaN labels

        if mask.sum() < 2:
            continue  # need at least 2 samples

        y_true = targets[mask, i]
        y_pred = preds[mask, i]

        if len(np.unique(y_true)) < 2:
            continue  # cannot compute AUC with single class

        try:
            auc = roc_auc_score(y_true, y_pred)
            aucs.append(auc)
        except ValueError:
            continue

    # --- Final mean AUC ---
    return float(np.mean(aucs)) if len(aucs) > 0 else 0.0

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def binary_task_metrics(outputs, targets, prefix="tr"):
    """AUROC / AUPRC / Precision@10% / accuracy for a binary (2-class logit) task."""
    targets_np = targets.detach().cpu().numpy()
    scores_np = outputs.softmax(-1)[:, 1].detach().cpu().numpy()

    if len(np.unique(targets_np)) < 2:
        auroc, auprc = float("nan"), float("nan")
    else:
        auroc = roc_auc_score(targets_np, scores_np)
        auprc = average_precision_score(targets_np, scores_np)

    k = max(1, int(0.1 * len(scores_np)))
    top_k_idx = np.argsort(-scores_np)[:k]
    precision_at_10 = targets_np[top_k_idx].mean()

    accuracy = ((scores_np >= 0.5).astype(int) == targets_np).mean()

    met = {
        "accuracy": accuracy,
        "roc_auc": auroc,
        "pr_auc": auprc,
        "precision_at_10": precision_at_10,
    }
    return {f"{prefix}_{k}": v for k, v in met.items()}

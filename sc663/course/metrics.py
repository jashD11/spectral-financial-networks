"""Support recovery and bias against a known Q."""
import numpy as np

from common import edges_of


def support_metrics(est, true):
    """est, true: boolean upper-triangle vectors."""
    tp, fp, fn = int((est & true).sum()), int((est & ~true).sum()), int((~est & true).sum())
    return dict(edges=int(est.sum()), tp=tp, fp=fp, fn=fn,
                tpr=tp / max(int(true.sum()), 1), fpr=fp / max(int((~true).sum()), 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1))


def bias_metrics(Qhat, Q0):
    """Course measure on the true edges, and the same restricted to detected true edges."""
    iu = edges_of(Q0.shape[0])
    true = Q0[iu] != 0
    gap = np.abs(Qhat[iu][true]) - np.abs(Q0[iu][true])
    hit = Qhat[iu][true] != 0
    return dict(bias=float(gap.mean()), bias_detected=float(gap[hit].mean()) if hit.any() else float("nan"))

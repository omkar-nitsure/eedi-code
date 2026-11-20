"""Accuracy metrics of right/wrong predictions. A pair is predicted "correct" when its logit is >= 0 (P(correct) >= 0.5).

per_student_accuracy  the main metric: for each student, the share of their scored answers whose right/wrong prediction matches the
                      outcome; the mean over students (each student counts once).
pooled_accuracy       the share over all scored answers.
auc                   ROC AUC of the scores (ties count one half; Mann-Whitney U with average ranks), threshold-free.
"""
import numpy as np
from scipy.stats import rankdata


def predict_correct(scores, threshold=0.0):
    return np.asarray(scores) >= threshold


def per_student_accuracy(users, y, pred):
    users, hit = np.asarray(users), (np.asarray(pred).astype(np.int64) == np.asarray(y).astype(np.int64)).astype(np.float64)
    uniq, inv = np.unique(users, return_inverse=True)
    per = np.bincount(inv, weights=hit) / np.bincount(inv)
    return float(per.mean()), uniq, per


def pooled_accuracy(y, pred):
    return float((np.asarray(pred).astype(np.int64) == np.asarray(y).astype(np.int64)).mean())


def auc(y, scores):
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(s).all():
        return float("nan")
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)                                  # average ranks for ties
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(users, y, scores, threshold=0.0):
    s = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(s).all():
        return {"acc_student": float("nan"), "acc_pooled": float("nan"), "auc": float("nan"), "n_pairs": int(len(s)),
                "n_students": int(len(np.unique(users)))}
    pred = predict_correct(s, threshold)
    acc_s, uniq, _ = per_student_accuracy(users, y, pred)
    return {"acc_student": acc_s, "acc_pooled": pooled_accuracy(y, pred), "auc": auc(y, s), "n_pairs": int(len(s)),
            "n_students": int(len(uniq))}

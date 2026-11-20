"""Simple baselines on the same stages (data.stage): the training answers of the stage are their only input.

always_correct  every answer predicted correct (score constant; AUC 0.5).
student_rate    the student's share of correct training answers; predicted correct when >= 0.5.
question_rate   the question's share of correct training answers (the overall training share when the question has none); >= 0.5.
irt             logistic regression on one-hot student + one-hot question with an intercept (a 1PL / Rasch-type ability and difficulty
                model), L2 penalty with sklearn's C chosen on validation per-student accuracy from C_GRID (train-only stage); the refit
                uses that C on train + val. Score = the logit.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from .metrics import evaluate

C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)      # 100 added 2026-11-18: 10 was chosen at the edge (validation flat from C = 1)


def _rates(keys, y, n):
    cnt = np.bincount(keys, minlength=n).astype(np.float64)
    pos = np.bincount(keys, weights=y.astype(np.float64), minlength=n)
    return pos, cnt


def _design(d, idx):
    rows = np.arange(len(idx))
    nu, nq = d["n_users"], d["n_questions"]
    X = sp.csr_matrix((np.ones(2 * len(idx)), (np.r_[rows, rows], np.r_[d["u"][idx], nu + d["q"][idx]])), shape=(len(idx), nu + nq))
    return X


def fit_irt(d, train_idx, C):
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=5000, tol=1e-8)
    clf.fit(_design(d, train_idx), d["y"][train_idx])
    return clf


def scores(d, name, train_idx, eval_idx, C=None):
    y_tr = d["y"][train_idx]
    if name == "always_correct":
        return np.ones(len(eval_idx))
    if name == "student_rate":
        pos, cnt = _rates(d["u"][train_idx], y_tr, d["n_users"])
        u = d["u"][eval_idx]
        assert (cnt[u] > 0).all(), "an evaluated student has no training answers"
        return pos[u] / cnt[u] - 0.5                      # >= 0  <=>  rate >= 0.5
    if name == "question_rate":
        pos, cnt = _rates(d["q"][train_idx], y_tr, d["n_questions"])
        q = d["q"][eval_idx]
        rate = np.where(cnt[q] > 0, pos[q] / np.maximum(cnt[q], 1), y_tr.mean())
        return rate - 0.5
    if name == "irt":
        return fit_irt(d, train_idx, C).decision_function(_design(d, eval_idx))
    raise ValueError(name)


def _eval(d, idx, s):
    return evaluate(d["user_ids"][d["u"][idx]], d["y"][idx], s)


def run_all(d, s_train, s_refit):
    """Records for both stages. IRT's C is chosen on the train-only stage's validation answers."""
    out = {}
    for name in ("always_correct", "student_rate", "question_rate"):
        out[name] = dict(trainonly=dict(val=_eval(d, s_train["val"], scores(d, name, s_train["train"], s_train["val"])),
                                        test=_eval(d, s_train["test"], scores(d, name, s_train["train"], s_train["test"]))),
                         refit=dict(test=_eval(d, s_refit["test"], scores(d, name, s_refit["train"], s_refit["test"]))))
    grid = []
    for C in C_GRID:
        clf = fit_irt(d, s_train["train"], C)
        v = _eval(d, s_train["val"], clf.decision_function(_design(d, s_train["val"])))
        grid.append(dict(C=C, val=v, n_iter=int(np.max(clf.n_iter_)),
                         test=_eval(d, s_train["test"], clf.decision_function(_design(d, s_train["test"])))))
    best = max(grid, key=lambda r: r["val"]["acc_student"])                # first maximum = smallest C among ties
    out["irt"] = dict(trainonly=dict(C=best["C"], val=best["val"], test=best["test"], grid=grid),
                      refit=dict(C=best["C"], test=_eval(d, s_refit["test"], scores(d, "irt", s_refit["train"], s_refit["test"], best["C"]))))
    return out

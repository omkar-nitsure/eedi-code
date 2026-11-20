"""Metric tests (hand-computed cases, AUC against sklearn). Run: python tests/test_metrics.py (from ~/EEDI)."""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eedi.metrics import auc, evaluate, per_student_accuracy, pooled_accuracy, predict_correct  # noqa: E402


def main():
    # student 7: 3 answers, predictions right on 2; student 3: 1 answer, right; student 9: 2 answers, both wrong
    users = np.array([7, 7, 7, 3, 9, 9])
    y = np.array([1, 0, 1, 0, 1, 0])
    logits = np.array([2.0, -1.0, -0.5, -3.0, -0.1, 0.0])            # predictions: 1, 0, 0, 0, 0, 1 (logit 0 -> "correct")
    pred = predict_correct(logits)
    assert pred.tolist() == [True, False, False, False, False, True]
    acc_s, uniq, per = per_student_accuracy(users, y, pred)
    assert uniq.tolist() == [3, 7, 9] and np.allclose(per, [1.0, 2 / 3, 0.0])
    assert np.isclose(acc_s, (1 + 2 / 3 + 0) / 3)
    assert np.isclose(pooled_accuracy(y, pred), 3 / 6)
    m = evaluate(users, y, logits)
    assert np.isclose(m["acc_student"], 5 / 9) and np.isclose(m["acc_pooled"], 0.5) and m["n_students"] == 3 and m["n_pairs"] == 6
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(10, 2000))
        yy = rng.integers(0, 2, n)
        ss = np.round(rng.normal(size=n), int(rng.integers(0, 3)))          # rounding creates ties
        assert np.isclose(auc(yy, ss), roc_auc_score(yy, ss), atol=1e-12)
    assert np.isclose(auc(np.array([1, 0, 1, 0]), np.ones(4)), 0.5)
    assert np.isnan(evaluate(users, y, np.array([1, np.nan, 0, 0, 0, 0]))["acc_student"])
    print("ALL METRIC TESTS PASSED")


if __name__ == "__main__":
    main()

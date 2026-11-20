"""Baseline tests: each baseline recomputed independently with pandas / numpy. Run: python tests/test_baselines.py (from ~/EEDI)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402


def frame(d, idx):
    return pd.DataFrame(dict(user=d["user_ids"][d["u"][idx]], question=d["question_ids"][d["q"][idx]], y=d["y"][idx]))


def per_student(f, pred):
    return float(f.assign(hit=(pred.astype(int) == f.y).astype(float)).groupby("user").hit.mean().mean())


def main():
    df = D.load_answers()
    for setting in D.SETTINGS:
        d = D.build(setting, df=df)
        for stage_name in ("trainonly", "refit"):
            s = D.stage(d, stage_name)
            tr, te = frame(d, s["train"]), frame(d, s["test"])
            got = {k: B._eval(d, s["test"], B.scores(d, k, s["train"], s["test"]))["acc_student"]
                   for k in ("always_correct", "student_rate", "question_rate")}
            exp_always = float(te.groupby("user").y.mean().mean())
            srate = tr.groupby("user").y.mean()
            exp_student = per_student(te, (te.user.map(srate) >= 0.5).to_numpy())
            qrate = tr.groupby("question").y.mean()
            qr = te.question.map(qrate).fillna(tr.y.mean())
            exp_question = per_student(te, (qr >= 0.5).to_numpy())
            assert np.isclose(got["always_correct"], exp_always), (got, exp_always)
            assert np.isclose(got["student_rate"], exp_student), (got, exp_student)
            assert np.isclose(got["question_rate"], exp_question), (got, exp_question)
            print(f"  {setting} {stage_name}: always {exp_always:.4f} student {exp_student:.4f} question {exp_question:.4f} "
                  f"(test questions without training answers: {int(te.question.map(qrate).isna().sum())})")
        # IRT: the logit equals intercept + student coefficient + question coefficient
        s = D.stage(d, "trainonly")
        clf = B.fit_irt(d, s["train"], 1.0)
        logit = B.scores(d, "irt", s["train"], s["test"], 1.0)
        coef = clf.coef_.ravel()
        manual = clf.intercept_[0] + coef[d["u"][s["test"]]] + coef[d["n_users"] + d["q"][s["test"]]]
        assert np.allclose(logit, manual), "IRT logit"
        assert clf.n_iter_.max() < 5000, "IRT did not converge"
    print("ALL BASELINE TESTS PASSED")


if __name__ == "__main__":
    main()

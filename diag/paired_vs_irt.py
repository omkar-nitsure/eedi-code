"""Paired per-student comparison on the refit test answers: the variant chosen on validation per model (and the plain models) vs the IRT
baseline. IRT is refitted exactly as in baselines.run_all (refit train answers, the C chosen on validation); its per-student accuracy
must equal baselines.json. Per student: accuracy difference; mean with a 95% bootstrap interval over students (10,000 resamples) and
the Wilcoxon signed-rank p-value. Writes diag/paired_vs_irt.json."""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402
from eedi.metrics import per_student_accuracy  # noqa: E402

OUT = "/users/onitsure/EEDI/outputs"
tab = __import__("pandas").read_csv(f"{OUT}/tables/all_variants.csv")
res = {}
for setting in ("S1", "S2"):
    d = D.build(setting)
    s = D.stage(d, "refit")
    pairs = np.load(f"{OUT}/{setting}/pairs_test.npz")
    assert np.array_equal(pairs["answer_id"], d["answer_id"][s["test"]])
    users, y = pairs["user_id"], pairs["is_correct"]
    base = json.load(open(f"{OUT}/{setting}/baselines.json"))["baselines"]["irt"]["refit"]
    irt_logit = B.scores(d, "irt", s["train"], s["test"], base["C"])
    m_irt, u_irt, per_irt = per_student_accuracy(users, y, irt_logit >= 0)
    assert abs(m_irt - base["test"]["acc_student"]) < 1e-12, (m_irt, base["test"]["acc_student"])
    t = tab[tab.setting == setting]
    picks = {}
    for model in ("lightgcn", "jgcf"):
        tm = t[t.model == model]
        picks[f"{model} chosen on validation"] = tm.loc[tm.val_acc_student.idxmax()]       # first maximum, as in tables.py
        for design in ("signed", "unsigned"):
            picks[f"{model} {design} plain"] = tm[(tm.design == design) & (tm.qq == "none") & (tm.temporal == "none")].iloc[0]
    rng = np.random.default_rng(0)
    for name, r in picks.items():
        vdir = f"{OUT}/{setting}/{r.model}/{r.design}/qq-{r.qq}__t-{r.temporal}"
        logits = np.load(f"{vdir}/refit.npz")["test_logits"].astype(np.float64)
        m, u, per = per_student_accuracy(users, y, logits >= 0)
        assert np.array_equal(u, u_irt) and abs(m - r.refit_test_acc_student) < 1e-12
        diff = per - per_irt
        boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        p = wilcoxon(diff[diff != 0]).pvalue
        res[f"{setting} {name}"] = dict(variant=f"{r.design} qq-{r.qq} t-{r.temporal}", acc=m, irt=m_irt, diff=float(diff.mean()),
                                        ci95=[float(lo), float(hi)], wilcoxon_p=float(p), better=int((diff > 0).sum()),
                                        worse=int((diff < 0).sum()), tied=int((diff == 0).sum()))
        print(f"{setting} {name:28s} {r.design:8s} qq-{r.qq:7s} t-{r.temporal:10s} acc {m:.4f} vs IRT {m_irt:.4f}: "
              f"diff {diff.mean():+.4f} [95% {lo:+.4f}, {hi:+.4f}] Wilcoxon p {p:.1e} | students better/worse/tied "
              f"{(diff > 0).sum()}/{(diff < 0).sum()}/{(diff == 0).sum()}", flush=True)
json.dump(res, open("/users/onitsure/EEDI/diag/paired_vs_irt.json", "w"), indent=1)

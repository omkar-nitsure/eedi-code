"""Paired per-student comparison of the FINAL recommended configuration (S1, LightGCN, signed, no question graph, temporal loss weights in
calendar months, refit) against every baseline and the main alternative variants, on the refit test answers (identical in S1 and S2).
Baselines are recomputed exactly as in baselines.run_all (refit train answers; IRT with the C chosen on validation) and must equal
baselines.json; every variant's per-student accuracy must equal its refit.json. Per student: accuracy(final) - accuracy(other); mean with a
95% bootstrap interval over students (10,000 resamples, seed 0) and the Wilcoxon signed-rank p-value (zero differences dropped).
Also the pooled accuracy and AUC of each method. Writes diag/paired_final.json; changes nothing else."""
import json
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402
from eedi.metrics import evaluate, per_student_accuracy  # noqa: E402

OUT = "/users/onitsure/EEDI/outputs"
FINAL = ("S1", "lightgcn", "signed", "none", "loss-month")
OTHERS = {
    "LightGCN signed, plain (no QQ, no temporal)": ("S1", "lightgcn", "signed", "none", "none"),
    "LightGCN unsigned, plain": ("S1", "lightgcn", "unsigned", "none", "none"),
    "LightGCN unsigned, no QQ, loss-month": ("S1", "lightgcn", "unsigned", "none", "loss-month"),
    "LightGCN signed, no QQ, loss-week": ("S1", "lightgcn", "signed", "none", "loss-week"),
    "LightGCN signed, leaf QQ, loss-week (best on val of all S1)": ("S1", "lightgcn", "signed", "leaf", "loss-week"),
    "JGCF signed, no QQ, loss-month": ("S1", "jgcf", "signed", "none", "loss-month"),
    "S2: LightGCN signed, no QQ, loss-month": ("S2", "lightgcn", "signed", "none", "loss-month"),
}

d = D.build("S1")
s_tr, s_rf = D.stage(d, "trainonly"), D.stage(d, "refit")
pairs = np.load(f"{OUT}/S1/pairs_test.npz")
assert np.array_equal(pairs["answer_id"], d["answer_id"][s_rf["test"]])
users, y = pairs["user_id"], pairs["is_correct"]
bjson = json.load(open(f"{OUT}/S1/baselines.json"))["baselines"]


def variant_scores(key):
    setting, model, design, qq, temporal = key
    if setting == "S2":
        p2 = np.load(f"{OUT}/S2/pairs_test.npz")
        assert np.array_equal(p2["answer_id"], pairs["answer_id"]) and np.array_equal(p2["user_id"], users)
    vdir = f"{OUT}/{setting}/{model}/{design}/qq-{qq}__t-{temporal}"
    rec = json.load(open(f"{vdir}/refit.json"))
    s = np.load(f"{vdir}/refit.npz")["test_logits"].astype(np.float64)
    return s, rec["test"]["acc_student"], f"{rec['selected_from']} x {rec['epochs']} epochs"


final_s, final_ref, final_hp = variant_scores(FINAL)
m_final = evaluate(users, y, final_s)
assert abs(m_final["acc_student"] - final_ref) < 1e-12
_, u0, per_final = per_student_accuracy(users, y, final_s >= 0)
print(f"FINAL {FINAL} ({final_hp}): acc/student {m_final['acc_student']:.4f} pooled {m_final['acc_pooled']:.4f} auc {m_final['auc']:.4f}",
      flush=True)

comps = {}
for name in ("irt", "student_rate", "question_rate", "always_correct"):
    C = bjson["irt"]["refit"]["C"] if name == "irt" else None
    comps[name if name != "irt" else f"irt (C={C:g})"] = (B.scores(d, name, s_rf["train"], s_rf["test"], C),
                                                          bjson[name]["refit"]["test"]["acc_student"], "baseline")
for name, key in OTHERS.items():
    comps[name] = variant_scores(key)

rng = np.random.default_rng(0)
res = dict(final=dict(config=FINAL, hp=final_hp, **m_final), comparisons={})
for name, (s, ref, hp) in comps.items():
    m = evaluate(users, y, s)
    assert abs(m["acc_student"] - ref) < 1e-12, (name, m["acc_student"], ref)
    _, u, per = per_student_accuracy(users, y, s >= 0)
    assert np.array_equal(u, u0)
    diff = per_final - per
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = float(wilcoxon(diff[diff != 0]).pvalue) if (diff != 0).any() else 1.0
    res["comparisons"][name] = dict(hp=hp, acc_student=m["acc_student"], acc_pooled=m["acc_pooled"], auc=m["auc"],
                                    final_minus=float(diff.mean()), ci95=[float(lo), float(hi)], wilcoxon_p=p,
                                    final_better=int((diff > 0).sum()), final_worse=int((diff < 0).sum()), tied=int((diff == 0).sum()))
    print(f"{name:62s} acc/st {m['acc_student']:.4f} pooled {m['acc_pooled']:.4f} auc {m['auc']:.4f} | final - this {diff.mean():+.4f} "
          f"[95% {lo:+.4f}, {hi:+.4f}] p {p:.1e} | students final better/worse/tied {(diff > 0).sum()}/{(diff < 0).sum()}/{(diff == 0).sum()}",
          flush=True)
json.dump(res, open("/users/onitsure/EEDI/diag/paired_final.json", "w"), indent=1)
print("written diag/paired_final.json", flush=True)

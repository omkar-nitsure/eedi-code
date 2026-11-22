"""HiTER (WSDM's model, LightGCN in LKGR geometry) on Eedi T34: results of the 9 variants (S1, signed, question graph {none, leaf,
jaccard} x temporal {none, loss-month, edge-month}) in outputs_hiter/, against the LightGCN variants with the same settings (outputs/),
the recommended LightGCN setting (no question graph, loss-month) and IRT. Writes diag/hiter_results.json.

Per variant: the grid point chosen on validation, its best epoch and curvature, divergences among the 12 points, the latest best epoch
(margin to the 3,000 cap), validation, train-only test, refit test (per-student, pooled, AUC), refit curvature. Paired per-student
comparisons on the refit test answers (HiTER minus the other): mean, 95% bootstrap CI over students (10,000 resamples, seed 0), Wilcoxon
p, students better / worse / tied. IRT is refitted as in baselines.run_all and must equal baselines.json."""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402
from eedi.metrics import evaluate, per_student_accuracy  # noqa: E402

E = "/users/onitsure/EEDI"
CAP = 3000
QQS, TEMPS = ("none", "leaf", "jaccard"), ("none", "loss-month", "edge-month")

pairs = np.load(f"{E}/outputs/S1/pairs_test.npz")
users, y = pairs["user_id"], pairs["is_correct"]
d = D.build("S1")
s = D.stage(d, "refit")
assert np.array_equal(pairs["answer_id"], d["answer_id"][s["test"]])
base = json.load(open(f"{E}/outputs/S1/baselines.json"))["baselines"]["irt"]["refit"]
irt = B.scores(d, "irt", s["train"], s["test"], base["C"])
assert abs(evaluate(users, y, irt)["acc_student"] - base["test"]["acc_student"]) < 1e-12
_, u0, per_irt = per_student_accuracy(users, y, irt >= 0)
rng = np.random.default_rng(0)


def per_student(logits):
    _, u, per = per_student_accuracy(users, y, logits >= 0)
    assert np.array_equal(u, u0)
    return per


def paired(a, b):
    diff = a - b
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = float(wilcoxon(diff[diff != 0]).pvalue) if (diff != 0).any() else 1.0
    return dict(diff=float(diff.mean()), ci95=[float(lo), float(hi)], p=p, better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                tied=int((diff == 0).sum()))


def load_variant(root, model, qq, tmp):
    vdir = f"{E}/{root}/S1/{model}/signed/qq-{qq}__t-{tmp}"
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
    rf = json.load(open(f"{vdir}/refit.json"))
    logits = np.load(f"{vdir}/refit.npz")["test_logits"].astype(np.float64)
    m = evaluate(users, y, logits)
    assert abs(m["acc_student"] - rf["test"]["acc_student"]) < 1e-12
    return pts, rf, logits, m


rec_lg = per_student(load_variant("outputs", "lightgcn", "none", "loss-month")[2])
out = {}
print(f"{'variant':24s} {'chosen':22s} {'best':>5s} {'c_sel':>6s} {'div':>4s} {'max best':>8s} {'val':>6s} {'to-test':>7s} {'refit':>6s} "
      f"{'pooled':>6s} {'auc':>6s} {'c_refit':>7s} | LightGCN same: val / refit")
for qq in QQS:
    for tmp in TEMPS:
        pts, rf, logits, m = load_variant("outputs_hiter", "hiter", qq, tmp)
        assert len(pts) == 12
        sel = pts[rf["selected_from"]]
        div = sorted(k for k, p in pts.items() if p["diverged_at_epoch"] is not None)
        lpts, lrf, llogits, lm = load_variant("outputs", "lightgcn", qq, tmp)
        lsel = lpts[lrf["selected_from"]]
        per = per_student(logits)
        name = f"qq-{qq} t-{tmp}"
        out[name] = dict(chosen=rf["selected_from"], best_epoch=sel["best_epoch"], curvature_selected=sel.get("curvature_c"),
                         diverged_points=div, diverged_at={k: pts[k]["diverged_at_epoch"] for k in div},
                         max_best_epoch=max(p["best_epoch"] for p in pts.values()), val=sel["val"]["acc_student"],
                         trainonly_test=sel["test"]["acc_student"], refit_epochs=rf["epochs"], refit_test=m, curvature_refit=rf.get("curvature_c"),
                         lightgcn=dict(chosen=lrf["selected_from"], val=lsel["val"]["acc_student"], refit_test=lm),
                         vs_lightgcn_same=paired(per, per_student(llogits)), vs_lightgcn_recommended=paired(per, rec_lg),
                         vs_irt=paired(per, per_irt))
        o = out[name]
        print(f"{name:24s} {o['chosen']:22s} {o['best_epoch']:5d} {o['curvature_selected']:6.3f} {len(div):4d} {o['max_best_epoch']:8d} "
              f"{o['val']:.4f} {o['trainonly_test']:.4f}  {m['acc_student']:.4f} {m['acc_pooled']:.4f} {m['auc']:.4f} {o['curvature_refit']:7.3f} | "
              f"{o['lightgcn']['val']:.4f} / {lm['acc_student']:.4f}")
print()
for name, o in out.items():
    for k in ("vs_lightgcn_same", "vs_lightgcn_recommended", "vs_irt"):
        c = o[k]
        print(f"{name:24s} HiTER - {k[3:]:22s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] p {c['p']:.2g} "
              f"better/worse/tied {c['better']}/{c['worse']}/{c['tied']}")
    print(f"{'':24s} diverged points: {o['diverged_at'] or 'none'}")
json.dump(out, open(f"{E}/diag/hiter_results.json", "w"), indent=1)
print("written diag/hiter_results.json")

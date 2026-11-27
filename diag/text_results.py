"""Question text on Eedi T34 (S1, signed): results of the 24 text variants in outputs_text/ next to the LightGCN variants of outputs/ with
the same settings. Writes diag/text_results.json.

Variants: question init {ID table (lightgcn), text projection (lightgcn-tproj), text PCA (lightgcn-tpca)} x question graph {none, text,
text-jaccard} x temporal {none, loss-month, edge-month}; the ID-table rows with graph none / leaf / jaccard come from outputs/ (the
earlier run, same code path, bit-identical reruns checked by jobs/text_check.sbatch).

Per variant: the grid point chosen on validation, its best epoch, divergences among the 12 points, the latest best epoch of the 12
(margin to the 3,000 cap), validation, train-only test, refit test (per-student, pooled, AUC). Paired per-student comparisons on the
refit test answers (variant minus reference): mean, 95% bootstrap CI over students (10,000 resamples, seed 0), Wilcoxon p, students
better / worse / tied; references: LightGCN (ID table) with no question graph and the same temporal mode, LightGCN with the jaccard
graph and the same temporal mode, the recommended LightGCN (no graph, loss-month) and IRT (refitted as in baselines.run_all, must equal
baselines.json). Every record is checked: 12 points of 3,000 epochs, refit = validation-best point for best_epoch + 1 epochs, recorded
test metrics = metrics of the saved logits."""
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
from run_eedi import GRID_ORDER  # noqa: E402

E = "/users/onitsure/EEDI"
CAP = 3000
TEMPS = ("none", "loss-month", "edge-month")
ROWS = ([("outputs", "lightgcn", q) for q in ("none", "leaf", "jaccard")] + [("outputs_text", "lightgcn", q) for q in ("text", "text-jaccard")]
        + [("outputs_text", m, q) for m in ("lightgcn-tproj", "lightgcn-tpca") for q in ("none", "text", "text-jaccard")])
INIT = {"lightgcn": "ID", "lightgcn-tproj": "text-proj", "lightgcn-tpca": "text-PCA"}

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
    assert sorted(pts) == sorted(GRID_ORDER), f"{vdir}: {sorted(pts)}"
    assert all(p["epochs"] == CAP and p["eval_every"] == 10 and p["seed"] == 0 and p["model"] == model and p["qq"] == qq for p in pts.values())
    best = max(GRID_ORDER, key=lambda k: pts[k]["val"]["acc_student"])                # first maximum in grid order
    sel = pts[best]
    assert rf["selected_from"] == best and rf["epochs"] == sel["best_epoch"] + 1 and rf["selected_val_acc_student"] == sel["val"]["acc_student"]
    assert (rf["layers"], rf["lr"], rf["l2"]) == (sel["layers"], sel["lr"], sel["l2"]) and rf["diverged_at_epoch"] is None
    logits = np.load(f"{vdir}/refit.npz")["test_logits"].astype(np.float64)
    m = evaluate(users, y, logits)
    assert all(abs(m[k] - rf["test"][k]) < 1e-12 for k in ("acc_student", "acc_pooled", "auc"))
    return pts, sel, rf, logits, m


rec = per_student(load_variant("outputs", "lightgcn", "none", "loss-month")[3])
loaded = {(root, model, qq, tmp): load_variant(root, model, qq, tmp) for root, model, qq in ROWS for tmp in TEMPS}
best_val = max(v[1]["val"]["acc_student"] for k, v in loaded.items() if k[0] == "outputs_text")
out = {}
print(f"{'init':9s} {'graph':12s} {'temporal':10s} {'chosen':20s} {'best':>5s} {'div':>3s} {'maxbest':>7s} {'val':>6s} {'to-test':>7s} "
      f"{'refit':>6s} {'pooled':>6s} {'auc':>6s} | refit - ID/no graph (same temporal), p")
for root, model, qq in ROWS:
    for tmp in TEMPS:
        pts, sel, rf, logits, m = loaded[(root, model, qq, tmp)]
        div = sorted(k for k, p in pts.items() if p["diverged_at_epoch"] is not None)
        per = per_student(logits)
        ref_none = per_student(loaded[("outputs", "lightgcn", "none", tmp)][3])
        ref_jac = per_student(loaded[("outputs", "lightgcn", "jaccard", tmp)][3])
        name = f"{model} qq-{qq} t-{tmp}"
        o = out[name] = dict(source=root, model=model, init=INIT[model], qq=qq, temporal=tmp, chosen=rf["selected_from"],
                             best_epoch=sel["best_epoch"], diverged_points=div, diverged_at={k: pts[k]["diverged_at_epoch"] for k in div},
                             max_best_epoch=max(p["best_epoch"] for p in pts.values()), val=sel["val"]["acc_student"],
                             trainonly_test=sel["test"]["acc_student"], refit_epochs=rf["epochs"], refit_test=m,
                             qq_info=rf["qq_info"], text_features=rf.get("text_features"),
                             vs_id_nograph_same_temporal=paired(per, ref_none), vs_id_jaccard_same_temporal=paired(per, ref_jac),
                             vs_recommended=paired(per, rec), vs_irt=paired(per, per_irt))
        c = o["vs_id_nograph_same_temporal"]
        star = "*" if root == "outputs_text" and o["val"] == best_val else " "
        print(f"{INIT[model]:9s} {qq:12s} {tmp:10s} {o['chosen']:20s} {o['best_epoch']:5d} {len(div):3d} {o['max_best_epoch']:7d} "
              f"{o['val']:.4f}{star}{o['trainonly_test']:.4f}  {m['acc_student']:.4f} {m['acc_pooled']:.4f} {m['auc']:.4f} | "
              f"{c['diff']:+.4f} p {c['p']:.2g}")
    print()
print("* = highest validation accuracy among the 24 new variants\n")
for name, o in out.items():
    if o["source"] != "outputs_text":
        continue
    for k in ("vs_id_nograph_same_temporal", "vs_id_jaccard_same_temporal", "vs_recommended", "vs_irt"):
        c = o[k]
        print(f"{name:42s} minus {k[3:]:28s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] p {c['p']:.2g} "
              f"better/worse/tied {c['better']}/{c['worse']}/{c['tied']}")
    print(f"{'':42s} diverged points: {o['diverged_at'] or 'none'}")
json.dump(out, open(f"{E}/diag/text_results.json", "w"), indent=1)
print("written diag/text_results.json")

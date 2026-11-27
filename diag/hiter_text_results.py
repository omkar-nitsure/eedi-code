"""HiTER with question text on Eedi T34 (S1, signed): results of the 24 variants in outputs_hiter_text/ - hiter (ID tables) with the
text question graphs {text, text-jaccard}, and hiter-tproj / hiter-tpca with question graph {none, text, text-jaccard}; each x temporal
{none, loss-month, edge-month} - next to HiTER with ID tables and graphs {none, leaf, jaccard} (outputs_hiter/) and the matching LightGCN
variants (outputs/, outputs_text/). Writes diag/hiter_text_results.json.

Checks. check_records on outputs_hiter_text and on outputs_hiter (--expect-full): the expected numbers of variants and records, and the
only problems are the diverged points (each listed problem is "diverged at <epoch>" / "not 3000 epochs" of a point whose record has that
divergence, and every diverged point is listed). Every variant: the 12 grid points with epochs = 3000, each run to the end or stopped at
its recorded divergence; the refit = the validation-best point (first in grid order) for best_epoch + 1 epochs, not diverged; recorded
test metrics (refit and the chosen train-only point) = metrics of the saved logits; records carry the model / graph / temporal mode, the
curvature, the text provenance (text models: the current text file and embeddings) and the graph info (text graphs: identical in all 13
records and equal to the LightGCN text runs'). The HiTER-minus-LightGCN comparisons of the 9 old HiTER rows must equal
diag/hiter_results.json (difference, Wilcoxon p, students better / worse / tied).

Per variant: the chosen point, its best epoch and curvature, divergences among the 12 points, the latest best epoch (margin to the 3,000
cap), validation, train-only test, refit test (per student, pooled, AUC), refit curvature. Paired per-student comparisons on the refit
test answers (variant minus reference): mean, 95% bootstrap CI over students (10,000 resamples, seed 0 for each comparison), Wilcoxon p,
students better / worse / tied. References: HiTER (ID) with no question graph and the same temporal mode; HiTER (ID) with the same graph
and temporal mode (text-initialised rows); the LightGCN counterpart (same initial question vectors, graph and temporal mode); the
recommended LightGCN (no graph, loss-month); IRT (refitted as in baselines.run_all, must equal baselines.json).

--dry-run: tests this script before the results exist. The 24 new variant folders are replaced by links to the LightGCN text records
(hiter -> lightgcn, hiter-tproj -> lightgcn-tproj, hiter-tpca -> lightgcn-tpca, in a temporary folder); the record-identity checks
(model name, curvature) are skipped, every LightGCN-counterpart comparison must then be exactly zero (2,854 students tied), and the
output goes to a temporary file."""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.stats import wilcoxon

E = "/users/onitsure/EEDI"
sys.path.insert(0, E)
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402
from eedi import text as TX  # noqa: E402
from eedi.metrics import evaluate, per_student_accuracy  # noqa: E402
from run_eedi import GRID_ORDER, point_key  # noqa: E402

PY = "/users/onitsure/venvs/cqa/bin/python"
CAP = 3000
TEMPS = ("none", "loss-month", "edge-month")
OLD_ROWS = [("hiter", q) for q in ("none", "leaf", "jaccard")]
NEW_ROWS = [("hiter", q) for q in ("text", "text-jaccard")] + [(m, q) for m in ("hiter-tproj", "hiter-tpca") for q in ("none", "text", "text-jaccard")]
INIT = {"hiter": "ID", "hiter-tproj": "text-proj", "hiter-tpca": "text-PCA"}
LG = {"hiter": "lightgcn", "hiter-tproj": "lightgcn-tproj", "hiter-tpca": "lightgcn-tpca"}
TEXT_MODELS = ("hiter-tproj", "hiter-tpca", "lightgcn-tproj", "lightgcn-tpca")

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
A = ap.parse_args()
DRY = A.dry_run


def lg_root(model, qq):
    """Folder of a LightGCN-family variant."""
    return f"{E}/outputs" if model == "lightgcn" and qq in ("none", "leaf", "jaccard") else f"{E}/outputs_text"


tmpdir = None
if DRY:
    tmpdir = tempfile.mkdtemp(prefix="hiter_text_dry_")
    NEW = f"{tmpdir}/outputs_hiter_text"
    os.makedirs(f"{NEW}/S1")
    for f in ("pairs_test.npz", "pairs_val.npz", "data.json", "baselines.json"):
        os.symlink(f"{E}/outputs/S1/{f}", f"{NEW}/S1/{f}")
    for model, qq in NEW_ROWS:
        for tmp in TEMPS:
            os.makedirs(f"{NEW}/S1/{model}/signed", exist_ok=True)
            os.symlink(f"{lg_root(LG[model], qq)}/S1/{LG[model]}/signed/qq-{qq}__t-{tmp}", f"{NEW}/S1/{model}/signed/qq-{qq}__t-{tmp}")
    OUT_JSON = f"{tmpdir}/hiter_text_results.json"
else:
    NEW = f"{E}/outputs_hiter_text"
    OUT_JSON = f"{E}/diag/hiter_text_results.json"
OLD = f"{E}/outputs_hiter"

pairs = np.load(f"{E}/outputs/S1/pairs_test.npz")
users, y = pairs["user_id"], pairs["is_correct"]
d = D.build("S1")
s = D.stage(d, "refit")
assert np.array_equal(pairs["answer_id"], d["answer_id"][s["test"]])
base = json.load(open(f"{E}/outputs/S1/baselines.json"))["baselines"]["irt"]["refit"]
irt = B.scores(d, "irt", s["train"], s["test"], base["C"])
assert abs(evaluate(users, y, irt)["acc_student"] - base["test"]["acc_student"]) < 1e-12
_, u0, per_irt = per_student_accuracy(users, y, irt >= 0)
EMB_MD5 = TX.file_md5(TX.EMB_PATH)
TEXT_QQ_INFO = {q: json.load(open(f"{E}/outputs_text/S1/lightgcn/signed/qq-{q}__t-none/refit.json"))["qq_info"] for q in ("text", "text-jaccard")}


def per_student(logits):
    _, u, per = per_student_accuracy(users, y, logits >= 0)
    assert np.array_equal(u, u0)
    return per


def paired(a, b):
    rng = np.random.default_rng(0)
    diff = a - b
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = float(wilcoxon(diff[diff != 0]).pvalue) if (diff != 0).any() else 1.0
    return dict(diff=float(diff.mean()), ci95=[float(lo), float(hi)], p=p, better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                tied=int((diff == 0).sum()))


def load_variant(root, model, qq, tmp, identity=True):
    """identity=False (dry run, LightGCN records standing in for HiTER ones): skip the model-name and curvature checks."""
    vdir = os.path.join(root, "S1", model, "signed", f"qq-{qq}__t-{tmp}")
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
    rf = json.load(open(f"{vdir}/refit.json"))
    assert sorted(pts) == sorted(GRID_ORDER), f"{vdir}: {sorted(pts)}"
    recs = list(pts.values()) + [rf]
    for k, p in pts.items():
        assert p["epochs"] == CAP and p["eval_every"] == 10 and p["seed"] == 0 and p["stage"] == "trainonly", (vdir, k)
        assert point_key(p["layers"], p["lr"], p["l2"]) == k, (vdir, k)
        assert (p["diverged_at_epoch"] is None and p["epochs_run"] == CAP and p["curve"][-1]["epoch"] == CAP - 1) or \
               (p["diverged_at_epoch"] is not None and p["epochs_run"] == p["diverged_at_epoch"] < CAP), (vdir, k)
    for r in recs:
        assert r["setting"] == "S1" and r["design"] == "signed" and r["qq"] == qq and r["temporal"] == tmp and r["ok"], vdir
        assert r["data_md5"] == D.DATA_MD5, vdir
        if identity:
            # the clamp (>= 0.01) acts before the optimiser step, so a recorded curvature can be slightly below 0.01 (earlier runs: ~0.008)
            assert r["model"] == model and np.isfinite(r["curvature_c"]) and r["curvature_c"] > 0, vdir
        if model in TEXT_MODELS:
            tf = r["text_features"]
            assert tf["text_md5"] == TX.TEXT_MD5 and tf["emb_md5"] == EMB_MD5 and tf["sbert_model"] == TX.SBERT_MODEL_NAME, vdir
        else:
            assert "text_features" not in r, vdir
        if qq in TEXT_QQ_INFO:
            assert r["qq_info"] == TEXT_QQ_INFO[qq], vdir
    assert all(r["qq_info"] == rf["qq_info"] for r in recs), vdir
    best = max(GRID_ORDER, key=lambda k: pts[k]["val"]["acc_student"])                # first maximum in grid order
    sel = pts[best]
    assert rf["stage"] == "refit" and rf["selected_from"] == best and rf["epochs"] == sel["best_epoch"] + 1, vdir
    assert rf["selected_val_acc_student"] == sel["val"]["acc_student"] and rf["best_epoch"] == rf["epochs"] - 1, vdir
    assert (rf["layers"], rf["lr"], rf["l2"]) == (sel["layers"], sel["lr"], sel["l2"]) and rf["diverged_at_epoch"] is None, vdir
    logits = np.load(f"{vdir}/refit.npz")["test_logits"].astype(np.float64)
    m = evaluate(users, y, logits)
    assert all(abs(m[k] - rf["test"][k]) < 1e-12 for k in ("acc_student", "acc_pooled", "auc")), vdir
    ms = evaluate(users, y, np.load(f"{vdir}/trainonly/{best}.npz")["test_logits"].astype(np.float64))
    assert all(abs(ms[k] - sel["test"][k]) < 1e-12 for k in ("acc_student", "acc_pooled", "auc")), vdir
    return dict(vdir=vdir, pts=pts, sel=sel, rf=rf, best=best, logits=logits, m=m, per=per_student(logits))


def check_records_problems(root, loaded, n_var, n_rec):
    """check_records on `root`; the only problems allowed are those of the diverged points in `loaded` (and all of them must be listed
    when the listing is not truncated at 200 lines)."""
    out = subprocess.run([PY, "-I", f"{E}/check_records.py", root, "--expect-full"], capture_output=True, text=True, cwd=E)
    lines = out.stdout.splitlines()
    assert lines and lines[0] == f"{n_var} variants, {n_rec} records checked", (root, out.stdout[-2000:], out.stderr[-2000:])
    problems = [] if out.returncode == 0 else lines[lines.index("PROBLEMS:") + 1:]
    assert out.returncode != 0 or lines[-1] == "CHECK_OK", out.stdout[-2000:]
    expected = []
    for v in loaded:
        for k, p in sorted(v["pts"].items()):
            if p["diverged_at_epoch"] is not None:
                expected += [f"{v['vdir']}/{k}: diverged at {p['diverged_at_epoch']}", f"{v['vdir']}/{k}: not {CAP} epochs"]
    unexpected = [x for x in problems if x not in expected]
    assert not unexpected, f"{root}: unexpected check_records problems: {unexpected[:20]}"
    if len(problems) < 200:
        assert sorted(problems) == sorted(expected), f"{root}: diverged points missing from check_records' list"
    return dict(n_variants=n_var, n_records=n_rec, n_problems=len(problems), all_problems_are_divergences=True)


# load everything -----------------------------------------------------------------------------------------------------------------------
hiter = {}
for model, qq in OLD_ROWS:
    for tmp in TEMPS:
        hiter[(model, qq, tmp)] = load_variant(OLD, model, qq, tmp)
for model, qq in NEW_ROWS:
    for tmp in TEMPS:
        hiter[(model, qq, tmp)] = load_variant(NEW, model, qq, tmp, identity=not DRY)
lg = {}
for model, qq in OLD_ROWS + NEW_ROWS:
    for tmp in TEMPS:
        lg[(LG[model], qq, tmp)] = load_variant(lg_root(LG[model], qq), LG[model], qq, tmp, identity=False)
cr_new = check_records_problems(NEW, [hiter[(m, q, t)] for m, q in NEW_ROWS for t in TEMPS], 24, 312)
cr_old = check_records_problems(OLD, [hiter[(m, q, t)] for m, q in OLD_ROWS for t in TEMPS], 9, 117)
rec = lg[("lightgcn", "none", "loss-month")]["per"]

# the 9 old HiTER rows against diag/hiter_results.json
hres = json.load(open(f"{E}/diag/hiter_results.json"))
for model, qq in OLD_ROWS:
    for tmp in TEMPS:
        c = paired(hiter[(model, qq, tmp)]["per"], lg[("lightgcn", qq, tmp)]["per"])
        h = hres[f"qq-{qq} t-{tmp}"]["vs_lightgcn_same"]
        assert abs(c["diff"] - h["diff"]) < 1e-15 and abs(c["p"] - h["p"]) <= 1e-12 * max(1.0, h["p"]), (qq, tmp, c, h)
        assert (c["better"], c["worse"], c["tied"]) == (h["better"], h["worse"], h["tied"]), (qq, tmp)
print(f"checks passed: check_records {NEW} ({cr_new['n_problems']} problem lines, all divergences), {OLD} ({cr_old['n_problems']}, all "
      f"divergences); old HiTER rows = diag/hiter_results.json\n")

# table ---------------------------------------------------------------------------------------------------------------------------------
out = dict(_checks=dict(check_records_new=cr_new, check_records_old=cr_old, dry_run=DRY))
best_val = max(hiter[(m, q, t)]["sel"]["val"]["acc_student"] for m, q in NEW_ROWS for t in TEMPS)
print(f"{'init':9s} {'graph':12s} {'temporal':10s} {'chosen':20s} {'best':>5s} {'c_sel':>6s} {'div':>3s} {'maxbest':>7s} {'val':>7s} "
      f"{'to-test':>7s} {'refit':>6s} {'pooled':>6s} {'auc':>6s} {'c_ref':>6s} | vs HiTER/no graph | vs HiTER/same graph | vs LightGCN same")
for model, qq in OLD_ROWS + NEW_ROWS:
    for tmp in TEMPS:
        v = hiter[(model, qq, tmp)]
        pts, sel, rf, m = v["pts"], v["sel"], v["rf"], v["m"]
        div = sorted(k for k, p in pts.items() if p["diverged_at_epoch"] is not None)
        new = (model, qq) in NEW_ROWS
        cmp_ = dict(vs_hiter_nograph_same_temporal=None if (model, qq) == ("hiter", "none") else paired(v["per"], hiter[("hiter", "none", tmp)]["per"]),
                    vs_hiter_same_graph_temporal=paired(v["per"], hiter[("hiter", qq, tmp)]["per"]) if model != "hiter" else None,
                    vs_lightgcn_same=paired(v["per"], lg[(LG[model], qq, tmp)]["per"]),
                    vs_recommended_lightgcn=paired(v["per"], rec), vs_irt=paired(v["per"], per_irt))
        if DRY and new:
            c = cmp_["vs_lightgcn_same"]
            assert c["diff"] == 0 and c["tied"] == len(u0) and c["p"] == 1.0, c
        o = out[f"{model} qq-{qq} t-{tmp}"] = dict(
            source=os.path.basename(NEW if new else OLD), model=model, init=INIT[model], qq=qq, temporal=tmp, chosen=v["best"],
            best_epoch=sel["best_epoch"], curvature_selected=sel.get("curvature_c"), diverged_points=div,
            diverged_at={k: pts[k]["diverged_at_epoch"] for k in div}, max_best_epoch=max(p["best_epoch"] for p in pts.values()),
            val=sel["val"]["acc_student"], trainonly_test=sel["test"]["acc_student"], refit_epochs=rf["epochs"], refit_test=m,
            curvature_refit=rf.get("curvature_c"), qq_info=rf["qq_info"], text_features=rf.get("text_features"),
            lightgcn_same=dict(chosen=lg[(LG[model], qq, tmp)]["best"], val=lg[(LG[model], qq, tmp)]["sel"]["val"]["acc_student"],
                               refit_test=lg[(LG[model], qq, tmp)]["m"]), **cmp_)
        f = lambda c: "      -        " if c is None else f"{c['diff']:+.4f} p {c['p']:<7.2g}"   # noqa: E731
        star = "*" if new and o["val"] == best_val else " "
        cs, cr = o["curvature_selected"], o["curvature_refit"]
        print(f"{INIT[model]:9s} {qq:12s} {tmp:10s} {o['chosen']:20s} {o['best_epoch']:5d} {cs if cs is None else round(cs, 4)!s:>6s} "
              f"{len(div):3d} {o['max_best_epoch']:7d} {o['val']:.4f}{star} {o['trainonly_test']:.4f}  {m['acc_student']:.4f} "
              f"{m['acc_pooled']:.4f} {m['auc']:.4f} {cr if cr is None else round(cr, 4)!s:>6s} | {f(cmp_['vs_hiter_nograph_same_temporal'])} | "
              f"{f(cmp_['vs_hiter_same_graph_temporal'])} | {f(cmp_['vs_lightgcn_same'])}")
    print()
print("* = highest validation accuracy among the 24 new variants\n")
for name, o in out.items():
    if name.startswith("_") or o["source"] == os.path.basename(OLD):
        continue
    for k in ("vs_hiter_nograph_same_temporal", "vs_hiter_same_graph_temporal", "vs_lightgcn_same", "vs_recommended_lightgcn", "vs_irt"):
        c = o[k]
        if c is not None:
            print(f"{name:40s} minus {k[3:]:26s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] p {c['p']:.2g} "
                  f"better/worse/tied {c['better']}/{c['worse']}/{c['tied']}")
    print(f"{'':40s} diverged points: {o['diverged_at'] or 'none'}")
div_all = [(n, k) for n, o in out.items() if not n.startswith("_") and o["source"] != os.path.basename(OLD) for k in o["diverged_points"]]
div_lr3 = [(n, k) for n, k in div_all if "_lr0.001_" in k]
print(f"\ndiverged grid points in the new variants: {len(div_all)} of 288 ({sum('_lr0.01_' in k for _, k in div_all)} at lr 1e-2, "
      f"{len(div_lr3)} at lr 1e-3)")
if div_lr3:
    print("WARNING: lr 1e-3 points diverged:", div_lr3)
out["_checks"]["diverged_new"] = dict(total=len(div_all), lr_1e3=div_lr3)
json.dump(out, open(OUT_JSON, "w"), indent=1)
print(f"written {OUT_JSON}")
if DRY:
    shutil.rmtree(tmpdir)
    print("DRY RUN OK (temporary folder removed)")

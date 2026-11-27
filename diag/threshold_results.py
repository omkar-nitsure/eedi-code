"""Results of the 66 S1 signed variants of report/eedi_results_tables.tex at one student threshold, all in ONE output root (the
threshold-50 run: outputs_t50/, every command with --min-answers 50). Writes a JSON (diag/t50_results.json) that
diag/make_latex_tables.py --root cross-checks.

  python diag/threshold_results.py --root outputs_t50 --min-answers 50 --out diag/t50_results.json
  python diag/threshold_results.py --merged-200 DIR --out FILE        (test of this script, see below)

Variants (model, question graph) x temporal {none, loss-month, edge-month}:
  Table 1  lightgcn                         x graph {none, leaf, jaccard, text, text-jaccard}
  Table 2  hiter                            x graph {none, leaf, jaccard, text, text-jaccard}
  Table 3  lightgcn-tproj, lightgcn-tpca    x graph {none, text, text-jaccard}
  Table 4  hiter-tproj, hiter-tpca          x graph {none, text, text-jaccard}

Checks. The root: S1/data.json was prepared with this threshold (key min_answers; absent = 200), its split fingerprint, evaluated
students and test pairs equal a fresh data.build("S1", min_answers=...). Every variant: the 12 grid points, each 3,000 epochs (run to
the end, or stopped at its recorded divergence); every record carries the threshold, the root's split fingerprint, evaluated students
and test pairs, the model / graph / temporal mode, the curvature (HiTER models only) and the text provenance (text models only: the
current text file and embeddings); the graph info is identical in all records of all variants with that graph; the refit = the
validation-best point (first in grid order) for best_epoch + 1 epochs and did not diverge; the recorded test metrics of the refit and of
the chosen point = the metrics of their saved logits. check_records (--expect-full --all-problems) on the root: 66 variants, 858
records, and its problems are exactly the two lines ("diverged at <epoch>", "not 3000 epochs") of every diverged grid point. IRT
(refitted as in baselines.run_all) = the root's baselines.json.

Per variant: the chosen point, its best epoch (flagged when >= 2,700 of the 3,000), divergences among the 12 points, the latest best
epoch of the 12, validation, train-only test, refit test (per student, pooled, AUC), curvatures (HiTER). Paired per-student comparisons
on the refit test answers (variant minus reference): mean, 95% bootstrap CI over students (10,000 resamples, seed 0 for each
comparison), Wilcoxon p, students better / worse / tied. References: the ID model of the same family (lightgcn / hiter) with no graph
and the same temporal mode; the ID model with the same graph and temporal mode (text-initialised rows: the Delta of Tables 3 and 4); the
LightGCN counterpart of a HiTER model (same initial question vectors, graph and temporal mode: the Delta of Table 2); the LightGCN with
no graph and loss-month; IRT.

--merged-200 DIR: the test of this script on the finished threshold-200 runs. DIR (must not exist) is made with links to their records
(outputs/, outputs_text/, outputs_hiter/, outputs_hiter_text/; S1 pair files, data.json and baselines.json from outputs/S1), the
script runs on it with threshold 200, and every comparison that diag/hiter_results.json, diag/text_results.json and
diag/hiter_text_results.json also made must be equal (difference, Wilcoxon p, students better / worse / tied; the per-comparison
bootstrap CIs of hiter_text_results.json too), as must their chosen points, validation and refit test accuracies.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
from scipy.stats import wilcoxon

E = "/users/onitsure/EEDI"
sys.path.insert(0, E)
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402
from eedi import text as TX  # noqa: E402
from eedi.metrics import evaluate, per_student_accuracy  # noqa: E402
from run_eedi import GRID_ORDER, pairs_hash, point_key  # noqa: E402

PY = "/users/onitsure/venvs/cqa/bin/python"
CAP = 3000
NEAR_CAP = 2700
TEMPS = ("none", "loss-month", "edge-month")
ALL_QQ = ("none", "leaf", "jaccard", "text", "text-jaccard")
TEXT_QQ = ("none", "text", "text-jaccard")
ROWS = ([("lightgcn", q) for q in ALL_QQ] + [("hiter", q) for q in ALL_QQ]
        + [(m, q) for m in ("lightgcn-tproj", "lightgcn-tpca") for q in TEXT_QQ]
        + [(m, q) for m in ("hiter-tproj", "hiter-tpca") for q in TEXT_QQ])
TABLE = {"lightgcn": 1, "hiter": 2, "lightgcn-tproj": 3, "lightgcn-tpca": 3, "hiter-tproj": 4, "hiter-tpca": 4}
ID_OF = {"lightgcn": "lightgcn", "lightgcn-tproj": "lightgcn", "lightgcn-tpca": "lightgcn", "hiter": "hiter", "hiter-tproj": "hiter",
         "hiter-tpca": "hiter"}
LG_OF = {"hiter": "lightgcn", "hiter-tproj": "lightgcn-tproj", "hiter-tpca": "lightgcn-tpca"}
HITER_MODELS = ("hiter", "hiter-tproj", "hiter-tpca")
TEXT_MODELS = ("lightgcn-tproj", "lightgcn-tpca", "hiter-tproj", "hiter-tpca")
N_VAR, N_REC = len(ROWS) * len(TEMPS), len(ROWS) * len(TEMPS) * 13


def name_of(model, qq, tmp):
    return f"{model} qq-{qq} t-{tmp}"


def source_200(model, qq):
    """Folder of a threshold-200 variant."""
    if model == "lightgcn":
        return "outputs" if qq in ("none", "leaf", "jaccard") else "outputs_text"
    if model == "hiter":
        return "outputs_hiter" if qq in ("none", "leaf", "jaccard") else "outputs_hiter_text"
    return "outputs_text" if model.startswith("lightgcn") else "outputs_hiter_text"


def make_merged_200(view):
    assert not os.path.exists(view), f"{view} exists"
    os.makedirs(f"{view}/S1")
    for f in ("pairs_test.npz", "pairs_val.npz", "data.json", "baselines.json"):
        os.symlink(f"{E}/outputs/S1/{f}", f"{view}/S1/{f}")
    for model, qq in ROWS:
        os.makedirs(f"{view}/S1/{model}/signed", exist_ok=True)
        for tmp in TEMPS:
            src = f"{E}/{source_200(model, qq)}/S1/{model}/signed/qq-{qq}__t-{tmp}"
            assert os.path.isdir(src), src
            os.symlink(src, f"{view}/S1/{model}/signed/qq-{qq}__t-{tmp}")


ap = argparse.ArgumentParser()
ap.add_argument("--root")
ap.add_argument("--min-answers", type=int)
ap.add_argument("--merged-200")
ap.add_argument("--out", required=True)
A = ap.parse_args()
if A.merged_200:
    assert A.root is None and A.min_answers in (None, 200)
    make_merged_200(os.path.abspath(A.merged_200))
    ROOT, M = os.path.abspath(A.merged_200), 200
else:
    assert A.root and A.min_answers is not None
    ROOT, M = os.path.abspath(A.root), A.min_answers

# data ----------------------------------------------------------------------------------------------------------------------------------
data_json = json.load(open(f"{ROOT}/S1/data.json"))
assert data_json.get("min_answers", D.MIN_ANSWERS) == M, (data_json.get("min_answers"), M)
pairs = np.load(f"{ROOT}/S1/pairs_test.npz")
users, y = pairs["user_id"], pairs["is_correct"]
d = D.build("S1", min_answers=M)
s = D.stage(d, "refit")
assert np.array_equal(pairs["answer_id"], d["answer_id"][s["test"]])
assert data_json["split_fingerprint"] == d["split_fingerprint"] and data_json["n_evaluated"] == d["n_evaluated"] == d["n_users"]
assert data_json["test_pairs_hash"] == pairs_hash(d, s["test"]) and data_json["n_questions"] == d["n_questions"]
base = json.load(open(f"{ROOT}/S1/baselines.json"))
assert base.get("min_answers", D.MIN_ANSWERS) == M and base["split_fingerprint"] == d["split_fingerprint"]
irt_rec = base["baselines"]["irt"]["refit"]
irt = B.scores(d, "irt", s["train"], s["test"], irt_rec["C"])
assert abs(evaluate(users, y, irt)["acc_student"] - irt_rec["test"]["acc_student"]) < 1e-12
_, u0, per_irt = per_student_accuracy(users, y, irt >= 0)
assert len(u0) == d["n_evaluated"]
EMB_MD5 = TX.file_md5(TX.EMB_PATH)
DATA = dict(min_answers=M, n_evaluated=d["n_evaluated"], n_questions=d["n_questions"], n_test_answers=int(len(s["test"])),
            n_answers=int(len(d["part"])), split_fingerprint=d["split_fingerprint"], test_pairs_hash=data_json["test_pairs_hash"])
print(f"root {ROOT}: threshold > {M} answers, {DATA['n_evaluated']} students, {DATA['n_questions']} questions, {DATA['n_answers']} "
      f"answers, {DATA['n_test_answers']} test answers; IRT refit test {irt_rec['test']['acc_student']:.4f} (recomputed)")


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


QQ_INFO = {}                                                       # graph -> info, identical in every record that uses the graph


def load_variant(model, qq, tmp):
    vdir = os.path.join(ROOT, "S1", model, "signed", f"qq-{qq}__t-{tmp}")
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
    rf = json.load(open(f"{vdir}/refit.json"))
    assert sorted(pts) == sorted(GRID_ORDER), f"{vdir}: {sorted(pts)}"
    for k, p in pts.items():
        assert p["epochs"] == CAP and p["eval_every"] == 10 and p["seed"] == 0 and p["stage"] == "trainonly", (vdir, k)
        assert point_key(p["layers"], p["lr"], p["l2"]) == k, (vdir, k)
        assert (p["diverged_at_epoch"] is None and p["epochs_run"] == CAP and p["curve"][-1]["epoch"] == CAP - 1) or \
               (p["diverged_at_epoch"] is not None and p["epochs_run"] == p["diverged_at_epoch"] < CAP), (vdir, k)
    for r in list(pts.values()) + [rf]:
        assert r["setting"] == "S1" and r["design"] == "signed" and r["model"] == model and r["qq"] == qq and r["temporal"] == tmp, vdir
        assert r["ok"] and r["data_md5"] == D.DATA_MD5 and r["hidden"] == 64, vdir
        assert r.get("min_answers", D.MIN_ANSWERS) == M and r["split_fingerprint"] == DATA["split_fingerprint"], vdir
        assert r["n_evaluated"] == DATA["n_evaluated"] and r["n_questions"] == DATA["n_questions"], vdir
        assert r["test_pairs_hash"] == DATA["test_pairs_hash"] and r["test"]["n_students"] == DATA["n_evaluated"], vdir
        assert r["test"]["n_pairs"] == DATA["n_test_answers"], vdir
        if model in HITER_MODELS:
            # the clamp (>= 0.01) acts before the optimiser step, so a recorded curvature can be slightly below 0.01 (earlier runs: ~0.008)
            assert np.isfinite(r["curvature_c"]) and r["curvature_c"] > 0, vdir
        else:
            assert "curvature_c" not in r, vdir
        if model in TEXT_MODELS:
            tf = r["text_features"]
            assert tf["text_md5"] == TX.TEXT_MD5 and tf["emb_md5"] == EMB_MD5 and tf["sbert_model"] == TX.SBERT_MODEL_NAME, vdir
        else:
            assert "text_features" not in r, vdir
        assert r["qq_info"] == QQ_INFO.setdefault(qq, r["qq_info"]), (vdir, qq)
        assert (r["qq_info"] == {}) == (qq == "none"), vdir
    best = max(GRID_ORDER, key=lambda k: pts[k]["val"]["acc_student"])                # first maximum in grid order
    sel = pts[best]
    assert rf["stage"] == "refit" and rf["selected_from"] == best and rf["epochs"] == sel["best_epoch"] + 1, vdir
    assert rf["selected_val_acc_student"] == sel["val"]["acc_student"] and rf["best_epoch"] == rf["epochs"] - 1, vdir
    assert (rf["layers"], rf["lr"], rf["l2"]) == (sel["layers"], sel["lr"], sel["l2"]) and rf["diverged_at_epoch"] is None, vdir
    assert sel["diverged_at_epoch"] is None or sel["best_epoch"] < sel["diverged_at_epoch"], vdir
    logits = np.load(f"{vdir}/refit.npz")["test_logits"].astype(np.float64)
    m = evaluate(users, y, logits)
    assert all(abs(m[k] - rf["test"][k]) < 1e-12 for k in ("acc_student", "acc_pooled", "auc")), vdir
    ms = evaluate(users, y, np.load(f"{vdir}/trainonly/{best}.npz")["test_logits"].astype(np.float64))
    assert all(abs(ms[k] - sel["test"][k]) < 1e-12 for k in ("acc_student", "acc_pooled", "auc")), vdir
    return dict(vdir=vdir, pts=pts, sel=sel, rf=rf, best=best, m=m, per=per_student(logits))


V = {(model, qq, tmp): load_variant(model, qq, tmp) for model, qq in ROWS for tmp in TEMPS}
for qq in ("text", "text-jaccard"):
    assert QQ_INFO[qq]["text_md5"] == TX.TEXT_MD5 and QQ_INFO[qq]["emb_md5"] == EMB_MD5
assert QQ_INFO["text-jaccard"]["text_threshold"] == QQ_INFO["text"]["text_threshold"]
assert QQ_INFO["text-jaccard"]["text_pairs"] == QQ_INFO["text"]["n_pairs"]
assert QQ_INFO["text-jaccard"]["jaccard_threshold"] == QQ_INFO["jaccard"]["jaccard_threshold"]
assert QQ_INFO["text-jaccard"]["jaccard_pairs"] == QQ_INFO["jaccard"]["n_pairs"]

# check_records: the only problems are the two lines of each diverged point, and all of them are listed
out = subprocess.run([PY, "-I", f"{E}/check_records.py", ROOT, "--expect-full", "--all-problems"], capture_output=True, text=True, cwd=E)
lines = out.stdout.splitlines()
assert lines and lines[0] == f"{N_VAR} variants, {N_REC} records checked", (out.stdout[-2000:], out.stderr[-2000:])
problems = [] if out.returncode == 0 else lines[lines.index("PROBLEMS:") + 1:]
assert out.returncode != 0 or lines[-1] == "CHECK_OK", out.stdout[-2000:]
expected = [f"{v['vdir']}/{k}: {msg}" for v in V.values() for k, p in sorted(v["pts"].items()) if p["diverged_at_epoch"] is not None
            for msg in (f"diverged at {p['diverged_at_epoch']}", f"not {CAP} epochs")]
assert sorted(problems) == sorted(expected), ("check_records problems other than the divergences, or divergences missing",
                                              sorted(set(problems) ^ set(expected))[:20])
CHECKS = dict(check_records=dict(n_variants=N_VAR, n_records=N_REC, n_problem_lines=len(problems), all_are_the_divergences=True))
print(f"checks passed: {N_VAR} variants / {N_REC} records; check_records' {len(problems)} problem lines are exactly the diverged "
      f"points' two lines each; IRT = baselines.json\n")

# results -------------------------------------------------------------------------------------------------------------------------------
rec = V[("lightgcn", "none", "loss-month")]["per"]
res = dict(_data=DATA, _qq_info=QQ_INFO, _checks=CHECKS)
print(f"{'model':15s} {'graph':12s} {'temporal':10s} {'chosen':20s} {'best':>5s} {'div':>3s} {'maxbest':>7s} {'val':>7s} {'to-test':>7s} "
      f"{'refit':>6s} {'pooled':>6s} {'auc':>6s} | vs ID/no graph  | vs ID/same graph | vs LightGCN same")
best_val = {t: max(v["sel"]["val"]["acc_student"] for (m, _, _), v in V.items() if TABLE[m] == t) for t in (1, 2, 3, 4)}
for model, qq in ROWS:
    for tmp in TEMPS:
        v = V[(model, qq, tmp)]
        pts, sel, rf, m = v["pts"], v["sel"], v["rf"], v["m"]
        div = sorted(k for k, p in pts.items() if p["diverged_at_epoch"] is not None)
        idm = ID_OF[model]
        cmp_ = dict(vs_id_nograph_same_temporal=None if (model, qq) == (idm, "none") else paired(v["per"], V[(idm, "none", tmp)]["per"]),
                    vs_id_same_graph_temporal=paired(v["per"], V[(idm, qq, tmp)]["per"]) if model != idm else None,
                    vs_lightgcn_same=paired(v["per"], V[(LG_OF[model], qq, tmp)]["per"]) if model in HITER_MODELS else None,
                    vs_recommended_lightgcn=paired(v["per"], rec), vs_irt=paired(v["per"], per_irt))
        o = res[name_of(model, qq, tmp)] = dict(
            table=TABLE[model], model=model, qq=qq, temporal=tmp, chosen=v["best"], best_epoch=sel["best_epoch"],
            chosen_epoch_near_cap=sel["best_epoch"] >= NEAR_CAP, chosen_from_diverged_run=sel["diverged_at_epoch"],
            curvature_selected=sel.get("curvature_c"), diverged_points=div, diverged_at={k: pts[k]["diverged_at_epoch"] for k in div},
            max_best_epoch=max(p["best_epoch"] for p in pts.values()), val=sel["val"]["acc_student"],
            trainonly_test=sel["test"]["acc_student"], refit_epochs=rf["epochs"], refit_test=m, curvature_refit=rf.get("curvature_c"),
            qq_info=rf["qq_info"], text_features=rf.get("text_features"), **cmp_)
        f = lambda c: "       -        " if c is None else f"{c['diff']:+.4f} p {c['p']:<7.2g}"   # noqa: E731
        star = "*" if o["val"] == best_val[TABLE[model]] else " "
        print(f"{model:15s} {qq:12s} {tmp:10s} {o['chosen']:20s} {o['best_epoch']:5d} {len(div):3d} {o['max_best_epoch']:7d} "
              f"{o['val']:.4f}{star} {o['trainonly_test']:.4f}  {m['acc_student']:.4f} {m['acc_pooled']:.4f} {m['auc']:.4f} | "
              f"{f(cmp_['vs_id_nograph_same_temporal'])} | {f(cmp_['vs_id_same_graph_temporal'])} | {f(cmp_['vs_lightgcn_same'])}")
    print()
print("* = highest validation accuracy of its table\n")
for name, o in res.items():
    if name.startswith("_"):
        continue
    for k in ("vs_id_nograph_same_temporal", "vs_id_same_graph_temporal", "vs_lightgcn_same", "vs_recommended_lightgcn", "vs_irt"):
        c = o[k]
        if c is not None:
            print(f"{name:40s} minus {k[3:]:26s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] p {c['p']:.2g} "
                  f"better/worse/tied {c['better']}/{c['worse']}/{c['tied']}")
    print(f"{'':40s} diverged points: {o['diverged_at'] or 'none'}")
names = [n for n in res if not n.startswith("_")]
div_all = [(n, k) for n in names for k in res[n]["diverged_points"]]
div_lr3 = [(n, k) for n, k in div_all if "_lr0.001_" in k]
near = [(n, res[n]["best_epoch"]) for n in names if res[n]["chosen_epoch_near_cap"]]
from_div = [(n, res[n]["chosen"], res[n]["best_epoch"], res[n]["chosen_from_diverged_run"]) for n in names if res[n]["chosen_from_diverged_run"]]
print(f"\ndiverged grid points: {len(div_all)} of {len(names) * 12} ({sum('_lr0.01_' in k for _, k in div_all)} at lr 1e-2, {len(div_lr3)} at "
      f"lr 1e-3), by model: { {mm: sum(res[n]['model'] == mm for n, _ in div_all) for mm in TABLE} }")
print(f"lr 1e-3 points that diverged: {div_lr3 or 'none'}")
print(f"chosen best epochs >= {NEAR_CAP}: {near or 'none'}")
print(f"chosen points from runs that diverged later (best checkpoint before the divergence): {from_div or 'none'}")
CHECKS.update(diverged=dict(total=len(div_all), lr_1e3=div_lr3), chosen_epoch_near_cap=near, chosen_from_diverged_run=from_div)

# --merged-200: equal to the threshold-200 results scripts ------------------------------------------------------------------------------
if A.merged_200:
    hres = json.load(open(f"{E}/diag/hiter_results.json"))
    tres = json.load(open(f"{E}/diag/text_results.json"))
    htres = json.load(open(f"{E}/diag/hiter_text_results.json"))
    n_cmp = 0

    def same(a, b, ci=False):
        global n_cmp
        assert abs(a["diff"] - b["diff"]) < 1e-15 and abs(a["p"] - b["p"]) <= 1e-12 * max(1.0, b["p"]), (a, b)
        assert (a["better"], a["worse"], a["tied"]) == (b["better"], b["worse"], b["tied"]), (a, b)
        if ci:
            assert np.allclose(a["ci95"], b["ci95"], rtol=0, atol=1e-15), (a, b)
        n_cmp += 1

    def same_row(o, t):
        assert o["chosen"] == t["chosen"] and o["val"] == t["val"] and abs(o["refit_test"]["acc_student"] - t["refit_test"]["acc_student"]) < 1e-15

    for model, qq in ROWS:
        for tmp in TEMPS:
            o = res[name_of(model, qq, tmp)]
            if model == "hiter" and qq in ("none", "leaf", "jaccard"):
                h = hres[f"qq-{qq} t-{tmp}"]
                same_row(o, h)
                same(o["vs_lightgcn_same"], h["vs_lightgcn_same"])
                same(o["vs_recommended_lightgcn"], h["vs_lightgcn_recommended"])
                same(o["vs_irt"], h["vs_irt"])
            if model in HITER_MODELS:
                h = htres[name_of(model, qq, tmp)]
                same_row(o, h)
                for mine, theirs in (("vs_id_nograph_same_temporal", "vs_hiter_nograph_same_temporal"),
                                     ("vs_id_same_graph_temporal", "vs_hiter_same_graph_temporal"), ("vs_lightgcn_same", "vs_lightgcn_same"),
                                     ("vs_recommended_lightgcn", "vs_recommended_lightgcn"), ("vs_irt", "vs_irt")):
                    assert (o[mine] is None) == (h[theirs] is None), (model, qq, tmp, mine)
                    if o[mine] is not None:
                        same(o[mine], h[theirs], ci=True)
            else:
                t = tres[name_of(model, qq, tmp)]
                same_row(o, t)
                if o["vs_id_nograph_same_temporal"] is not None:
                    same(o["vs_id_nograph_same_temporal"], t["vs_id_nograph_same_temporal"])
                else:
                    assert t["vs_id_nograph_same_temporal"]["diff"] == 0
                same(o["vs_recommended_lightgcn"], t["vs_recommended"])
                same(o["vs_irt"], t["vs_irt"])
    print(f"\nCOMPARE_200_OK: {n_cmp} paired comparisons and the 66 chosen points / validation / refit test accuracies equal "
          f"diag/hiter_results.json, diag/text_results.json and diag/hiter_text_results.json")
    CHECKS["compare_200"] = n_cmp

json.dump(res, open(A.out, "w"), indent=1)
print(f"written {A.out}")

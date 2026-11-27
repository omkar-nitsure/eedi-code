"""Results of the given-split run (jobs/split_finish.sbatch, outputs_split/): the datasets All (data/Eedi_T34_All.ft) and filtered
(data/Eedi_T34_filtered.ft) with their own train / val / test split, models lightgcn-tproj and hiter-tproj, signed answer edges, question
graph text-jaccard, temporal none / loss-month / edge-month: 12 variants. Writes a JSON (diag/split_results.json) that
diag/make_latex_split.py turns into report/eedi_results_tables_split.tex.

  python diag/split_results.py --root outputs_split --out diag/split_results.json
  python diag/split_results.py --root R --out FILE --epochs 20 --found      (test on a smoke root: only the variants present)

Checks. Per dataset: data.json is of that file (split given, md5), its split fingerprint, students and test pairs equal a fresh
data.build_given; baselines.json likewise; IRT refitted as in baselines.run_all = baselines.json. Every variant: the 12 grid points, each
--epochs (3,000) epochs (run to the end, or stopped at its recorded divergence); every record carries the dataset's file and md5, split
given, clipped temporal weights, the root's split fingerprint, all students (every one tested), the test pairs, the model / graph /
temporal mode, the curvature (hiter-tproj only), the current text provenance; the graph info is identical in all records; the refit =
the validation-best point (first in grid order) for best_epoch + 1 epochs and did not diverge; the recorded test metrics of the refit
and of the chosen point = the metrics of their saved logits. check_records (--expect-full --all-problems): every record read, and its
problems are exactly the two lines ("diverged at <epoch>", "not N epochs") of every diverged grid point.

Per variant: the chosen point, its best epoch (flagged when >= 90% of the epochs), divergences, validation (students with validation
answers), train-only test, refit test (per student, pooled, AUC), curvatures. Paired per-student comparisons on the refit test answers
(variant minus reference; all students of the dataset): mean, 95% bootstrap CI over students (10,000 resamples, seed 0 for each
comparison), Wilcoxon p, students better / worse / tied. References: LightGCN with the same recency (HiTER rows: the Delta of the
tables); the same model without recency (recency rows); IRT.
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
TEMPS = ("none", "loss-month", "edge-month")
MODELS = ("lightgcn-tproj", "hiter-tproj")
QQ = "text-jaccard"
N_NO_VAL = 493

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=3000)
ap.add_argument("--found", action="store_true", help="test mode: only the variants present (at least one)")
A = ap.parse_args()
ROOT, CAP = os.path.abspath(A.root), A.epochs
NEAR_CAP = int(0.9 * CAP)


def name_of(model, tmp):
    return f"{model} t-{tmp}"


def paired(a, b):
    rng = np.random.default_rng(0)
    diff = a - b
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = float(wilcoxon(diff[diff != 0]).pvalue) if (diff != 0).any() else 1.0
    return dict(diff=float(diff.mean()), ci95=[float(lo), float(hi)], p=p, better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                tied=int((diff == 0).sum()))


EMB_MD5 = TX.file_md5(TX.EMB_PATH)
QQ_INFO = {}                                                     # identical in every record of both datasets (same 948 questions)
res = dict(_checks={})
n_var_total = n_rec_total = 0
for setting in D.GIVEN_SETTINGS:
    # data ------------------------------------------------------------------------------------------------------------------------------
    path, md5 = D.GIVEN_DATA[setting]
    dj = json.load(open(f"{ROOT}/{setting}/data.json"))
    assert dj["split"] == "given" and (dj["data_path"], dj["data_md5"]) == (path, md5) and dj["min_answers"] is None, setting
    pairs = np.load(f"{ROOT}/{setting}/pairs_test.npz")
    users, y = pairs["user_id"], pairs["is_correct"]
    d = D.build_given(setting)
    s = D.stage(d, "refit")
    assert np.array_equal(pairs["answer_id"], d["answer_id"][s["test"]])
    assert dj["split_fingerprint"] == d["split_fingerprint"] and dj["n_evaluated"] == d["n_evaluated"] == d["n_users"]
    assert dj["test_pairs_hash"] == pairs_hash(d, s["test"]) and dj["n_questions"] == d["n_questions"] == 948
    assert dj["n_students_without_val"] == d["n_students_without_val"] == N_NO_VAL
    base = json.load(open(f"{ROOT}/{setting}/baselines.json"))
    assert base["split"] == "given" and base["data_md5"] == md5 and base["split_fingerprint"] == d["split_fingerprint"]
    irt_rec = base["baselines"]["irt"]["refit"]
    irt = B.scores(d, "irt", s["train"], s["test"], irt_rec["C"])
    assert abs(evaluate(users, y, irt)["acc_student"] - irt_rec["test"]["acc_student"]) < 1e-12
    _, u0, per_irt = per_student_accuracy(users, y, irt >= 0)
    assert len(u0) == d["n_users"]
    DATA = dict(file=os.path.basename(path), md5=md5, n_students=d["n_users"], n_students_without_val=N_NO_VAL, n_questions=d["n_questions"],
                n_answers=int(len(d["part"])), answers_by_part=dj["answers_by_part"], n_test_answers=int(len(s["test"])),
                answers_later_than_reference=dj["answers_later_than_reference"], split_fingerprint=d["split_fingerprint"],
                test_pairs_hash=dj["test_pairs_hash"],
                baselines={k: dict(refit_test=v["refit"]["test"], C=v["refit"].get("C")) for k, v in base["baselines"].items()})
    print(f"{setting}: {DATA['file']}, {DATA['n_students']} students ({N_NO_VAL} without validation answers), {DATA['n_questions']} "
          f"questions, {DATA['n_answers']} answers {DATA['answers_by_part']}; IRT refit test {irt_rec['test']['acc_student']:.4f} (recomputed)")

    def per_student(logits):
        _, u, per = per_student_accuracy(users, y, logits >= 0)
        assert np.array_equal(u, u0)
        return per

    def load_variant(model, tmp):
        vdir = os.path.join(ROOT, setting, model, "signed", f"qq-{QQ}__t-{tmp}")
        pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
        rf = json.load(open(f"{vdir}/refit.json"))
        assert sorted(pts) == sorted(GRID_ORDER), f"{vdir}: {sorted(pts)}"
        for k, p in pts.items():
            assert p["epochs"] == CAP and p["eval_every"] == 10 and p["seed"] == 0 and p["stage"] == "trainonly", (vdir, k)
            assert point_key(p["layers"], p["lr"], p["l2"]) == k, (vdir, k)
            assert (p["diverged_at_epoch"] is None and p["epochs_run"] == CAP and p["curve"][-1]["epoch"] == CAP - 1) or \
                   (p["diverged_at_epoch"] is not None and p["epochs_run"] == p["diverged_at_epoch"] < CAP), (vdir, k)
            assert p["val"]["n_students"] == d["n_users"] - N_NO_VAL, (vdir, k)
        for r in list(pts.values()) + [rf]:
            assert r["setting"] == setting and r["design"] == "signed" and r["model"] == model and r["qq"] == QQ and r["temporal"] == tmp, vdir
            assert r["ok"] and (r["data_path"], r["data_md5"]) == (path, md5) and r["hidden"] == 64, vdir
            assert r["split"] == "given" and r["recency_clip"] is True and r["min_answers"] is None, vdir
            assert r["n_students_without_val"] == N_NO_VAL and r["split_fingerprint"] == DATA["split_fingerprint"], vdir
            assert r["n_evaluated"] == r["n_users"] == DATA["n_students"] and r["n_questions"] == DATA["n_questions"], vdir
            assert r["test_pairs_hash"] == DATA["test_pairs_hash"] and r["test"]["n_students"] == DATA["n_students"], vdir
            assert r["test"]["n_pairs"] == DATA["n_test_answers"], vdir
            if model == "hiter-tproj":
                assert np.isfinite(r["curvature_c"]) and r["curvature_c"] > 0, vdir
            else:
                assert "curvature_c" not in r, vdir
            tf = r["text_features"]
            assert tf["text_md5"] == TX.TEXT_MD5 and tf["emb_md5"] == EMB_MD5 and tf["sbert_model"] == TX.SBERT_MODEL_NAME, vdir
            assert r["qq_info"] == QQ_INFO.setdefault(QQ, r["qq_info"]), vdir
        best = max(GRID_ORDER, key=lambda k: pts[k]["val"]["acc_student"])            # first maximum in grid order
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

    keys = [(m, t) for m in MODELS for t in TEMPS]
    if A.found:
        keys = [(m, t) for m, t in keys if os.path.exists(os.path.join(ROOT, setting, m, "signed", f"qq-{QQ}__t-{t}", "refit.json"))]
    V = {k: load_variant(*k) for k in keys}
    n_var_total += len(V)
    n_rec_total += 13 * len(V)

    # results -----------------------------------------------------------------------------------------------------------------------------
    R = res[setting] = dict(_data=DATA)
    best_val = max(v["sel"]["val"]["acc_student"] for v in V.values()) if V else None
    print(f"{'model':15s} {'temporal':10s} {'chosen':20s} {'best':>5s} {'div':>3s} {'val':>7s} {'to-test':>7s} {'refit':>6s} {'pooled':>6s} "
          f"{'auc':>6s} | HiTER - LightGCN       | recency - none         | - IRT")
    for model, tmp in keys:
        v = V[(model, tmp)]
        pts, sel, rf, m = v["pts"], v["sel"], v["rf"], v["m"]
        div = sorted(k for k, p in pts.items() if p["diverged_at_epoch"] is not None)
        lg = ("lightgcn-tproj", tmp)
        nr = (model, "none")
        cmp_ = dict(vs_lightgcn_same_recency=paired(v["per"], V[lg]["per"]) if model == "hiter-tproj" and lg in V else None,
                    vs_no_recency=paired(v["per"], V[nr]["per"]) if tmp != "none" and nr in V else None,
                    vs_irt=paired(v["per"], per_irt))
        o = R[name_of(model, tmp)] = dict(
            setting=setting, model=model, qq=QQ, temporal=tmp, chosen=v["best"], layers=sel["layers"], lr=sel["lr"], l2=sel["l2"],
            best_epoch=sel["best_epoch"], chosen_epoch_near_cap=sel["best_epoch"] >= NEAR_CAP, chosen_from_diverged_run=sel["diverged_at_epoch"],
            curvature_selected=sel.get("curvature_c"), diverged_points=div, diverged_at={k: pts[k]["diverged_at_epoch"] for k in div},
            max_best_epoch=max(p["best_epoch"] for p in pts.values()), val=sel["val"]["acc_student"], val_n_students=sel["val"]["n_students"],
            highest_val=sel["val"]["acc_student"] == best_val, trainonly_test=sel["test"]["acc_student"], refit_epochs=rf["epochs"],
            refit_test=m, curvature_refit=rf.get("curvature_c"), **cmp_)
        f = lambda c: "          -           " if c is None else f"{c['diff']:+.4f} p {c['p']:<9.2g}"   # noqa: E731
        star = "*" if o["highest_val"] else " "
        print(f"{model:15s} {tmp:10s} {o['chosen']:20s} {o['best_epoch']:5d} {len(div):3d} {o['val']:.4f}{star} {o['trainonly_test']:.4f}  "
              f"{m['acc_student']:.4f} {m['acc_pooled']:.4f} {m['auc']:.4f} | {f(cmp_['vs_lightgcn_same_recency'])} | "
              f"{f(cmp_['vs_no_recency'])} | {f(cmp_['vs_irt'])}")
    print("* = highest validation accuracy of the dataset\n")
    for name, o in R.items():
        if name.startswith("_"):
            continue
        for k in ("vs_lightgcn_same_recency", "vs_no_recency", "vs_irt"):
            c = o[k]
            if c is not None:
                print(f"{setting} {name:28s} minus {k[3:]:20s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] p {c['p']:.2g} "
                      f"better/worse/tied {c['better']}/{c['worse']}/{c['tied']}")
        print(f"{'':45s} diverged points: {o['diverged_at'] or 'none'}")
    names = [n for n in R if not n.startswith("_")]
    div_all = [(n, k) for n in names for k in R[n]["diverged_points"]]
    near = [(n, R[n]["best_epoch"]) for n in names if R[n]["chosen_epoch_near_cap"]]
    from_div = [(n, R[n]["chosen"], R[n]["best_epoch"], R[n]["chosen_from_diverged_run"]) for n in names if R[n]["chosen_from_diverged_run"]]
    print(f"\n{setting}: diverged grid points {len(div_all)} of {len(names) * 12} ({sum('_lr0.01_' in k for _, k in div_all)} at lr 1e-2); "
          f"lr 1e-3 points that diverged: {[x for x in div_all if '_lr0.001_' in x[1]] or 'none'}")
    print(f"{setting}: chosen best epochs >= {NEAR_CAP}: {near or 'none'}; chosen points from runs that diverged later: {from_div or 'none'}\n")
    res["_checks"][setting] = dict(diverged=len(div_all), diverged_lr_1e3=[x for x in div_all if "_lr0.001_" in x[1]],
                                   chosen_epoch_near_cap=near, chosen_from_diverged_run=from_div)
    res["_checks"].setdefault("_V", {})[setting] = V

# check_records: the only problems are the two lines of each diverged point, and all of them are listed --------------------------------
Vs = res["_checks"].pop("_V")
out = subprocess.run([PY, "-I", f"{E}/check_records.py", ROOT, "--expect-full", "--expect-epochs", str(CAP), "--all-problems"],
                     capture_output=True, text=True, cwd=E)
lines = out.stdout.splitlines()
assert lines and lines[0] == f"{n_var_total} variants, {n_rec_total} records checked", (out.stdout[-2000:], out.stderr[-2000:])
problems = [] if out.returncode == 0 else lines[lines.index("PROBLEMS:") + 1:]
assert out.returncode != 0 or lines[-1] == "CHECK_OK", out.stdout[-2000:]
expected = [f"{v['vdir']}/{k}: {msg}" for V in Vs.values() for v in V.values() for k, p in sorted(v["pts"].items())
            if p["diverged_at_epoch"] is not None for msg in (f"diverged at {p['diverged_at_epoch']}", f"not {CAP} epochs")]
assert sorted(problems) == sorted(expected), ("check_records problems other than the divergences, or divergences missing",
                                              sorted(set(problems) ^ set(expected))[:20])
assert QQ_INFO[QQ]["n_pairs"] == 1642 and QQ_INFO[QQ]["text_md5"] == TX.TEXT_MD5 and QQ_INFO[QQ]["emb_md5"] == EMB_MD5
res["_qq_info"] = QQ_INFO[QQ]
res["_checks"]["check_records"] = dict(n_variants=n_var_total, n_records=n_rec_total, n_problem_lines=len(problems), all_are_the_divergences=True)
res["_epochs"] = CAP
print(f"checks passed: {n_var_total} variants / {n_rec_total} records; check_records' {len(problems)} problem lines are exactly the "
      f"diverged points' two lines each; IRT = baselines.json; question graph {QQ_INFO[QQ]['n_pairs']} pairs in every record")
json.dump(res, open(A.out, "w"), indent=1)
print(f"written {A.out}")

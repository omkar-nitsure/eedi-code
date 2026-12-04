"""Export the refit model's probability of a correct answer for every test answer of the "LightGCN + recency" row (slide 4, Table 2:
LightGCN, signed answer edges, ID question table = random init, no question graph, loss-month recency) on the three poster datasets:

  gt200     students with > 200 answers, chronological split   outputs/S1/lightgcn/signed/qq-none__t-loss-month           (the 70.1 % row)
  All       the given split, all 4,918 students                outputs_split_id/All/lightgcn/signed/qq-none__t-loss-month
  filtered  the given split, the 2,575 students with 50-250    outputs_split_id/filtered/lightgcn/signed/qq-none__t-loss-month

Writes OUT_DIR/test_predictions_<dataset>.csv.gz (one row per test answer, in the order of <root>/<setting>/pairs_test.npz), plus
manifest.json and README.md. Columns: AnswerId, UserId, QuestionId, DateAnswered, IsCorrect, logit, prob_correct.
  logit         the refit model's score z_u . z_q exactly as saved in refit.npz (float32; written with 9 significant digits, which
                round-trips float32 exactly)
  prob_correct  1 / (1 + exp(-logit)), computed in float64 from that float32 logit (scipy.special.expit), written with 17 significant
                digits (round-trips float64 exactly); the model predicts "correct" iff logit >= 0, i.e. prob_correct >= 0.5
The files hold Eedi ids and labels: OUT_DIR must be a git-ignored folder (default test_predictions/, in .gitignore); never commit or
redistribute them.

Checks, before anything is written and on the files read back: every record of the variant (12 grid points of 3,000 epochs, refit =
the validation-best point, first maximum in grid order, for best_epoch + 1 epochs, no divergence in the selected run or the refit, data
file / md5 / split fingerprint / test-pair hash of the root's data.json); the rows are exactly the stage's test answers of the data file
(AnswerId order of pairs_test.npz; UserId, QuestionId, IsCorrect, DateAnswered equal the raw data file's, joined by AnswerId); the
logits read back equal refit.npz bit for bit and the probabilities the computed float64 values exactly; per-student accuracy, pooled
accuracy and AUC recomputed from each file (from logit, and from prob_correct >= 0.5) equal refit.json; for gt200 the per-student
accuracy is also the reported 0.7010 (diag/paired_final.json).

  python diag/export_test_predictions.py [--out-dir test_predictions] [--force] [--datasets gt200 All filtered]
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

E = "/users/onitsure/EEDI"
sys.path.insert(0, E)
from eedi import data as D  # noqa: E402
from eedi.metrics import evaluate  # noqa: E402
from run_eedi import GRID_ORDER, pairs_hash, point_key  # noqa: E402

MODEL, DESIGN, QQ, TEMPORAL = "lightgcn", "signed", "none", "loss-month"
DATASETS = (("gt200", "S1", "outputs"), ("All", "All", "outputs_split_id"), ("filtered", "filtered", "outputs_split_id"))
COLUMNS = ["AnswerId", "UserId", "QuestionId", "DateAnswered", "IsCorrect", "logit", "prob_correct"]
TOL = 1e-12

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=f"{E}/test_predictions")
ap.add_argument("--force", action="store_true", help="overwrite existing files in --out-dir")
ap.add_argument("--datasets", nargs="+", default=[n for n, _, _ in DATASETS], choices=[n for n, _, _ in DATASETS],
                help="default: all three (a test of the script may export fewer, into another --out-dir)")
A = ap.parse_args()
os.makedirs(A.out_dir, exist_ok=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_variant(root, setting, data_json):
    vdir = os.path.join(E, root, setting, MODEL, DESIGN, f"qq-{QQ}__t-{TEMPORAL}")
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
    rf = json.load(open(f"{vdir}/refit.json"))
    assert sorted(pts) == sorted(GRID_ORDER), (vdir, sorted(pts))
    given = setting in D.GIVEN_SETTINGS
    for k, r in list(pts.items()) + [("refit", rf)]:
        assert (r["setting"], r["model"], r["design"], r["qq"], r["temporal"]) == (setting, MODEL, DESIGN, QQ, TEMPORAL), (vdir, k)
        assert r["ok"] and r["hidden"] == 64 and r["seed"] == 0 and r["eval_every"] == 10, (vdir, k)
        assert r["split_fingerprint"] == data_json["split_fingerprint"] and r["test_pairs_hash"] == data_json["test_pairs_hash"], (vdir, k)
        assert r["data_md5"] == data_json["data_md5"] if given else r["data_md5"] == D.DATA_MD5, (vdir, k)
        if given:
            assert (r["data_path"], r["data_md5"]) == D.GIVEN_DATA[setting] and r["split"] == "given" and r["recency_clip"] is True, (vdir, k)
        else:
            assert r.get("min_answers", D.MIN_ANSWERS) == D.MIN_ANSWERS == data_json.get("min_answers", D.MIN_ANSWERS), (vdir, k)
        if k != "refit":
            assert r["stage"] == "trainonly" and r["epochs"] == 3000 and point_key(r["layers"], r["lr"], r["l2"]) == k, (vdir, k)
            vals = [c["val_acc_student"] for c in r["curve"]]
            assert r["curve"][int(np.nanargmax(vals))]["epoch"] == r["best_epoch"], (vdir, k)
    best = max(GRID_ORDER, key=lambda k: pts[k]["val"]["acc_student"])               # first maximum in grid order
    sel = pts[best]
    assert rf["stage"] == "refit" and rf["selected_from"] == best and rf["epochs"] == sel["best_epoch"] + 1, vdir
    assert (rf["layers"], rf["lr"], rf["l2"]) == (sel["layers"], sel["lr"], sel["l2"]) and rf["best_epoch"] == rf["epochs"] - 1, vdir
    assert rf["diverged_at_epoch"] is None and (sel["diverged_at_epoch"] is None or sel["best_epoch"] < sel["diverged_at_epoch"]), vdir
    diverged = {k: p["diverged_at_epoch"] for k, p in pts.items() if p["diverged_at_epoch"] is not None}
    return vdir, rf, sel, best, diverged


manifest = dict(written=datetime.datetime.now().isoformat(timespec="seconds"), script="diag/export_test_predictions.py",
                variant=dict(model=MODEL, design=DESIGN, question_init="random (ID table)", question_graph=QQ, recency=TEMPORAL), files={})
pfin = json.load(open(f"{E}/diag/paired_final.json"))["final"]
for name, setting, root in [x for x in DATASETS if x[0] in A.datasets]:
    out = os.path.join(A.out_dir, f"test_predictions_{name}.csv.gz")
    assert A.force or not os.path.exists(out), f"{out} exists (use --force)"
    data_json = json.load(open(os.path.join(E, root, setting, "data.json")))
    vdir, rf, sel, best, diverged = check_variant(root, setting, data_json)
    pairs = np.load(os.path.join(E, root, setting, "pairs_test.npz"))
    d = D.build_any(setting)
    s = D.stage(d, "refit")
    te = s["test"]
    assert d["split_fingerprint"] == data_json["split_fingerprint"] and pairs_hash(d, te) == data_json["test_pairs_hash"]
    assert np.array_equal(d["answer_id"][te], pairs["answer_id"]) and np.array_equal(d["user_ids"][d["u"][te]], pairs["user_id"])
    assert np.array_equal(d["question_ids"][d["q"][te]], pairs["question_id"]) and np.array_equal(d["y"][te], pairs["is_correct"])
    raw = (D.load_given(setting) if setting in D.GIVEN_SETTINGS else D.load_answers()).set_index("AnswerId")
    assert raw.index.is_unique
    rr = raw.loc[pairs["answer_id"]]
    assert np.array_equal(rr["UserId"].to_numpy(), pairs["user_id"]) and np.array_equal(rr["QuestionId"].to_numpy(), pairs["question_id"])
    assert np.array_equal(rr["IsCorrect"].to_numpy(), pairs["is_correct"])
    t_raw = rr["DateAnswered"].to_numpy("datetime64[ns]")
    assert np.array_equal(t_raw, d["t"][te])
    if setting in D.GIVEN_SETTINGS:
        assert (rr["Dataset"] == "test").all()
    logit = np.load(f"{vdir}/refit.npz")["test_logits"]
    assert logit.dtype == np.float32 and logit.shape == (len(te),) and np.isfinite(logit).all()
    prob = expit(logit.astype(np.float64))
    users, y = pairs["user_id"], pairs["is_correct"]
    m = evaluate(users, y, logit.astype(np.float64))
    assert all(abs(m[k] - rf["test"][k]) < TOL for k in ("acc_student", "acc_pooled", "auc")) and m["n_pairs"] == rf["test"]["n_pairs"]
    if name == "gt200":
        assert abs(m["acc_student"] - pfin["acc_student"]) < TOL and pfin["config"] == ["S1", MODEL, DESIGN, QQ, TEMPORAL]
    df = pd.DataFrame({"AnswerId": pairs["answer_id"], "UserId": users, "QuestionId": pairs["question_id"],
                       "DateAnswered": pd.DatetimeIndex(t_raw).strftime("%Y-%m-%d %H:%M:%S"), "IsCorrect": y,
                       "logit": np.char.mod("%.9g", logit.astype(np.float64)), "prob_correct": np.char.mod("%.17g", prob)})
    tmp = out + f".tmp{os.getpid()}.csv.gz"
    df.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0})
    # read back
    b = pd.read_csv(tmp, dtype={"AnswerId": np.int64, "UserId": np.int64, "QuestionId": np.int64, "DateAnswered": str, "IsCorrect": np.int64,
                                "logit": str, "prob_correct": str})
    assert list(b.columns) == COLUMNS and len(b) == len(te) and b["AnswerId"].is_unique
    assert np.array_equal(b["AnswerId"].to_numpy(), pairs["answer_id"]) and np.array_equal(b["UserId"].to_numpy(), users)
    assert np.array_equal(b["QuestionId"].to_numpy(), pairs["question_id"]) and np.array_equal(b["IsCorrect"].to_numpy(), y)
    assert np.array_equal(pd.to_datetime(b["DateAnswered"]).to_numpy("datetime64[ns]"), t_raw)
    lb = b["logit"].astype(np.float64).to_numpy().astype(np.float32)
    assert np.array_equal(lb.view(np.uint32), logit.view(np.uint32)), "logits do not round-trip"
    pb = b["prob_correct"].astype(np.float64).to_numpy()
    assert np.array_equal(pb.view(np.uint64), prob.view(np.uint64)) and ((pb > 0) & (pb < 1)).all(), "probabilities do not round-trip"
    assert np.array_equal(pb >= 0.5, lb >= 0), "prob_correct >= 0.5 differs from logit >= 0"
    m2 = evaluate(b["UserId"].to_numpy(), b["IsCorrect"].to_numpy(), lb.astype(np.float64))
    m3 = evaluate(b["UserId"].to_numpy(), b["IsCorrect"].to_numpy(), pb, threshold=0.5)
    for k in ("acc_student", "acc_pooled", "auc"):
        assert abs(m2[k] - rf["test"][k]) < TOL and abs(m3[k] - rf["test"][k]) < TOL, (name, k, m2[k], m3[k], rf["test"][k])
    os.replace(tmp, out)
    manifest["files"][name] = dict(
        file=os.path.basename(out), md5=md5(out), setting=setting, records=os.path.relpath(vdir, E), data_file=d.get("data_path", D.DATA_PATH),
        split="given (file's own train / val / test)" if setting in D.GIVEN_SETTINGS else "chronological per student, 80 / 10 / 10",
        n_rows=int(len(te)), n_students=int(m["n_students"]), selected_point=best, selected_val_acc_student=sel["val"]["acc_student"],
        refit_epochs=rf["epochs"], diverged_grid_points=diverged,
        test=dict(acc_student=m["acc_student"], acc_pooled=m["acc_pooled"], auc=m["auc"]),
        prob_correct_quantiles=[float(v) for v in np.quantile(prob, [0, 0.25, 0.5, 0.75, 1])], mean_prob_correct=float(prob.mean()),
        share_correct=float(y.mean()))
    print(f"{name:9s} {len(te):7d} rows, {m['n_students']} students, refit {best} x {rf['epochs']} epochs: test per-student "
          f"{m['acc_student']:.4f} pooled {m['acc_pooled']:.4f} auc {m['auc']:.4f} -> {out}", flush=True)

with open(os.path.join(A.out_dir, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)
F = manifest["files"]
readme = f"""# Test-set predictions: LightGCN + recency (Eedi)

Model: the "LightGCN + recency" row of the poster (slide 4, Table 2): LightGCN, signed student-question graph (a correct answer is a
+1 edge, a wrong answer a -1 edge), random (ID) initial question vectors, no question-question graph, recency weight
1 / (1 + months ago) on each training answer's loss, hidden size 64. Hyperparameters (K layers, learning rate, L2) and the stopping
epoch chosen on validation per-student accuracy only; the final model was retrained on train + validation for best_epoch + 1 epochs
(refit) and scored the test answers once. One seed (0).

| File | Dataset | Test answers | Students | Selected point | Refit epochs | Per-student acc. | Pooled acc. | AUC |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(f"| {v['file']} | {k} | {v['n_rows']:,} | {v['n_students']:,} | {v['selected_point']} | {v['refit_epochs']} | "
                f"{v['test']['acc_student']:.4f} | {v['test']['acc_pooled']:.4f} | {v['test']['auc']:.4f} |" for k, v in F.items()) + """

Datasets: gt200 = the students with more than 200 answers, each student's answers split by time 80 / 10 / 10 (the test answers are the
last 10 % of each student's history); All = all 4,918 students with the split given in Eedi_T34_All.ft; filtered = the 2,575 students
with 50 to 250 answers, with the split given in Eedi_T34_filtered.ft.

Columns (one row per test answer):
- AnswerId, UserId, QuestionId, DateAnswered, IsCorrect: as in the data file (IsCorrect 1 = answered correctly).
- logit: the model's score (dot product of the student's and the question's final vectors), float32 as saved by the run.
- prob_correct: the model's probability that the student answers this question correctly, 1 / (1 + exp(-logit)) (float64).
  The model predicts "correct" when prob_correct >= 0.5 (logit >= 0).

Per-student accuracy = the mean over students of the share of each student's test answers predicted correctly; recomputed from each
file, it equals the run's record (checked by diag/export_test_predictions.py, which wrote these files; see manifest.json for md5s and
the record folders).

Do not commit or redistribute these files: they contain Eedi ids and answer labels.
"""
open(os.path.join(A.out_dir, "README.md"), "w").write(readme)
print("EXPORT_OK")

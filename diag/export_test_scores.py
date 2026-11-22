"""Export the final (refit) model score of every test answer for six S1 LightGCN signed variants (the recommended setting and its
question-graph x temporal neighbours, EXPERIMENTS.md) as one CSV per variant, zipped with a README and a manifest:
outputs/test_scores/test_scores_S1_lightgcn_signed.zip. Reads outputs/ and the data file; changes nothing else.

Each CSV: one row per test answer of the 2,854 evaluated students (> 200 answers), in the order of outputs/S1/pairs_test.npz, columns
AnswerId, UserId, QuestionId, DateAnswered, IsCorrect, logit. logit = the refit model's score z_u . z_q exactly as saved (float32,
written with 9 significant digits, which round-trips float32 exactly). P(correct) = 1 / (1 + exp(-logit)); predicted "correct" <=>
logit >= 0. Checks (on the files read back from the zip): rows are exactly the test answers of the data file, the logits equal refit.npz
bit for bit, and per-student accuracy, pooled accuracy and AUC recomputed from each file equal refit.json."""
import argparse
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import data as D  # noqa: E402
from eedi.metrics import evaluate  # noqa: E402

E = "/users/onitsure/EEDI"
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["lightgcn", "hiter"], default="lightgcn")      # hiter: the WSDM model, results in outputs_hiter/
ap.add_argument("--out-dir", default=None, help="default: <results root>/test_scores")
A = ap.parse_args()
MODEL = A.model
ROOT = "outputs" if MODEL == "lightgcn" else "outputs_hiter"
OUT = A.out_dir or f"{E}/{ROOT}/test_scores"
FOLDER = f"test_scores_S1_{MODEL}_signed"
MODEL_TEXT = {"lightgcn": "LightGCN",
              "hiter": "HiTER (the WSDM paper's model: LightGCN propagation in hyperbolic Lorentz (LKGR) geometry with a trainable curvature)"}[MODEL]
LOGIT_TEXT = {"lightgcn": "exactly as the model produced it (float32)",
              "hiter": "in the tangent space at the origin, log_o(z_u) . log_o(z_q); computed in float64, saved as float32"}[MODEL]
VARIANTS = [  # (file name, question graph, temporal, description)
    ("recommended_noqq_recency-month", "none", "loss-month", "RECOMMENDED: no question graph, recency loss weighting (months)"),
    ("noqq_no-recency", "none", "none", "no question graph, no recency weighting"),
    ("leaf-qq_recency-month", "leaf", "loss-month", "leaf question graph, recency loss weighting (months)"),
    ("jaccard-qq_recency-month", "jaccard", "loss-month", "jaccard question graph, recency loss weighting (months)"),
    ("leaf-qq_no-recency", "leaf", "none", "leaf question graph, no recency weighting"),
    ("jaccard-qq_no-recency", "jaccard", "none", "jaccard question graph, no recency weighting"),
]

d = D.build("S1")
s = D.stage(d, "refit")
pairs = np.load(f"{E}/outputs/S1/pairs_test.npz")
assert np.array_equal(pairs["answer_id"], d["answer_id"][s["test"]])
assert np.array_equal(pairs["user_id"], d["user_ids"][d["u"][s["test"]]])
assert np.array_equal(pairs["question_id"], d["question_ids"][d["q"][s["test"]]])
assert np.array_equal(pairs["is_correct"], d["y"][s["test"]])
base = pd.DataFrame({"AnswerId": pairs["answer_id"], "UserId": pairs["user_id"], "QuestionId": pairs["question_id"],
                     "DateAnswered": pd.DatetimeIndex(d["t"][s["test"]]).strftime("%Y-%m-%d %H:%M"), "IsCorrect": pairs["is_correct"]})
test_hash = json.load(open(f"{E}/outputs/S1/data.json"))["test_pairs_hash"]

files, manifest, table = {}, dict(rows_per_file=len(base), students=int(base.UserId.nunique()), questions=int(base.QuestionId.nunique()),
                                  files={}), []
for name, qq, tmp, desc in VARIANTS:
    vdir = f"{E}/{ROOT}/S1/{MODEL}/signed/qq-{qq}__t-{tmp}"
    rec = json.load(open(f"{vdir}/refit.json"))
    logit = np.load(f"{vdir}/refit.npz")["test_logits"]
    assert logit.dtype == np.float32 and len(logit) == len(base) and rec["test_pairs_hash"] == test_hash
    df = base.copy()
    df["logit"] = logit
    files[f"{name}.csv"] = df.to_csv(index=False, float_format="%.9g")
    m = rec["test"]
    manifest["files"][f"{name}.csv"] = dict(description=desc, setting="S1", model=MODEL, design="signed", question_graph=qq,
                                            temporal=tmp, grid_point=rec["selected_from"], refit_epochs=rec["epochs"],
                                            source=os.path.relpath(f"{vdir}/refit.npz", E), refit_test=m)
    table.append(f"  {name + '.csv':36s} {desc:64s} {m['acc_student']:.4f}       {m['acc_pooled']:.4f}  {m['auc']:.4f}")

readme = f"""Eedi T34 right/wrong prediction: final model scores on the test answers
==========================================================================

One CSV per model setting. All settings: S1 students (the 2,854 students with more than 200 answers), {MODEL_TEXT}, signed answer edges
(correct = +1, wrong = -1), refit model (retrained on train + validation answers with the hyperparameters and epoch count chosen on
validation). Each file has {len(base):,} rows, one per test answer (the last ~10% of each student's answers in time), same rows in the same
order in every file.

Columns
  AnswerId, UserId, QuestionId   ids from the Eedi T34 file
  DateAnswered                   time of the answer (minute resolution)
  IsCorrect                      1 = the student answered correctly, 0 = wrong
  logit                          the model's score for this student-question pair (dot product of the two final embeddings),
                                 {LOGIT_TEXT}

Using the score
  P(correct) = 1 / (1 + exp(-logit))       (sigmoid; the logit is kept because the probability can always be computed from it exactly)
  predicted correct  <=>  logit >= 0  <=>  P(correct) >= 0.5     (the rule behind all reported accuracies)

Files and their test results (per-student accuracy = mean over students of the share of their test answers predicted correctly)
  {'file':36s} {'setting':64s} per-student  pooled  AUC
{chr(10).join(table)}

manifest.json has, per file, the chosen hyperparameters (layers, learning rate, L2), the refit epoch count and the metrics.
Generated by diag/export_test_scores.py in the EEDI repository; the scores come from {ROOT}/S1/{MODEL}/signed/*/refit.npz.
"""
files["README.txt"] = readme
files["manifest.json"] = json.dumps(manifest, indent=1)

os.makedirs(OUT, exist_ok=True)
zpath = f"{OUT}/{FOLDER}.zip"
tmpz = f"{zpath}.tmp{os.getpid()}"
with zipfile.ZipFile(tmpz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for fn, content in files.items():
        z.writestr(f"{FOLDER}/{fn}", content)
os.replace(tmpz, zpath)

# verify from the zip
with zipfile.ZipFile(zpath) as z:
    assert z.testzip() is None
    names = sorted(z.namelist())
    assert names == sorted(f"{FOLDER}/{fn}" for fn in files), names
    for name, qq, tmp, _ in VARIANTS:
        back = pd.read_csv(io.BytesIO(z.read(f"{FOLDER}/{name}.csv")))
        assert list(back.columns) == ["AnswerId", "UserId", "QuestionId", "DateAnswered", "IsCorrect", "logit"]
        assert len(back) == 115013 and back.AnswerId.is_unique and back.UserId.nunique() == 2854
        for col in ("AnswerId", "UserId", "QuestionId", "IsCorrect", "DateAnswered"):
            assert np.array_equal(back[col].to_numpy(), base[col].to_numpy()), (name, col)
        lg = back["logit"].to_numpy(np.float32)
        assert np.array_equal(lg, np.load(f"{E}/{ROOT}/S1/{MODEL}/signed/qq-{qq}__t-{tmp}/refit.npz")["test_logits"]), name
        m = evaluate(back.UserId.to_numpy(), back.IsCorrect.to_numpy(), lg.astype(np.float64))
        ref = manifest["files"][f"{name}.csv"]["refit_test"]
        assert all(abs(m[k] - ref[k]) < 1e-12 for k in ("acc_student", "acc_pooled", "auc")), (name, m, ref)
        print(f"{name + '.csv':36s} rows {len(back)}  per-student {m['acc_student']:.4f}  pooled {m['acc_pooled']:.4f}  auc {m['auc']:.4f}  (= refit.json, logits bit-identical)")
    print("\n".join(f"  {i.filename:70s} {i.file_size / 1e6:6.2f} MB -> {i.compress_size / 1e6:5.2f} MB" for i in z.infolist()))
print(f"wrote {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")

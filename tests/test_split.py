"""Tests of the given-split datasets (data.GIVEN_SETTINGS: All = data/Eedi_T34_All.ft, filtered = data/Eedi_T34_filtered.ft, with their own
train / val / test split; data.build_given, clipped temporal weights; run_eedi.py --setting All / filtered, prepare --given-split), on
the real data, CPU. Run: EEDI_THREADS=16 python tests/test_split.py [data train e2e regress]

data     The built data recomputed independently from the raw files with pandas: answers in file order (ids, labels, times), parts =
         the Dataset column, every student evaluated, the question tags = Eedi_model_df_T34.ft's SubjectId per question, every answer
         = the Eedi_model_df_T34.ft row with its AnswerId, filtered = All restricted to its students (same answers, same parts), the
         reference times (first validation answer, else the first test answer; first test answer), the stages (sets of answers per
         stage, no leakage; check_stage catches a planted leak), tests/test_data.py's stage test, the clipped temporal weights
         (synthetic cases, and on every stage recomputed with integer nanoseconds / calendar months, exactly), the weights in the
         stage tensors of both stages for loss / edge x week / month (answers later than their reference: weight exactly 1), the
         question graph (text-jaccard = the 1,642 pairs of S1's at threshold 50, the same 948 questions), the baselines recomputed with pandas.
train    First-epoch loss recomputed with the clipped loss weights for lightgcn-tproj (float32) and hiter-tproj (float64) on both
         datasets; determinism; test / validation labels cannot reach the test predictions; recorded = saved metrics; refit length;
         tests/test_train.py's loss formula, determinism and label independence (both stages) and refit length on filtered.
e2e      run_eedi in a temporary root: prepare --given-split (data.json, pair files = the raw test / validation rows), baselines of All
         and filtered, one grid point + refit of lightgcn-tproj and hiter-tproj on each dataset (text-jaccard; edge-month / loss-month);
         records carry the dataset's file and md5, split given, recency clip, all students; check_records CHECK_OK. Guards: --min-answers
         with a given-split dataset, a root of the other kind, a record with another md5 (check_records), run_all.sbatch's defaults.
regress  The S1 / S2 code paths are unchanged: data.build / stage / temporal weights / stage tensors equal those of the backed-up
         data.py (EEDI_backups/split_20261127_203801) at thresholds 200 and 50; check_records.py and tables.py give the same output as
         the backed-up versions on outputs_t50 and outputs_hiter_text; provenance of S1 has the old keys and values.
"""
import ast
import copy
import glob
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

E = "/users/onitsure/EEDI"
BACKUP = "/users/onitsure/EEDI_backups/split_20261127_203801"
PY = sys.executable
sys.path.insert(0, E)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402
from eedi import text as TX  # noqa: E402
from eedi import train as T  # noqa: E402
from eedi.graph import Graph  # noqa: E402
from eedi.metrics import evaluate  # noqa: E402
from eedi.models import make_model, pair_logits  # noqa: E402
from run_eedi import pairs_hash, provenance  # noqa: E402

DEV = torch.device("cpu")
N_USERS = {"All": 4918, "filtered": 2575}
N_ANSWERS = {"All": 1382727, "filtered": 349196}
N_NO_VAL = 493
NS = 1_000_000_000


def raises(fn, text=""):
    try:
        fn()
    except (AssertionError, ValueError, KeyError) as e:
        assert text in str(e), (text, str(e))
        return True
    return False


def raw(setting):
    path, md5 = D.GIVEN_DATA[setting]
    assert D.file_md5(path) == md5
    return pd.read_feather(path)


# data ----------------------------------------------------------------------------------------------------------------------------------
def test_data_vs_raw(model_df):
    q_subj = model_df.groupby("QuestionId").SubjectId.first()
    out = {}
    for setting in D.GIVEN_SETTINGS:
        r = raw(setting)
        d = D.build_given(setting, "none")
        assert len(r) == N_ANSWERS[setting] and d["n_users"] == N_USERS[setting] == r.UserId.nunique() and d["n_questions"] == 948
        # answers in file order
        assert np.array_equal(d["answer_id"], r.AnswerId.to_numpy()) and np.array_equal(d["y"], r.IsCorrect.to_numpy())
        assert np.array_equal(d["t"], r.DateAnswered.to_numpy("datetime64[ns]"))
        assert np.array_equal(d["user_ids"][d["u"]], r.UserId.to_numpy()) and np.array_equal(d["question_ids"][d["q"]], r.QuestionId.to_numpy())
        assert np.array_equal(d["user_ids"], np.sort(r.UserId.unique())) and np.array_equal(d["question_ids"], np.sort(r.QuestionId.unique()))
        # parts = Dataset column; every student evaluated, has train and test answers
        exp_part = r.Dataset.map({"train": 0, "val": 1, "test": 2}).to_numpy()
        assert np.array_equal(d["part"], exp_part) and not (d["part"] == D.OTHER).any()
        assert d["is_eval_user"].all() and d["n_evaluated"] == d["n_users"] and d["min_answers"] is None
        assert d["split"] == "given" and d["recency_clip"] is True and (d["data_path"], d["data_md5"]) == D.GIVEN_DATA[setting]
        sets = r.groupby("UserId").Dataset.agg(frozenset)
        assert (sets == frozenset({"train", "val", "test"})).sum() == N_USERS[setting] - N_NO_VAL
        assert (sets == frozenset({"train", "test"})).sum() == N_NO_VAL == d["n_students_without_val"]
        # every answer = the Eedi_model_df_T34.ft row with its AnswerId
        j = r.merge(model_df, on="AnswerId", how="left", suffixes=("", "_m"))
        assert j.UserId_m.notna().all() and all((j[c] == j[f"{c}_m"]).all() for c in ("UserId", "QuestionId", "IsCorrect", "DateAnswered"))
        # question tags: Eedi_model_df_T34.ft's SubjectId
        assert d["paths"] == [ast.literal_eval(q_subj.loc[q]) for q in d["question_ids"]]
        # reference times
        first = r.groupby(["UserId", "Dataset"]).DateAnswered.min().unstack()
        exp_test = first.loc[d["user_ids"], "test"].to_numpy("datetime64[ns]")
        exp_val = first.loc[d["user_ids"], "val"].fillna(first.loc[d["user_ids"], "test"]).to_numpy("datetime64[ns]")
        assert np.array_equal(d["t_test_ref"], exp_test) and np.array_equal(d["t_val_ref"], exp_val)
        assert not np.isnat(d["t_val_ref"]).any() and not np.isnat(d["t_test_ref"]).any()
        # deterministic
        d2 = D.build_given(setting, "none")
        assert d2["split_fingerprint"] == d["split_fingerprint"] and all(np.array_equal(d[k], d2[k]) for k in ("u", "q", "y", "t", "part"))
        out[setting] = (r, d)
        print(f"  ok {setting}: {len(r)} answers = the file (order, ids, labels, times), parts = Dataset, {d['n_users']} students all "
              f"evaluated ({N_NO_VAL} without validation answers), answers = Eedi_model_df_T34.ft rows, tags = its SubjectId, reference times")
    ra, rf = out["All"][0], out["filtered"][0]
    sub = ra[ra.UserId.isin(rf.UserId.unique())].sort_values("AnswerId").reset_index(drop=True)
    assert sub.equals(rf.sort_values("AnswerId").reset_index(drop=True)), "filtered != All restricted to its students"
    print("  ok filtered = All restricted to the filtered students (same answers, same parts)")
    return {k: v[1] for k, v in out.items()}


def test_stages_given(d):
    import test_data as TD
    TD.test_stages(d)                                                        # tests/test_data.py's stage test
    part, aid = d["part"], d["answer_id"]
    tr, rf = D.stage(d, "trainonly"), D.stage(d, "refit")
    assert np.array_equal(tr["train"], np.flatnonzero(part == D.TRAIN)) and np.array_equal(tr["val"], np.flatnonzero(part == D.VAL))
    assert np.array_equal(tr["val_graph"], tr["train"]) and np.array_equal(tr["test_graph"], np.flatnonzero(part != D.TEST))
    assert np.array_equal(rf["train"], np.flatnonzero(part != D.TEST)) and np.array_equal(rf["test_graph"], rf["train"]) and rf["val"] is None
    assert np.array_equal(tr["test"], np.flatnonzero(part == D.TEST)) and np.array_equal(rf["test"], tr["test"])
    assert np.array_equal(tr["train_ref"], d["t_val_ref"][d["u"][tr["train"]]]) and np.array_equal(tr["val_graph_ref"], tr["train_ref"])
    assert np.array_equal(tr["test_graph_ref"], d["t_test_ref"][d["u"][tr["test_graph"]]])
    assert np.array_equal(rf["train_ref"], d["t_test_ref"][d["u"][rf["train"]]]) and np.array_equal(rf["test_graph_ref"], rf["train_ref"])
    assert not set(aid[tr["test"]]) & set(aid[tr["train"]]) and not set(aid[tr["val"]]) & set(aid[tr["train"]])
    # check_stage catches a planted leak (a test answer in the graph / loss, a validation answer in the training answers)
    for key, extra in (("train", tr["test"][:1]), ("test_graph", tr["test"][:1]), ("train", tr["val"][:1])):
        s = dict(tr)
        s[key] = np.r_[s[key], extra]
        s[f"{key}_ref"] = np.r_[s[f"{key}_ref"], d["t_val_ref"][d["u"][extra]]]
        if key == "train":
            s["val_graph"], s["val_graph_ref"] = s["train"], s["train_ref"]
        assert raises(lambda: D.check_stage(d, s), "LEAKAGE"), key
    later = {f"{s['name']} {k}": int((d["t"][s[k]] > s[f"{k}_ref"]).sum()) for s in (tr, rf) for k in ("train", "test_graph")}
    print(f"  ok {d['setting']} stages: answer sets, reference times, no leakage (planted leaks caught); tests/test_data.py stages; "
          f"answers later than their reference time {later}")


def exp_weights(ref, t, unit):
    """Clipped temporal weights recomputed independently: integer nanoseconds (weeks, floor division) / calendar months."""
    ref, t = np.asarray(ref, "datetime64[ns]"), np.asarray(t, "datetime64[ns]")
    if unit == "week":
        delta = (ref.astype(np.int64) - t.astype(np.int64)) // (7 * 86400 * NS)        # floor for negative differences too
    else:
        r, a = pd.Series(ref), pd.Series(t)
        delta = ((r.dt.year * 12 + r.dt.month) - (a.dt.year * 12 + a.dt.month)).to_numpy()
    return 1.0 / (1.0 + np.maximum(delta, 0))


def test_clipped_weights_unit():
    ref = np.array(["2020-01-15T10:00"] * 9, dtype="datetime64[ns]")
    a = np.array(["2020-01-15T09:59", "2020-01-08T10:00", "2020-01-08T10:01", "2019-12-31T23:00", "2019-11-30T10:00",
                  "2020-01-15T10:01", "2020-01-23T10:00", "2020-02-01T00:00", "2020-04-30T10:00"], dtype="datetime64[ns]")
    # earlier: weeks 0, 1, 0, 2, 6; months 0, 0, 0, 1, 2 (tests/test_data.py); later (1 min, 8 days, Feb, Apr): delta 0
    assert D.week_delta(ref, a, clip=True).tolist() == [0, 1, 0, 2, 6, 0, 0, 0, 0]
    assert D.month_delta(ref, a, clip=True).tolist() == [0, 0, 0, 1, 2, 0, 0, 0, 0]
    assert np.array_equal(D.temporal_weights(ref, a, "week", clip=True), 1 / (1 + np.array([0, 1, 0, 2, 6, 0, 0, 0, 0])))
    assert np.array_equal(D.temporal_weights(ref, a, "month", clip=True), 1 / (1 + np.array([0, 0, 0, 1, 2, 0, 0, 0, 0])))
    for unit in ("week", "month"):
        assert raises(lambda: D.temporal_weights(ref, a, unit), "later than its reference")           # unclipped: refuses
        assert np.array_equal(D.temporal_weights(ref[:5], a[:5], unit, clip=True), D.temporal_weights(ref[:5], a[:5], unit))
        assert np.array_equal(D.temporal_weights(ref, a, unit, clip=True), exp_weights(ref, a, unit))
    ref2 = ref.copy()
    ref2[[1, 6]] = np.datetime64("NaT", "ns")
    w = D.temporal_weights(ref2, a, "week", clip=True)
    assert w[1] == 1 and w[6] == 1 and np.isclose(w[3], 1 / 3)
    print("  ok clipped temporal weights (synthetic: earlier answers as before, later answers delta 0, NaT weight 1; unclipped refuses)")


def test_weights_given(d):
    tr, rf = D.stage(d, "trainonly"), D.stage(d, "refit")
    for s in (tr, rf):
        for k in ("train", "test_graph"):
            for unit in ("week", "month"):
                exp = exp_weights(s[f"{k}_ref"], d["t"][s[k]], unit)
                assert np.array_equal(D.temporal_weights(s[f"{k}_ref"], d["t"][s[k]], unit, clip=True), exp), (s["name"], k, unit)
    n_later = 0
    for s in (tr, rf):
        for temporal in ("loss", "edge"):
            for unit in ("week", "month"):
                st = T.StageTensors(d, s, "signed", temporal, unit, DEV)
                w_tr = torch.from_numpy(exp_weights(s["train_ref"], d["t"][s["train"]], unit)).float()
                w_te = torch.from_numpy(exp_weights(s["test_graph_ref"], d["t"][s["test_graph"]], unit)).float()
                later = torch.from_numpy(d["t"][s["train"]] > s["train_ref"])
                if temporal == "loss":
                    assert torch.equal(st.loss_w, w_tr) and st.tr_edge_w is None
                    assert st.test_graph.a is None or bool((st.test_graph.a == 1).all())
                    assert bool((st.loss_w[later] == 1).all())
                else:
                    assert torch.equal(st.tr_edge_w, w_tr) and st.loss_w is None
                    assert torch.equal(st.test_graph.a[:len(s["test_graph"])], w_te)
                    assert torch.equal(st.test_graph.a[len(s["test_graph"]):2 * len(s["test_graph"])], w_te)   # both directions
                    if s["val"] is not None:
                        assert torch.equal(st.val_graph.a[:len(s["train"])], w_tr)
                    assert bool((st.tr_edge_w[later] == 1).all())
                n_later = max(n_later, int(later.sum()))
    assert n_later > 0
    print(f"  ok {d['setting']} clipped weights on every stage (= integer-ns weeks / calendar months, exactly) and in the stage tensors "
          f"(loss / edge x week / month, both stages; answers later than their reference: weight 1, up to {n_later} per stage)")


def test_qq_given():
    d1 = D.build("S1", "text-jaccard", min_answers=50)                    # the 948 questions (threshold 200: 919)
    for setting in D.GIVEN_SETTINGS:
        d = D.build_given(setting, "text-jaccard")
        assert np.array_equal(d["question_ids"], d1["question_ids"]) and d["paths"] == d1["paths"]
        assert np.array_equal(d["qq_src"], d1["qq_src"]) and np.array_equal(d["qq_dst"], d1["qq_dst"]) and d["qq_info"] == d1["qq_info"]
        assert d["qq_info"]["n_pairs"] == 1642 and d["qq_info"]["text_pairs"] == 4489 and d["qq_info"]["jaccard_pairs"] == 11670
        n = D.build_given(setting, "none")
        assert len(n["qq_src"]) == 0 and n["qq_info"] == {}
    print("  ok question graph: text-jaccard of both datasets = S1's at threshold 50 (1,642 pairs of text 4,489 AND jaccard 11,670; "
          "same 948 questions)")


def frame(d, idx):
    return pd.DataFrame(dict(user=d["user_ids"][d["u"][idx]], question=d["question_ids"][d["q"][idx]], y=d["y"][idx]))


def per_student(f, pred):
    return float(f.assign(hit=(pred.astype(int) == f.y).astype(float)).groupby("user").hit.mean().mean())


def test_baselines_given(d):
    for stage_name in ("trainonly", "refit"):
        s = D.stage(d, stage_name)
        tr, te = frame(d, s["train"]), frame(d, s["test"])
        got = {k: B._eval(d, s["test"], B.scores(d, k, s["train"], s["test"]))["acc_student"] for k in ("always_correct", "student_rate", "question_rate")}
        srate = tr.groupby("user").y.mean()
        qrate = tr.groupby("question").y.mean()
        exp = dict(always_correct=float(te.groupby("user").y.mean().mean()),
                   student_rate=per_student(te, (te.user.map(srate) >= 0.5).to_numpy()),
                   question_rate=per_student(te, (te.question.map(qrate).fillna(tr.y.mean()) >= 0.5).to_numpy()))
        assert all(np.isclose(got[k], exp[k]) for k in exp), (got, exp)
        assert te.user.nunique() == d["n_users"]
    s = D.stage(d, "trainonly")
    clf = B.fit_irt(d, s["train"], 1.0)
    coef = clf.coef_.ravel()
    manual = clf.intercept_[0] + coef[d["u"][s["test"]]] + coef[d["n_users"] + d["q"][s["test"]]]
    assert np.allclose(B.scores(d, "irt", s["train"], s["test"], 1.0), manual) and clf.n_iter_.max() < 5000
    print(f"  ok {d['setting']} baselines recomputed with pandas (both stages, all {d['n_users']} students tested); IRT logit")


# train ---------------------------------------------------------------------------------------------------------------------------------
def short(st, model, q_feat, epochs=6, eval_every=3, **kw):
    return T.run(st, model, 2, 1e-2, 1e-4, epochs=epochs, eval_every=eval_every, q_feat=q_feat, **kw)


def test_training_given(ds):
    for setting, model, temporal, unit in (("All", "hiter-tproj", "edge", "month"), ("All", "lightgcn-tproj", "loss", "month"),
                                           ("filtered", "hiter-tproj", "loss", "month"), ("filtered", "lightgcn-tproj", "edge", "month"),
                                           ("filtered", "hiter-tproj", "none", None), ("filtered", "lightgcn-tproj", "loss", "week")):
        d = ds[setting]
        s = D.stage(d, "trainonly")
        st = T.StageTensors(d, s, "signed", temporal, unit, DEV)
        q_feat = torch.from_numpy(TX.load_embeddings(d["question_ids"]))
        assert st.qq_src is not None and st.qq_src.numel() == 1642
        r = short(st, model, q_feat, epochs=1, eval_every=1)
        torch.manual_seed(0)
        m = make_model(model, st.nu, st.nq, 64, 2, q_feat=q_feat)
        gen = torch.Generator().manual_seed(0)
        sup = torch.rand(st.tr_u.numel(), generator=gen) < 0.5
        keep = ~sup
        g = Graph(st.nu, st.nq, st.tr_u[keep], st.tr_q[keep], st.tr_sign[keep], None if st.tr_edge_w is None else st.tr_edge_w[keep],
                  st.qq_src, st.qq_dst)
        z = m(g)
        uu, qq, yy = st.tr_u[sup], st.tr_q[sup], st.tr_y[sup].double()
        lg = pair_logits(z, st.nu, uu, qq).double()
        bce = yy * F.softplus(-lg) + (1 - yy) * F.softplus(lg)
        if temporal == "loss":
            wt = torch.from_numpy(exp_weights(s["train_ref"], d["t"][s["train"]], unit)).float()[sup].double()
        else:
            wt = torch.ones_like(bce)
        e0 = m.ego().double()
        if model == "hiter-tproj":
            assert torch.equal(e0, torch.cat([m.user, q_feat.double() @ m.proj.weight.t()]))
        expected = (wt * bce).mean() + 1e-4 * ((e0[uu] ** 2).sum() + (e0[st.nu + qq] ** 2).sum()) / len(uu)
        tol = 1e-9 if model == "hiter-tproj" else 1e-5
        assert abs(r["curve"][0]["loss"] - expected.item()) < tol, (setting, model, temporal, r["curve"][0]["loss"], expected.item())
        r1, r2 = short(st, model, q_feat), short(st, model, q_feat)
        assert np.array_equal(r1["test_logits"], r2["test_logits"]) and r1["curve"] == r2["curve"], "not deterministic"
        assert r1["test_logits"].dtype == np.float32 and np.isfinite(r1["test_logits"]).all()
        mm = evaluate(d["user_ids"][d["u"][s["test"]]], d["y"][s["test"]], r1["test_logits"].astype(np.float64))
        assert all(mm[k] == r1["test"][k] for k in ("acc_student", "acc_pooled", "auc")) and mm["n_students"] == d["n_users"]
        assert r1["val"]["n_students"] == d["n_users"] - N_NO_VAL
        rng = np.random.default_rng(0)
        d_perm = copy.copy(d)
        yp = d["y"].copy()
        yp[s["test"]] = rng.permutation(yp[s["test"]])
        d_perm["y"] = yp
        r3 = short(T.StageTensors(d_perm, s, "signed", temporal, unit, DEV), model, q_feat)
        assert np.array_equal(r1["test_logits"], r3["test_logits"]) and r1["curve"] == r3["curve"], "test labels reach the test predictions"
        d_v = copy.copy(d)
        yv = d["y"].copy()
        yv[s["val"]] = rng.permutation(yv[s["val"]])
        d_v["y"] = yv
        r4 = short(T.StageTensors(d_v, s, "signed", temporal, unit, DEV), model, q_feat)
        assert [c["loss"] for c in r4["curve"]] == [c["loss"] for c in r1["curve"]], "validation labels change training"
        print(f"  ok {setting} {model} t-{temporal}-{unit}: first-epoch loss (clipped weights), determinism, test / validation label "
              f"independence, recorded = saved metrics ({mm['n_students']} test students, {r1['val']['n_students']} validation)")
    d = ds["filtered"]
    st = T.StageTensors(d, D.stage(d, "refit"), "signed", "edge", "month", DEV)
    for model in ("hiter-tproj", "lightgcn-tproj"):
        r = short(st, model, torch.from_numpy(TX.load_embeddings(d["question_ids"])), epochs=4, use_last_epoch=True)
        assert r["best_epoch"] == 3 and r["curve"] == [] and r["val"] is None and r["test"]["n_students"] == d["n_users"]
    print("  ok refit of both models (last of the epochs, all students tested)")


def test_reuse_train(ds):
    import test_train as TT
    d = D.build_given("filtered", "leaf")
    TT.test_loss_formula(d, D.stage(d, "trainonly"))
    TT.test_determinism_and_label_independence(d, "trainonly")
    TT.test_determinism_and_label_independence(d, "refit")
    TT.test_refit_length(d)
    print("  ok tests/test_train.py loss formula, determinism, label independence (both stages), refit length on filtered")


# e2e -----------------------------------------------------------------------------------------------------------------------------------
def run(args, ok=True):
    out = subprocess.run([PY, f"{E}/run_eedi.py", *args], capture_output=True, text=True, cwd=E)
    if ok:
        assert out.returncode == 0, " ".join(args) + "\n" + out.stdout[-2000:] + out.stderr[-3000:]
    return out


def test_end_to_end(ds):
    root = tempfile.mkdtemp(prefix="eedi_split_e2e_")
    run(["prepare", "--given-split", "--out-root", root])
    assert sorted(os.listdir(root)) == sorted(D.GIVEN_SETTINGS)
    for setting in D.GIVEN_SETTINGS:
        d = ds[setting]
        dj = json.load(open(f"{root}/{setting}/data.json"))
        assert dj["split"] == "given" and (dj["data_path"], dj["data_md5"]) == D.GIVEN_DATA[setting] and dj["min_answers"] is None
        assert dj["n_evaluated"] == dj["n_users"] == N_USERS[setting] and dj["n_students_without_val"] == N_NO_VAL
        assert dj["split_fingerprint"] == d["split_fingerprint"] and dj["n_answers"] == N_ANSWERS[setting]
        assert dj["answers_by_part"] == {"train": int((d["part"] == 0).sum()), "val": int((d["part"] == 1).sum()),
                                         "test": int((d["part"] == 2).sum()), "other": 0}
        r = raw(setting)
        for name in ("val", "test"):
            z = np.load(f"{root}/{setting}/pairs_{name}.npz")
            rr = r[r.Dataset == name]
            assert np.array_equal(z["answer_id"], rr.AnswerId.to_numpy()) and np.array_equal(z["user_id"], rr.UserId.to_numpy())
            assert np.array_equal(z["question_id"], rr.QuestionId.to_numpy()) and np.array_equal(z["is_correct"], rr.IsCorrect.to_numpy())
            assert dj[f"{name}_pairs_hash"] == pairs_hash(d, np.flatnonzero(d["part"] == (1 if name == "val" else 2)))
        assert dj["answers_later_than_reference"]["trainonly_train"] > 0
        run(["baselines", "--setting", setting, "--out-root", root])
        bl = json.load(open(f"{root}/{setting}/baselines.json"))
        assert bl["split"] == "given" and bl["data_md5"] == D.GIVEN_DATA[setting][1]
        assert bl["baselines"]["irt"]["refit"]["test"]["n_students"] == N_USERS[setting]
    cases = (("All", "hiter-tproj", "edge-month"), ("All", "lightgcn-tproj", "loss-month"), ("filtered", "hiter-tproj", "loss-month"),
             ("filtered", "lightgcn-tproj", "none"))
    for setting, model, temporal in cases:
        run(["variant", "--setting", setting, "--model", model, "--design", "signed", "--qq", "text-jaccard", "--temporal", temporal,
             "--layers", "1", "--lrs", "0.001", "--l2s", "0.0001", "--epochs", "12", "--threads", os.environ.get("EEDI_THREADS", "8"),
             "--out-root", root])
        vdir = f"{root}/{setting}/{model}/signed/qq-text-jaccard__t-{temporal}"
        pt = json.load(open(f"{vdir}/trainonly/K1_lr0.001_l20.0001.json"))
        rf = json.load(open(f"{vdir}/refit.json"))
        for rec in (pt, rf):
            assert rec["setting"] == setting and rec["split"] == "given" and rec["recency_clip"] is True and rec["min_answers"] is None
            assert (rec["data_path"], rec["data_md5"]) == D.GIVEN_DATA[setting] and rec["split_fingerprint"] == ds[setting]["split_fingerprint"]
            assert rec["n_evaluated"] == rec["n_users"] == N_USERS[setting] and rec["test"]["n_students"] == N_USERS[setting]
            assert rec["n_students_without_val"] == N_NO_VAL and rec["qq_info"]["n_pairs"] == 1642
            assert rec["text_features"]["emb_md5"] == TX.file_md5(TX.EMB_PATH)
        assert pt["val"]["n_students"] == N_USERS[setting] - N_NO_VAL and rf["epochs"] == pt["best_epoch"] + 1
    chk = subprocess.run([PY, "-I", f"{E}/check_records.py", root], capture_output=True, text=True, cwd=E)
    assert chk.returncode == 0 and chk.stdout.strip().endswith("CHECK_OK") and "4 variants, 8 records" in chk.stdout, chk.stdout + chk.stderr
    print(f"  ok run_eedi end to end: prepare --given-split (pair files = the raw rows), baselines, {len(cases)} variants (grid point + "
          f"refit), records of the given files; check_records: CHECK_OK")
    # guards
    v = ["variant", "--setting", "All", "--model", "lightgcn-tproj", "--design", "signed", "--qq", "text-jaccard", "--layers", "1",
         "--lrs", "0.001", "--l2s", "0.0001", "--epochs", "2", "--no-refit"]
    o = run(v + ["--min-answers", "50", "--out-root", root], ok=False)
    assert o.returncode != 0 and "does not apply to the given-split" in o.stderr
    o = run(["baselines", "--setting", "filtered", "--min-answers", "50", "--out-root", root], ok=False)
    assert o.returncode != 0 and "does not apply to the given-split" in o.stderr
    o = run(["prepare", "--given-split", "--min-answers", "50", "--out-root", f"{root}/x"], ok=False)
    assert o.returncode != 0 and "does not apply to the given-split" in o.stderr and not os.path.exists(f"{root}/x")
    mixed = tempfile.mkdtemp(prefix="eedi_split_mixed_")
    for st_name, src in (("All", f"{E}/outputs_t50/S1/data.json"), ("S1", f"{root}/All/data.json")):
        os.makedirs(f"{mixed}/{st_name}")
        shutil.copy(src, f"{mixed}/{st_name}/data.json")
    o = run(v + ["--out-root", mixed], ok=False)
    assert o.returncode != 0 and "is not of" in o.stderr, o.stderr[-500:]
    o = run(["variant", "--setting", "S1", "--model", "lightgcn", "--design", "signed", "--layers", "1", "--lrs", "0.001", "--l2s",
             "0.0001", "--epochs", "2", "--no-refit", "--out-root", mixed], ok=False)
    assert o.returncode != 0 and "is of a given-split dataset" in o.stderr, o.stderr[-500:]
    shutil.rmtree(mixed)
    p = f"{root}/filtered/lightgcn-tproj/signed/qq-text-jaccard__t-none/refit.json"
    rec = json.load(open(p))
    for key, val in (("data_md5", D.DATA_MD5), ("recency_clip", None), ("split_fingerprint", "x")):
        bad = dict(rec, **{key: val})
        json.dump(bad, open(p, "w"))
        chk = subprocess.run([PY, "-I", f"{E}/check_records.py", root], capture_output=True, text=True, cwd=E)
        assert chk.returncode == 1 and "PROBLEMS" in chk.stdout, (key, chk.stdout)
    json.dump(rec, open(p, "w"))
    chk = subprocess.run([PY, "-I", f"{E}/check_records.py", root], capture_output=True, text=True, cwd=E)
    assert chk.returncode == 0 and chk.stdout.strip().endswith("CHECK_OK")
    shutil.rmtree(root)
    # run_all.sbatch: the defaults of the two new options keep the old prepare / baselines
    lines = [ln for ln in open(f"{E}/jobs/run_all.sbatch") if ln.startswith(("export PREPARE_ARGS=", "export BASELINE_SETTINGS="))]
    assert len(lines) == 2
    for env, exp in (({"MIN_ANSWERS": "50"}, "--min-answers 50|S1 S2"), ({"MIN_ANSWERS": "200", "PREPARE_ARGS": "--given-split",
                                                                          "BASELINE_SETTINGS": "All filtered"}, "--given-split|All filtered")):
        base = {k: v for k, v in os.environ.items() if k not in ("PREPARE_ARGS", "BASELINE_SETTINGS", "MIN_ANSWERS")}
        o = subprocess.run(["bash", "-c", "".join(lines) + 'echo "$PREPARE_ARGS|$BASELINE_SETTINGS"'], capture_output=True, text=True,
                           env=dict(base, **env))
        assert o.stdout.strip() == exp, (o.stdout, exp)
    print("  ok guards: --min-answers refused for the given-split datasets (variant, baselines, prepare), a root of the other kind "
          "refused (both ways), check_records flags another md5 / no recency clip / another split; run_all.sbatch defaults")


# regress -------------------------------------------------------------------------------------------------------------------------------
def same_array(a, b):
    """np.array_equal, with NaT == NaT for datetime arrays (S2's never-evaluated students)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "M" or b.dtype.kind == "M":
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(np.isnat(a), np.isnat(b)) and np.array_equal(a[~np.isnat(a)], b[~np.isnat(b)])
    return a.dtype == b.dtype and np.array_equal(a, b)


def old_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_regress_data():
    OD = old_module("old_eedi_data", f"{BACKUP}/eedi/data.py")
    df = D.load_answers()
    for m in (200, 50):
        for setting in D.SETTINGS:
            for rule in ("none", "jaccard"):
                a, b = D.build(setting, rule, min_answers=m, df=df), OD.build(setting, rule, min_answers=m, df=df)
                assert sorted(a) == sorted(b), (sorted(a), sorted(b))
                for k in a:
                    same = same_array(a[k], b[k]) if isinstance(a[k], np.ndarray) else a[k] == b[k]
                    assert same, (m, setting, rule, k)
            for name in ("trainonly", "refit"):
                sa, sb = D.stage(a, name), OD.stage(b, name)
                assert sorted(sa) == sorted(sb) and all(
                    (sa[k] is None and sb[k] is None) or (isinstance(sa[k], str) and sa[k] == sb[k]) or same_array(sa[k], sb[k]) for k in sa)
                for k in ("train", "test_graph"):
                    for unit in ("week", "month"):
                        wa = D.temporal_weights(sa[f"{k}_ref"], a["t"][sa[k]], unit)
                        assert np.array_equal(wa, OD.temporal_weights(sb[f"{k}_ref"], b["t"][sb[k]], unit))
                for temporal, unit in (("loss", "week"), ("edge", "month")):
                    st = T.StageTensors(a, sa, "signed", temporal, unit, DEV)
                    w = torch.from_numpy(OD.temporal_weights(sb["train_ref"], b["t"][sb["train"]], unit)).float()
                    assert torch.equal(st.loss_w if temporal == "loss" else st.tr_edge_w, w)
                    if temporal == "edge":
                        wt = torch.from_numpy(OD.temporal_weights(sb["test_graph_ref"], b["t"][sb["test_graph"]], unit)).float()
                        assert torch.equal(st.test_graph.a[:len(sb["test_graph"])], wt)
            print(f"  ok threshold {m} {setting}: build (none, jaccard), stages, temporal weights, stage tensors = the backed-up data.py")
    a = D.build("S1", df=df)
    assert a["split_fingerprint"] == json.load(open(f"{E}/outputs/S1/data.json"))["split_fingerprint"]
    assert D.build("S1", min_answers=50, df=df)["split_fingerprint"] == json.load(open(f"{E}/outputs_t50/S1/data.json"))["split_fingerprint"]
    p = provenance(a)
    assert list(p) == ["data_path", "data_md5", "min_answers", "split_fingerprint", "n_users", "n_questions", "n_evaluated", "qq_info", "torch",
                       "python", "host", "slurm_job", "written", "argv"]
    assert p["data_path"] == D.DATA_PATH and p["data_md5"] == D.DATA_MD5 and p["min_answers"] == 200
    assert raises(lambda: D.build_any("All", min_answers=50), "does not apply")
    b = D.build_any("S1", "none", min_answers=50)
    assert b["split_fingerprint"] == D.build("S1", min_answers=50, df=df)["split_fingerprint"]
    print("  ok split fingerprints = outputs/S1, outputs_t50/S1; S1 provenance keys and values as before; build_any dispatch")


def old_tree():
    """A copy of the code with the backed-up data.py / train.py / run_eedi.py / check_records.py / tables.py (the code before the change)."""
    t = tempfile.mkdtemp(prefix="eedi_old_code_")
    shutil.copytree(f"{E}/eedi", f"{t}/eedi", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("eedi/data.py", "eedi/train.py", "run_eedi.py", "check_records.py", "tables.py"):
        shutil.copy(f"{BACKUP}/{f}", f"{t}/{f}")
    return t


def test_regress_scripts():
    t = old_tree()
    for root in ("outputs_t50", "outputs_hiter_text"):
        new = subprocess.run([PY, "-I", f"{E}/check_records.py", f"{E}/{root}", "--all-problems"], capture_output=True, text=True, cwd=E)
        old = subprocess.run([PY, "-I", f"{t}/check_records.py", f"{E}/{root}", "--all-problems"], capture_output=True, text=True, cwd=E)
        assert old.stderr == "" and new.stderr == "", (old.stderr[-500:], new.stderr[-500:])
        assert new.stdout == old.stdout and new.returncode == old.returncode, root
        frames = {}
        for name, code in (("new", E), ("old", t)):
            o = subprocess.run([PY, "-c", f"import sys, pickle; sys.path.insert(0, {code!r}); import tables; "
                                f"pickle.dump((tables.load({E + '/' + root!r}), tables.baselines({E + '/' + root!r})), sys.stdout.buffer)"],
                               capture_output=True, cwd=t)
            assert o.returncode == 0, o.stderr[-2000:]
            frames[name] = pickle.loads(o.stdout)
        assert frames["new"][0].equals(frames["old"][0]) and frames["new"][1].equals(frames["old"][1]) and len(frames["new"][0]) > 0, root
        print(f"  ok {root}: check_records output = the backed-up version's ({new.stdout.splitlines()[0]}, exit {new.returncode}); "
              f"tables.py frames = the backed-up version's ({len(frames['new'][0])} variants)")
    shutil.rmtree(t)


GROUPS = ("data", "train", "e2e", "regress")


def main():
    torch.set_num_threads(int(os.environ.get("EEDI_THREADS", "16")))
    torch.use_deterministic_algorithms(True)
    groups = sys.argv[1:] or list(GROUPS)
    assert set(groups) <= set(GROUPS), groups
    if "data" in groups:
        model_df = pd.read_feather(D.DATA_PATH, columns=["UserId", "QuestionId", "AnswerId", "IsCorrect", "DateAnswered", "SubjectId"])
        ds = test_data_vs_raw(model_df)
        test_clipped_weights_unit()
        for setting in D.GIVEN_SETTINGS:
            test_stages_given(ds[setting])
            test_weights_given(ds[setting])
            test_baselines_given(ds[setting])
        test_qq_given()
    if "train" in groups or "e2e" in groups:
        ds = {s: D.build_given(s, "text-jaccard") for s in D.GIVEN_SETTINGS}
        if "train" in groups:
            test_training_given(ds)
            test_reuse_train(ds)
        if "e2e" in groups:
            test_end_to_end(ds)
    if "regress" in groups:
        test_regress_data()
        test_regress_scripts()
    print(f"ALL GIVEN-SPLIT TESTS PASSED ({' '.join(groups)})")


if __name__ == "__main__":
    main()

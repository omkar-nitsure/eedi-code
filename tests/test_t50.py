"""Tests of the student threshold (data.build(min_answers=...), run_eedi.py --min-answers; the threshold-50 run in outputs_t50/), on the
real data, CPU. Run: EEDI_THREADS=16 python tests/test_t50.py

1. Data at threshold 50 (> 50 answers): the evaluated students are exactly those with more than 50 answers (4,886; the 32 others have
   exactly 50, nobody fewer); S1 holds exactly their answers, S2 every answer with the 32 others as training-only nodes; 948 questions.
   The split, recomputed independently per student: every student has train, validation and test answers, all train answers strictly
   earlier than all validation answers, strictly earlier than all test answers (so no same-minute group is cut), and the cuts are the
   optimal pair of group boundaries (brute force over all pairs, the tie rule of data.split_cuts) for the students whose train share
   is far from 80%, the 300 smallest and 300 random students. The 2,854 students of threshold 200 keep exactly their threshold-200
   parts; S1 and S2 agree; the default threshold still gives the threshold-200 split (fingerprint of outputs/S1/data.json). Both stages
   pass data.check_stage (no leakage) in both settings.
2. Question graphs and the PCA scale on the 948 questions: text = exactly the pairs with cosine >= the 99% quantile of all 448,878
   pairs (recomputed with torch), text-jaccard = text AND jaccard, jaccard = all tag-sharing pairs with tag Jaccard >= the threshold,
   leaf = same finest subject (recomputed with Python sets); hiter-tpca's question rows have RMS hiter_init_std(948, 64) =
   2 / sqrt(1013), lightgcn-tpca's 0.1.
3. run_eedi end to end at threshold 50 in a temporary root: prepare (data.json of S1 / S2, pair files), baselines S1, one grid point +
   refit of each of the six models; every record carries the threshold, the students and the test pairs of threshold 50; the graph
   info is the same for every model; check_records: CHECK_OK.
4. Guards: variant / baselines with another threshold than the root's data.json fail (both directions), and check_records reports a
   record whose threshold differs from data.json.
5. The existing threshold-free tests rerun on the threshold-50 data: tests/test_data.py's stages (no leakage, reference times) and
   question rules (jaccard = WWW's rule) in S1 and S2; tests/test_train.py's loss formula, temporal weights and signs per stage,
   determinism, label independence (shuffled test / validation labels) and refit length in S1 and S2; tests/test_hiter.py's,
   tests/test_text.py's and tests/test_hiter_text.py's training tests (first-epoch loss recomputed, determinism, label independence,
   recorded = saved metrics, curvature) for hiter, lightgcn-tproj / -tpca and hiter-tproj / -tpca; tests/test_baselines.py (each
   baseline recomputed with pandas, IRT logit) in S1 and S2. Tests that build the data themselves run with data.build defaulting to
   threshold 50 (checked on every call).
Groups (default: all): python tests/test_t50.py [data graphs e2e reuse_data reuse_train reuse_models reuse_baselines]
"""
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

E = "/users/onitsure/EEDI"
sys.path.insert(0, E)
from eedi import data as D  # noqa: E402
from eedi import text as TX  # noqa: E402
from eedi.models import hiter_init_std, make_model  # noqa: E402
from run_eedi import pairs_hash  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PY = sys.executable
M = 50
N_EVAL, N_ALL, N_Q, N_TEST, N_VAL = 4886, 4918, 948, 138743, 138567


def run(cmd, ok=True):
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=E)
    if ok:
        assert out.returncode == 0, (cmd, out.stdout[-2000:], out.stderr[-3000:])
    return out


# 1 ------------------------------------------------------------------------------------------------------------------------------------
def brute_cuts(times, f1=0.8, f2=0.9):
    """Independent cut choice: all pairs c1 < c2 of group starts (positions i > 0 with a new timestamp), minimal
    |c1 - f1 n| + |c2 - f2 n|, ties to the earliest c1, then the earliest c2."""
    n = len(times)
    cand = [i for i in range(1, n) if times[i] != times[i - 1]]
    return min(((abs(c1 - f1 * n) + abs(c2 - f2 * n), c1, c2) for a, c1 in enumerate(cand) for c2 in cand[a + 1:]))[1:]


def test_data(df):
    cnt = df.groupby("UserId").size()
    ev = set(cnt.index[cnt > M])
    assert len(ev) == N_EVAL and cnt.min() == 50 and int((cnt == 50).sum()) == N_ALL - N_EVAL and len(cnt) == N_ALL
    d1, d2 = D.build("S1", min_answers=M, df=df), D.build("S2", min_answers=M, df=df)
    assert d1["min_answers"] == d2["min_answers"] == M
    assert set(d1["user_ids"]) == ev and d1["n_evaluated"] == d1["n_users"] == N_EVAL and d1["is_eval_user"].all()
    assert len(d1["part"]) == int(cnt[cnt > M].sum()) and d1["n_questions"] == d2["n_questions"] == N_Q
    assert set(d1["answer_id"]) == set(df.loc[df["UserId"].isin(ev), "AnswerId"])
    assert d2["n_users"] == N_ALL and d2["n_evaluated"] == N_EVAL and len(d2["part"]) == len(df)
    assert set(d2["user_ids"][~d2["is_eval_user"]]) == set(cnt.index[cnt == 50])
    assert np.array_equal(d2["part"] == D.OTHER, ~d2["is_eval_user"][d2["u"]])
    p1 = pd.Series(d1["part"], index=d1["answer_id"])
    p2 = pd.Series(d2["part"], index=d2["answer_id"])
    assert np.array_equal(p2.loc[p1.index].to_numpy(), p1.to_numpy())                                  # S1 and S2 agree
    assert int((d1["part"] == D.TEST).sum()) == N_TEST and int((d1["part"] == D.VAL).sum()) == N_VAL

    # the split, per student
    t = pd.DataFrame({"u": d1["u"], "p": d1["part"], "t": d1["t"]})
    g = t.groupby(["u", "p"])["t"].agg(["min", "max", "size"]).unstack()
    assert g["size"].notna().all().all() and len(g) == N_EVAL, "a student lacks train, validation or test answers"
    assert (g["max"][D.TRAIN] < g["min"][D.VAL]).all() and (g["max"][D.VAL] < g["min"][D.TEST]).all()
    size = g["size"].astype(int)
    n = size.sum(axis=1)
    share = size[D.TRAIN] / n
    far = list(share.index[(share - 0.8).abs() > 0.05])
    small = list(n.sort_values(kind="mergesort").index[:300])
    rnd = list(np.random.default_rng(0).choice(n.index.to_numpy(), 300, replace=False))
    sample = sorted(set(far) | set(small) | set(rnd))
    ts = t.sort_values(["u", "t"], kind="mergesort")
    by_u = dict(tuple(ts.groupby("u")))
    for u in sample:
        x = by_u[u]
        c1, c2 = brute_cuts(x["t"].to_numpy())
        assert c1 == size.loc[u, D.TRAIN] and c2 == size.loc[u, D.TRAIN] + size.loc[u, D.VAL], (u, c1, c2, size.loc[u].tolist())
    print(f"ok split: {N_EVAL} students, all with train / val / test, strict time order between parts; optimal cuts for {len(sample)} "
          f"students ({len(far)} with train share off 80% by > 5 points, the 300 smallest ({int(n.min())}-{int(n.loc[small].max())} "
          f"answers), 300 random); test answers per student min {int(size[D.TEST].min())} median {int(size[D.TEST].median())}")

    # the students of threshold 200 keep their parts; the default threshold is unchanged
    d200 = D.build("S1", df=df)
    assert d200["min_answers"] == 200 and d200["n_evaluated"] == 2854
    assert d200["split_fingerprint"] == json.load(open(f"{E}/outputs/S1/data.json"))["split_fingerprint"]
    p200 = pd.Series(d200["part"], index=d200["answer_id"])
    assert np.array_equal(p1.loc[p200.index].to_numpy(), p200.to_numpy())
    for d in (d1, d2):
        for st in ("trainonly", "refit"):
            s = D.stage(d, st)                                                                          # runs data.check_stage
            assert (d["part"][s["test"]] == D.TEST).all() and len(s["test"]) == N_TEST
            allowed = {D.TRAIN, D.OTHER} if st == "trainonly" else {D.TRAIN, D.VAL, D.OTHER}
            assert set(np.unique(d["part"][s["train"]]).tolist()) == (allowed if d["setting"] == "S2" else allowed - {D.OTHER})
    print(f"ok data at threshold {M}: {N_EVAL} students (the {N_ALL - N_EVAL} others have exactly 50 answers), {len(d1['part'])} answers "
          f"(S2: {len(d2['part'])}), {N_Q} questions, {N_TEST} test / {N_VAL} validation answers; the 2,854 threshold-200 students keep "
          f"their parts; default threshold = outputs/S1/data.json; both stages leak-free in S1 and S2")
    return d1


# 2 ------------------------------------------------------------------------------------------------------------------------------------
def test_graphs_and_pca(d1):
    n = d1["n_questions"]
    iu, ju = np.triu_indices(n, k=1)
    emb = TX.load_embeddings(d1["question_ids"])
    x = torch.from_numpy(emb).double()
    x = x / x.norm(dim=1, keepdim=True)
    v = (x @ x.T).numpy()[iu, ju]
    thr = float(torch.quantile(torch.from_numpy(v), 0.99))
    src, dst, info = D.build_qq(d1["paths"], "text", d1["question_ids"])
    assert abs(info["text_threshold"] - thr) < 1e-12 and len(v) == 448878
    got = set(zip(src.tolist(), dst.tolist()))
    clear = np.abs(v - thr) > 1e-12                                     # pairs at the threshold itself: rounding of the two cosines
    exp = set(zip(iu[clear & (v >= thr)].tolist(), ju[clear & (v >= thr)].tolist()))
    assert exp <= got and all(abs(v[i * n - i * (i + 1) // 2 + (j - i - 1)] - thr) <= 1e-12 for i, j in got - exp)
    assert abs(len(got) - 0.01 * len(v)) <= 2, len(got)
    tags = [set(p[2:]) for p in d1["paths"]]
    js, jd, jinfo = D.build_qq(d1["paths"], "jaccard")
    jthr = jinfo["jaccard_threshold"]
    jac = {(i, j): len(tags[i] & tags[j]) / len(tags[i] | tags[j]) for i, j in zip(iu.tolist(), ju.tolist()) if tags[i] & tags[j]}
    jexp = {k for k, val in jac.items() if val >= jthr}
    jgot = set(zip(js.tolist(), jd.tolist()))
    assert jgot == jexp, (len(jgot), len(jexp))
    ls, ld, _ = D.build_qq(d1["paths"], "leaf")
    leaf = d1["paths"]
    assert set(zip(ls.tolist(), ld.tolist())) == {(i, j) for i, j in zip(iu.tolist(), ju.tolist()) if leaf[i][-1] == leaf[j][-1]}
    ts_, td_, tinfo = D.build_qq(d1["paths"], "text-jaccard", d1["question_ids"])
    assert set(zip(ts_.tolist(), td_.tolist())) == got & jgot
    assert tinfo["text_pairs"] == len(got) and tinfo["jaccard_pairs"] == len(jgot) and tinfo["text_threshold"] == info["text_threshold"]
    std = hiter_init_std(n, 64)
    assert abs(std - 2 / math.sqrt(1013)) < 1e-15
    q = torch.from_numpy(emb)
    mh = make_model("hiter-tpca", d1["n_users"], n, 64, 1, q_feat=q)
    ml = make_model("lightgcn-tpca", d1["n_users"], n, 64, 1, q_feat=q)
    rh = mh.emb.detach()[d1["n_users"]:].pow(2).mean().sqrt().item()
    rl = ml.emb.detach()[d1["n_users"]:].double().pow(2).mean().sqrt().item()
    assert mh.emb.dtype == torch.float64 and ml.emb.dtype == torch.float32
    assert abs(rh - std) < 1e-12 and abs(rl - 0.1) < 1e-6, (rh, rl)
    print(f"ok graphs on {n} questions: text {len(got)} pairs (cosine >= {thr:.4f}), jaccard {len(jgot)} (>= {jthr:.4f}), leaf {len(ls)}, "
          f"text-jaccard {len(ts_)}; PCA question rows RMS hiter-tpca {rh:.6f} = 2/sqrt(1013), lightgcn-tpca {rl:.6f}")


# 3 / 4 --------------------------------------------------------------------------------------------------------------------------------
def test_end_to_end(d1):
    th = os.environ.get("EEDI_THREADS", "8")
    root = tempfile.mkdtemp(prefix="eedi_t50_e2e_")
    run([PY, f"{E}/run_eedi.py", "prepare", "--min-answers", str(M), "--out-root", root])
    for setting, nu in (("S1", N_EVAL), ("S2", N_ALL)):
        dj = json.load(open(f"{root}/{setting}/data.json"))
        assert dj["min_answers"] == M and dj["n_evaluated"] == N_EVAL and dj["n_users"] == nu and dj["n_questions"] == N_Q
        assert dj["answers_by_part"]["test"] == N_TEST
    s_tr = D.stage(d1, "trainonly")
    z = np.load(f"{root}/S1/pairs_test.npz")
    assert np.array_equal(z["answer_id"], d1["answer_id"][s_tr["test"]])
    assert json.load(open(f"{root}/S1/data.json"))["test_pairs_hash"] == pairs_hash(d1, s_tr["test"])
    for setting in D.SETTINGS:                            # (check_records wants the baselines of every prepared setting)
        run([PY, f"{E}/run_eedi.py", "baselines", "--setting", setting, "--min-answers", str(M), "--out-root", root])
        b = json.load(open(f"{root}/{setting}/baselines.json"))
        assert b["min_answers"] == M and b["setting"] == setting and b["n_evaluated"] == N_EVAL
        assert all(r[st]["test"]["n_students"] == N_EVAL and r[st]["test"]["n_pairs"] == N_TEST for r in b["baselines"].values()
                   for st in ("trainonly", "refit"))
    b = json.load(open(f"{root}/S1/baselines.json"))
    cases = (("lightgcn", "none", "loss-month"), ("hiter", "text", "edge-month"), ("lightgcn-tproj", "text-jaccard", "none"),
             ("lightgcn-tpca", "text", "loss-month"), ("hiter-tproj", "none", "none"), ("hiter-tpca", "text-jaccard", "loss-month"),
             ("lightgcn", "text", "none"), ("hiter", "leaf", "none"))
    info = {}
    for model, rule, temporal in cases:
        run([PY, f"{E}/run_eedi.py", "variant", "--setting", "S1", "--min-answers", str(M), "--model", model, "--design", "signed",
             "--qq", rule, "--temporal", temporal, "--layers", "1", "--lrs", "0.001", "--l2s", "0.0001", "--epochs", "12",
             "--threads", th, "--out-root", root])
        vdir = f"{root}/S1/{model}/signed/qq-{rule}__t-{temporal}"
        rf = json.load(open(f"{vdir}/refit.json"))
        pt = json.load(open(glob.glob(f"{vdir}/trainonly/*.json")[0]))
        for r in (rf, pt):
            assert r["min_answers"] == M and r["n_evaluated"] == N_EVAL and r["n_questions"] == N_Q and r["model"] == model
            assert r["test"]["n_students"] == N_EVAL and r["test"]["n_pairs"] == N_TEST
            assert r["split_fingerprint"] == d1["split_fingerprint"]
            assert r["qq_info"] == info.setdefault(rule, r["qq_info"])
        assert rf["epochs"] == pt["best_epoch"] + 1 and rf["diverged_at_epoch"] is None
    chk = run([PY, "-I", f"{E}/check_records.py", root])
    assert chk.stdout.strip().endswith("CHECK_OK"), chk.stdout[-2000:]
    print(f"ok run_eedi end to end at threshold {M}: prepare, baselines S1 / S2 (S1 IRT refit test {b['baselines']['irt']['refit']['test']['acc_student']:.4f}), "
          f"{len(cases)} variants (grid point + refit), records carry the threshold; check_records: CHECK_OK")

    # 4: guards
    v = ["variant", "--setting", "S1", "--model", "lightgcn", "--design", "signed", "--layers", "1", "--lrs", "0.001", "--l2s",
         "1e-05", "--epochs", "2", "--threads", th, "--no-refit"]
    bad = run([PY, f"{E}/run_eedi.py", *v, "--out-root", root], ok=False)                     # default threshold on the 50 root
    assert bad.returncode != 0 and "was prepared with --min-answers 50, this run uses --min-answers 200" in bad.stderr, bad.stderr[-1000:]
    bad = run([PY, f"{E}/run_eedi.py", "baselines", "--setting", "S1", "--out-root", root], ok=False)
    assert bad.returncode != 0 and "was prepared with --min-answers 50" in bad.stderr
    r200 = tempfile.mkdtemp(prefix="eedi_t50_guard_")
    os.makedirs(f"{r200}/S1")
    for f in ("pairs_test.npz", "pairs_val.npz", "data.json", "baselines.json"):
        os.symlink(f"{E}/outputs/S1/{f}", f"{r200}/S1/{f}")
    bad = run([PY, f"{E}/run_eedi.py", *v, "--min-answers", str(M), "--out-root", r200], ok=False)  # threshold 50 on a 200 root
    assert bad.returncode != 0 and "was prepared with --min-answers 200, this run uses --min-answers 50" in bad.stderr
    assert not glob.glob(f"{r200}/S1/*/")                                                           # nothing written
    shutil.rmtree(r200)
    cp = tempfile.mkdtemp(prefix="eedi_t50_cr_")
    shutil.copytree(root, f"{cp}/r")
    p = glob.glob(f"{cp}/r/S1/hiter/signed/qq-leaf__t-none/trainonly/*.json")[0]
    r = json.load(open(p))
    r["min_answers"] = 200
    json.dump(r, open(p, "w"))
    chk = run([PY, "-I", f"{E}/check_records.py", f"{cp}/r"], ok=False)
    tag = p[:-5].replace("/trainonly/", "/")                                      # check_records' tag: <variant folder>/<point>
    assert chk.returncode != 0 and chk.stdout.splitlines()[-1] == f"{tag}: min_answers 200 != data.json", chk.stdout[-1500:]
    shutil.rmtree(cp)
    shutil.rmtree(root)
    print("ok guards: variant / baselines refuse a root prepared with another threshold (50 vs 200, both ways, nothing written); "
          "check_records reports a record with another threshold")


# 5 ------------------------------------------------------------------------------------------------------------------------------------
class Threshold50:
    """data.build defaults to min_answers=50 inside the block (for reused tests that build the data themselves); every call is
    checked and counted."""

    def __enter__(self):
        self.orig, self.calls = D.build, 0

        def build(setting, qq_rule="none", path=D.DATA_PATH, min_answers=M, df=None):
            assert min_answers == M, min_answers
            self.calls += 1
            d = self.orig(setting, qq_rule, path, min_answers, df)
            assert d["min_answers"] == M and d["n_evaluated"] == N_EVAL
            return d
        D.build = build
        return self

    def __exit__(self, *exc):
        D.build = self.orig


def build50(setting, rule, df):
    d = D.build(setting, rule, min_answers=M, df=df)
    assert d["min_answers"] == M and d["n_evaluated"] == N_EVAL and d["n_users"] == (N_EVAL if setting == "S1" else N_ALL)
    return d


def test_reuse_data(df):
    import test_data as TD
    for setting in D.SETTINGS:
        d = build50(setting, "none", df)
        TD.test_stages(d)
        TD.test_qq(df, d)
    print(f"ok tests/test_data.py stages and question rules at threshold {M} (S1, S2)")


def test_reuse_train(df):
    import test_train as TT
    for setting in D.SETTINGS:
        d = build50(setting, "leaf", df)
        print(f"--- test_train at threshold {M}, {setting}")
        TT.test_loss_formula(d, D.stage(d, "trainonly"))
        TT.test_weights_per_stage(d)
        TT.test_determinism_and_label_independence(d, "trainonly")
        TT.test_determinism_and_label_independence(d, "refit")
        TT.test_refit_length(d)
    print(f"ok tests/test_train.py at threshold {M} (S1, S2)")


def test_reuse_models(df):
    import test_hiter as TH
    import test_hiter_text as THT
    import test_text as TTX
    TH.test_training(build50("S1", "leaf", df))
    with Threshold50() as t:
        TTX.test_training(df)
        THT.test_training(df)
    assert t.calls >= 8, t.calls
    print(f"ok tests/test_hiter.py, test_text.py, test_hiter_text.py training tests at threshold {M} ({t.calls} data builds at {M})")


def test_reuse_baselines():
    import test_baselines as TB
    with Threshold50() as t:
        TB.main()
    assert t.calls == 2, t.calls
    print(f"ok tests/test_baselines.py at threshold {M} (S1, S2)")


GROUPS = ("data", "graphs", "e2e", "reuse_data", "reuse_train", "reuse_models", "reuse_baselines")


def main():
    torch.set_num_threads(int(os.environ.get("EEDI_THREADS", "16")))
    torch.use_deterministic_algorithms(True)
    groups = sys.argv[1:] or list(GROUPS)
    assert set(groups) <= set(GROUPS), groups
    df = D.load_answers()
    d1 = test_data(df) if "data" in groups else build50("S1", "none", df)
    if "graphs" in groups:
        test_graphs_and_pca(d1)
    if "e2e" in groups:
        test_end_to_end(d1)
    if "reuse_data" in groups:
        test_reuse_data(df)
    if "reuse_train" in groups:
        test_reuse_train(df)
    if "reuse_models" in groups:
        test_reuse_models(df)
    if "reuse_baselines" in groups:
        test_reuse_baselines()
    print(f"ALL THRESHOLD-50 TESTS PASSED ({' '.join(groups)})")


if __name__ == "__main__":
    main()

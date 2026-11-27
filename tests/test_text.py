"""Question-text tests. Run: python tests/test_text.py (from ~/EEDI). CPU.

1. Text file and embeddings: the file covers exactly the T34 questions; the saved embeddings equal a fresh SBERT encoding of the texts
   (same model, batch size, order) and have unit length; load_embeddings returns rows in the requested question order and refuses a file
   made from other texts; the ids are aligned with the questions (same-subject questions have more similar texts; scrambled ids do not).
2. Text graph: equals an independent brute force (scipy pdist cosines, np.quantile) and WWW's own edge function at that threshold; the
   exact threshold agrees with WWW's 2M-random-pair estimate.
3. text-jaccard: exactly the intersection of the text graph and an independently recomputed jaccard graph.
4. Every question-question rule gives unique pairs src < dst in range; the original rules (jaccard, leaf) are unchanged (= the qq_info of
   the existing result records).
5. Models: lightgcn-tproj = LightGCN with question rows X W^T (forward, one-hot equivalence, gradients reach the student table and W but
   not X, X unchanged by an optimiser step, identical texts -> identical question inputs); lightgcn-tpca = LightGCN with the PCA rows;
   both have LightGCN's student rows for the same seed; make_model's q_feat guard; state_dict round trip.
6. PCA init: equals scikit-learn's PCA up to the documented sign rule and one global scale; RMS 0.1; deterministic.
7. Training on the real data (short runs, both text models, text graphs): the first epoch's loss equals an independent recomputation,
   determinism, test labels cannot reach the test predictions, recorded test metrics = metrics of the saved logits, refit mode.
8. run_eedi end to end (CPU, few epochs): grid point + refit for each text model / text graph; records carry the text provenance;
   check_records passes on the result folder.
"""
import copy
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, E)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_models import NQ, NU, H, random_graph  # noqa: E402

from eedi import data as D  # noqa: E402
from eedi import text as TX  # noqa: E402
from eedi import train as T  # noqa: E402
from eedi.graph import Graph  # noqa: E402
from eedi.metrics import evaluate  # noqa: E402
from eedi.models import LightGCN, LightGCNTextPCA, LightGCNTextProj, make_model, pair_logits  # noqa: E402

WWW = "/users/onitsure/WWW"
PY = sys.executable
DEV = torch.device("cpu")


def pair_set(src, dst):
    return set(zip(np.asarray(src).tolist(), np.asarray(dst).tolist()))


# 1 ------------------------------------------------------------------------------------------------------------------------------------
def test_text_and_embeddings(df, d1):
    s = TX.load_texts()
    assert list(s.index) == sorted(df["QuestionId"].unique()), "the text file does not cover exactly the T34 questions"
    z = np.load(TX.EMB_PATH)
    assert np.array_equal(z["question_id"], s.index.to_numpy()) and z["emb"].shape == (len(s), TX.EMB_DIM) and z["emb"].dtype == np.float32
    norms = np.linalg.norm(z["emb"].astype(np.float64), axis=1)
    assert np.abs(norms - 1).max() < 1e-5, "embeddings are not unit length"
    fresh = TX.compute_embeddings(s.values)
    diff = np.abs(fresh - z["emb"]).max()
    assert diff < 1e-5, f"saved embeddings differ from a fresh encoding by {diff}"
    # order: rows follow the requested question ids
    qids = d1["question_ids"]
    perm = np.random.default_rng(0).permutation(len(qids))
    got = TX.load_embeddings(qids[perm])
    pos = {int(q): i for i, q in enumerate(z["question_id"])}
    assert np.array_equal(got, z["emb"][[pos[int(q)] for q in qids[perm]]])
    # a file made from other texts is refused
    tmp = tempfile.mkdtemp()
    bad = os.path.join(tmp, "bad.npz")
    np.savez(bad, question_id=z["question_id"], emb=z["emb"], text_md5=np.array("0" * 32), model=z["model"], column=z["column"])
    try:
        TX.load_embeddings(qids, path=bad)
        raise AssertionError("load_embeddings accepted embeddings of other texts")
    except AssertionError as e:
        assert "not made from the current text file" in str(e), e
    shutil.rmtree(tmp)
    # alignment: same-leaf questions have more similar texts than random pairs; scrambling the ids removes that
    c = TX.cosine_matrix(TX.load_embeddings(qids))
    ls, ld, _ = D.build_qq(d1["paths"], "leaf")
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, len(qids), 200000), rng.integers(0, len(qids), 200000)
    rand = c[i[i != j], j[i != j]].mean()
    sc = rng.permutation(len(qids))
    leaf, scrambled = c[ls, ld].mean(), c[sc[ls], sc[ld]].mean()
    assert leaf > rand + 0.05 and abs(scrambled - rand) < 0.01, (leaf, rand, scrambled)
    print(f"ok text file + embeddings: 948 questions, fresh encoding max diff {diff:.1e}; cosine same-leaf {leaf:.3f} vs random {rand:.3f} "
          f"(ids scrambled {scrambled:.3f})")


# 2 ------------------------------------------------------------------------------------------------------------------------------------
def test_text_graph(d1):
    from scipy.spatial.distance import pdist
    emb = TX.load_embeddings(d1["question_ids"])
    n = len(emb)
    src, dst, val, thr = TX.text_qq_edges(emb)
    sims = 1.0 - pdist(emb.astype(np.float64), "cosine")                   # condensed order = (i, j), i < j, row-major
    thr_ref = float(np.quantile(sims, 0.99))
    assert abs(thr - thr_ref) < 1e-12, (thr, thr_ref)
    ii, jj = np.triu_indices(n, k=1)
    ref = pair_set(ii[sims >= thr_ref], jj[sims >= thr_ref])
    near = pair_set(ii[np.abs(sims - thr_ref) < 1e-12], jj[np.abs(sims - thr_ref) < 1e-12])
    got = pair_set(src, dst)
    assert (got ^ ref) <= near, f"{len(got ^ ref)} pairs differ from the brute force"
    n_pairs = n * (n - 1) // 2
    assert abs(len(got) - 0.01 * n_pairs) <= 2, (len(got), 0.01 * n_pairs)
    k = n * src - src * (src + 1) // 2 + (dst - src - 1)                  # condensed index of (src, dst)
    assert np.allclose(val, sims[k], atol=1e-12, rtol=0), "returned cosines differ from the brute force"
    # WWW's code: its edge function at this threshold gives the same pairs (float32 arithmetic: pairs within 1e-6 of it may differ);
    # its sampled threshold estimate is close to the exact value
    sys.path.insert(1, WWW)
    from teaqr.data import _cosine_edges_at_threshold, _estimate_cosine_threshold
    ws, wd, _ = _cosine_edges_at_threshold(torch.from_numpy(emb), thr)
    www = pair_set(ws.numpy(), wd.numpy())
    near6 = pair_set(ii[np.abs(sims - thr) < 1e-6], jj[np.abs(sims - thr) < 1e-6])
    assert (www ^ got) <= near6, f"{len(www ^ got)} pairs differ from WWW's edge function"
    est = _estimate_cosine_threshold(torch.from_numpy(emb), 0.01)
    assert abs(est - thr) < 0.01, (est, thr)
    deg = np.bincount(np.r_[src, dst], minlength=n)
    print(f"ok text graph: {len(got)} pairs ({len(got) / n_pairs:.4%}), threshold {thr:.4f} = brute force; WWW edge function at it: "
          f"{len(www ^ got)} differing pairs; WWW sampled estimate {est:.4f}; {int((deg == 0).sum())} questions without a text edge")
    return got, sims


# 3 ------------------------------------------------------------------------------------------------------------------------------------
def test_text_jaccard(d1, text_pairs):
    paths, qids = d1["paths"], d1["question_ids"]
    n = len(paths)
    tags = [set(p[2:]) for p in paths]
    # independent jaccard rule: all pairs sharing a tag, threshold keeping 1% of all pairs (all sharing pairs if fewer)
    ii, jj = np.triu_indices(n, k=1)
    inter = np.array([len(tags[a] & tags[b]) for a, b in zip(ii, jj)])
    union = np.array([len(tags[a] | tags[b]) for a, b in zip(ii, jj)])
    share = inter > 0
    jac = inter[share] / union[share]
    target = 0.01 * (n * (n - 1) // 2)
    thr = 0.0 if target >= share.sum() else float(np.quantile(jac, 1 - target / share.sum()))
    jac_pairs = pair_set(ii[share][jac >= thr], jj[share][jac >= thr])
    js, jd, _ = D.build_qq(paths, "jaccard")
    assert pair_set(js, jd) == jac_pairs, "jaccard rule differs from the independent recomputation"
    s, t, info = D.build_qq(paths, "text-jaccard", qids)
    got = pair_set(s, t)
    assert got == (text_pairs & jac_pairs) and len(got) == info["n_pairs"] > 0
    assert info["text_pairs"] == len(text_pairs) and info["jaccard_pairs"] == len(jac_pairs)
    print(f"ok text-jaccard: {len(got)} pairs = text ({len(text_pairs)}) AND jaccard ({len(jac_pairs)}), both recomputed independently")


# 4 ------------------------------------------------------------------------------------------------------------------------------------
def test_all_rules(df):
    stored = {}
    for rule in ("jaccard", "leaf"):
        stored[rule] = json.load(open(f"{E}/outputs/S1/lightgcn/signed/qq-{rule}__t-none/refit.json"))["qq_info"]
    for setting in D.SETTINGS:
        for rule in D.ALL_QQ_RULES:
            d = D.build(setting, rule, df=df)
            s, t = d["qq_src"], d["qq_dst"]
            n = d["n_questions"]
            assert len(s) == len(t) and (s < t).all() and (s >= 0).all() and (t < n).all()
            assert len(np.unique(s * n + t)) == len(s), f"{setting} {rule}: duplicate pairs"
            if rule == "none":
                assert len(s) == 0 and d["qq_info"] == {}
            else:
                assert d["qq_info"]["n_pairs"] == len(s) > 0
            if setting == "S1" and rule in stored:
                assert d["qq_info"] == stored[rule], (rule, d["qq_info"], stored[rule])
    print("ok every rule (both settings): unique pairs src < dst; jaccard and leaf unchanged (= the existing records' qq_info)")


# 5 ------------------------------------------------------------------------------------------------------------------------------------
def test_models():
    u, q, y, w, qs, qd = random_graph(seed=7)
    g = Graph(NU, NQ, u, q, (2.0 * y - 1).float(), w, qs, qd)              # signed, edge-weighted, with question edges
    X = torch.nn.functional.normalize(torch.randn(NQ, 16, generator=torch.Generator().manual_seed(3)), dim=1)
    for layers in (1, 2, 3):
        torch.manual_seed(11)
        lg = LightGCN(NU, NQ, H, layers)
        torch.manual_seed(11)
        tp = LightGCNTextProj(NU, NQ, H, layers, X)
        assert torch.equal(tp.user, lg.emb[:NU]), "tproj student rows differ from LightGCN's for the same seed"
        assert sorted(n for n, _ in tp.named_parameters()) == ["proj.weight", "user"] and not tp.q_feat.requires_grad
        e0 = tp.ego()
        assert torch.equal(e0, torch.cat([tp.user, X @ tp.proj.weight.t()]))
        ref = LightGCN(NU, NQ, H, layers)
        with torch.no_grad():
            ref.emb.copy_(e0)
        assert torch.allclose(tp(g), ref(g), atol=1e-6, rtol=0)
        # one-hot inputs: tproj = LightGCN with question table = W^T
        oh = LightGCNTextProj(NU, NQ, H, layers, torch.eye(NQ))
        with torch.no_grad():
            oh.user.copy_(lg.emb[:NU])
            oh.proj.weight.copy_(lg.emb[NU:].t())
        assert torch.allclose(oh(g), lg(g), atol=1e-6, rtol=0)
        # gradients reach the student table and W; an optimiser step leaves X unchanged and changes W
        (tp(g) ** 2).sum().backward()
        assert tp.user.grad.abs().sum() > 0 and tp.proj.weight.grad.abs().sum() > 0 and torch.isfinite(tp.proj.weight.grad).all()
        w0, x0 = tp.proj.weight.detach().clone(), tp.q_feat.clone()
        torch.optim.Adam(tp.parameters(), lr=1e-2).step()
        assert torch.equal(tp.q_feat, x0) and not torch.equal(tp.proj.weight, w0)
        # identical texts -> identical question inputs
        X2 = X.clone()
        X2[5] = X2[9]
        t2 = LightGCNTextProj(NU, NQ, H, layers, X2)
        assert torch.equal(t2.ego()[NU + 5], t2.ego()[NU + 9])
        # state_dict round trip (the best-epoch snapshot in train.run)
        t3 = LightGCNTextProj(NU, NQ, H, layers, X)
        t3.load_state_dict({k: v.clone() for k, v in tp.state_dict().items()})
        assert torch.equal(t3(g), tp(g))
        # tpca
        q_init = torch.from_numpy(TX.pca_init(X.numpy(), H))
        torch.manual_seed(11)
        pc = LightGCNTextPCA(NU, NQ, H, layers, q_init)
        assert torch.equal(pc.emb[:NU], lg.emb[:NU]) and torch.equal(pc.emb[NU:], q_init)
        with torch.no_grad():
            ref.emb.copy_(pc.emb)
        assert torch.equal(pc(g), ref(g))
    # make_model guard and the PCA path
    for name in ("lightgcn-tproj", "lightgcn-tpca"):
        try:
            make_model(name, NU, NQ, H, 2)
            raise RuntimeError("make_model accepted a text model without q_feat")
        except AssertionError:
            pass
    try:
        make_model("lightgcn", NU, NQ, H, 2, q_feat=X)
        raise RuntimeError("make_model accepted q_feat for lightgcn")
    except AssertionError:
        pass
    m = make_model("lightgcn-tpca", NU, NQ, H, 2, q_feat=X)
    assert torch.equal(m.emb[NU:], torch.from_numpy(TX.pca_init(X.numpy(), H)))
    print("ok models: tproj = LightGCN on [students; X W^T] (and on one-hot X), gradients, X fixed; tpca = LightGCN with PCA rows; "
          "same student rows as LightGCN; guards; state_dict")


# 6 ------------------------------------------------------------------------------------------------------------------------------------
def test_pca(d1):
    from sklearn.decomposition import PCA
    X = TX.load_embeddings(d1["question_ids"])
    k = 64
    z = TX.pca_init(X, k)
    assert z.dtype == np.float32 and z.shape == (len(X), k) and np.array_equal(z, TX.pca_init(X, k))
    assert abs(np.sqrt(np.mean(z.astype(np.float64) ** 2)) - TX.INIT_STD) < 1e-6
    p = PCA(n_components=k, svd_solver="full").fit(X.astype(np.float64))
    comp = p.components_ * np.sign(p.components_[np.arange(k), np.abs(p.components_).argmax(axis=1)])[:, None]
    ref = (X.astype(np.float64) - p.mean_) @ comp.T
    scale = TX.INIT_STD / np.sqrt(np.mean(ref ** 2))
    assert np.allclose(z, ref * scale, atol=1e-5, rtol=0), np.abs(z - ref * scale).max()
    cov = np.cov(z.astype(np.float64), rowvar=False)
    off = cov - np.diag(np.diag(cov))
    assert np.abs(off).max() < 1e-6 * np.abs(np.diag(cov)).max() * 10 and (np.diff(np.diag(cov)) <= 1e-12).all()
    print(f"ok PCA init: = scikit-learn PCA (sign rule, one scale), RMS 0.1, uncorrelated, decreasing variance; 64 components explain "
          f"{p.explained_variance_ratio_.sum():.1%} of the text variance")


# 7 ------------------------------------------------------------------------------------------------------------------------------------
def short(st, model, q_feat, epochs=6, eval_every=3, **kw):
    return T.run(st, model, 2, 1e-2, 1e-4, epochs=epochs, eval_every=eval_every, q_feat=q_feat, **kw)


def test_training(df):
    for rule, model, temporal, unit in (("text", "lightgcn-tproj", "loss", "month"), ("text-jaccard", "lightgcn-tpca", "edge", "month"),
                                        ("none", "lightgcn-tproj", "none", None), ("text", "lightgcn", "loss", "month")):
        d = D.build("S1", rule, df=df)
        s = D.stage(d, "trainonly")
        st = T.StageTensors(d, s, "signed", temporal, unit, DEV)
        q_feat = torch.from_numpy(TX.load_embeddings(d["question_ids"])) if model != "lightgcn" else None
        assert (st.qq_src is None) == (rule == "none")
        r = short(st, model, q_feat, epochs=1, eval_every=1)
        # first-epoch loss, recomputed independently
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
        wt = st.loss_w[sup].double() if temporal == "loss" else torch.ones_like(bce)
        e0 = m.ego().double()
        expected = (wt * bce).mean() + 1e-4 * ((e0[uu] ** 2).sum() + (e0[st.nu + qq] ** 2).sum()) / len(uu)
        assert abs(r["curve"][0]["loss"] - expected.item()) < 1e-5, (rule, model, r["curve"][0]["loss"], expected.item())
        # determinism; recorded metrics = saved logits
        r1, r2 = short(st, model, q_feat), short(st, model, q_feat)
        assert np.array_equal(r1["test_logits"], r2["test_logits"]) and r1["curve"] == r2["curve"], "not deterministic"
        mm = evaluate(d["user_ids"][d["u"][s["test"]]], d["y"][s["test"]], r1["test_logits"].astype(np.float64))
        assert all(mm[k] == r1["test"][k] for k in ("acc_student", "acc_pooled", "auc"))
        # test labels cannot reach the test predictions
        d_perm = copy.copy(d)
        yp = d["y"].copy()
        yp[s["test"]] = np.random.default_rng(0).permutation(yp[s["test"]])
        d_perm["y"] = yp
        r3 = short(T.StageTensors(d_perm, s, "signed", temporal, unit, DEV), model, q_feat)
        assert np.array_equal(r1["test_logits"], r3["test_logits"]) and r1["curve"] == r3["curve"]
        print(f"  ok {model} qq-{rule} t-{temporal}: loss formula, determinism, label independence, recorded = saved metrics")
    st = T.StageTensors(d, D.stage(d, "refit"), "signed", "loss", "month", DEV)
    r = short(st, "lightgcn-tpca", torch.from_numpy(TX.load_embeddings(d["question_ids"])), epochs=4, use_last_epoch=True)
    assert r["best_epoch"] == 3 and r["curve"] == []
    print("ok training on the real data")


# 8 ------------------------------------------------------------------------------------------------------------------------------------
def test_run_eedi_end_to_end():
    root = tempfile.mkdtemp(prefix="eedi_text_e2e_")
    os.makedirs(f"{root}/S1")
    for f in ("pairs_test.npz", "pairs_val.npz", "data.json", "baselines.json"):
        os.symlink(f"{E}/outputs/S1/{f}", f"{root}/S1/{f}")
    cases = (("lightgcn-tproj", "text", "loss-month"), ("lightgcn-tpca", "text-jaccard", "none"), ("lightgcn", "text", "edge-month"),
             ("lightgcn-tproj", "none", "none"))
    for model, rule, temporal in cases:
        cmd = [PY, f"{E}/run_eedi.py", "variant", "--setting", "S1", "--model", model, "--design", "signed", "--qq", rule, "--temporal",
               temporal, "--layers", "1", "--lrs", "0.01", "--l2s", "0.0001", "--epochs", "15", "--threads", os.environ.get("EEDI_THREADS", "8"),
               "--out-root", root]
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=E)
        assert out.returncode == 0, out.stderr[-3000:]
        vdir = f"{root}/S1/{model}/signed/qq-{rule}__t-{temporal}"
        rf = json.load(open(f"{vdir}/refit.json"))
        pt = json.load(open(glob.glob(f"{vdir}/trainonly/*.json")[0]))
        assert rf["model"] == model and rf["qq"] == rule and rf["epochs"] == pt["best_epoch"] + 1
        if model != "lightgcn":
            assert rf["text_features"]["text_md5"] == TX.TEXT_MD5 and rf["text_features"]["emb_md5"] == TX.file_md5(TX.EMB_PATH)
        else:
            assert "text_features" not in rf
        if rule != "none":
            assert rf["qq_info"]["text_md5"] == TX.TEXT_MD5 and rf["qq_info"]["n_pairs"] > 0
    chk = subprocess.run([PY, "-I", f"{E}/check_records.py", root], capture_output=True, text=True, cwd=E)
    assert chk.returncode == 0 and "CHECK_OK" in chk.stdout, chk.stdout[-2000:] + chk.stderr[-2000:]
    shutil.rmtree(root)
    print(f"ok run_eedi end to end ({len(cases)} variants, grid point + refit), check_records: CHECK_OK")


def main():
    torch.set_num_threads(int(os.environ.get("EEDI_THREADS", "16")))
    torch.use_deterministic_algorithms(True)
    df = D.load_answers()
    d1 = D.build("S1", df=df)
    test_text_and_embeddings(df, d1)
    text_pairs, _ = test_text_graph(d1)
    test_text_jaccard(d1, text_pairs)
    test_all_rules(df)
    test_models()
    test_pca(d1)
    test_training(df)
    test_run_eedi_end_to_end()
    print("ALL TEXT TESTS PASSED")


if __name__ == "__main__":
    main()

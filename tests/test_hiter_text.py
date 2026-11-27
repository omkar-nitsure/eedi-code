"""HiTER-with-question-text tests (hiter-tproj, hiter-tpca, HiTER with the text question graphs). Run: python tests/test_hiter_text.py
(from ~/EEDI). CPU, float64.

1. hiter_init_std = the RMS of HiTER's xavier tables: equals an independent formula of torch's xavier_uniform (gain * sqrt(2 / (fan_in +
   fan_out))) and the empirical RMS of HiTER's question and student rows at the real sizes.
2. hiter-tproj = WSDM's own HiTER with SBERT question features: WSDM's LKGRLightGCNEncoder (InputEmbedding: xavier student table +
   bias-free projection of the question features; origin anchor, no attention) + log0_dot with the same parameters: outputs and gradients
   (student table, W, curvature), with / without question edges and edge weights, 1-3 layers, two curvatures. The projection starts with
   WSDM's distribution (torch Linear default: U(-1/sqrt(d), 1/sqrt(d))).
3. Models: hiter-tproj = HiTER with the layer-0 rows [students; X W^T] (signed, edge-weighted graph with question edges, two curvatures),
   = HiTER with question table W^T on one-hot X, same student rows as HiTER for the same seed; X a float64 buffer (no gradient, unchanged
   by an optimiser step), identical texts -> identical inputs, state_dict round trip, curvature clamp; flat limit -> lightgcn-tproj with
   the same parameters (error proportional to c). hiter-tpca = HiTER with the PCA rows (same student rows), float32 rows refused.
   make_model: q_feat guard, the hiter-tpca rows = pca_init at HiTER's scale, the hiter-tproj model = the class under the same seed.
4. PCA init at HiTER's scale on the real embeddings: float64, RMS = hiter_init_std(919, 64) = 0.0638, = the LightGCN PCA init times one
   factor (same components), and the LightGCN call (default arguments) still returns float32 at RMS 0.1.
5. Training on the real data (short runs; hiter-tproj / hiter-tpca / hiter with the text graphs; temporal modes): the first epoch's loss
   equals an independent recomputation (float64 BCE, temporal loss weights, ego L2 on [students; X W^T] / the PCA rows), determinism,
   test labels cannot reach the test predictions, recorded test metrics = metrics of the saved float32 logits, curvature recorded; refit
   mode.
6. run_eedi end to end (CPU, few epochs): grid point + refit for each HiTER text model / text graph; records carry the text provenance
   (text models), the text graph info (= that of the LightGCN text runs in outputs_text) and the curvature; check_records passes.
"""
import copy
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch_geometric.data import HeteroData

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, E)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_models import NQ, NU, H, random_graph  # noqa: E402

from eedi import data as D  # noqa: E402
from eedi import text as TX  # noqa: E402
from eedi import train as T  # noqa: E402
from eedi.graph import Graph  # noqa: E402
from eedi.metrics import evaluate  # noqa: E402
from eedi.models import (HiTER, HiTERTextPCA, HiTERTextProj, LightGCNTextProj, hiter_init_std, make_model,  # noqa: E402
                         pair_logits)

WSDM = "/users/onitsure/WSDM"
PY = sys.executable
DEV = torch.device("cpu")


def raises(fn):
    try:
        fn()
    except AssertionError:
        return True
    return False


# 1 ------------------------------------------------------------------------------------------------------------------------------------
def test_init_std():
    gain = math.sqrt(2.0)                                                   # calculate_gain("relu")
    for n, h in ((919, 64), (2854, 64), (NQ, H)):
        assert abs(hiter_init_std(n, h) - gain * math.sqrt(2.0 / ((h + 1) + n))) < 1e-15
    assert abs(hiter_init_std(919, 64) - 0.0637577) < 1e-6
    torch.manual_seed(0)
    m = HiTER(2854, 919, 64, 1)
    q, u = m.emb[2854:].detach(), m.emb[:2854].detach()
    rq, ru = q.pow(2).mean().sqrt().item(), u.pow(2).mean().sqrt().item()
    assert abs(rq / hiter_init_std(919, 64) - 1) < 0.01 and abs(ru / hiter_init_std(2854, 64) - 1) < 0.01, (rq, ru)
    assert q.abs().max().item() <= math.sqrt(3) * hiter_init_std(919, 64) + 1e-12
    print(f"ok hiter_init_std: = torch's xavier formula; HiTER question rows RMS {rq:.5f} vs {hiter_init_std(919, 64):.5f}, "
          f"student rows {ru:.5f} vs {hiter_init_std(2854, 64):.5f}")


# 2 ------------------------------------------------------------------------------------------------------------------------------------
def test_tproj_vs_wsdm():
    sys.path.insert(1, WSDM)
    from wsdm import lorentz as WL
    from wsdm.graph import QQ, QU, UQ
    from wsdm.models import Curvature, LKGRLightGCNEncoder
    u, q, y, w, qs, qd = random_graph(seed=5)
    F = 16
    X = torch.nn.functional.normalize(torch.randn(NQ, F, generator=torch.Generator().manual_seed(8), dtype=torch.float64), dim=1)
    n = 0
    for with_qq in (False, True):
        for ew in (None, w):
            for layers in (1, 2, 3):
                for c0 in (1.0, 0.37):
                    torch.manual_seed(100 + n)
                    data = HeteroData()
                    data["user"].x = torch.arange(NU)
                    data["question"].x = X                                         # real-valued question features
                    curv = Curvature(c0, trainable=True)
                    enc = LKGRLightGCNEncoder(data, H, layers, curv, norm="sym_joint", user_init="xavier", anchor=True, attention=False).double()
                    mine = HiTERTextProj(NU, NQ, H, layers, X, c_init=c0)
                    with torch.no_grad():
                        mine.user.copy_(enc.embed.user)
                        mine.proj.weight.copy_(enc.embed.question.weight)
                        mine.c.copy_(curv.c)
                    eid = {UQ: torch.stack([u, q]), QU: torch.stack([q, u])}
                    if with_qq:
                        eid[QQ] = torch.stack([torch.cat([qs, qd]), torch.cat([qd, qs])])
                    ewd = None if ew is None else {UQ: ew, QU: ew}
                    theirs = WL.logmap0(enc({"user": data["user"].x, "question": data["question"].x}, eid, ewd), curv())
                    got = mine(Graph(NU, NQ, u, q, None, ew, qs if with_qq else None, qd if with_qq else None))
                    tag = (with_qq, ew is None, layers, c0)
                    assert got.dtype == torch.float64 and torch.allclose(got, theirs, atol=1e-12, rtol=0), (tag, (got - theirs).abs().max())
                    pu, pq = torch.tensor([0, 5, 11]), torch.tensor([3, 7, 1])
                    assert torch.allclose(pair_logits(got, NU, pu, pq), (theirs[pu] * theirs[NU + pq]).sum(-1), atol=1e-12, rtol=0)
                    (got ** 2).sum().backward()
                    (theirs ** 2).sum().backward()
                    assert torch.allclose(mine.user.grad, enc.embed.user.grad, atol=1e-10, rtol=0), tag
                    assert torch.allclose(mine.proj.weight.grad, enc.embed.question.weight.grad, atol=1e-10, rtol=0), tag
                    assert torch.allclose(mine.c.grad, curv.c.grad, atol=1e-10, rtol=1e-10), (tag, mine.c.grad, curv.c.grad)
                    assert mine.proj.weight.grad.abs().sum() > 0
                    n += 1
    # the projection's initial distribution = WSDM's (torch Linear default), at the real sizes
    Xr = torch.nn.functional.normalize(torch.randn(919, 384, generator=torch.Generator().manual_seed(9)), dim=1)
    data = HeteroData()
    data["user"].x = torch.arange(50)
    data["question"].x = Xr
    torch.manual_seed(0)
    wsdm_w = LKGRLightGCNEncoder(data, 64, 1, Curvature(1.0, trainable=True), norm="sym_joint", user_init="xavier", anchor=True,
                                 attention=False).embed.question.weight.detach().double()
    torch.manual_seed(0)
    mine_w = HiTERTextProj(50, 919, 64, 1, Xr).proj.weight.detach()
    bound = 1 / math.sqrt(384)
    for wt in (wsdm_w, mine_w):
        assert wt.shape == (64, 384) and wt.abs().max().item() <= bound and abs(wt.std().item() / (bound / math.sqrt(3)) - 1) < 0.02
    print(f"ok hiter-tproj = WSDM LKGRLightGCNEncoder with projected question features + log0_dot: outputs and gradients "
          f"({n} configurations); projection init = WSDM's distribution (U(+-1/sqrt(384)))")


# 3 ------------------------------------------------------------------------------------------------------------------------------------
def test_models():
    u, q, y, w, qs, qd = random_graph(seed=7)
    g = Graph(NU, NQ, u, q, (2.0 * y - 1).float(), w, qs, qd)              # signed, edge-weighted, with question edges
    X = torch.nn.functional.normalize(torch.randn(NQ, 16, generator=torch.Generator().manual_seed(3)), dim=1)   # float32, as run_eedi
    std = hiter_init_std(NQ, H)
    for layers in (1, 2, 3):
        torch.manual_seed(11)
        hi = HiTER(NU, NQ, H, layers)
        torch.manual_seed(11)
        tp = HiTERTextProj(NU, NQ, H, layers, X)
        assert torch.equal(tp.user, hi.emb[:NU]), "hiter-tproj student rows differ from HiTER's for the same seed"
        assert sorted(nm for nm, _ in tp.named_parameters()) == ["c", "proj.weight", "user"]
        assert tp.q_feat.dtype == torch.float64 and not tp.q_feat.requires_grad and torch.equal(tp.q_feat, X.double())
        assert tp.proj.weight.dtype == torch.float64 and tp.proj.bias is None and tp.c.item() == 1.0
        e0 = tp.ego()
        assert e0.dtype == torch.float64 and torch.allclose(e0, torch.cat([tp.user, X.double() @ tp.proj.weight.t()]), atol=1e-15, rtol=0)
        ref = HiTER(NU, NQ, H, layers)
        for c in (1.0, 0.37):
            with torch.no_grad():
                tp.c.fill_(c)
                ref.emb.copy_(e0)
                ref.c.fill_(c)
            assert torch.equal(tp(g), ref(g)), (layers, c)
        with torch.no_grad():
            tp.c.fill_(1.0)
        # one-hot inputs: hiter-tproj = HiTER with question table W^T
        oh = HiTERTextProj(NU, NQ, H, layers, torch.eye(NQ))
        with torch.no_grad():
            oh.user.copy_(hi.emb[:NU])
            oh.proj.weight.copy_(hi.emb[NU:].t())
        assert torch.allclose(oh(g), hi(g), atol=1e-12, rtol=0)
        # gradients reach the student table, W and c; an optimiser step leaves X unchanged
        (tp(g) ** 2).sum().backward()
        assert tp.user.grad.abs().sum() > 0 and tp.proj.weight.grad.abs().sum() > 0 and torch.isfinite(tp.proj.weight.grad).all()
        assert tp.c.grad is not None and torch.isfinite(tp.c.grad).all() and tp.c.grad.abs().item() > 0
        w0, u0, x0 = tp.proj.weight.detach().clone(), tp.user.detach().clone(), tp.q_feat.clone()
        torch.optim.Adam(tp.parameters(), lr=1e-2).step()
        assert torch.equal(tp.q_feat, x0) and not torch.equal(tp.proj.weight, w0) and not torch.equal(tp.user, u0)
        # identical texts -> identical question inputs
        X2 = X.clone()
        X2[5] = X2[9]
        t2 = HiTERTextProj(NU, NQ, H, layers, X2)
        assert torch.equal(t2.ego()[NU + 5], t2.ego()[NU + 9])
        # state_dict round trip (the best-epoch snapshot in train.run) and the curvature clamp
        t3 = HiTERTextProj(NU, NQ, H, layers, X)
        t3.load_state_dict({k: v.clone() for k, v in tp.state_dict().items()})
        assert torch.equal(t3(g), tp(g))
        with torch.no_grad():
            t3.c.fill_(0.003)
        t3.clamp_curvature_()
        assert t3.c.item() == 0.01
        # flat limit: c -> 0 gives lightgcn-tproj with the same parameters (error proportional to c)
        lt = LightGCNTextProj(NU, NQ, H, layers, X).double()
        with torch.no_grad():
            lt.user.copy_(tp.user)
            lt.proj.weight.copy_(tp.proj.weight)
        flat = lt(g)
        err = {}
        for c in (1e-2, 1e-4):
            with torch.no_grad():
                tp.c.fill_(c)
            out = tp(g)
            assert torch.all(out[:, 0] == 0)
            err[c] = (out[:, 1:] - flat).abs().max().item()
        assert err[1e-2] < 2e-3 and err[1e-4] < 2e-5 and 50 < err[1e-2] / err[1e-4] < 200, (layers, err)
        # hiter-tpca
        q_init = torch.from_numpy(TX.pca_init(X.numpy(), H, init_std=std, dtype=np.float64))
        torch.manual_seed(11)
        pc = HiTERTextPCA(NU, NQ, H, layers, q_init)
        assert torch.equal(pc.emb[:NU], hi.emb[:NU]) and torch.equal(pc.emb[NU:], q_init) and pc.emb.dtype == torch.float64
        with torch.no_grad():
            ref.emb.copy_(pc.emb)
            ref.c.copy_(pc.c)
        assert torch.equal(pc(g), ref(g))
        assert raises(lambda: HiTERTextPCA(NU, NQ, H, layers, q_init.float()))
    # make_model
    for name in ("hiter-tproj", "hiter-tpca"):
        assert raises(lambda: make_model(name, NU, NQ, H, 2)), f"make_model accepted {name} without q_feat"
    assert raises(lambda: make_model("hiter", NU, NQ, H, 2, q_feat=X)), "make_model accepted q_feat for hiter"
    m = make_model("hiter-tpca", NU, NQ, H, 2, q_feat=X)
    assert isinstance(m, HiTERTextPCA) and torch.equal(m.emb[NU:], torch.from_numpy(TX.pca_init(X.numpy(), H, init_std=std, dtype=np.float64)))
    torch.manual_seed(5)
    m1 = make_model("hiter-tproj", NU, NQ, H, 2, q_feat=X)
    torch.manual_seed(5)
    m2 = HiTERTextProj(NU, NQ, H, 2, X)
    assert isinstance(m1, HiTERTextProj) and all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
    print(f"ok models: hiter-tproj = HiTER on [students; X W^T] (and on one-hot X), same student rows as HiTER, X a fixed float64 buffer, "
          f"gradients, clamp, state_dict, flat limit -> lightgcn-tproj (error {err[1e-2]:.1e} at c = 1e-2, {err[1e-4]:.1e} at 1e-4); "
          f"hiter-tpca = HiTER with the PCA rows; make_model guards")


# 4 ------------------------------------------------------------------------------------------------------------------------------------
def test_pca_scale(d1):
    X = TX.load_embeddings(d1["question_ids"])
    std = hiter_init_std(len(X), 64)
    z = TX.pca_init(X, 64, init_std=std, dtype=np.float64)
    assert z.dtype == np.float64 and z.shape == (919, 64) and abs(np.sqrt(np.mean(z ** 2)) - std) < 1e-12
    zl = TX.pca_init(X, 64)                                                 # the LightGCN call
    assert zl.dtype == np.float32 and abs(np.sqrt(np.mean(zl.astype(np.float64) ** 2)) - TX.INIT_STD) < 1e-6
    assert np.allclose(z * (TX.INIT_STD / std), zl, atol=1e-7, rtol=0), np.abs(z * (TX.INIT_STD / std) - zl).max()
    m = make_model("hiter-tpca", 10, len(X), 64, 1, q_feat=torch.from_numpy(X))
    assert torch.equal(m.emb[10:], torch.from_numpy(z))
    print(f"ok PCA init at HiTER's scale: float64, RMS {std:.5f} (= HiTER's question table), = the LightGCN PCA init x {std / TX.INIT_STD:.4f}; "
          f"LightGCN call unchanged (float32, RMS 0.1)")


# 5 ------------------------------------------------------------------------------------------------------------------------------------
def short(st, model, q_feat, epochs=6, eval_every=3, **kw):
    return T.run(st, model, 2, 1e-2, 1e-4, epochs=epochs, eval_every=eval_every, q_feat=q_feat, **kw)


def test_training(df):
    for rule, model, temporal, unit in (("text", "hiter-tproj", "loss", "month"), ("text-jaccard", "hiter-tpca", "edge", "month"),
                                        ("none", "hiter-tproj", "none", None), ("text", "hiter", "loss", "month")):
        d = D.build("S1", rule, df=df)
        s = D.stage(d, "trainonly")
        st = T.StageTensors(d, s, "signed", temporal, unit, DEV)
        q_feat = torch.from_numpy(TX.load_embeddings(d["question_ids"])) if model != "hiter" else None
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
        p = torch.sigmoid(pair_logits(z, st.nu, uu, qq))
        bce = -(yy * torch.log(p) + (1 - yy) * torch.log(1 - p))
        wt = st.loss_w[sup].double() if temporal == "loss" else torch.ones_like(bce)
        e0 = torch.cat([m.user, q_feat.double() @ m.proj.weight.t()]) if model == "hiter-tproj" else m.emb
        if model == "hiter-tpca":
            assert torch.equal(e0[st.nu:], torch.from_numpy(TX.pca_init(q_feat.numpy(), 64, init_std=hiter_init_std(st.nq, 64), dtype=np.float64)))
        expected = (wt * bce).mean() + 1e-4 * ((e0[uu] ** 2).sum() + (e0[st.nu + qq] ** 2).sum()) / len(uu)
        assert abs(r["curve"][0]["loss"] - expected.item()) < 1e-9, (rule, model, r["curve"][0]["loss"], expected.item())
        # determinism; recorded metrics = saved logits; curvature recorded
        r1, r2 = short(st, model, q_feat), short(st, model, q_feat)
        assert np.array_equal(r1["test_logits"], r2["test_logits"]) and r1["curve"] == r2["curve"], "not deterministic"
        assert r1["test_logits"].dtype == np.float32 and np.isfinite(r1["test_logits"]).all()
        mm = evaluate(d["user_ids"][d["u"][s["test"]]], d["y"][s["test"]], r1["test_logits"].astype(np.float64))
        assert all(mm[k] == r1["test"][k] for k in ("acc_student", "acc_pooled", "auc"))
        assert "curvature_c" in r1 and r1["curvature_c"] >= 0.01 and r1["diverged_at_epoch"] is None
        # test labels cannot reach the test predictions
        d_perm = copy.copy(d)
        yp = d["y"].copy()
        yp[s["test"]] = np.random.default_rng(0).permutation(yp[s["test"]])
        d_perm["y"] = yp
        r3 = short(T.StageTensors(d_perm, s, "signed", temporal, unit, DEV), model, q_feat)
        assert np.array_equal(r1["test_logits"], r3["test_logits"]) and r1["curve"] == r3["curve"]
        print(f"  ok {model} qq-{rule} t-{temporal}: loss formula, determinism, label independence, recorded = saved metrics, "
              f"c = {r1['curvature_c']:.4f}")
    st = T.StageTensors(d, D.stage(d, "refit"), "signed", "loss", "month", DEV)
    for model in ("hiter-tproj", "hiter-tpca"):
        r = short(st, model, torch.from_numpy(TX.load_embeddings(d["question_ids"])), epochs=4, use_last_epoch=True)
        assert r["best_epoch"] == 3 and r["curve"] == [] and "curvature_c" in r
    print("ok training on the real data")


# 6 ------------------------------------------------------------------------------------------------------------------------------------
def test_run_eedi_end_to_end():
    root = tempfile.mkdtemp(prefix="eedi_hiter_text_e2e_")
    os.makedirs(f"{root}/S1")
    for f in ("pairs_test.npz", "pairs_val.npz", "data.json", "baselines.json"):
        os.symlink(f"{E}/outputs/S1/{f}", f"{root}/S1/{f}")
    cases = (("hiter-tproj", "text", "loss-month"), ("hiter-tpca", "text-jaccard", "none"), ("hiter", "text", "edge-month"),
             ("hiter", "text-jaccard", "loss-month"), ("hiter-tpca", "none", "edge-month"), ("hiter-tproj", "none", "none"))
    for model, rule, temporal in cases:
        cmd = [PY, f"{E}/run_eedi.py", "variant", "--setting", "S1", "--model", model, "--design", "signed", "--qq", rule, "--temporal",
               temporal, "--layers", "1", "--lrs", "0.001", "--l2s", "0.0001", "--epochs", "12", "--threads", os.environ.get("EEDI_THREADS", "8"),
               "--out-root", root]
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=E)
        assert out.returncode == 0, out.stderr[-3000:]
        vdir = f"{root}/S1/{model}/signed/qq-{rule}__t-{temporal}"
        rf = json.load(open(f"{vdir}/refit.json"))
        pt = json.load(open(glob.glob(f"{vdir}/trainonly/*.json")[0]))
        assert rf["model"] == pt["model"] == model and rf["qq"] == rule and rf["epochs"] == pt["best_epoch"] + 1
        assert "curvature_c" in rf and "curvature_c" in pt and rf["diverged_at_epoch"] is None
        if model != "hiter":
            assert rf["text_features"]["text_md5"] == TX.TEXT_MD5 and rf["text_features"]["emb_md5"] == TX.file_md5(TX.EMB_PATH)
            assert rf["text_features"]["sbert_model"] == "all-MiniLM-L6-v2"
        else:
            assert "text_features" not in rf
        if rule != "none":
            ref = json.load(open(f"{E}/outputs_text/S1/lightgcn/signed/qq-{rule}__t-none/refit.json"))["qq_info"]
            assert rf["qq_info"] == pt["qq_info"] == ref, (rule, rf["qq_info"], ref)
        else:
            assert rf["qq_info"] == {}
    chk = subprocess.run([PY, "-I", f"{E}/check_records.py", root], capture_output=True, text=True, cwd=E)
    assert chk.returncode == 0 and "CHECK_OK" in chk.stdout, chk.stdout[-2000:] + chk.stderr[-2000:]
    shutil.rmtree(root)
    print(f"ok run_eedi end to end ({len(cases)} variants, grid point + refit; text graph info = the LightGCN text runs'), "
          f"check_records: CHECK_OK")


def main():
    torch.set_num_threads(int(os.environ.get("EEDI_THREADS", "16")))
    torch.use_deterministic_algorithms(True)
    test_init_std()
    test_tproj_vs_wsdm()
    test_models()
    df = D.load_answers()
    d1 = D.build("S1", df=df)
    test_pca_scale(d1)
    test_training(df)
    test_run_eedi_end_to_end()
    print("ALL HITER TEXT TESTS PASSED")


if __name__ == "__main__":
    main()

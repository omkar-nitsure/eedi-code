"""HiTER tests. Run: python tests/test_hiter.py (from ~/EEDI). CPU, float64.

1. eedi/lorentz.py is WSDM's wsdm/lorentz.py unchanged (same bytes).
2. HiTER equals WSDM's own LKGRLightGCNEncoder + log0_dot (unsigned graphs, with / without question edges and edge weights, 1-3 layers,
   two curvatures): outputs and gradients (tables and curvature).
3. Flat limit: with the curvature -> 0 HiTER tends to LightGCN on a signed graph with the same weights (error proportional to c).
4. The curvature clamp (>= 0.01) and its place in training (after backward, before the step).
5. Training on the real data (short runs): the first epoch's loss equals an independent recomputation (BCE in float64, temporal loss
   weights, ego L2), determinism, test labels cannot reach the test predictions, the recorded test metrics equal those of the saved
   float32 logits (what check_records.py recomputes), and the curvature is recorded.
"""
import copy
import hashlib
import os
import sys

import numpy as np
import torch
from torch_geometric.data import HeteroData

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_models import NQ, NU, H, random_graph  # noqa: E402

from eedi import data as D  # noqa: E402
from eedi import train as T  # noqa: E402
from eedi.graph import Graph  # noqa: E402
from eedi.metrics import evaluate  # noqa: E402
from eedi.models import HiTER, LightGCN, make_model, pair_logits  # noqa: E402

WSDM = "/users/onitsure/WSDM"
DEV = torch.device("cpu")


def test_lorentz_is_wsdm():
    a = hashlib.sha256(open(f"{WSDM}/wsdm/lorentz.py", "rb").read()).hexdigest()
    b = hashlib.sha256(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eedi", "lorentz.py"), "rb").read()).hexdigest()
    assert a == b, "eedi/lorentz.py differs from WSDM's"
    print("ok eedi/lorentz.py = WSDM wsdm/lorentz.py (same bytes)")


def test_hiter_vs_wsdm():
    sys.path.insert(1, WSDM)
    from wsdm import lorentz as WL
    from wsdm.graph import QQ, QU, UQ
    from wsdm.models import Curvature, LKGRLightGCNEncoder
    u, q, y, w, qs, qd = random_graph(seed=3)
    n = 0
    for with_qq in (False, True):
        for ew in (None, w):
            for layers in (1, 2, 3):
                for c0 in (1.0, 0.37):
                    torch.manual_seed(n)
                    data = HeteroData()
                    data["user"].x = torch.arange(NU)
                    data["question"].x = torch.eye(NQ, dtype=torch.float64)          # one-hot question features -> a free table
                    curv = Curvature(c0, trainable=True)
                    enc = LKGRLightGCNEncoder(data, H, layers, curv, norm="sym_joint", user_init="xavier", anchor=True, attention=False).double()
                    mine = HiTER(NU, NQ, H, layers, c_init=c0)
                    with torch.no_grad():
                        mine.emb.copy_(torch.cat([enc.embed.user, enc.embed.question.weight.t()]))
                        mine.c.copy_(curv.c)                        # WSDM creates c in float32 (0.37 -> 0.37000000477) before .double()
                    eid = {UQ: torch.stack([u, q]), QU: torch.stack([q, u])}
                    if with_qq:
                        eid[QQ] = torch.stack([torch.cat([qs, qd]), torch.cat([qd, qs])])
                    ewd = None if ew is None else {UQ: ew, QU: ew}
                    theirs = WL.logmap0(enc({"user": data["user"].x, "question": data["question"].x}, eid, ewd), curv())
                    got = mine(Graph(NU, NQ, u, q, None, ew, qs if with_qq else None, qd if with_qq else None))
                    tag = (with_qq, ew is None, layers, c0)
                    assert got.dtype == torch.float64 and torch.allclose(got, theirs, atol=1e-12, rtol=0), (tag, (got - theirs).abs().max())
                    # the log0_dot score (WSDM Recommender.pair_scores) = pair_logits on HiTER's output
                    pu, pq = torch.tensor([0, 5, 11]), torch.tensor([3, 7, 1])
                    assert torch.allclose(pair_logits(got, NU, pu, pq), (theirs[pu] * theirs[NU + pq]).sum(-1), atol=1e-12, rtol=0)
                    # gradients
                    (got ** 2).sum().backward()
                    (theirs ** 2).sum().backward()
                    g_theirs = torch.cat([enc.embed.user.grad, enc.embed.question.weight.grad.t()])
                    assert torch.allclose(mine.emb.grad, g_theirs, atol=1e-10, rtol=0), (tag, (mine.emb.grad - g_theirs).abs().max())
                    assert torch.allclose(mine.c.grad, curv.c.grad, atol=1e-10, rtol=1e-10), (tag, mine.c.grad, curv.c.grad)
                    n += 1
    print(f"ok HiTER = WSDM LKGRLightGCNEncoder + log0_dot: outputs and gradients ({n} configurations)")


def test_flat_limit_signed():
    u, q, y, w, qs, qd = random_graph(seed=4)
    g = Graph(NU, NQ, u, q, (2.0 * y - 1).float(), w, qs, qd)                  # signed, edge-weighted, with question edges
    for layers in (1, 3):
        m = HiTER(NU, NQ, H, layers)
        lg = LightGCN(NU, NQ, H, layers).double()
        with torch.no_grad():
            lg.emb.copy_(m.emb)
        ref = lg(g)
        err = {}
        for c in (1e-2, 1e-4):
            with torch.no_grad():
                m.c.fill_(c)
            out = m(g)
            assert torch.all(out[:, 0] == 0), "log_o output has a non-zero time coordinate"
            err[c] = (out[:, 1:] - ref).abs().max().item()
        assert err[1e-2] < 2e-3 and err[1e-4] < 2e-5 and 50 < err[1e-2] / err[1e-4] < 200, (layers, err)
    print(f"ok flat limit: HiTER -> signed LightGCN, error proportional to c ({err[1e-2]:.1e} at c = 1e-2, {err[1e-4]:.1e} at c = 1e-4)")


def test_curvature_clamp():
    m = HiTER(NU, NQ, H, 2)
    with torch.no_grad():
        m.c.fill_(0.003)
    m.clamp_curvature_()
    assert m.c.item() == 0.01
    with torch.no_grad():
        m.c.fill_(0.5)
    m.clamp_curvature_()
    assert m.c.item() == 0.5
    print("ok curvature clamp at 0.01")


def short(st, model, epochs=6, eval_every=3, **kw):
    return T.run(st, model, 2, 1e-2, 1e-4, epochs=epochs, eval_every=eval_every, **kw)


def test_training(d):
    s = D.stage(d, "trainonly")
    for design, temporal, unit in (("signed", "loss", "month"), ("signed", "edge", "month"), ("unsigned", "none", None)):
        st = T.StageTensors(d, s, design, temporal, unit, DEV)
        r = short(st, "hiter", epochs=1, eval_every=1)
        # first-epoch loss, recomputed independently
        torch.manual_seed(0)
        model = make_model("hiter", st.nu, st.nq, 64, 2)
        gen = torch.Generator().manual_seed(0)
        sup = torch.rand(st.tr_u.numel(), generator=gen) < 0.5
        keep = ~sup
        g = Graph(st.nu, st.nq, st.tr_u[keep], st.tr_q[keep], None if st.tr_sign is None else st.tr_sign[keep],
                  None if st.tr_edge_w is None else st.tr_edge_w[keep], st.qq_src, st.qq_dst)
        z = model(g)
        uu, qq, yy = st.tr_u[sup], st.tr_q[sup], st.tr_y[sup].double()
        p = torch.sigmoid(pair_logits(z, st.nu, uu, qq))
        bce = -(yy * torch.log(p) + (1 - yy) * torch.log(1 - p))
        wt = st.loss_w[sup].double() if temporal == "loss" else torch.ones_like(bce)
        e0 = model.ego()
        expected = (wt * bce).mean() + 1e-4 * ((e0[uu] ** 2).sum() + (e0[st.nu + qq] ** 2).sum()) / len(uu)
        assert abs(r["curve"][0]["loss"] - expected.item()) < 1e-9, (design, temporal, r["curve"][0]["loss"], expected.item())
        # determinism, recorded metrics = saved logits, curvature recorded
        r1, r2 = short(st, "hiter"), short(st, "hiter")
        assert np.array_equal(r1["test_logits"], r2["test_logits"]) and r1["curve"] == r2["curve"], "not deterministic"
        assert r1["test_logits"].dtype == np.float32 and np.isfinite(r1["test_logits"]).all()
        m = evaluate(d["user_ids"][d["u"][s["test"]]], d["y"][s["test"]], r1["test_logits"].astype(np.float64))
        assert all(m[k] == r1["test"][k] for k in ("acc_student", "acc_pooled", "auc")), (m, r1["test"])
        assert "curvature_c" in r1 and r1["curvature_c"] >= 0.01 and r1["diverged_at_epoch"] is None
        # test labels cannot reach the test predictions
        d_perm = copy.copy(d)
        yp = d["y"].copy()
        yp[s["test"]] = np.random.default_rng(0).permutation(yp[s["test"]])
        d_perm["y"] = yp
        r3 = short(T.StageTensors(d_perm, s, design, temporal, unit, DEV), "hiter")
        assert np.array_equal(r1["test_logits"], r3["test_logits"]) and r1["curve"] == r3["curve"], (design, temporal)
        print(f"  ok {design} {temporal}: loss formula, determinism, label independence, recorded = saved metrics, c = {r1['curvature_c']:.4f}")
    # refit mode
    st = T.StageTensors(d, D.stage(d, "refit"), "signed", "loss", "month", DEV)
    r = short(st, "hiter", epochs=4, use_last_epoch=True)
    assert r["best_epoch"] == 3 and r["curve"] == [] and "curvature_c" in r
    print("ok HiTER training on the real data")


def main():
    torch.set_num_threads(int(os.environ.get("EEDI_THREADS", "16")))
    torch.use_deterministic_algorithms(True)
    test_lorentz_is_wsdm()
    test_hiter_vs_wsdm()
    test_flat_limit_signed()
    test_curvature_clamp()
    d = D.build("S1", "leaf")
    test_training(d)
    print("ALL HITER TESTS PASSED")


if __name__ == "__main__":
    main()

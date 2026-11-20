"""Training tests on the real data (CPU, short runs): the loss formula, determinism, the hold-out, temporal weights per stage, refit,
and label independence (no test or validation label can reach the test predictions). Run: python tests/test_train.py (from ~/EEDI)."""
import copy
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eedi import data as D  # noqa: E402
from eedi import train as T  # noqa: E402
from eedi.models import make_model, pair_logits  # noqa: E402

DEV = torch.device("cpu")


def short(st, model="lightgcn", layers=2, lr=1e-2, l2=1e-4, epochs=12, eval_every=5, **kw):
    return T.run(st, model, layers, lr, l2, epochs=epochs, eval_every=eval_every, **kw)


def test_loss_formula(d, s):
    for temporal, unit in (("none", None), ("loss", "week"), ("edge", "month")):
        for design in T.DESIGNS:
            st = T.StageTensors(d, s, design, temporal, unit, DEV)
            r = short(st, "jgcf", epochs=1, eval_every=1)
            # recompute the first epoch's loss independently
            torch.manual_seed(0)
            model = make_model("jgcf", st.nu, st.nq, 64, 2)
            gen = torch.Generator().manual_seed(0)
            sup = torch.rand(st.tr_u.numel(), generator=gen) < 0.5
            keep = ~sup
            from eedi.graph import Graph
            g = Graph(st.nu, st.nq, st.tr_u[keep], st.tr_q[keep], None if st.tr_sign is None else st.tr_sign[keep],
                      None if st.tr_edge_w is None else st.tr_edge_w[keep], st.qq_src, st.qq_dst)
            z = model(g)
            u, q, y = st.tr_u[sup], st.tr_q[sup], st.tr_y[sup].double()
            x = pair_logits(z, st.nu, u, q).double()
            p = torch.sigmoid(x)
            bce = -(y * torch.log(p) + (1 - y) * torch.log(1 - p))
            w = st.loss_w[sup].double() if temporal == "loss" else torch.ones_like(bce)
            e0 = model.ego().double()
            reg = (e0[u] ** 2).sum() / len(u) + (e0[st.nu + q] ** 2).sum() / len(u)
            expected = (w * bce).mean() + 1e-4 * reg
            assert abs(r["curve"][0]["loss"] - expected.item()) < 1e-5, (temporal, design, r["curve"][0]["loss"], expected.item())
            assert abs(sup.float().mean().item() - 0.5) < 0.01
    print("ok loss formula (BCE, temporal loss weights, ego L2) and hold-out fraction")


def test_weights_per_stage(d):
    s_tr, s_rf = D.stage(d, "trainonly"), D.stage(d, "refit")
    st = T.StageTensors(d, s_tr, "signed", "loss", "week", DEV)
    exp = D.temporal_weights(d["t_val_ref"][d["u"][s_tr["train"]]], d["t"][s_tr["train"]], "week")
    assert np.allclose(st.loss_w.numpy(), exp) and st.tr_edge_w is None
    st = T.StageTensors(d, s_tr, "signed", "edge", "month", DEV)
    exp_tr = D.temporal_weights(d["t_val_ref"][d["u"][s_tr["train"]]], d["t"][s_tr["train"]], "month")
    exp_te = D.temporal_weights(d["t_test_ref"][d["u"][s_tr["test_graph"]]], d["t"][s_tr["test_graph"]], "month")
    assert np.allclose(st.tr_edge_w.numpy(), exp_tr) and st.loss_w is None
    assert np.allclose(st.test_graph.a[:len(s_tr["test_graph"])].numpy(), exp_te)
    assert np.allclose(st.val_graph.a[:len(s_tr["train"])].numpy(), exp_tr)
    # signs: +1 correct, -1 wrong, on both directions of every answer edge
    n = len(s_tr["test_graph"])
    sg = st.test_graph.s
    assert torch.equal(sg[:n], sg[n:2 * n]) and torch.equal(sg[:n], torch.from_numpy(2.0 * d["y"][s_tr["test_graph"]] - 1).float())
    st = T.StageTensors(d, s_rf, "unsigned", "edge", "week", DEV)
    exp = D.temporal_weights(d["t_test_ref"][d["u"][s_rf["train"]]], d["t"][s_rf["train"]], "week")
    assert np.allclose(st.tr_edge_w.numpy(), exp) and st.test_graph.s is None
    if (~d["is_eval_user"]).any():
        others = ~d["is_eval_user"][d["u"][s_rf["train"]]]
        assert (st.tr_edge_w.numpy()[others] == 1).all()
    print("ok temporal weights and signs per stage")


def test_determinism_and_label_independence(d, s_name):
    s = D.stage(d, s_name)
    refit = s_name == "refit"
    for design, temporal, unit, model in (("signed", "edge", "week", "lightgcn"), ("unsigned", "loss", "month", "jgcf"), ("signed", "none", None, "jgcf")):
        st = T.StageTensors(d, s, design, temporal, unit, DEV)
        r1 = short(st, model, use_last_epoch=refit)
        r2 = short(st, model, use_last_epoch=refit)
        assert np.array_equal(r1["test_logits"], r2["test_logits"]) and r1["curve"] == r2["curve"], "not deterministic"
        # shuffle the test labels: the test logits must not change
        d_perm = copy.copy(d)
        y = d["y"].copy()
        rng = np.random.default_rng(0)
        y[s["test"]] = rng.permutation(y[s["test"]])
        d_perm["y"] = y
        st_p = T.StageTensors(d_perm, s, design, temporal, unit, DEV)
        r3 = short(st_p, model, use_last_epoch=refit)
        assert np.array_equal(r1["test_logits"], r3["test_logits"]), f"test labels reach the test predictions ({design}, {temporal})"
        assert r1["curve"] == r3["curve"]
        if not refit:
            # shuffle the validation labels: training (losses) unchanged; only the selection may move
            y2 = d["y"].copy()
            y2[s["val"]] = rng.permutation(y2[s["val"]])
            d_v = copy.copy(d)
            d_v["y"] = y2
            r4 = short(T.StageTensors(d_v, s, design, temporal, unit, DEV), model)
            assert [c["loss"] for c in r4["curve"]] == [c["loss"] for c in r1["curve"]], "validation labels change training"
    print(f"ok determinism and label independence ({s_name})")


def test_refit_length(d):
    s = D.stage(d, "refit")
    st = T.StageTensors(d, s, "signed", "none", None, DEV)
    r = short(st, "lightgcn", epochs=7, use_last_epoch=True)
    assert r["best_epoch"] == 6 and r["curve"] == [] and r["val"] is None
    print("ok refit uses the last of `epochs` epochs")


def main():
    torch.set_num_threads(int(os.environ.get("EEDI_THREADS", "16")))
    torch.use_deterministic_algorithms(True)
    df = D.load_answers()
    for setting in D.SETTINGS:
        d = D.build(setting, "leaf", df=df)
        print(f"--- {setting}")
        test_loss_formula(d, D.stage(d, "trainonly"))
        test_weights_per_stage(d)
        test_determinism_and_label_independence(d, "trainonly")
        test_determinism_and_label_independence(d, "refit")
        test_refit_length(d)
    print("ALL TRAINING TESTS PASSED")


if __name__ == "__main__":
    main()

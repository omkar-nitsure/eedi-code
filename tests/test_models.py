"""Graph and encoder tests: the copied code equals the WSDM / WWW originals, signs and edge weights equal a dense-matrix reference.
Run: python tests/test_models.py (from ~/EEDI). CPU, float32 (and float64 for the dense references)."""
import os
import sys

import torch
from torch_geometric.data import HeteroData

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eedi.graph import Graph  # noqa: E402
from eedi.models import JGCF, LightGCN, pair_logits  # noqa: E402

torch.manual_seed(0)
NU, NQ, H = 37, 23, 8


def random_graph(n_edges=150, n_qq=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randperm(NU * NQ, generator=g)[:n_edges]
    u, q = keys // NQ, keys % NQ
    y = torch.randint(0, 2, (n_edges,), generator=g)
    w = torch.rand(n_edges, generator=g) * 0.9 + 0.1
    pairs = torch.combinations(torch.arange(NQ), 2)
    pq = pairs[torch.randperm(len(pairs), generator=g)[:n_qq]]
    return u, q, y, w, pq[:, 0], pq[:, 1]


def wsdm_graph(u, q, qs, qd, w=None):
    sys.path.insert(1, "/users/onitsure/WSDM")
    from wsdm.graph import QQ, QU, UQ
    from wsdm.graph import Graph as WGraph
    eid = {UQ: torch.stack([u, q]), QU: torch.stack([q, u]), QQ: torch.stack([torch.cat([qs, qd]), torch.cat([qd, qs])])}
    ew = None if w is None else {UQ: w, QU: w}
    return WGraph(eid, NU, NQ, ew)


def dense_operator(u, q, sign, w, qs, qd, kind, dtype=torch.float64):
    """Reference: the normalised (signed, weighted) adjacency as a dense matrix over the global index."""
    n = NU + NQ
    A = {r: torch.zeros(n, n, dtype=dtype) for r in range(3)}                  # A[r][v, j] = weight of message j -> v in relation r
    a = torch.ones(len(u), dtype=dtype) if w is None else w.to(dtype)
    s = torch.ones(len(u), dtype=dtype) if sign is None else sign.to(dtype)
    for k in range(len(u)):
        A[0][NU + q[k], u[k]] += a[k]       # ANS: student -> question
        A[1][u[k], NU + q[k]] += a[k]       # REV
    for i, j in zip(qs.tolist(), qd.tolist()):
        A[2][NU + j, NU + i] += 1.0
        A[2][NU + i, NU + j] += 1.0
    S = torch.zeros(n, n, dtype=dtype)                                         # signs of the answer messages
    S[NU + q, u] = s
    S[u, NU + q] = s
    sgn = {0: S, 1: S, 2: None}
    out = torch.zeros(n, n, dtype=dtype)
    if kind == "sym_joint":
        At = A[0] + A[1] + A[2]
        d = At.sum(1)
        dinv = torch.where(d > 0, d.rsqrt(), torch.zeros_like(d))
        for r in range(3):
            M = dinv[:, None] * A[r] * dinv[None, :]
            out += M if sgn[r] is None else M * torch.where(A[r] > 0, sgn[r], torch.ones_like(M))
    else:
        for r in range(3):
            din, dout = A[r].sum(1), A[r].sum(0)                                # in-degree of v, out-degree of j within relation r
            M = torch.where(A[r] > 0, A[r] / (din[:, None].clamp(min=1e-30).sqrt() * dout[None, :].clamp(min=1e-30).sqrt()), torch.zeros_like(A[r]))
            out += M if sgn[r] is None else M * torch.where(A[r] > 0, sgn[r], torch.ones_like(M))
    return out


def test_graph_vs_wsdm():
    u, q, y, w, qs, qd = random_graph()
    for ew in (None, w):
        mine = Graph(NU, NQ, u, q, None, ew, qs, qd)
        theirs = wsdm_graph(u, q, qs, qd, ew)
        assert torch.equal(mine.src, theirs.src) and torch.equal(mine.dst, theirs.dst) and torch.equal(mine.rel, theirs.rel)
        for kind in ("sym_joint", "sym_relation"):
            wm = mine.weights(kind)
            wt, _ = theirs.weights(kind)
            assert torch.equal(wm, wt), (kind, ew is None, (wm - wt).abs().max())
            x = torch.randn(NU + NQ, H)
            assert torch.equal(mine.propagate(x, wm), theirs.propagate(x, wt))


def test_signed_weighted_vs_dense():
    u, q, y, w, qs, qd = random_graph(seed=1)
    sign = (2.0 * y - 1.0)
    x = torch.randn(NU + NQ, H, dtype=torch.float64)
    for sg in (None, sign):
        for ew in (None, w):
            for with_qq in (True, False):
                g = Graph(NU, NQ, u, q, sg, ew, qs if with_qq else None, qd if with_qq else None)
                for kind in ("sym_joint", "sym_relation"):
                    ref = dense_operator(u, q, sg, ew, qs if with_qq else torch.zeros(0, dtype=torch.long),
                                         qd if with_qq else torch.zeros(0, dtype=torch.long), kind) @ x
                    got = g.propagate(x, g.weights(kind, torch.float64))
                    assert torch.allclose(got, ref, atol=1e-12), (kind, sg is None, ew is None, with_qq, (got - ref).abs().max())
    # signed weights = sign x unsigned weights (same degrees)
    g0, g1 = Graph(NU, NQ, u, q, None, w, qs, qd), Graph(NU, NQ, u, q, sign, w, qs, qd)
    for kind in ("sym_joint", "sym_relation"):
        s_full = torch.cat([sign, sign, torch.ones(2 * len(qs))])
        assert torch.equal(g1.weights(kind), s_full * g0.weights(kind))


def test_lightgcn_vs_wsdm():
    sys.path.insert(1, "/users/onitsure/WSDM")
    from wsdm.graph import QQ, QU, UQ
    from wsdm.models import LightGCNEncoder
    u, q, y, w, qs, qd = random_graph(seed=2)
    for with_qq in (False, True):
        for ew in (None, w):
            for layers in (1, 2, 3):
                data = HeteroData()
                data["user"].x = torch.arange(NU)
                data["question"].x = torch.eye(NQ)                                  # one-hot question features -> a free table
                enc = LightGCNEncoder(data, H, layers)
                mine = LightGCN(NU, NQ, H, layers)
                with torch.no_grad():
                    mine.emb.copy_(torch.cat([enc.embed.user, enc.embed.question.weight.t()]))
                eid = {UQ: torch.stack([u, q]), QU: torch.stack([q, u])}
                if with_qq:
                    eid[QQ] = torch.stack([torch.cat([qs, qd]), torch.cat([qd, qs])])
                ewd = None if ew is None else {UQ: ew, QU: ew}
                theirs = enc({"user": data["user"].x, "question": data["question"].x}, eid, ewd)
                got = mine(Graph(NU, NQ, u, q, None, ew, qs if with_qq else None, qd if with_qq else None))
                assert torch.allclose(got, theirs, atol=1e-7, rtol=0), (with_qq, ew is None, layers, (got - theirs).abs().max())


def test_jgcf_vs_www():
    sys.path.insert(1, "/users/onitsure/WWW")
    import torch_geometric.transforms as T
    from teaqr.data import QQ, UQ
    from teaqr.model import JGCFEncoder
    u, q, y, w, qs, qd = random_graph(seed=3)
    for with_qq in (False, True):
        for K in (1, 2, 3):
            data = HeteroData()
            data["user"].x = torch.arange(NU)
            data["question"].x = torch.arange(NQ)                                   # one-hot as indices (WWW InputProjection)
            data[UQ].edge_index = torch.stack([u, q])
            if with_qq:
                data[QQ].edge_index = torch.stack([qs, qd])
            data = T.ToUndirected()(data)
            enc = JGCFEncoder(H, data, K=K)
            mine = JGCF(NU, NQ, H, K=K)
            with torch.no_grad():
                mine.user.weight.copy_(enc.proj.lins["user"].weight)
                mine.question.weight.copy_(enc.proj.lins["question"].weight)
            theirs = enc(data.x_dict, data.edge_index_dict)
            got = mine(Graph(NU, NQ, u, q, None, None, qs if with_qq else None, qd if with_qq else None))
            assert torch.allclose(got[:NU], theirs["user"], atol=1e-6, rtol=0), (with_qq, K, (got[:NU] - theirs["user"]).abs().max())
            assert torch.allclose(got[NU:], theirs["question"], atol=1e-6, rtol=0), (with_qq, K, (got[NU:] - theirs["question"]).abs().max())


def test_pair_logits_and_init():
    m = LightGCN(NU, NQ, H, 2)
    assert abs(m.emb.std().item() - 0.1) < 0.02
    j = JGCF(NU, NQ, H, 2)
    e = j.ego()
    assert e.shape == (NU + NQ, H)
    assert e[:NU].abs().max() <= 1 / NU ** 0.5 + 1e-7 and e[NU:].abs().max() <= 1 / NQ ** 0.5 + 1e-7   # torch Linear: U(+-1/sqrt(fan_in))
    z = torch.randn(NU + NQ, 4)
    u, q = torch.tensor([0, 5]), torch.tensor([3, 7])
    assert torch.allclose(pair_logits(z, NU, u, q), torch.stack([z[0] @ z[NU + 3], z[5] @ z[NU + 7]]))


def main():
    torch.set_num_threads(4)
    test_graph_vs_wsdm()
    print("ok graph = WSDM graph (weights and propagation, with and without edge weights)")
    test_signed_weighted_vs_dense()
    print("ok signed / weighted propagation = dense reference")
    test_lightgcn_vs_wsdm()
    print("ok LightGCN = WSDM LightGCNEncoder")
    test_jgcf_vs_www()
    print("ok JGCF = WWW JGCFEncoder")
    test_pair_logits_and_init()
    print("ok scores and initialisation")
    print("ALL MODEL TESTS PASSED")


if __name__ == "__main__":
    main()

"""Spectral radius of the propagation operators (diagnostic for the JGCF unsigned + question-graph results).
JGCF's Jacobi polynomials assume an operator with eigenvalues in [-1, 1]. sym_relation (JGCF) normalises each relation separately and sums
them, so question nodes with both answer and question-question edges can exceed 1; sym_joint (LightGCN) normalises all edges jointly.
For each setting, question-graph rule and edge design: the largest |eigenvalue| (power iteration, float64, symmetric operator) on the
train-only stage's training graph with half of the answers held out (as in an epoch), validation graph (all training answers) and test
graph (training + validation answers). Writes nothing; prints one line per case."""
import sys

import numpy as np
import torch

sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import data as D  # noqa: E402
from eedi import train as T  # noqa: E402

torch.set_num_threads(16)


def radius(g, kind, iters=500):
    w = g.weights(kind, torch.float64)
    n = g.n_users + g.n_questions
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(n, 1, generator=gen, dtype=torch.float64)
    x /= x.norm()
    lam = 0.0
    for _ in range(iters):
        y = g.propagate(x, w)
        lam = float((x * y).sum())               # Rayleigh quotient of a symmetric operator
        x = y / y.norm()
    asym = 0.0
    return abs(lam), float(g.propagate(x, w).norm())   # |Rayleigh| and ||A x|| at the dominant vector


for setting in ("S1", "S2"):
    df = D.load_answers() if setting == "S1" else df
    for qq in ("none", "jaccard", "leaf"):
        d = D.build(setting, qq, df=df)
        s = D.stage(d, "trainonly")
        for design in ("unsigned", "signed"):
            st = T.StageTensors(d, s, design, "none", None, torch.device("cpu"))
            gen = torch.Generator().manual_seed(0)
            keep = torch.rand(st.tr_u.numel(), generator=gen) >= 0.5
            graphs = (("train-half", st.train_graph(keep)), ("val", st.val_graph), ("test", st.test_graph))
            for kind in ("sym_relation", "sym_joint"):
                out = []
                for gname, g in graphs:
                    r, nrm = radius(g, kind)
                    out.append(f"{gname} {nrm:.3f}")
                print(f"{setting} qq={qq:7s} {design:8s} {kind:12s} spectral radius: " + " | ".join(out), flush=True)

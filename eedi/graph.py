"""The student-question graph over one global node index (students 0..n_u-1, questions n_u..n_u+n_q-1).

Copied from WSDM wsdm/graph.py (Graph: message list, degrees, the sym_joint / sym_relation weights, propagate) and extended by one thing:
an optional sign per answer edge. Relations: ANS student -> question, REV question -> student (its reverse), QQ question <-> question
(both directions). Every answer edge is stored once per direction.

Neighbour weights (per message j -> v), a = edge weight (1 unless temporal edge weights are used), s = sign (+1 unless signed):
  sym_joint     LightGCN: w = s a / sqrt(d_v d_j), d = sum of a over all messages into the node (all relations).
  sym_relation  JGCF / TEAQR (WWW teaqr.model.LightConv per relation, relations summed): w = s a / sqrt(d_v^r d_j^r), degrees within the
                message's relation (in-degree of v, out-degree of j).
Degrees never use the sign: a signed graph keeps the normalisation of the unsigned one, so "signed" and "unsigned" differ only in the sign
of the wrong-answer messages. QQ edges always have a = 1, s = +1.
"""
import torch

ANS, REV, QQ = 0, 1, 2
N_REL = 3


class Graph:
    def __init__(self, n_users, n_questions, ans_u, ans_q, ans_sign=None, ans_w=None, qq_src=None, qq_dst=None):
        dev = ans_u.device
        nu = n_users
        e = ans_u.numel()
        src = [ans_u, ans_q + nu]
        dst = [ans_q + nu, ans_u]
        rel = [torch.full((e,), ANS, dtype=torch.long, device=dev), torch.full((e,), REV, dtype=torch.long, device=dev)]
        a = [ans_w, ans_w] if ans_w is not None else None
        s = [ans_sign, ans_sign] if ans_sign is not None else None
        if qq_src is not None and qq_src.numel() > 0:
            m = qq_src.numel()
            src += [qq_src + nu, qq_dst + nu]
            dst += [qq_dst + nu, qq_src + nu]
            rel.append(torch.full((2 * m,), QQ, dtype=torch.long, device=dev))
            if a is not None:
                a.append(torch.ones(2 * m, dtype=ans_w.dtype, device=dev))
            if s is not None:
                s.append(torch.ones(2 * m, dtype=ans_sign.dtype, device=dev))
        self.src, self.dst, self.rel = torch.cat(src), torch.cat(dst), torch.cat(rel)
        self.a = None if a is None else torch.cat(a)
        self.s = None if s is None else torch.cat(s)
        if self.a is not None:
            assert bool((self.a > 0).all()), "edge weights must be positive"
        if self.s is not None:
            assert bool(((self.s == 1) | (self.s == -1)).all()), "signs must be +-1"
        self.n_users, self.n_questions, self.n = n_users, n_questions, n_users + n_questions

    def degree(self, rel=None, dtype=torch.float32):
        """Number of messages into each node (all relations, or relation rel); with edge weights the sum of their weights."""
        m = slice(None) if rel is None else self.rel == rel
        val = torch.ones_like(self.dst[m], dtype=dtype) if self.a is None else self.a[m].to(dtype)
        return torch.zeros(self.n, dtype=dtype, device=self.dst.device).index_add_(0, self.dst[m], val)

    def weights(self, kind, dtype=torch.float32):
        """Per-message weights."""
        a = None if self.a is None else self.a.to(dtype)
        if kind == "sym_joint":
            d = self.degree(dtype=dtype)
            if a is None:
                w = d[self.src].rsqrt() * d[self.dst].rsqrt()
            else:
                w = a * d[self.src].rsqrt() * d[self.dst].rsqrt()                  # WSDM's order of operations (bitwise equal)
        elif kind == "sym_relation":
            dr = torch.stack([self.degree(r, dtype) for r in range(N_REL)])      # in-degree of dst within relation r
            out_r = torch.zeros(N_REL, self.n, dtype=dtype, device=self.src.device)  # out-degree of src within relation r
            out_r.index_put_((self.rel, self.src), torch.ones_like(self.src, dtype=dtype) if a is None else a, accumulate=True)
            if a is None:
                w = out_r[self.rel, self.src].rsqrt() * dr[self.rel, self.dst].rsqrt()
            else:
                w = a * out_r[self.rel, self.src].rsqrt() * dr[self.rel, self.dst].rsqrt()
        else:
            raise ValueError(kind)
        if self.s is not None:
            w = self.s.to(dtype) * w
        return w

    def propagate(self, x, w):
        """sum_j w_vj x_j."""
        return torch.zeros_like(x).index_add_(0, self.dst, w.unsqueeze(-1) * x[self.src])

    def to(self, device):
        for k in ("src", "dst", "rel", "a", "s"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, v.to(device))
        return self

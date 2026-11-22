"""LightGCN and JGCF encoders with free ID embeddings, dot-product score.

LightGCN (copied from WSDM wsdm/models.py, lightgcn_tangent + LightGCNEncoder; He et al., SIGIR 2020): E^(k+1) = A^ E^(k) with the
  sym_joint weights, z = mean_{k=0..K} E^(k); the embedding table ~ N(0, 0.1) (official code) for students and questions (Eedi questions
  have no text, so both node types get free tables, as in the LightGCN paper). Output dimension = hidden.
JGCF (copied from WWW teaqr/model.py, JGCFEncoder; Guo et al., KDD 2023): Jacobi bases P_0..P_K of the propagation operator (sym_relation
  weights, relations summed, the TEAQR propagation) by the three-term recurrence; E_low = mean of the bases, z = [E_low || tanh(alpha E0 -
  E_low)], a = b = 1, alpha = 0.1. E0 = one-hot inputs through a bias-free Linear (WWW InputProjection), i.e. a free table initialised
  like torch.nn.Linear (U(-1/sqrt(n), 1/sqrt(n)) per node type). Output dimension = 2 x hidden.
HiTER (the WSDM paper's model; copied from WSDM wsdm/models.py: LKGRLightGCNEncoder with the origin anchor and no attention, a trainable
  Curvature, InputEmbedding with user_init = xavier, decoder log0_dot; Lorentz maps in eedi/lorentz.py = WSDM wsdm/lorentz.py unchanged):
  LightGCN in LKGR geometry. x^0 = exp_o(E0); x_v^(k+1) = exp_{x_v}( sum_j w_vj log_{x_v}(x_j) + (1 - sum_j w_vj) log_{x_v}(o) ) with
  LightGCN's sym_joint weights w (signed in the signed design, temporal edge weights in edge-*: graph.py); z = exp_o(mean_k log_o(x^(k)));
  trainable curvature c = 1/K (init 1), clamped at >= 0.01 after backward and before the optimiser step (LKGR / WSDM before_step).
  Free tables for students and questions (no question text), each initialised like WSDM's xavier user table. Output: log_o(z), so that
  z_u . z_q = log_o(z_u) . log_o(z_q) = WSDM's log0_dot score. Float64, WSDM's default dtype. Flat limit (c -> 0): LightGCN with the same
  weights. Output dimension = hidden + 1 (time coordinate 0).
Score of a (student, question) pair: z_u . z_q, the logit of P(correct).
"""
import torch

from . import lorentz as L

CURVATURE_MIN = 0.01                                     # WSDM models.CURVATURE_MIN = LKGR's CURVATURE_THRESHOLD


class LightGCN(torch.nn.Module):
    def __init__(self, n_users, n_questions, hidden=64, layers=3):
        super().__init__()
        self.n_users, self.layers = n_users, layers
        self.emb = torch.nn.Parameter(torch.empty(n_users + n_questions, hidden))
        with torch.no_grad():
            self.emb.normal_(0.0, 0.1)

    def ego(self):
        return self.emb

    def forward(self, g):
        w = g.weights("sym_joint", self.emb.dtype)
        embs = [self.emb]
        for _ in range(self.layers):
            embs.append(g.propagate(embs[-1], w))
        return torch.stack(embs).mean(dim=0)


class JGCF(torch.nn.Module):
    def __init__(self, n_users, n_questions, hidden=64, K=3, a=1.0, b=1.0, alpha=0.1):
        super().__init__()
        self.n_users = n_users
        self.user = torch.nn.Linear(n_users, hidden, bias=False)
        self.question = torch.nn.Linear(n_questions, hidden, bias=False)
        self.K, self.a, self.b, self.alpha = K, a, b, alpha

    def ego(self):
        return torch.cat([self.user.weight.t(), self.question.weight.t()], dim=0)

    def jacobi_terms(self, x0, prop):
        a, b, K = self.a, self.b, self.K
        terms = [x0]
        if K >= 1:
            c1, c2 = (a - b) / 2, (a + b + 2) / 2
            terms.append(x0 * c1 + prop(x0) * c2)
        for k in range(2, K + 1):
            theta = (2 * k + a + b) * (2 * k + a + b - 1) / (2 * k * (k + a + b))
            theta_p = (2 * k + a + b - 1) * (a ** 2 - b ** 2) / (2 * k * (k + a + b) * (2 * k + a + b - 2))
            theta_pp = (k + a - 1) * (k + b - 1) * (2 * k + a + b) / (k * (k + a + b) * (2 * k + a + b - 2))
            terms.append(prop(terms[-1]) * theta + terms[-1] * theta_p - terms[-2] * theta_pp)
        return terms

    def forward(self, g):
        x0 = self.ego()
        w = g.weights("sym_relation", x0.dtype)
        terms = self.jacobi_terms(x0, lambda x: g.propagate(x, w))
        e_low = torch.stack(terms, dim=0).mean(dim=0)
        e_mid = torch.tanh(self.alpha * x0 - e_low)
        return torch.cat([e_low, e_mid], dim=-1)


def general_point_aggregate(x, src, dst, w, c, n):
    """WSDM models.general_point_aggregate with anchor = True: exp_{x_v}( sum_j w_vj log_{x_v}(x_j) + (1 - sum_j w_vj) log_{x_v}(o) )."""
    v = L.logmap(x[dst], x[src], c)
    agg = torch.zeros_like(x).index_add_(0, dst, w.unsqueeze(-1) * v)
    mass = torch.zeros(n, dtype=x.dtype, device=x.device).index_add_(0, dst, w)
    agg = agg + (1.0 - mass).unsqueeze(-1) * L.logmap(x, L.origin(x, c), c)
    return L.expmap(agg, x, c)


class HiTER(torch.nn.Module):
    def __init__(self, n_users, n_questions, hidden=64, layers=3, c_init=1.0):
        super().__init__()
        self.n_users, self.layers = n_users, layers
        self.emb = torch.nn.Parameter(torch.empty(n_users + n_questions, hidden, dtype=torch.float64))
        self.c = torch.nn.Parameter(torch.tensor([float(c_init)], dtype=torch.float64))
        with torch.no_grad():
            for lo, hi in ((0, n_users), (n_users, n_users + n_questions)):     # WSDM InputEmbedding, user_init = "xavier", per table
                full = torch.empty(hi - lo, hidden + 1)
                torch.nn.init.xavier_uniform_(full, gain=torch.nn.init.calculate_gain("relu"))
                self.emb[lo:hi] = full[:, 1:]                   # the time column is zeroed by proj_tan0 in the official code

    def ego(self):
        return self.emb

    def clamp_curvature_(self):
        """WSDM Curvature.clamp_ (LKGR clamp_curvature): called after backward, before the optimiser step."""
        if self.c.item() < CURVATURE_MIN:
            self.c.data.clamp_(min=CURVATURE_MIN)

    def forward(self, g):
        c = self.c
        w = g.weights("sym_joint", self.emb.dtype)
        x = L.expmap0(L.tangent0(self.emb), c)
        tangents = [L.logmap0(x, c)]
        for _ in range(self.layers):
            x = general_point_aggregate(x, g.src, g.dst, w, c, g.n)
            tangents.append(L.logmap0(x, c))
        z = L.expmap0(torch.stack(tangents).mean(dim=0), c)
        return L.logmap0(z, c)


MODELS = {"lightgcn": LightGCN, "jgcf": JGCF, "hiter": HiTER}


def make_model(name, n_users, n_questions, hidden=64, layers=3):
    if name == "lightgcn":
        return LightGCN(n_users, n_questions, hidden, layers)
    if name == "jgcf":
        return JGCF(n_users, n_questions, hidden, K=layers)
    if name == "hiter":
        return HiTER(n_users, n_questions, hidden, layers)
    raise ValueError(name)


def pair_logits(z, n_users, u, q):
    return (z[u] * z[n_users + q]).sum(dim=-1)

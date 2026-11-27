"""Training and evaluation of one (model, edge design, question-question rule, temporal variant, hyperparameters) on one stage.

Edge designs.
  unsigned  every answer is an edge with sign +1 (who attempted what); right/wrong enters only through the loss.
  signed    wrong answers enter the propagation with sign -1 (same normalisation as unsigned; graph.py).
Temporal variants: none; loss (each training answer's BCE term weighted by its temporal weight, the WWW / TEAQR way); edge (the answer
  edges' weights a = temporal weight in the propagation, the WSDM --temporal-edges way). Unit week or month (data.temporal_weights).
  The weights of a graph or loss are measured at its reference time (data.stage); clipped (delta >= 0) for the given-split datasets.

Loss: mean binary cross-entropy of sigmoid(z_u . z_q) against IsCorrect over the scored training answers (temporal-loss variant: mean of
  w * BCE), plus l2 * (sum of ||E0||^2 of the scored pairs' student and question rows) / number of scored pairs (the WWW ego L2).
Message-passing hold-out (the WWW mp_holdout_frac = 0.5): every epoch a fresh random half of the training answers is scored and removed
  from the graph; the graph of that epoch is the other half (+ question-question edges). A scored answer's own edge (whose sign, in the
  signed design, is its label) is therefore never visible when it is scored, as for validation and test answers.
Full-batch Adam. Validation every `eval_every` epochs (and at the last epoch) on the graph of all training answers; selection = the first
  epoch with the highest validation per-student accuracy. The selected model scores the test answers on the stage's test graph.
Refit (use_last_epoch): train for `epochs` epochs (the train-only run's best_epoch + 1), no validation, test the last model.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .graph import Graph
from .metrics import evaluate
from .models import make_model, pair_logits

DESIGNS = ("unsigned", "signed")
TEMPORAL = ("none", "loss", "edge")


class StageTensors:
    """The tensors of one stage for one edge design and temporal variant."""

    def __init__(self, d, s, design, temporal, unit, device):
        assert design in DESIGNS and temporal in TEMPORAL and (temporal == "none") == (unit is None)
        self.d, self.s, self.design, self.temporal, self.unit, self.device = d, s, design, temporal, unit, device
        self.nu, self.nq = d["n_users"], d["n_questions"]
        self.qq_src = torch.from_numpy(d["qq_src"]).to(device) if len(d["qq_src"]) else None
        self.qq_dst = torch.from_numpy(d["qq_dst"]).to(device) if len(d["qq_dst"]) else None
        tr = s["train"]
        self.tr_u, self.tr_q, self.tr_y, self.tr_sign = self._edges(tr)
        tw = self._tw(tr, s["train_ref"])
        self.loss_w = tw if temporal == "loss" else None
        self.tr_edge_w = tw if temporal == "edge" else None
        if s["val"] is not None:
            self.val_graph = self._graph(s["val_graph"], s["val_graph_ref"])
            self.val_u, self.val_q, self.val_y, _ = self._edges(s["val"])
        self.test_graph = self._graph(s["test_graph"], s["test_graph_ref"])
        self.test_u, self.test_q, self.test_y, _ = self._edges(s["test"])

    def _edges(self, idx):
        u = torch.from_numpy(self.d["u"][idx]).to(self.device)
        q = torch.from_numpy(self.d["q"][idx]).to(self.device)
        y = torch.from_numpy(self.d["y"][idx]).to(self.device)
        sign = (2.0 * y - 1.0).float() if self.design == "signed" else None
        return u, q, y, sign

    def _tw(self, idx, ref):
        if self.temporal == "none":
            return None
        return torch.from_numpy(D.temporal_weights(ref, self.d["t"][idx], self.unit, clip=self.d.get("recency_clip", False))).float().to(self.device)

    def _graph(self, idx, ref):
        u, q, _, sign = self._edges(idx)
        w = self._tw(idx, ref) if self.temporal == "edge" else None
        return Graph(self.nu, self.nq, u, q, sign, w, self.qq_src, self.qq_dst)

    def train_graph(self, keep):
        """The graph of the training answers with keep == True."""
        return Graph(self.nu, self.nq, self.tr_u[keep], self.tr_q[keep], None if self.tr_sign is None else self.tr_sign[keep],
                     None if self.tr_edge_w is None else self.tr_edge_w[keep], self.qq_src, self.qq_dst)


@torch.no_grad()
def score(model, g, nu, u, q):
    model.eval()
    return pair_logits(model(g), nu, u, q)


def _metrics(st, users_t, y_t, logits):
    users = st.d["user_ids"][users_t.cpu().numpy()]
    return evaluate(users, y_t.cpu().numpy(), logits.cpu().double().numpy())


def run(st, model_name, layers, lr, l2, epochs=3000, eval_every=10, holdout=0.5, hidden=64, seed=0, use_last_epoch=False,
        verbose=False, log_every=None, q_feat=None):
    """Train and test. Returns a result dict (metrics, curve, the selected epoch, the test logits as a float32 numpy array).
    q_feat: question text embeddings for the text models (models.TEXT_MODELS), else None."""
    assert 0.0 < holdout < 1.0
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)                         # the hold-out draws (CPU generator, device independent)
    model = make_model(model_name, st.nu, st.nq, hidden, layers, q_feat=q_feat).to(st.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = st.tr_u.numel()
    best = dict(val=-1.0, epoch=-1, state=None, metrics=None)
    curve, diverged = [], None
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        sup = (torch.rand(n_train, generator=gen) < holdout).to(st.device)   # scored this epoch, hidden from the graph
        g = st.train_graph(~sup)
        z = model(g)
        u, q, y = st.tr_u[sup], st.tr_q[sup], st.tr_y[sup]
        logits = pair_logits(z, st.nu, u, q)
        bce = F.binary_cross_entropy_with_logits(logits, y.to(logits.dtype), reduction="none")   # float32, or float64 for HiTER
        loss = (bce * st.loss_w[sup]).mean() if st.loss_w is not None else bce.mean()
        if l2 > 0:
            e0 = model.ego()
            loss = loss + l2 * (e0[u].pow(2).sum() + e0[st.nu + q].pow(2).sum()) / u.numel()
        if not torch.isfinite(loss):
            diverged = epoch
            print(f"!! non-finite loss at epoch {epoch}: training stopped", flush=True)
            break
        loss.backward()
        if hasattr(model, "clamp_curvature_"):                          # HiTER: WSDM's before_step (curvature clamp)
            model.clamp_curvature_()
        opt.step()
        if use_last_epoch:
            if epoch == epochs - 1:
                best.update(epoch=epoch, state={k: v.detach().clone() for k, v in model.state_dict().items()})
            if log_every and epoch % log_every == 0:
                print(f"epoch {epoch:3d} loss {loss.item():.4f}", flush=True)
            continue
        if epoch % eval_every == 0 or epoch == epochs - 1:
            m = _metrics(st, st.val_u, st.val_y, score(model, st.val_graph, st.nu, st.val_u, st.val_q))
            curve.append(dict(epoch=epoch, loss=float(loss.item()), val_acc_student=m["acc_student"], val_acc_pooled=m["acc_pooled"],
                              val_auc=m["auc"]))
            if verbose:
                print(f"epoch {epoch:3d} loss {loss.item():.4f} val acc/student {m['acc_student']:.4f} pooled {m['acc_pooled']:.4f} "
                      f"auc {m['auc']:.4f}", flush=True)
            if np.isfinite(m["acc_student"]) and m["acc_student"] > best["val"]:
                best.update(val=m["acc_student"], epoch=epoch, metrics=m,
                            state={k: v.detach().clone() for k, v in model.state_dict().items()})
    if best["state"] is None:
        raise FloatingPointError(f"no valid model (diverged at epoch {diverged})")
    model.load_state_dict(best["state"])
    test_logits = score(model, st.test_graph, st.nu, st.test_u, st.test_q).float()   # the saved precision (no-op for float32 models),
                                                                                       # so the recorded metrics equal those of the file
    test = _metrics(st, st.test_u, st.test_y, test_logits)
    out = dict(best_epoch=best["epoch"], val=best["metrics"], test=test, curve=curve, epochs_run=epochs if diverged is None else diverged,
               diverged_at_epoch=diverged, elapsed_s=time.time() - t0, test_logits=test_logits.cpu().numpy().astype(np.float32))
    if hasattr(model, "clamp_curvature_"):
        out["curvature_c"] = float(model.c.item())                    # of the selected (train-only) / last (refit) model
    return out

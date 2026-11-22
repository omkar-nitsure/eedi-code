"""Training stability and epoch sufficiency of the recommended S1 LightGCN signed variant and its neighbours (question graph x temporal),
from the saved train-only records (validation every 10 epochs over 3,000 epochs). Reads outputs/ only; writes nothing.

Per variant (the grid point chosen on validation): divergence / non-finite losses, best epoch vs the 3,000 cap, validation at the end,
the plateau (evaluated epochs within 0.001 / 0.0005 of the peak and the span they cover), validation at best_epoch +- 100 / +- 300, the
largest jump between consecutive evaluations within +- 300 epochs of the peak, and the training-loss trend. Per variant, over all 12
grid points: divergences, best epochs, and the spread of the validation peaks."""
import glob
import json
import os

import numpy as np

E = "/users/onitsure/EEDI/outputs/S1/lightgcn/signed"
VARIANTS = [("none", "loss-month"), ("none", "none"), ("leaf", "loss-month"), ("jaccard", "loss-month"), ("leaf", "none"),
            ("jaccard", "none")]
CAP = 3000


def at(curve, ep):
    e = np.array([c["epoch"] for c in curve])
    return curve[int(np.argmin(np.abs(e - ep)))]["val_acc_student"]


for qq, tmp in VARIANTS:
    vdir = f"{E}/qq-{qq}__t-{tmp}"
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(f"{vdir}/trainonly/*.json"))}
    assert len(pts) == 12
    refit = json.load(open(f"{vdir}/refit.json"))
    sel = pts[refit["selected_from"]]
    c = sel["curve"]
    ep = np.array([x["epoch"] for x in c])
    val = np.array([x["val_acc_student"] for x in c])
    loss = np.array([x["loss"] for x in c])
    b, peak = sel["best_epoch"], sel["val"]["acc_student"]
    assert abs(val[ep == b][0] - peak) < 1e-12 and ep[-1] == CAP - 1 and sel["epochs_run"] == CAP
    within1, within05 = ep[val >= peak - 0.001], ep[val >= peak - 0.0005]
    near = (ep >= b - 300) & (ep <= b + 300)
    jump = np.abs(np.diff(val[near])).max()
    lw = lambda lo, hi: loss[(ep >= lo) & (ep < hi)].mean()
    print(f"\n=== qq-{qq} t-{tmp}: chosen {refit['selected_from']}, refit {refit['epochs']} epochs")
    print(f"  diverged: {sel['diverged_at_epoch']} | all losses finite: {bool(np.isfinite(loss).all())} | all val finite: {bool(np.isfinite(val).all())}")
    print(f"  best epoch {b} of {CAP} ({CAP - 1 - b} epochs of margin); peak val {peak:.4f}; val at epoch 2999 {val[-1]:.4f} ({val[-1] - peak:+.4f})")
    print(f"  within 0.001 of peak: {len(within1)} evals, epochs {within1.min()}-{within1.max()} | within 0.0005: {len(within05)} evals, epochs {within05.min()}-{within05.max()}")
    print(f"  val at best-300/-100/+100/+300: {at(c, b - 300):.4f} / {at(c, b - 100):.4f} / {at(c, b + 100):.4f} / {at(c, b + 300):.4f}")
    print(f"  largest jump between consecutive evals (10 epochs) within +-300 of the peak: {jump:.4f}")
    print(f"  mean training loss, epochs 0-100 / {b - 100}-{b} / 2900-3000: {lw(0, 100):.4f} / {lw(b - 100, b + 1):.4f} / {lw(2900, 3000):.4f}")
    peaks = np.array([p["val"]["acc_student"] for p in pts.values()])
    bests = np.array([p["best_epoch"] for p in pts.values()])
    divs = [k for k, p in pts.items() if p["diverged_at_epoch"] is not None]
    print(f"  all 12 grid points: diverged {divs or 'none'}; best epochs {bests.min()}-{bests.max()} (max margin to cap {CAP - 1 - bests.max()}); "
          f"peak val {peaks.min():.4f}-{peaks.max():.4f} (spread {peaks.max() - peaks.min():.4f}); within 0.001 of the best point: "
          f"{int((peaks >= peaks.max() - 0.001).sum())}/12")

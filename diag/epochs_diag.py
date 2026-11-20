"""Epoch-budget diagnostic: does validation per-student accuracy peak within 400 full-batch epochs (= 400 Adam steps)?
One config per call: python diag/epochs_diag.py SETTING MODEL DESIGN LR [EPOCHS] [LAYERS] [L2]. qq none, temporal none, train-only stage.
Prints one summary line and writes the curve to diag/epochs_out/<config>.json. Writes nothing else."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import data as D  # noqa: E402
from eedi import train as T  # noqa: E402

setting, model, design, lr = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
layers = int(sys.argv[6]) if len(sys.argv) > 6 else 2
l2 = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-4
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
d = D.build(setting, "none")
st = T.StageTensors(d, D.stage(d, "trainonly"), design, "none", None, torch.device("cuda"))
r = T.run(st, model, layers, lr, l2, epochs=epochs, eval_every=10)
c = r["curve"]
val = {e["epoch"]: e["val_acc_student"] for e in c}
first_peak = max(c, key=lambda e: e["val_acc_student"])
# the epoch at which the curve first comes within 0.001 of its peak (how long training must run to get most of the gain)
near = next(e["epoch"] for e in c if e["val_acc_student"] >= first_peak["val_acc_student"] - 0.001)
name = f"{setting}_{model}_{design}_K{layers}_lr{lr:g}_l2{l2:g}_E{epochs}"
os.makedirs("/users/onitsure/EEDI/diag/epochs_out", exist_ok=True)
json.dump(dict(name=name, best_epoch=r["best_epoch"], val=r["val"], test=r["test"], curve=c, elapsed_s=r["elapsed_s"],
               diverged_at_epoch=r["diverged_at_epoch"]), open(f"/users/onitsure/EEDI/diag/epochs_out/{name}.json", "w"), indent=1)
print(f"{name:45s} peak val {first_peak['val_acc_student']:.4f} @ {first_peak['epoch']:4d} (within .001 @ {near:4d}) | "
      f"val@399 {val.get(399, val.get(390, float('nan'))):.4f} val@990 {val.get(990, float('nan')):.4f} val@1990 {val.get(1990, float('nan')):.4f} "
      f"last {c[-1]['val_acc_student']:.4f} | test@peak {r['test']['acc_student']:.4f} auc {r['test']['auc']:.4f} | "
      f"loss end {c[-1]['loss']:.4f} | {r['elapsed_s']:.0f}s" + (f" DIVERGED@{r['diverged_at_epoch']}" if r["diverged_at_epoch"] is not None else ""),
      flush=True)

import sys, time, numpy as np, torch
sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import data as D, train as T
d = D.build("S2", "leaf"); s = D.stage(d, "trainonly")
dev = torch.device("cuda")
for det in (True, False):
    torch.use_deterministic_algorithms(det)
    st = T.StageTensors(d, s, "signed", "edge", "week", dev)
    for model in ("lightgcn", "jgcf"):
        try:
            torch.cuda.synchronize(); t0 = time.time(); r1 = T.run(st, model, 3, 1e-2, 1e-4, epochs=100, eval_every=10); torch.cuda.synchronize(); t1 = time.time() - t0
            r2 = T.run(st, model, 3, 1e-2, 1e-4, epochs=100, eval_every=10)
            same = r1["curve"] == r2["curve"] and np.array_equal(r1["test_logits"], r2["test_logits"])
            print(f"GPU deterministic {det!s:5s} {model:8s}: {t1/100*1000:.0f} ms/epoch (evals every 10) | rerun identical: {same}"
                  + ("" if same else f" max|dlogit| {np.abs(r1['test_logits']-r2['test_logits']).max():.3g}"), flush=True)
        except Exception as e:
            print(f"GPU deterministic {det} {model}: {type(e).__name__}: {str(e)[:300]}", flush=True)

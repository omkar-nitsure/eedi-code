import sys, time, numpy as np, torch
sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import data as D, train as T
d = D.build("S2", "leaf"); s = D.stage(d, "trainonly")
for threads, det in ((8, True), (1, False), (8, False), (16, True)):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(det)
    st = T.StageTensors(d, s, "signed", "edge", "week", torch.device("cpu"))
    for model in ("lightgcn", "jgcf"):
        t0 = time.time(); r1 = T.run(st, model, 3, 1e-2, 1e-4, epochs=10, eval_every=5); t1 = time.time() - t0
        r2 = T.run(st, model, 3, 1e-2, 1e-4, epochs=10, eval_every=5)
        print(f"threads {threads:2d} deterministic {det!s:5s} {model:8s}: {t1/10:.2f} s/epoch (incl. 3 evals) | rerun identical:",
              r1["curve"] == r2["curve"] and np.array_equal(r1["test_logits"], r2["test_logits"]), flush=True)

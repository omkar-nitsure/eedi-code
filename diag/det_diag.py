import sys, numpy as np, torch
sys.path.insert(0, "/users/onitsure/EEDI")
from eedi import data as D, train as T
from eedi.models import make_model
d = D.build("S1", "leaf"); s = D.stage(d, "trainonly")
for threads in (1, 8):
    torch.set_num_threads(threads)
    st = T.StageTensors(d, s, "signed", "edge", "week", torch.device("cpu"))
    # forward-only determinism of the graph ops
    torch.manual_seed(0); m = make_model("lightgcn", st.nu, st.nq, 64, 2)
    g = st.train_graph(torch.ones(st.tr_u.numel(), dtype=torch.bool))
    z1, z2 = m(g), m(g)
    w1, w2 = g.weights("sym_joint"), g.weights("sym_joint")
    print(threads, "threads: forward identical", torch.equal(z1, z2), "| weights identical", torch.equal(w1, w2))
    # gradient determinism
    grads = []
    for _ in range(2):
        m.zero_grad(); z = m(g); (z[st.tr_u[:50000]] * z[st.nu + st.tr_q[:50000]]).sum().backward(); grads.append(m.emb.grad.clone())
    print("   backward identical", torch.equal(grads[0], grads[1]), float((grads[0]-grads[1]).abs().max()))
    r1 = T.run(st, "lightgcn", 2, 1e-2, 1e-4, epochs=4, eval_every=2)
    r2 = T.run(st, "lightgcn", 2, 1e-2, 1e-4, epochs=4, eval_every=2)
    print("   run losses", [c["loss"] for c in r1["curve"]], [c["loss"] for c in r2["curve"]])
    print("   curves equal", r1["curve"] == r2["curve"], "| logits equal", np.array_equal(r1["test_logits"], r2["test_logits"]),
          float(np.abs(r1["test_logits"] - r2["test_logits"]).max()))

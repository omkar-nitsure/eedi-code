import json, glob, numpy as np
ok = True
KEYS = ("best_epoch", "val", "test", "curve", "epochs_run", "diverged_at_epoch")
for old, rel in (("outputs", "S1/lightgcn/signed/qq-none__t-loss-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs", "S1/lightgcn/signed/qq-jaccard__t-edge-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs", "S1/jgcf/signed/qq-leaf__t-edge-week/trainonly/K1_lr0.001_l21e-05"),
                 ("outputs_hiter", "S1/hiter/signed/qq-leaf__t-none/trainonly/K1_lr0.001_l21e-05")):
    a, b = json.load(open(f"{old}/{rel}.json")), json.load(open(f"outputs_regress_text/{rel}.json"))
    same = all(a[k] == b[k] for k in KEYS) and a.get("curvature_c") == b.get("curvature_c") and a["qq_info"] == b["qq_info"]
    same = same and np.array_equal(np.load(f"{old}/{rel}.npz")["test_logits"], np.load(f"outputs_regress_text/{rel}.npz")["test_logits"])
    ok &= same
    print(rel, "BIT-IDENTICAL" if same else "DIFFERENT", a["best_epoch"], b["best_epoch"], a["test"]["acc_student"], b["test"]["acc_student"])
print("REGRESSION_OK" if ok else "REGRESSION_FAIL")
v = "S1/lightgcn-tproj/signed/qq-text__t-loss-month"
twin = True
for f in ("trainonly/K3_lr0.001_l20.0001", "refit"):
    a, b = json.load(open(f"outputs_smoke_text/{v}/{f}.json")), json.load(open(f"outputs_smoke_text2/{v}/{f}.json"))
    same = all(a[k] == b[k] for k in KEYS) and np.array_equal(np.load(f"outputs_smoke_text/{v}/{f}.npz")["test_logits"],
                                                              np.load(f"outputs_smoke_text2/{v}/{f}.npz")["test_logits"])
    twin &= same
    print(v, f, "GPU2 == GPU3" if same else "GPU2 != GPU3", a["best_epoch"], a["val"] and a["val"]["acc_student"], a["test"]["acc_student"])
print("GPU_TWIN_OK" if twin else "GPU_TWIN_FAIL")
for p in sorted(glob.glob("outputs_smoke_text/S1/*/signed/*/trainonly/*.json")):
    r = json.load(open(p))
    print(f"{p[len('outputs_smoke_text/S1/'):]}: best_epoch {r['best_epoch']} val {r['val']['acc_student']:.4f} test {r['test']['acc_student']:.4f} "
          f"diverged {r['diverged_at_epoch']} {r['elapsed_s']:.0f}s")

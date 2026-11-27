"""Independent consistency check of the run records under an output root
(python -I check_records.py OUT_ROOT [--expect-full [--expect-epochs N]] [--all-problems], N default 3000).

For every record: ok flag, data md5, the test-pair hash equals the setting's pairs file, the test metrics recomputed from the saved
logits and the pairs file equal the record, best_epoch = the first epoch with the highest validation per-student accuracy in the
curve (train-only). For every variant: all grid points present (--expect-full: the 12 standard points and N epochs), the refit uses the
point with the best validation per-student accuracy (first in grid order) for best_epoch + 1 epochs. Baselines: metrics present.
Student threshold (run_eedi.py --min-answers): every record's equals the root's data.json (absent = 200, records made before the
option existed). Given-split datasets (data.GIVEN_SETTINGS, folders All / filtered): every record's data file and md5 are that
dataset's, it is marked split "given" with clipped temporal weights, and its split fingerprint equals the root's data.json.
Prints CHECK_OK or the list of problems (the first 200; --all-problems: all of them).
"""
import glob
import hashlib
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eedi import data as D  # noqa: E402
from eedi.metrics import evaluate  # noqa: E402

GRID = [f"K{l}_lr{lr:g}_l2{l2:g}" for l, lr, l2 in itertools.product((1, 2, 3), (1e-3, 1e-2), (1e-4, 1e-5))]


def main():
    root = sys.argv[1]
    expect_full = "--expect-full" in sys.argv
    n_ep = int(sys.argv[sys.argv.index("--expect-epochs") + 1]) if "--expect-epochs" in sys.argv else 3000
    problems, n_rec, n_var = [], 0, 0
    pairs, data_json = {}, {}
    for setting in D.SETTINGS + D.GIVEN_SETTINGS:
        p = os.path.join(root, setting, "pairs_test.npz")
        if os.path.exists(p):
            z = np.load(p)
            pairs[setting] = {k: z[k] for k in z.files}
            data_json[setting] = json.load(open(os.path.join(root, setting, "data.json")))
            h = hashlib.sha1(pairs[setting]["answer_id"].astype(np.int64).tobytes()).hexdigest()
            if h != data_json[setting]["test_pairs_hash"]:
                problems.append(f"{setting}: pairs_test.npz hash != data.json")
    vdirs = sorted(glob.glob(os.path.join(root, "S?", "*", "*", "qq-*__t-*")))
    for setting in D.GIVEN_SETTINGS:
        vdirs += sorted(glob.glob(os.path.join(root, setting, "*", "*", "qq-*__t-*")))
    for vdir in vdirs:
        n_var += 1
        setting = vdir[len(root):].strip("/").split("/")[0]
        recs = {}
        for path in sorted(glob.glob(os.path.join(vdir, "trainonly", "*.json"))) + [os.path.join(vdir, "refit.json")]:
            if not os.path.exists(path):
                problems.append(f"{vdir}: missing refit.json")
                continue
            r = json.load(open(path))
            n_rec += 1
            key = "refit" if path.endswith("refit.json") else os.path.basename(path)[:-5]
            recs[key] = r
            tag = f"{vdir}/{key}"
            if not r.get("ok"):
                problems.append(f"{tag}: not ok")
            if setting in D.GIVEN_SETTINGS:
                if (r.get("data_path"), r.get("data_md5")) != D.GIVEN_DATA[setting]:
                    problems.append(f"{tag}: data file / md5 not {D.GIVEN_DATA[setting]}")
                if r.get("split") != "given" or r.get("recency_clip") is not True:
                    problems.append(f"{tag}: not marked split given with clipped temporal weights")
                if r.get("split_fingerprint") != data_json[setting]["split_fingerprint"]:
                    problems.append(f"{tag}: split fingerprint != data.json")
            elif r.get("data_md5") != D.DATA_MD5:
                problems.append(f"{tag}: data md5")
            if r.get("min_answers", D.MIN_ANSWERS) != data_json[setting].get("min_answers", D.MIN_ANSWERS):
                problems.append(f"{tag}: min_answers {r.get('min_answers', D.MIN_ANSWERS)} != data.json")
            if r.get("diverged_at_epoch") is not None:
                problems.append(f"{tag}: diverged at {r['diverged_at_epoch']}")
            pr = pairs[setting]
            if r["test_pairs_hash"] != data_json[setting]["test_pairs_hash"]:
                problems.append(f"{tag}: test pairs hash")
            logits = np.load(path[:-5] + ".npz")["test_logits"]
            m = evaluate(pr["user_id"], pr["is_correct"], logits.astype(np.float64))
            for k in ("acc_student", "acc_pooled", "auc", "n_pairs", "n_students"):
                if not np.isclose(m[k], r["test"][k], rtol=0, atol=1e-12):
                    problems.append(f"{tag}: test {k} recomputed {m[k]} != record {r['test'][k]}")
            if key != "refit":
                vals = [c["val_acc_student"] for c in r["curve"]]
                first_best = r["curve"][int(np.nanargmax(vals))]["epoch"]
                if first_best != r["best_epoch"] or not np.isclose(max(vals), r["val"]["acc_student"]):
                    problems.append(f"{tag}: best_epoch {r['best_epoch']} is not the first validation maximum ({first_best})")
                if expect_full and (r["epochs"] != n_ep or r["curve"][-1]["epoch"] != n_ep - 1 or r["epochs_run"] != n_ep):
                    problems.append(f"{tag}: not {n_ep} epochs")
        points = [k for k in recs if k != "refit"]
        if expect_full and sorted(points) != sorted(GRID):
            problems.append(f"{vdir}: grid points {sorted(points)}")
        if "refit" in recs and points:
            order = [k for k in GRID if k in points] + sorted(k for k in points if k not in GRID)
            best = max(order, key=lambda k: recs[k]["val"]["acc_student"])         # first maximum in grid order
            rf = recs["refit"]
            if rf["selected_from"] != best or rf["epochs"] != recs[best]["best_epoch"] + 1 or \
                    (rf["layers"], rf["lr"], rf["l2"]) != (recs[best]["layers"], recs[best]["lr"], recs[best]["l2"]):
                problems.append(f"{vdir}: refit selected {rf['selected_from']} x {rf['epochs']}, expected {best} x {recs[best]['best_epoch'] + 1}")
            if rf["best_epoch"] != rf["epochs"] - 1:
                problems.append(f"{vdir}: refit did not use its last epoch")
    for setting in pairs:
        p = os.path.join(root, setting, "baselines.json")
        if not os.path.exists(p):
            problems.append(f"{setting}: no baselines.json")
    print(f"{n_var} variants, {n_rec} records checked")
    if problems:
        print("PROBLEMS:")
        print("\n".join(problems if "--all-problems" in sys.argv else problems[:200]))
        sys.exit(1)
    print("CHECK_OK")


if __name__ == "__main__":
    main()

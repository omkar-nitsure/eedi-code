"""Result tables from the run records (python tables.py [OUT_ROOT]); writes OUT_ROOT/tables/{all_variants.csv, summary.md}.

One row per variant: the train-only point chosen on validation (per-student accuracy), its validation and test metrics, and the refit
(the main result) test metrics. "Chosen on validation" anywhere in these tables means by the train-only validation per-student accuracy;
test numbers are never used to choose.
"""
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eedi.data import GIVEN_SETTINGS  # noqa: E402
from run_eedi import GRID_ORDER  # noqa: E402

SETTING_GLOBS = ("S?",) + GIVEN_SETTINGS                 # S1 / S2, then the given-split datasets (All, filtered)


def load(root):
    rows = []
    for vdir in [v for g in SETTING_GLOBS for v in sorted(glob.glob(os.path.join(root, g, "*", "*", "qq-*__t-*")))]:
        setting, model, design, v = vdir[len(root):].strip("/").split("/")
        qq, temporal = v[3:].split("__t-")
        pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(vdir, "trainonly", "*.json"))}
        if not pts:
            continue
        order = [k for k in GRID_ORDER if k in pts]
        best = max(order, key=lambda k: pts[k]["val"]["acc_student"])
        b = pts[best]
        row = dict(setting=setting, model=model, design=design, qq=qq, temporal=temporal, n_points=len(pts), point=best,
                   best_epoch=b["best_epoch"], val_acc_student=b["val"]["acc_student"], val_auc=b["val"]["auc"],
                   trainonly_test_acc_student=b["test"]["acc_student"], trainonly_test_acc_pooled=b["test"]["acc_pooled"],
                   trainonly_test_auc=b["test"]["auc"])
        rf_path = os.path.join(vdir, "refit.json")
        if os.path.exists(rf_path):
            rf = json.load(open(rf_path))
            assert rf["selected_from"] == best
            row.update(refit_epochs=rf["epochs"], refit_test_acc_student=rf["test"]["acc_student"],
                       refit_test_acc_pooled=rf["test"]["acc_pooled"], refit_test_auc=rf["test"]["auc"])
        rows.append(row)
    return pd.DataFrame(rows)


def baselines(root):
    rows = []
    for p in [p for g in SETTING_GLOBS for p in sorted(glob.glob(os.path.join(root, g, "baselines.json")))]:
        b = json.load(open(p))
        for name, r in b["baselines"].items():
            rows.append(dict(setting=b["setting"], baseline=name + (f" (C={r['trainonly']['C']:g})" if "C" in r["trainonly"] else ""),
                             val_acc_student=r["trainonly"]["val"]["acc_student"], trainonly_test_acc_student=r["trainonly"]["test"]["acc_student"],
                             trainonly_test_auc=r["trainonly"]["test"]["auc"], refit_test_acc_student=r["refit"]["test"]["acc_student"],
                             refit_test_acc_pooled=r["refit"]["test"]["acc_pooled"], refit_test_auc=r["refit"]["test"]["auc"]))
    return pd.DataFrame(rows)


def fmt(df):
    try:
        return df.to_markdown(index=False, floatfmt=".4f")
    except ImportError:                                   # no tabulate: plain text
        return "```\n" + df.to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "outputs"
    out = os.path.join(root, "tables")
    os.makedirs(out, exist_ok=True)
    v, b = load(root), baselines(root)
    v.to_csv(os.path.join(out, "all_variants.csv"), index=False)
    b.to_csv(os.path.join(out, "baselines.csv"), index=False)
    lines = ["# Eedi T34: right/wrong prediction, per-student accuracy\n",
             "Refit = main result; train-only = robustness check. Every choice (grid point, epoch, variant) is by train-only validation "
             "per-student accuracy.\n"]
    cols = ["model", "design", "qq", "temporal", "point", "refit_epochs", "val_acc_student", "refit_test_acc_student", "refit_test_acc_pooled",
            "refit_test_auc", "trainonly_test_acc_student"]
    for setting in sorted(v["setting"].unique()) if len(v) else []:
        vs = v[v.setting == setting]
        lines += [f"\n## {setting}\n", "### Baselines\n", fmt(b[b.setting == setting].drop(columns="setting")), ""]
        lines += ["\n### Plain models (no question graph, no temporal weighting)\n",
                  fmt(vs[(vs.qq == "none") & (vs.temporal == "none")][cols]), ""]
        best = vs.loc[vs.groupby(["model"])["val_acc_student"].idxmax()]
        lines += ["\n### Variant chosen on validation, per model\n", fmt(best[cols]), ""]
        best_d = vs.loc[vs.groupby(["model", "design"])["val_acc_student"].idxmax()]
        lines += ["\n### Variant chosen on validation, per model and edge design\n", fmt(best_d[cols]), ""]
        lines += ["\n### All variants\n", fmt(vs.sort_values(["model", "design", "qq", "temporal"])[cols]), ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

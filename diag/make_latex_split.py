"""LaTeX tables of the given-split run (report/eedi_results_tables_split.tex): one table per dataset (All, filtered), rows LightGCN / HiTER
(both with projection question embeddings) x recency (none, loss, edge), the columns of report/eedi_results_tables.tex plus
Delta HiTER - LightGCN. Every number is read from the records under --root and cross-checked against --results (diag/split_results.py).
The captions of both tables are the user's edited versions of 2026-11-27 (the generated ones before them: local copy, not in git,
logs/split_tables_build/make_latex_split_before_user_caption.py).

  python diag/make_latex_split.py --root outputs_split --results diag/split_results.json --out report/eedi_results_tables_split.tex
"""
import argparse
import json
import math
import os
import sys

E = "/users/onitsure/EEDI"
sys.path.insert(0, E)
from eedi import data as D  # noqa: E402
from run_eedi import point_key  # noqa: E402

TEMPS = ("none", "loss-month", "edge-month")
MODELS = (("lightgcn-tproj", "LightGCN"), ("hiter-tproj", "HiTER"))
TEMP_LABEL = {"none": "none", "loss-month": "loss (month)", "edge-month": "edge (month)"}
QQ = "text-jaccard"

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()
res = json.load(open(A.results))
CAP = res["_epochs"]


def n(x):
    return f"{x:,}".replace(",", "{,}")


def pow10(x):
    e = round(math.log10(x))
    assert abs(x - 10.0 ** e) < 1e-12 * 10.0 ** e, x
    return f"$10^{{{e}}}$"


def signed(x):
    r = round(x, 4)
    if r == 0:
        return "0.0000"
    return f"$+${r:.4f}" if r > 0 else f"$-${-r:.4f}"


def row_numbers(setting, model, tmp):
    """The numbers of one row, from the records; cross-checked against the results JSON."""
    vdir = os.path.join(A.root, setting, model, "signed", f"qq-{QQ}__t-{tmp}")
    rf = json.load(open(f"{vdir}/refit.json"))
    sel = json.load(open(f"{vdir}/trainonly/{rf['selected_from']}.json"))
    o = res[setting][f"{model} t-{tmp}"]
    assert o["chosen"] == rf["selected_from"] == point_key(sel["layers"], sel["lr"], sel["l2"]), vdir
    assert (o["layers"], o["lr"], o["l2"], o["best_epoch"]) == (sel["layers"], sel["lr"], sel["l2"], sel["best_epoch"]), vdir
    assert o["val"] == sel["val"]["acc_student"] and o["trainonly_test"] == sel["test"]["acc_student"], vdir
    assert o["refit_epochs"] == rf["epochs"] == sel["best_epoch"] + 1, vdir
    for k in ("acc_student", "acc_pooled", "auc"):
        assert abs(o["refit_test"][k] - rf["test"][k]) < 1e-12, (vdir, k)
    return o, sel, rf


lines = [r"\documentclass[10pt]{article}", r"\usepackage[landscape,margin=1.6cm]{geometry}", r"\usepackage{booktabs}",
         r"\usepackage{amsmath}", r"\usepackage[position=top,skip=8pt]{caption}", r"\pagestyle{empty}", r"\begin{document}", ""]
qi = res["_qq_info"]
for ti, setting in enumerate(D.GIVEN_SETTINGS, 1):
    R, dat = res[setting], res[setting]["_data"]
    rows = {(m, t): row_numbers(setting, m, t) for m, _ in MODELS for t in TEMPS}
    best_val = max(o["val"] for o, _, _ in rows.values())
    bold = [k for k, (o, _, _) in rows.items() if o["val"] == best_val]
    assert all(rows[k][0]["highest_val"] for k in bold) and sum(o["highest_val"] for o, _, _ in rows.values()) == len(bold)
    fname = dat["file"].replace(".ft", "").replace("_", r"\_")
    if ti == 1:
        # the user's edited caption (2026-11-27 22:08): no count of students without validation answers, no projection sentence, no
        # definition of the recency reference time (all three were in the generated caption)
        cap = (rf"Eedi T34, dataset {fname} with its own train / validation / test split. {n(dat['n_students'])} students, all evaluated"
               rf"; {n(dat['n_test_answers'])} test answers; signed answer "
               r"edges (correct $+1$, wrong $-1$). LightGCN and HiTER (LightGCN propagation in Lorentz (LKGR) hyperbolic geometry with a "
               r"trainable curvature; encoder identical to the WSDM). Question graph text $\cap$ jaccard: the "
               rf"pairs in both the 1\% of question pairs whose texts are most similar (cosine similarity $\ge {qi['text_threshold']:.3f}$) "
               rf"and the jaccard graph ({n(qi['n_pairs'])} pairs), as in the WWW. Each row is one setting: 12 grid points ($K \in "
               r"\{1,2,3\}$ layers $\times$ lr $\in \{10^{-3}, 10^{-2}\}$ $\times$ L2 $\in \{10^{-4}, 10^{-5}\}$), "
               rf"{n(CAP)} epochs each, validation every 10 epochs; the chosen point and epoch have the highest validation accuracy. "
               r"Refit: retrained on train $+$ validation answers for best epoch $+\,1$ epochs and tested once. Accuracies are per "
               r"student (mean over students of the share of their test answers predicted correctly, prediction $=$ logit $\ge 0$) "
               r"except Pooled (over all test answers). Recency: weight $1/(1+\Delta\text{ months})$ on each training answer's loss "
               r"(loss) or on the graph edges (edge). One seed (0). $\Delta$ HiTER $-$ LightGCN: refit test accuracy of "
               r"HiTER minus LightGCN with the same recency.")
    else:
        # the user's edited caption (2026-11-27 22:44): no count of students without validation answers
        cap = rf"As Table~1, dataset {fname}: {n(dat['n_students'])} students, all evaluated; {n(dat['n_test_answers'])} test answers."
    if len(bold) > 1:
        cap += " Bold: the highest validation accuracy (tied: " + ", ".join(f"{dict(MODELS)[m]} {TEMP_LABEL[t]}" for m, t in bold) + ")."
    else:
        cap += " Bold: the highest validation accuracy."
    lines += [r"\begin{table}[p]", r"\centering", r"\small", rf"\caption{{{cap}}}", r"\begin{tabular}{llcccrcc rccc c}", r"\toprule",
              r" & & \multicolumn{4}{c}{Chosen grid point} & \multicolumn{2}{c}{Train-only} & \multicolumn{4}{c}{Refit (main result)} & \\",
              r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-12}",
              r"Model & Recency & $K$ & lr & L2 & Best ep. & Val & Test & Epochs & Test & Pooled & AUC & $\Delta$ HiTER $-$ LightGCN \\",
              r"\midrule"]
    for mi, (model, label) in enumerate(MODELS):
        if mi:
            lines.append(r"\addlinespace")
        for tmp in TEMPS:
            o, sel, rf = rows[(model, tmp)]
            val = f"{o['val']:.4f}"
            if (model, tmp) in bold:
                val = rf"\textbf{{{val}}}"
            if model == "hiter-tproj":
                lg = rows[("lightgcn-tproj", tmp)][0]
                delta = o["refit_test"]["acc_student"] - lg["refit_test"]["acc_student"]
                assert abs(delta - o["vs_lightgcn_same_recency"]["diff"]) < 1e-12
                dcell = signed(delta)
            else:
                assert o["vs_lightgcn_same_recency"] is None
                dcell = ""
            lines.append(f"{label} & {TEMP_LABEL[tmp]} & {sel['layers']} & {pow10(sel['lr'])} & {pow10(sel['l2'])} & {sel['best_epoch']} & "
                         f"{val} & {o['trainonly_test']:.4f} & {rf['epochs']} & {o['refit_test']['acc_student']:.4f} & "
                         f"{o['refit_test']['acc_pooled']:.4f} & {o['refit_test']['auc']:.4f} & {dcell} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
lines += [r"\end{document}", ""]
open(A.out, "w").write("\n".join(lines))
print(f"written {A.out}")

"""Two LaTeX tables (LightGCN in the Eedi code; HiTER, the WSDM paper's model) for the 9 S1 signed settings (question graph {none, leaf,
jaccard} x recency {none, loss-month, edge-month}), written to report/eedi_results_tables.tex (compiled with tectonic to
report/eedi_results_tables.pdf). Every number in the table bodies is read from the result records (outputs/, outputs_hiter/,
diag/hiter_results.json); the captions are fixed text (the user's edited version). Checks: the chosen grid point is the validation maximum
of the 12 points, the refit's recorded selection equals it, and the HiTER-minus-LightGCN differences refer to the same refit models."""
import argparse
import glob
import json
import os

E = "/users/onitsure/EEDI"
QQS = ("none", "leaf", "jaccard")
TEMPS = ("none", "loss-month", "edge-month")
TEMP_TEXT = {"none": "none", "loss-month": "loss (month)", "edge-month": "edge (month)"}
POW = {0.001: r"$10^{-3}$", 0.01: r"$10^{-2}$", 0.0001: r"$10^{-4}$", 1e-05: r"$10^{-5}$"}

COMMON = (r"2{,}854 students with more than 200 answers; 115{,}013 test answers, signed answer edges (correct $+1$, wrong $-1$). Each row "
          r"is one setting: 12 grid points ($K \in \{1,2,3\}$ layers $\times$ lr $\in \{10^{-3}, 10^{-2}\}$ $\times$ L2 $\in \{10^{-4}, "
          r"10^{-5}\}$), 3{,}000 epochs each, validation every 10 epochs; the chosen point and epoch have the highest validation accuracy. "
          r"Refit: retrained on train $+$ validation answers for best epoch $+\,1$ epochs and tested once. Accuracies are per student (mean "
          r"over students of the share of their test answers predicted correctly, prediction $=$ logit $\ge 0$) except Pooled (over all test "
          r"answers). Recency: weight $1/(1+\Delta\text{ months})$ on each training answer's loss (loss) or on the graph edges (edge). One "
          r"seed (0).")
CAPTION_LIGHTGCN = r"Eedi T34, LightGCN. " + COMMON
CAPTION_HITER = (r"""Eedi T34, HiTER (LightGCN propagation in Lorentz (LKGR) hyperbolic geometry with a trainable
curvature; encoder identical to the WSDM, trained with the same Eedi protocol as Table~1). """ + COMMON + r""" $c$: learned curvature of
the refit model. $\Delta$ LightGCN: refit test accuracy minus
LightGCN with the same setting (Table~1), Wilcoxon signed-rank $p$ over the 2{,}854 students in parentheses.""")
HEAD = r"""\toprule
 & & \multicolumn{4}{c}{Chosen grid point} & \multicolumn{2}{c}{Train-only} & \multicolumn{4}{c}{Refit (main result)}%s \\
\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-12}
Question graph & Recency & $K$ & lr & L2 & Best ep. & Val & Test & Epochs & Test & Pooled & AUC%s \\
\midrule"""


def variant(root, model, qq, tmp):
    vdir = f"{E}/{root}/S1/{model}/signed/qq-{qq}__t-{tmp}"
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
    rf = json.load(open(f"{vdir}/refit.json"))
    assert len(pts) == 12 and all(p["epochs"] == 3000 and p["eval_every"] == 10 and p["seed"] == 0 for p in pts.values())
    sel = pts[rf["selected_from"]]
    assert sel["val"]["acc_student"] == max(p["val"]["acc_student"] for p in pts.values()) == rf["selected_val_acc_student"]
    assert (rf["layers"], rf["lr"], rf["l2"], rf["epochs"]) == (sel["layers"], sel["lr"], sel["l2"], sel["best_epoch"] + 1)
    assert rf["diverged_at_epoch"] is None
    return pts, sel, rf


def rows(model, root, extra=None):
    data = {(qq, tmp): variant(root, model, qq, tmp) for qq in QQS for tmp in TEMPS}
    best_val = max(sel["val"]["acc_student"] for _, sel, _ in data.values())
    out = []
    for qq in QQS:
        for tmp in TEMPS:
            pts, sel, rf = data[(qq, tmp)]
            v = sel["val"]["acc_student"]
            b = (lambda s: rf"\textbf{{{s}}}") if v == best_val else (lambda s: s)       # bold: highest validation accuracy of the table
            cells = [qq, TEMP_TEXT[tmp], str(sel["layers"]), POW[sel["lr"]], POW[sel["l2"]], str(sel["best_epoch"]), b(f"{v:.4f}"),
                     f"{sel['test']['acc_student']:.4f}", str(rf["epochs"]), f"{rf['test']['acc_student']:.4f}",
                     f"{rf['test']['acc_pooled']:.4f}", f"{rf['test']['auc']:.4f}"]
            if extra:
                cells += extra(qq, tmp, pts, rf)
            out.append(" & ".join(cells) + r" \\")
        if qq != QQS[-1]:
            out.append(r"\addlinespace")
    return data, out


ap = argparse.ArgumentParser()
ap.add_argument("--out", default=f"{E}/report/eedi_results_tables.tex")
A = ap.parse_args()
hres = json.load(open(f"{E}/diag/hiter_results.json"))
lg_data, lg_rows = rows("lightgcn", "outputs")


def hiter_extra(qq, tmp, pts, rf):
    h = hres[f"qq-{qq} t-{tmp}"]
    assert h["chosen"] == rf["selected_from"] and h["refit_test"]["acc_student"] == rf["test"]["acc_student"]
    lsel = lg_data[(qq, tmp)][2]
    assert abs(h["lightgcn"]["refit_test"]["acc_student"] - lsel["test"]["acc_student"]) < 1e-12
    assert abs((rf["test"]["acc_student"] - lsel["test"]["acc_student"]) - h["vs_lightgcn_same"]["diff"]) < 1e-12
    diff = h["vs_lightgcn_same"]["diff"]
    return [("$+$" if diff >= 0 else "$-$") + f"{abs(diff):.4f}"]


hi_data, hi_rows = rows("hiter", "outputs_hiter", hiter_extra)
div = [p for pts, _, _ in hi_data.values() for p in pts.values() if p["diverged_at_epoch"] is not None]
assert all(p["lr"] == 0.01 for p in div) and len(div) == sum(p["lr"] == 0.01 for pts, _, _ in hi_data.values() for p in pts.values())

tex = rf"""\documentclass[10pt]{{article}}
\usepackage[landscape,margin=1.6cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}
\usepackage[position=top,skip=8pt]{{caption}}
\pagestyle{{empty}}
\begin{{document}}

\begin{{table}}[p]
\centering
\small
\caption{{{CAPTION_LIGHTGCN}}}
\begin{{tabular}}{{llcccrcc rccc}}
{HEAD % ("", "")}
{chr(10).join(lg_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[p]
\centering
\small
\caption{{{CAPTION_HITER}}}
\begin{{tabular}}{{llcccrcc rccc c}}
{HEAD % (" & ", r" & $\Delta$ LightGCN")}
{chr(10).join(hi_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\end{{document}}
"""
os.makedirs(os.path.dirname(A.out), exist_ok=True)
open(A.out, "w").write(tex)
print(f"wrote {A.out}")

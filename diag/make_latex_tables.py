"""Two LaTeX tables (LightGCN in the Eedi code; HiTER, the WSDM paper's model) for the 9 S1 signed settings (question graph {none, leaf,
jaccard} x recency {none, loss-month, edge-month}), written to report/eedi_results_tables.tex. Every number is read from the result
records (outputs/, outputs_hiter/, diag/hiter_results.json); nothing is typed by hand. Checks: the chosen grid point is the validation
maximum of the 12 points, the refit's recorded selection equals it, and the HiTER-vs-LightGCN numbers refer to the same refit models."""
import glob
import json
import os

E = "/users/onitsure/EEDI"
QQS = ("none", "leaf", "jaccard")
TEMPS = ("none", "loss-month", "edge-month")
REC = ("none", "loss-month")                       # the recommended setting (EXPERIMENTS.md)
TEMP_TEXT = {"none": "none", "loss-month": "loss (month)", "edge-month": "edge (month)"}
POW = {0.001: r"$10^{-3}$", 0.01: r"$10^{-2}$", 0.0001: r"$10^{-4}$", 1e-05: r"$10^{-5}$"}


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
            b = (lambda s: rf"\textbf{{{s}}}") if v == best_val else (lambda s: s)
            name = qq + (r"$^\dagger$" if (qq, tmp) == REC else "")
            cells = [name, TEMP_TEXT[tmp], str(sel["layers"]), POW[sel["lr"]], POW[sel["l2"]], str(sel["best_epoch"]), b(f"{v:.4f}"),
                     f"{sel['test']['acc_student']:.4f}", str(rf["epochs"]), f"{rf['test']['acc_student']:.4f}",
                     f"{rf['test']['acc_pooled']:.4f}", f"{rf['test']['auc']:.4f}"]
            if extra:
                cells += extra(qq, tmp, pts, rf)
            out.append(" & ".join(cells) + r" \\")
        if qq != QQS[-1]:
            out.append(r"\addlinespace")
    return data, out


def divergence(data):
    div = [(k, p["diverged_at_epoch"], p["lr"]) for pts, _, _ in data.values() for k, p in pts.items() if p["diverged_at_epoch"] is not None]
    n_lr2 = sum(1 for pts, _, _ in data.values() for p in pts.values() if p["lr"] == 0.01)
    return div, n_lr2


irt = json.load(open(f"{E}/outputs/S1/baselines.json"))["baselines"]["irt"]["refit"]["test"]
hres = json.load(open(f"{E}/diag/hiter_results.json"))

lg_data, lg_rows = rows("lightgcn", "outputs")
lg_div, _ = divergence(lg_data)


def hiter_extra(qq, tmp, pts, rf):
    h = hres[f"qq-{qq} t-{tmp}"]
    assert h["chosen"] == rf["selected_from"] and h["refit_test"]["acc_student"] == rf["test"]["acc_student"]
    lsel = lg_data[(qq, tmp)][2]
    assert abs(h["lightgcn"]["refit_test"]["acc_student"] - lsel["test"]["acc_student"]) < 1e-12
    assert abs((rf["test"]["acc_student"] - lsel["test"]["acc_student"]) - h["vs_lightgcn_same"]["diff"]) < 1e-12
    c = h["vs_lightgcn_same"]
    sign = "$+$" if c["diff"] >= 0 else "$-$"
    return [f"{rf['curvature_c']:.3f}", f"{sign}{abs(c['diff']):.4f} ({c['p']:.2f})"]


hi_data, hi_rows = rows("hiter", "outputs_hiter", hiter_extra)
hi_div, hi_lr2 = divergence(hi_data)
assert all(lr == 0.01 for _, _, lr in hi_div) and len(hi_div) == hi_lr2      # every lr 1e-2 point diverged, no lr 1e-3 point did
d_lo, d_hi = min(e for _, e, _ in hi_div), max(e for _, e, _ in hi_div)
irt_cells = ["\\multicolumn{9}{l}{IRT (student ability + question difficulty, logistic regression)}",
             f"{irt['acc_student']:.4f}", f"{irt['acc_pooled']:.4f}", f"{irt['auc']:.4f}"]

HEAD = r"""\toprule
 & & \multicolumn{4}{c}{Chosen grid point} & \multicolumn{2}{c}{Train-only} & \multicolumn{4}{c}{Refit (main result)}%s \\
\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-12}
Question graph & Recency & $K$ & lr & L2 & Best ep. & Val & Test & Epochs & Test & Pooled & AUC%s \\
\midrule"""
COMMON = (r"S1 students (2{,}854 with more than 200 answers; 115{,}013 test answers), signed answer edges (correct $+1$, wrong $-1$). "
          r"Each row is one setting: 12 grid points ($K \in \{1,2,3\}$ layers $\times$ lr $\in \{10^{-3}, 10^{-2}\}$ $\times$ "
          r"L2 $\in \{10^{-4}, 10^{-5}\}$), 3{,}000 epochs each, validation every 10 epochs; the chosen point and epoch have the "
          r"highest validation accuracy. Refit: retrained on train $+$ validation answers for best epoch $+\,1$ epochs and tested once. "
          r"Accuracies are per student (mean over students of the share of their test answers predicted correctly, prediction "
          r"$=$ logit $\ge 0$) except Pooled (over all test answers). Recency: weight $1/(1+\Delta\text{ months})$ on each training "
          r"answer's loss (loss) or on the graph edges (edge). Bold: highest validation accuracy in the table. $^\dagger$\,Recommended "
          r"setting. One seed (0).")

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
\caption{{Eedi T34, LightGCN (Eedi code). {COMMON} {"No grid point diverged." if not lg_div else f"{len(lg_div)} grid points diverged."}}}
\begin{{tabular}}{{llcccrcc rccc}}
{HEAD % ("", "")}
{chr(10).join(lg_rows)}
\midrule
{" & ".join(irt_cells)} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[p]
\centering
\small
\caption{{Eedi T34, HiTER (the WSDM paper's model: LightGCN propagation in Lorentz (LKGR) hyperbolic geometry with a trainable
curvature; encoder identical to the WSDM code, trained with the same Eedi protocol as Table~1). {COMMON} $c$: learned curvature of
the refit model (clamped at $\ge 0.01$ before each optimiser step, as in the WSDM code, so it can end slightly below 0.01; $c \to 0$
is flat geometry, i.e.\ LightGCN). All {hi_lr2} grid points with lr $10^{{-2}}$ diverged (non-finite loss at epochs {d_lo}--{d_hi}; the
best checkpoint before that was kept; none was chosen); no lr $10^{{-3}}$ point diverged. $\Delta$ LightGCN: refit test accuracy minus
LightGCN with the same setting (Table~1), Wilcoxon signed-rank $p$ over the 2{{,}}854 students in parentheses.}}
\begin{{tabular}}{{llcccrcc rccc cc}}
{HEAD % (" & & ", r" & $c$ & $\Delta$ LightGCN ($p$)")}
{chr(10).join(hi_rows)}
\midrule
{" & ".join(irt_cells)} & & \\
\bottomrule
\end{{tabular}}
\end{{table}}

\end{{document}}
"""
os.makedirs(f"{E}/report", exist_ok=True)
open(f"{E}/report/eedi_results_tables.tex", "w").write(tex)
print(tex)

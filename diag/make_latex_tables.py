"""Two LaTeX tables for the S1 signed settings, written to report/eedi_results_tables.tex (compiled with tectonic to
report/eedi_results_tables.pdf):
  Table 1  LightGCN in the Eedi code. Question init random (free per-question embeddings with a random start): question graph
           {none, leaf, jaccard} x recency {none, loss-month, edge-month} (outputs/); question init projection (lightgcn-tproj, the
           WWW/WSDM question input): question graph {text, text-jaccard} x recency (outputs_text/). No Delta column.
  Table 2  HiTER, the WSDM paper's model, the same rows (random: outputs_hiter/; projection = hiter-tproj from outputs_hiter_text/).
           Delta LightGCN: minus the Table 1 row with the same question init, question graph and recency.
Bold: the highest validation accuracy among the rows of the table.
(Until 2026-11-27 the text-initialised models had Tables 3 and 4 of their own, with PCA init and no-graph rows too; the user merged
the projection rows with the text graphs into Tables 1 and 2 and dropped the rest (four-table version: git commit 39c56ee). The same
day the user removed the random-init rows with the text graphs and Table 1's Delta random init column (21-row version: local copy,
not in git, logs/merge_tables_build/make_latex_tables_21rows.py). The random-init text-graph variants are still read and checked,
not shown.)
Every number in the table bodies is read from the result records (outputs/, outputs_hiter/, outputs_text/, outputs_hiter_text/,
diag/hiter_results.json, diag/text_results.json, diag/hiter_text_results.json); the captions are fixed text (the user's edited
version, trimmed by the user on 2026-11-27, plus the question-init sentences of the former Tables 3 and 4) plus the definition of the
text graphs (Table 1, pair counts read from the records) and a generated note on rows with the bold validation accuracy to four
decimals. Chosen points from runs that diverged later are checked (best checkpoint before the divergence, refit not diverged) but get
no caption note. Checks: the chosen grid point is the validation maximum of the 12 points, the refit's recorded selection equals it,
and the differences refer to the same refit models and equal those of the results scripts (diag/hiter_results.py,
diag/text_results.py, diag/hiter_text_results.py).

--root ROOT --results JSON --out FILE: the same tables from ONE output root that holds all 66 variants at another student threshold
(the threshold-50 run: --root outputs_t50 --results diag/t50_results.json --out report/eedi_results_tables_t50.tex); JSON is
diag/threshold_results.py's output for that root, against which the chosen points, metrics and differences are cross-checked. The
captions take the threshold and the numbers of students and test answers from the root's records; the note on near-ties of the bold
validation accuracy is generated for every table. Run on links to the threshold-200 records (diag/threshold_results.py --merged-200),
this mode writes the same file as the default mode, byte for byte."""
import argparse
import glob
import json
import os

E = "/users/onitsure/EEDI"
QQS = ("none", "leaf", "jaccard")                                   # the ID-table graphs of the first runs
LG_QQS = QQS + ("text", "text-jaccard")                             # random question init: every graph run (read and checked)
RAND_QQS = QQS                                                      # random question init: the graphs shown
PROJ_QQS = ("text", "text-jaccard")                                 # projection question init: the text graphs (shown)
INITS = ("random", "projection")
TEMPS = ("none", "loss-month", "edge-month")
TEMP_TEXT = {"none": "none", "loss-month": "loss (month)", "edge-month": "edge (month)"}
QQ_TEXT = {"none": "none", "leaf": "leaf", "jaccard": "jaccard", "text": "text", "text-jaccard": r"text $\cap$ jaccard"}
POW = {0.001: r"$10^{-3}$", 0.01: r"$10^{-2}$", 0.0001: r"$10^{-4}$", 1e-05: r"$10^{-5}$"}

COMMON = (r"@NST@ students with more than @MIN@ answers; @NTEST@ test answers, signed answer edges (correct $+1$, wrong $-1$). Each row "
          r"is one setting: 12 grid points ($K \in \{1,2,3\}$ layers $\times$ lr $\in \{10^{-3}, 10^{-2}\}$ $\times$ L2 $\in \{10^{-4}, "
          r"10^{-5}\}$), 3{,}000 epochs each, validation every 10 epochs; the chosen point and epoch have the highest validation accuracy. "
          r"Refit: retrained on train $+$ validation answers for best epoch $+\,1$ epochs and tested once. Accuracies are per student (mean "
          r"over students of the share of their test answers predicted correctly, prediction $=$ logit $\ge 0$) except Pooled (over all test "
          r"answers). Recency: weight $1/(1+\Delta\text{ months})$ on each training answer's loss (loss) or on the graph edges (edge). One "
          r"seed (0).")
CAPTION_LIGHTGCN = r"Eedi T34, LightGCN. " + COMMON
TEXT_GRAPHS = (r" Question graph text: the 1\%% of question pairs whose texts are most similar (cosine similarity of their SBERT "
               r"all-MiniLM-L6-v2 embeddings $\ge %.3f$; %s pairs), as in the WWW; text $\cap$ jaccard: the pairs in both the text "
               r"and the jaccard graph (%s pairs).")
CAPTION_HITER = (r"""Eedi T34, HiTER (LightGCN propagation in Lorentz (LKGR) hyperbolic geometry with a trainable
curvature; encoder identical to the WSDM, trained with the same Eedi protocol as Table~1). """ + COMMON + r""" $\Delta$ LightGCN: refit test accuracy minus
LightGCN with the same setting (Table~1).""")
INIT_LIGHTGCN = (r" Question init: random, randomly initialised question embeddings; projection, each question's text is embedded "
                 r"with SBERT (all-MiniLM-L6-v2, 384 dimensions) and the layer-0 embedding of question $q$ is $W x_q$, with $x_q$ its "
                 r"fixed text embedding and $W$ a learned $64 \times 384$ matrix shared by all questions (no per-question parameters).")
INIT_HITER = r" Question init as in Table~1; projection: the layer-0 (tangent) vector of question $q$ is $W x_q$."


def head(delta=None):
    """Column heads; delta: the last column's reference (a Delta column), None: no Delta column."""
    d = "" if delta is None else " &"
    return (r"\toprule" "\n"
            r" & & & \multicolumn{4}{c}{Chosen grid point} & \multicolumn{2}{c}{Train-only} & \multicolumn{4}{c}{Refit (main result)}" + d +
            r" \\" "\n"
            r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(lr){10-13}" "\n"
            r"Question init & Question graph & Recency & $K$ & lr & L2 & Best ep. & Val & Test & Epochs & Test & Pooled & AUC" +
            ("" if delta is None else rf" & $\Delta$ {delta}") + r" \\" "\n"
            r"\midrule")


def variant(root, model, qq, tmp):
    vdir = os.path.join(E, root, "S1", model, "signed", f"qq-{qq}__t-{tmp}")        # root: relative to E, or absolute
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
    rf = json.load(open(f"{vdir}/refit.json"))
    assert len(pts) == 12 and all(p["epochs"] == 3000 and p["eval_every"] == 10 and p["seed"] == 0 for p in pts.values())
    assert all(p["model"] == model and p["qq"] == qq and p["temporal"] == tmp for p in list(pts.values()) + [rf])
    sel = pts[rf["selected_from"]]
    assert sel["val"]["acc_student"] == max(p["val"]["acc_student"] for p in pts.values()) == rf["selected_val_acc_student"]
    assert (rf["layers"], rf["lr"], rf["l2"], rf["epochs"]) == (sel["layers"], sel["lr"], sel["l2"], sel["best_epoch"] + 1)
    assert rf["diverged_at_epoch"] is None
    assert all(r.get("min_answers", 200) == MIN_ANSWERS and r["n_evaluated"] == N_ST and r["test"]["n_pairs"] == N_TEST
               for r in list(pts.values()) + [rf])
    return pts, sel, rf


def same_metrics(a, b):
    return all(abs(a[k] - b[k]) < 1e-12 for k in ("acc_student", "acc_pooled", "auc"))


def best_val(data):
    return max(sel["val"]["acc_student"] for _, sel, _ in data.values())


def cells(sel, rf, bold):
    v = f"{sel['val']['acc_student']:.4f}"
    return [str(sel["layers"]), POW[sel["lr"]], POW[sel["l2"]], str(sel["best_epoch"]), rf"\textbf{{{v}}}" if bold else v,
            f"{sel['test']['acc_student']:.4f}", str(rf["epochs"]), f"{rf['test']['acc_student']:.4f}",
            f"{rf['test']['acc_pooled']:.4f}", f"{rf['test']['auc']:.4f}"]


def signed(x):
    s = f"{abs(x):.4f}"
    return s if s == "0.0000" else ("$+$" if x > 0 else "$-$") + s


def tie_note(data, label):
    """Caption note when another row shows the bold (highest) validation accuracy to four decimals."""
    bv = best_val(data)
    best = [k for k, (_, sel, _) in data.items() if sel["val"]["acc_student"] == bv]
    others = [k for k, (_, sel, _) in data.items() if f"{sel['val']['acc_student']:.4f}" == f"{bv:.4f}" and sel["val"]["acc_student"] != bv]
    if not others:
        return ""
    return " Bold: the highest validation accuracy, %.6f (%s); %s." % (bv, label(best[0]), "; ".join(
        f"{label(k)}: {data[k][1]['val']['acc_student']:.6f}" for k in others))


def check_diverged_choices(data):
    """Chosen points taken from a run that diverged later: the best checkpoint is before the divergence and the refit did not diverge
    (checked only; the user's trimmed captions carry no note on them, diag/threshold_results.py and the results scripts list them)."""
    for k, (pts, sel, rf) in data.items():
        if sel["diverged_at_epoch"] is not None:
            assert sel["best_epoch"] < sel["diverged_at_epoch"] and rf["diverged_at_epoch"] is None and rf["epochs"] == sel["best_epoch"] + 1


def body(groups, data, lead, extra=None, sep=lambda g: r"\addlinespace"):
    """groups: lists of keys of `data`; one row per key, `sep(group)` before every group but the first; bold: the table's highest
    validation accuracy."""
    bv = best_val(data)
    out = []
    for gi, keys in enumerate(groups):
        if gi:
            out.append(sep(keys))
        for k in keys:
            pts, sel, rf = data[k]
            row = lead(k) + cells(sel, rf, sel["val"]["acc_student"] == bv) + (extra(k, pts, rf) if extra else [])
            out.append(" & ".join(row) + r" \\")
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--out", default=f"{E}/report/eedi_results_tables.tex")
ap.add_argument("--root", help="one output root with all 66 variants (default: the threshold-200 roots)")
ap.add_argument("--results", help="diag/threshold_results.py's JSON for --root")
A = ap.parse_args()
ONE = A.root is not None
assert ONE == (A.results is not None), "--root and --results go together"
if ONE:
    ROOT = os.path.abspath(A.root)
    src = lambda model, qq: ROOT                                    # noqa: E731
    gres = json.load(open(A.results))
else:
    def src(model, qq):
        if model == "lightgcn":
            return "outputs_text" if qq.startswith("text") else "outputs"
        if model == "hiter":
            return "outputs_hiter_text" if qq.startswith("text") else "outputs_hiter"
        return "outputs_text" if model.startswith("lightgcn") else "outputs_hiter_text"
    hres = json.load(open(f"{E}/diag/hiter_results.json"))
    tres = json.load(open(f"{E}/diag/text_results.json"))
    htres = json.load(open(f"{E}/diag/hiter_text_results.json"))
data_json = json.load(open(os.path.join(E, src("lightgcn", "none"), "S1", "data.json")))
MIN_ANSWERS, N_ST, N_TEST = data_json.get("min_answers", 200), data_json["n_evaluated"], data_json["answers_by_part"]["test"]
assert data_json["setting"] == "S1" and data_json["n_users"] == N_ST
if ONE:
    g = gres["_data"]
    assert (g["min_answers"], g["n_evaluated"], g["n_test_answers"], g["split_fingerprint"]) == \
           (MIN_ANSWERS, N_ST, N_TEST, data_json["split_fingerprint"])
fmt_n = lambda n: f"{n:,}".replace(",", "{,}")                      # noqa: E731
NUMS = {"@NST@": fmt_n(N_ST), "@MIN@": str(MIN_ANSWERS), "@NTEST@": fmt_n(N_TEST)}


def fill(text):
    for k, v in NUMS.items():
        text = text.replace(k, v)
    assert "@" not in text
    return text


def gcheck(model, qq, tmp, sel, rf):
    """--root: the row equals diag/threshold_results.py's; returns its entry."""
    r = gres[f"{model} qq-{qq} t-{tmp}"]
    assert r["chosen"] == rf["selected_from"] and r["val"] == sel["val"]["acc_student"] and same_metrics(r["refit_test"], rf["test"])
    assert r["best_epoch"] == sel["best_epoch"] and r["refit_epochs"] == rf["epochs"]
    return r


# Table 1: LightGCN, random question init (every graph) and projection init (the text graphs)
lg = {(qq, tmp): variant(src("lightgcn", qq), "lightgcn", qq, tmp) for qq in LG_QQS for tmp in TEMPS}
for (qq, tmp), (_, sel, rf) in lg.items():                          # = diag/text_results.py (--root: diag/threshold_results.py)
    if ONE:
        gcheck("lightgcn", qq, tmp, sel, rf)
        continue
    t = tres[f"lightgcn qq-{qq} t-{tmp}"]
    assert t["chosen"] == rf["selected_from"] and t["val"] == sel["val"]["acc_student"] and same_metrics(t["refit_test"], rf["test"])
info = {qq: [lg[(qq, tmp)][2]["qq_info"] for tmp in TEMPS] for qq in ("text", "text-jaccard")}
assert all(i == info[qq][0] for qq in info for i in info[qq])       # the same graph in the three recency modes
assert info["text-jaccard"][0]["text_threshold"] == info["text"][0]["text_threshold"]
assert info["text-jaccard"][0]["text_pairs"] == info["text"][0]["n_pairs"]
assert info["text-jaccard"][0]["jaccard_pairs"] == lg[("jaccard", "none")][2]["qq_info"]["n_pairs"]
lgp = {(qq, tmp): variant(src("lightgcn-tproj", qq), "lightgcn-tproj", qq, tmp) for qq in PROJ_QQS for tmp in TEMPS}
for (qq, tmp), (pts, sel, rf) in lgp.items():                       # the same question graph as the random-init rows
    assert rf["text_features"]["sbert_model"] == "all-MiniLM-L6-v2" and rf["qq_info"] == lg[(qq, tmp)][2]["qq_info"]
if not ONE:                                                         # the threshold-200 runs: no LightGCN-text point diverged
    assert not [p for pts, _, _ in lgp.values() for p in pts.values() if p["diverged_at_epoch"] is not None]
for (qq, tmp), (_, sel, rf) in lgp.items():                         # = diag/text_results.py (--root: diag/threshold_results.py)
    if ONE:
        gcheck("lightgcn-tproj", qq, tmp, sel, rf)
        continue
    t = tres[f"lightgcn-tproj qq-{qq} t-{tmp}"]
    assert t["chosen"] == rf["selected_from"] and t["val"] == sel["val"]["acc_student"] and same_metrics(t["refit_test"], rf["test"])
    assert t["best_epoch"] == sel["best_epoch"] and t["refit_epochs"] == rf["epochs"]
# the rows shown: random init with the graphs of RAND_QQS, projection init with the text graphs
t1 = {("random", qq, tmp): lg[(qq, tmp)] for qq in RAND_QQS for tmp in TEMPS}
t1.update({("projection", qq, tmp): lgp[(qq, tmp)] for qq in PROJ_QQS for tmp in TEMPS})
assert len(t1) == 15


def groups_of():
    return [[(init, qq, tmp) for tmp in TEMPS] for init, qqs in (("random", RAND_QQS), ("projection", PROJ_QQS)) for qq in qqs]


def sep(keys):                                                      # a rule between the question inits, a space between graphs
    return r"\midrule" if keys[0][0] == "projection" and keys[0][1] == PROJ_QQS[0] else r"\addlinespace"


label3 = lambda k: f"{k[0]}, {QQ_TEXT[k[1]]}, {TEMP_TEXT[k[2]]}"    # noqa: E731
lead3 = lambda k: [k[0], QQ_TEXT[k[1]], TEMP_TEXT[k[2]]]            # noqa: E731
caption_lg = fill(CAPTION_LIGHTGCN) + TEXT_GRAPHS % (info["text"][0]["text_threshold"], fmt_n(info["text"][0]["n_pairs"]),
                                                     fmt_n(info["text-jaccard"][0]["n_pairs"])) + INIT_LIGHTGCN + tie_note(t1, label3)
check_diverged_choices(t1)
lg_rows = body(groups_of(), t1, lead3, sep=sep)


# Table 2: HiTER, the same rows; Delta LightGCN = minus the Table 1 row with the same question init, question graph and recency
def hiter_extra(k, pts, rf):
    init, qq, tmp = k
    if init == "projection":
        lsel = lgp[(qq, tmp)][2]
        diff = rf["test"]["acc_student"] - lsel["test"]["acc_student"]
        if ONE:                                                     # = diag/threshold_results.py
            r = gcheck("hiter-tproj", qq, tmp, pts[rf["selected_from"]], rf)
            assert abs(diff - r["vs_lightgcn_same"]["diff"]) < 1e-12
            return [signed(diff)]
        h = htres[f"hiter-tproj qq-{qq} t-{tmp}"]                  # = diag/hiter_text_results.py
        assert h["chosen"] == rf["selected_from"] and same_metrics(h["refit_test"], rf["test"]) and same_metrics(h["lightgcn_same"]["refit_test"], lsel["test"])
        assert abs(diff - h["vs_lightgcn_same"]["diff"]) < 1e-12
        return [signed(diff)]
    lsel = lg[(qq, tmp)][2]
    diff = rf["test"]["acc_student"] - lsel["test"]["acc_student"]
    if ONE:                                                         # = diag/threshold_results.py
        r = gcheck("hiter", qq, tmp, pts[rf["selected_from"]], rf)
        assert abs(diff - r["vs_lightgcn_same"]["diff"]) < 1e-12
        return [signed(diff)]
    assert qq in RAND_QQS
    h = hres[f"qq-{qq} t-{tmp}"]
    assert h["chosen"] == rf["selected_from"] and h["refit_test"]["acc_student"] == rf["test"]["acc_student"]
    assert abs(h["lightgcn"]["refit_test"]["acc_student"] - lsel["test"]["acc_student"]) < 1e-12
    assert abs(diff - h["vs_lightgcn_same"]["diff"]) < 1e-12
    return [signed(h["vs_lightgcn_same"]["diff"])]


hi = {(qq, tmp): variant(src("hiter", qq), "hiter", qq, tmp) for qq in LG_QQS for tmp in TEMPS}
hip = {(qq, tmp): variant(src("hiter-tproj", qq), "hiter-tproj", qq, tmp) for qq in PROJ_QQS for tmp in TEMPS}
for (qq, tmp), (pts, sel, rf) in hip.items():
    assert rf["text_features"]["sbert_model"] == "all-MiniLM-L6-v2" and rf["qq_info"] == hi[(qq, tmp)][2]["qq_info"]
if not ONE:                                                         # the threshold-200 runs: exactly the lr 1e-2 points diverged
    for dd in (hi, hip):
        div = [p for pts, _, _ in dd.values() for p in pts.values() if p["diverged_at_epoch"] is not None]
        assert all(p["lr"] == 0.01 for p in div) and len(div) == sum(p["lr"] == 0.01 for pts, _, _ in dd.values() for p in pts.values())
for (qq, tmp), (_, sel, rf) in hip.items():                         # = diag/hiter_text_results.py (--root: diag/threshold_results.py)
    if ONE:
        gcheck("hiter-tproj", qq, tmp, sel, rf)
        continue
    h = htres[f"hiter-tproj qq-{qq} t-{tmp}"]
    assert h["chosen"] == rf["selected_from"] and h["val"] == sel["val"]["acc_student"] and same_metrics(h["refit_test"], rf["test"])
    assert h["best_epoch"] == sel["best_epoch"] and h["refit_epochs"] == rf["epochs"]
t2 = {("random", qq, tmp): hi[(qq, tmp)] for qq in RAND_QQS for tmp in TEMPS}
t2.update({("projection", qq, tmp): hip[(qq, tmp)] for qq in PROJ_QQS for tmp in TEMPS})
assert len(t2) == 15
hi_rows = body(groups_of(), t2, lead3, hiter_extra, sep=sep)
caption_hi = fill(CAPTION_HITER) + " Question graphs text and text $\\cap$ jaccard as in Table~1." + INIT_HITER + tie_note(t2, label3)
check_diverged_choices(t2)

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
\caption{{{caption_lg}}}
\begin{{tabular}}{{lllcccrcc rccc}}
{head()}
{chr(10).join(lg_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[p]
\centering
\small
\caption{{{caption_hi}}}
\begin{{tabular}}{{lllcccrcc rccc c}}
{head("LightGCN")}
{chr(10).join(hi_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\end{{document}}
"""
os.makedirs(os.path.dirname(A.out), exist_ok=True)
open(A.out, "w").write(tex)
print(f"wrote {A.out}")

"""Four LaTeX tables for the S1 signed settings, written to report/eedi_results_tables.tex (compiled with tectonic to
report/eedi_results_tables.pdf):
  Table 1  LightGCN in the Eedi code, question graph {none, leaf, jaccard, text, text-jaccard} x recency {none, loss-month, edge-month}
           (none/leaf/jaccard from outputs/, the two text graphs from outputs_text/);
  Table 2  HiTER, the WSDM paper's model, question graph {none, leaf, jaccard, text, text-jaccard} x recency (none/leaf/jaccard from
           outputs_hiter/, the two text graphs from outputs_hiter_text/);
  Table 3  LightGCN with the question text as the starting question embeddings (lightgcn-tproj, lightgcn-tpca), question graph
           {none, text, text-jaccard} x recency (outputs_text/);
  Table 4  HiTER with the question text as the starting question embeddings (hiter-tproj, hiter-tpca), question graph
           {none, text, text-jaccard} x recency (outputs_hiter_text/).
Every number in the table bodies is read from the result records (outputs/, outputs_hiter/, outputs_text/, outputs_hiter_text/,
diag/hiter_results.json, diag/text_results.json, diag/hiter_text_results.json); the captions are fixed text (the user's edited
version, trimmed by the user on 2026-11-27) plus the definition of the text graphs (Table 1, pair counts read from the records) and a
generated note on rows with the bold validation accuracy to four decimals. Chosen points from runs that diverged later are checked
(best checkpoint before the divergence, refit not diverged) but get no caption note. Checks: the chosen grid point is the
validation maximum of the 12 points, the refit's recorded selection equals it, and the differences refer to the same refit models and
equal those of the results scripts (diag/hiter_results.py, diag/text_results.py, diag/hiter_text_results.py).

--root ROOT --results JSON --out FILE: the same four tables from ONE output root that holds all 66 variants at another student threshold
(the threshold-50 run: --root outputs_t50 --results diag/t50_results.json --out report/eedi_results_tables_t50.tex); JSON is
diag/threshold_results.py's output for that root, against which the chosen points, metrics and differences are cross-checked. The
captions take the threshold, the numbers of students and test answers and the PCA scale from the root's records; the note on near-ties
of the bold validation accuracy is generated for every table. Run on links to the threshold-200 records
(diag/threshold_results.py --merged-200), this mode writes the same file as the default mode, byte for byte."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, "/users/onitsure/EEDI")
from eedi.models import hiter_init_std  # noqa: E402

E = "/users/onitsure/EEDI"
QQS = ("none", "leaf", "jaccard")                                   # the ID-table graphs of the first runs
LG_QQS = QQS + ("text", "text-jaccard")                             # LightGCN (Table 1) and HiTER (Table 2)
TEXT_QQS = ("none", "text", "text-jaccard")                         # text-initialised LightGCN (Table 3) and HiTER (Table 4)
TEXT_MODELS = (("lightgcn-tproj", "projection"), ("lightgcn-tpca", "PCA"))
HTEXT_MODELS = (("hiter-tproj", "projection"), ("hiter-tpca", "PCA"))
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
CAPTION_TEXT = (r"Eedi T34, LightGCN with the question text as the starting question embeddings; protocol, student embeddings and "
                r"question graphs as in Table~1. Each question's text is embedded with SBERT (all-MiniLM-L6-v2, 384 dimensions). "
                r"Projection: the layer-0 embedding of question $q$ is $W x_q$, with $x_q$ its fixed text embedding and $W$ a learned "
                r"$64 \times 384$ matrix shared by all questions (no per-question parameters). PCA: the layer-0 question embeddings start "
                r"at the first 64 principal components of the text embeddings, scaled to a root mean square of 0.1 like LightGCN's random "
                r"start, and are then trained freely like LightGCN's question embeddings. $\Delta$ LightGCN: refit test accuracy minus "
                r"LightGCN (randomly initialised question embeddings) with the same question graph and recency (Table~1).")
CAPTION_HTEXT = (r"Eedi T34, HiTER with the question text as the starting question embeddings; protocol, student embeddings and "
                 r"question graphs as in Table~2, question texts embedded as in Table~3. Projection: the layer-0 (tangent) vector of "
                 r"question $q$ is $W x_q$, with $x_q$ its fixed text embedding and $W$ a learned $64 \times 384$ matrix shared by all "
                 r"questions. PCA: the layer-0 question "
                 r"vectors start at the first 64 principal components of the text embeddings, scaled to a root mean square of %.4f like "
                 r"HiTER's random start, and are then trained freely like HiTER's question embeddings. $\Delta$ HiTER: refit test accuracy "
                 r"minus HiTER (randomly initialised question embeddings) with the same question graph and recency (Table~2).")
HEAD = r"""\toprule
 & & \multicolumn{4}{c}{Chosen grid point} & \multicolumn{2}{c}{Train-only} & \multicolumn{4}{c}{Refit (main result)}%s \\
\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-12}
Question graph & Recency & $K$ & lr & L2 & Best ep. & Val & Test & Epochs & Test & Pooled & AUC%s \\
\midrule"""
HEAD_TEXT = r"""\toprule
 & & & \multicolumn{4}{c}{Chosen grid point} & \multicolumn{2}{c}{Train-only} & \multicolumn{4}{c}{Refit (main result)} & \\
\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(lr){10-13}
Question init & Question graph & Recency & $K$ & lr & L2 & Best ep. & Val & Test & Epochs & Test & Pooled & AUC & $\Delta$ @REF@ \\
\midrule"""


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


# Table 1: LightGCN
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
label_lg = lambda k: f"{QQ_TEXT[k[0]]}, {TEMP_TEXT[k[1]]}"          # noqa: E731
caption_lg = fill(CAPTION_LIGHTGCN) + TEXT_GRAPHS % (info["text"][0]["text_threshold"], fmt_n(info["text"][0]["n_pairs"]),
                                                     fmt_n(info["text-jaccard"][0]["n_pairs"])) + tie_note(lg, label_lg)
check_diverged_choices(lg)
lg_rows = body([[(qq, tmp) for tmp in TEMPS] for qq in LG_QQS], lg, lambda k: [QQ_TEXT[k[0]], TEMP_TEXT[k[1]]])


# Table 2: HiTER
def hiter_extra(k, pts, rf):
    qq, tmp = k
    lsel = lg[(qq, tmp)][2]
    diff = rf["test"]["acc_student"] - lsel["test"]["acc_student"]
    if ONE:                                                         # = diag/threshold_results.py
        r = gcheck("hiter", qq, tmp, pts[rf["selected_from"]], rf)
        assert abs(diff - r["vs_lightgcn_same"]["diff"]) < 1e-12
        return [signed(diff)]
    if qq.startswith("text"):                                       # = diag/hiter_text_results.py
        h = htres[f"hiter qq-{qq} t-{tmp}"]
        assert h["chosen"] == rf["selected_from"] and same_metrics(h["refit_test"], rf["test"]) and same_metrics(h["lightgcn_same"]["refit_test"], lsel["test"])
        assert abs(diff - h["vs_lightgcn_same"]["diff"]) < 1e-12
        return [signed(diff)]
    h = hres[f"qq-{qq} t-{tmp}"]
    assert h["chosen"] == rf["selected_from"] and h["refit_test"]["acc_student"] == rf["test"]["acc_student"]
    assert abs(h["lightgcn"]["refit_test"]["acc_student"] - lsel["test"]["acc_student"]) < 1e-12
    assert abs(diff - h["vs_lightgcn_same"]["diff"]) < 1e-12
    return [signed(h["vs_lightgcn_same"]["diff"])]


hi = {(qq, tmp): variant(src("hiter", qq), "hiter", qq, tmp) for qq in LG_QQS for tmp in TEMPS}
hi_rows = body([[(qq, tmp) for tmp in TEMPS] for qq in LG_QQS], hi, lambda k: [QQ_TEXT[k[0]], TEMP_TEXT[k[1]]], hiter_extra)
if not ONE:                                                         # the threshold-200 runs: exactly the lr 1e-2 points diverged
    div = [p for pts, _, _ in hi.values() for p in pts.values() if p["diverged_at_epoch"] is not None]
    assert all(p["lr"] == 0.01 for p in div) and len(div) == sum(p["lr"] == 0.01 for pts, _, _ in hi.values() for p in pts.values())
label_hi = label_lg
caption_hi = fill(CAPTION_HITER) + " Question graphs text and text $\\cap$ jaccard as in Table~1." + tie_note(hi, label_hi)
check_diverged_choices(hi)


# Table 3: LightGCN with text-initialised question embeddings
def text_extra(k, pts, rf):
    m, qq, tmp = k
    assert rf["text_features"]["sbert_model"] == "all-MiniLM-L6-v2"
    diff = rf["test"]["acc_student"] - lg[(qq, tmp)][2]["test"]["acc_student"]
    if ONE:                                                         # = diag/threshold_results.py's paired comparison
        r = gcheck(m, qq, tmp, pts[rf["selected_from"]], rf)
        assert abs(diff - r["vs_id_same_graph_temporal"]["diff"]) < 1e-12
        return [signed(diff)]
    t = tres[f"{m} qq-{qq} t-{tmp}"]
    assert t["chosen"] == rf["selected_from"] and same_metrics(t["refit_test"], rf["test"])
    # the same difference through text_results.py's paired per-student comparisons: (variant - ID/no graph) - (ID same graph - ID/no graph)
    cross = t["vs_id_nograph_same_temporal"]["diff"] - tres[f"lightgcn qq-{qq} t-{tmp}"]["vs_id_nograph_same_temporal"]["diff"]
    assert abs(diff - cross) < 1e-12
    return [signed(diff)]


tx = {(m, qq, tmp): variant(src(m, qq), m, qq, tmp) for m, _ in TEXT_MODELS for qq in TEXT_QQS for tmp in TEMPS}
if not ONE:                                                         # the threshold-200 runs: no LightGCN-text point diverged
    assert not [p for pts, _, _ in tx.values() for p in pts.values() if p["diverged_at_epoch"] is not None]
INIT_TEXT = dict(TEXT_MODELS)
tx_rows = body([[(m, qq, tmp) for tmp in TEMPS] for m, _ in TEXT_MODELS for qq in TEXT_QQS], tx,
               lambda k: [INIT_TEXT[k[0]], QQ_TEXT[k[1]], TEMP_TEXT[k[2]]], text_extra,
               sep=lambda keys: r"\midrule" if keys[0][1] == TEXT_QQS[0] else r"\addlinespace")
label_tx = lambda k: f"{INIT_TEXT[k[0]]}, {QQ_TEXT[k[1]]}, {TEMP_TEXT[k[2]]}"      # noqa: E731
caption_tx = CAPTION_TEXT + tie_note(tx, label_tx)
check_diverged_choices(tx)


# Table 4: HiTER with text-initialised question embeddings
def htext_extra(k, pts, rf):
    m, qq, tmp = k
    assert rf["text_features"]["sbert_model"] == "all-MiniLM-L6-v2"
    diff = rf["test"]["acc_student"] - hi[(qq, tmp)][2]["test"]["acc_student"]
    if ONE:                                                         # = diag/threshold_results.py's paired comparison
        r = gcheck(m, qq, tmp, pts[rf["selected_from"]], rf)
        assert abs(diff - r["vs_id_same_graph_temporal"]["diff"]) < 1e-12
        return [signed(diff)]
    h = htres[f"{m} qq-{qq} t-{tmp}"]
    assert h["chosen"] == rf["selected_from"] and same_metrics(h["refit_test"], rf["test"])
    assert abs(diff - h["vs_hiter_same_graph_temporal"]["diff"]) < 1e-12      # = diag/hiter_text_results.py's paired comparison
    return [signed(diff)]


htx = {(m, qq, tmp): variant(src(m, qq), m, qq, tmp) for m, _ in HTEXT_MODELS for qq in TEXT_QQS for tmp in TEMPS}
if not ONE:                                                         # the threshold-200 runs: exactly the lr 1e-2 points diverged
    hdiv = [p for pts, _, _ in htx.values() for p in pts.values() if p["diverged_at_epoch"] is not None]
    assert all(p["lr"] == 0.01 for p in hdiv) and len(hdiv) == sum(p["lr"] == 0.01 for pts, _, _ in htx.values() for p in pts.values())
HINIT_TEXT = dict(HTEXT_MODELS)
label_htx = lambda k: f"{HINIT_TEXT[k[0]]}, {QQ_TEXT[k[1]]}, {TEMP_TEXT[k[2]]}"     # noqa: E731
htx_rows = body([[(m, qq, tmp) for tmp in TEMPS] for m, _ in HTEXT_MODELS for qq in TEXT_QQS], htx,
                lambda k: [HINIT_TEXT[k[0]], QQ_TEXT[k[1]], TEMP_TEXT[k[2]]], htext_extra,
                sep=lambda keys: r"\midrule" if keys[0][1] == TEXT_QQS[0] else r"\addlinespace")
nq = {rf["n_questions"] for _, _, rf in htx.values()}
hid = {rf["hidden"] for _, _, rf in htx.values()}
assert len(nq) == 1 and len(hid) == 1
caption_htx = CAPTION_HTEXT % hiter_init_std(nq.pop(), hid.pop()) + tie_note(htx, label_htx)
check_diverged_choices(htx)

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
\begin{{tabular}}{{llcccrcc rccc}}
{HEAD % ("", "")}
{chr(10).join(lg_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[p]
\centering
\small
\caption{{{caption_hi}}}
\begin{{tabular}}{{llcccrcc rccc c}}
{HEAD % (" & ", r" & $\Delta$ LightGCN")}
{chr(10).join(hi_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[p]
\centering
\small
\caption{{{caption_tx}}}
\begin{{tabular}}{{lllcccrcc rccc c}}
{HEAD_TEXT.replace("@REF@", "LightGCN")}
{chr(10).join(tx_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[p]
\centering
\small
\caption{{{caption_htx}}}
\begin{{tabular}}{{lllcccrcc rccc c}}
{HEAD_TEXT.replace("@REF@", "HiTER")}
{chr(10).join(htx_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\end{{document}}
"""
os.makedirs(os.path.dirname(A.out), exist_ok=True)
open(A.out, "w").write(tex)
print(f"wrote {A.out}")

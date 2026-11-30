"""Numbers of POSTER_BRIEF.md (the brief for the poster on the Eedi results at > 200 answers and on the two given-split datasets).

Threshold 200 (S1, signed edges): the 30 rows of report/eedi_results_tables.tex (Table 1 LightGCN, Table 2 HiTER; question init random
x question graph none / leaf / jaccard and projection x text / text-jaccard; x recency none / loss-month / edge-month), read from the
records with the selection checks, and paired per-student comparisons on the refit test answers (the method of
diag/threshold_results.py: mean per-student difference, bootstrap 95% CI over students with 10,000 resamples and seed 0, Wilcoxon
signed-rank p over the students whose accuracies differ, counts of students better / worse / tied):
  vs_irt                         row minus IRT;
  hiter_minus_lightgcn           HiTER row minus the LightGCN row with the same question init, graph and recency (Table 2's Delta);
  projection_minus_random_none   projection-init row minus the random-init row with no question graph and the same recency;
  recency_minus_none             loss-month / edge-month row minus the recency-none row with the same model, init and graph (new here);
  graph_minus_none               random-init row with the leaf / jaccard graph minus the random-init row with no graph, same recency;
  projection_minus_random_same_graph  projection-init row minus the random-init row with the SAME text / text-jaccard graph and recency
                                 (these 12 random-init rows are not in the report tables; they are read from outputs_text/S1/lightgcn and
                                 outputs_hiter_text/S1/hiter with the same checks and given under random_init_text_graph_rows).
Every comparison that diag/text_results.json, diag/hiter_results.json, diag/hiter_text_results.json or diag/paired_final.json also made
is asserted equal to it (difference, p and counts; the CI too for hiter_text_results.json), which checks this script against the scripts
that produced those files. CIs: as in diag/threshold_results.py and diag/hiter_text_results.py, every comparison draws its bootstrap
resamples from its own generator seeded with 0; diag/text_results.py, diag/hiter_results.py and diag/paired_final.py draw all their
comparisons from one generator seeded once, so their CIs differ slightly (same distribution, other resamples).
Also: the S1 data summary, the baselines, the HiTER curvatures and divergences, the parameter counts, and the 12 grid points of
LightGCN / no graph / loss-month.
Given split (All, filtered): the rows, baselines and comparisons of diag/split_results.json (checked by diag/split_results.py), copied.

  python diag/poster_brief_numbers.py --out diag/poster_brief_numbers.json --tables <file for the Markdown tables>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

E = "/users/onitsure/EEDI"
sys.path.insert(0, E)
from eedi import baselines as B  # noqa: E402
from eedi import data as D  # noqa: E402
from eedi.metrics import evaluate, per_student_accuracy  # noqa: E402
from run_eedi import GRID_ORDER, pairs_hash, point_key  # noqa: E402

TEMPS = ("none", "loss-month", "edge-month")
RANDOM_QQ, PROJ_QQ = ("none", "leaf", "jaccard"), ("text", "text-jaccard")
FAMILIES = (("LightGCN", "lightgcn", "lightgcn-tproj"), ("HiTER", "hiter", "hiter-tproj"))
ROOT = {"lightgcn": "outputs", "lightgcn-tproj": "outputs_text", "hiter": "outputs_hiter", "hiter-tproj": "outputs_hiter_text"}
HITER_MODELS = ("hiter", "hiter-tproj")
TEMP_TEXT = {"none": "none", "loss-month": "loss (month)", "edge-month": "edge (month)"}
QQ_TEXT = {"none": "none", "leaf": "leaf", "jaccard": "jaccard", "text": "text", "text-jaccard": "text ∩ jaccard"}
TOL = 1e-12

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--tables", required=True)
A = ap.parse_args()

# data, test answers, IRT ----------------------------------------------------------------------------------------------------------------
data_json = json.load(open(f"{E}/outputs/S1/data.json"))
pairs = np.load(f"{E}/outputs/S1/pairs_test.npz")
users, y = pairs["user_id"], pairs["is_correct"]
d = D.build("S1")
s = D.stage(d, "refit")
assert np.array_equal(pairs["answer_id"], d["answer_id"][s["test"]]) and data_json["test_pairs_hash"] == pairs_hash(d, s["test"])
assert data_json["split_fingerprint"] == d["split_fingerprint"] and data_json["n_evaluated"] == d["n_evaluated"] == d["n_users"] == 2854
base = json.load(open(f"{E}/outputs/S1/baselines.json"))
assert base["split_fingerprint"] == d["split_fingerprint"]
irt_rec = base["baselines"]["irt"]["refit"]
irt = B.scores(d, "irt", s["train"], s["test"], irt_rec["C"])
assert abs(evaluate(users, y, irt)["acc_student"] - irt_rec["test"]["acc_student"]) < TOL
_, u0, per_irt = per_student_accuracy(users, y, irt >= 0)


def per_student(logits):
    _, u, per = per_student_accuracy(users, y, logits >= 0)
    assert np.array_equal(u, u0)
    return per


def paired(a, b):
    rng = np.random.default_rng(0)
    diff = a - b
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = float(wilcoxon(diff[diff != 0]).pvalue) if (diff != 0).any() else 1.0
    return dict(diff=float(diff.mean()), ci95=[float(lo), float(hi)], p=p, better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                tied=int((diff == 0).sum()))


def same_cmp(a, b, ci):
    """a: this script's comparison; b: a results file's (its own key names mapped to these). ci: also compare the CI (only for the
    files whose bootstrap is seeded per comparison, as here)."""
    for k in ("diff", "ci95", "p", "better", "worse", "tied") if ci else ("diff", "p", "better", "worse", "tied"):
        if k == "ci95":
            assert all(abs(x - z) < TOL for x, z in zip(a[k], b[k])), (k, a[k], b[k])
        elif k == "p":
            assert abs(a[k] - b[k]) <= 1e-9 * max(abs(b[k]), 1e-300), (k, a[k], b[k])
        elif isinstance(b[k], float):
            assert abs(a[k] - b[k]) < TOL, (k, a[k], b[k])
        else:
            assert a[k] == b[k], (k, a[k], b[k])


def load_variant(model, qq, tmp, root=None):
    root = root or ROOT[model]
    vdir = os.path.join(E, root, "S1", model, "signed", f"qq-{qq}__t-{tmp}")
    pts = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{vdir}/trainonly/*.json")}
    rf = json.load(open(f"{vdir}/refit.json"))
    assert sorted(pts) == sorted(GRID_ORDER), vdir
    for k, p in pts.items():
        assert p["epochs"] == 3000 and p["eval_every"] == 10 and p["seed"] == 0 and point_key(p["layers"], p["lr"], p["l2"]) == k, vdir
    for r in list(pts.values()) + [rf]:
        assert (r["setting"], r["design"], r["model"], r["qq"], r["temporal"]) == ("S1", "signed", model, qq, tmp), vdir
        assert r["ok"] and r.get("min_answers", 200) == 200 and r["split_fingerprint"] == d["split_fingerprint"], vdir
        assert r["test_pairs_hash"] == data_json["test_pairs_hash"] and r["hidden"] == 64, vdir
    best = max(GRID_ORDER, key=lambda k: pts[k]["val"]["acc_student"])               # first maximum in grid order
    sel = pts[best]
    assert rf["selected_from"] == best and rf["epochs"] == sel["best_epoch"] + 1 and rf["diverged_at_epoch"] is None, vdir
    assert sel["diverged_at_epoch"] is None or sel["best_epoch"] < sel["diverged_at_epoch"], vdir
    logits = np.load(f"{vdir}/refit.npz")["test_logits"].astype(np.float64)
    m = evaluate(users, y, logits)
    assert all(abs(m[k] - rf["test"][k]) < TOL for k in ("acc_student", "acc_pooled", "auc")), vdir
    div = {k: p["diverged_at_epoch"] for k, p in pts.items() if p["diverged_at_epoch"] is not None}
    row = dict(model=model, qq=qq, temporal=tmp, root=root, chosen=best, layers=sel["layers"], lr=sel["lr"], l2=sel["l2"],
               best_epoch=sel["best_epoch"], val=sel["val"]["acc_student"], val_auc=sel["val"]["auc"], trainonly_test=sel["test"]["acc_student"],
               refit_epochs=rf["epochs"], refit_test=dict(acc_student=m["acc_student"], acc_pooled=m["acc_pooled"], auc=m["auc"]),
               diverged_points=div, chosen_from_diverged_run=sel["diverged_at_epoch"])
    if model in HITER_MODELS:
        row.update(curvature_selected=sel["curvature_c"], curvature_refit=rf["curvature_c"])
    return row, per_student(logits), pts


V, PER, PTS = {}, {}, {}
for fam, mr, mp in FAMILIES:
    for qq in RANDOM_QQ:
        for tmp in TEMPS:
            V[(mr, qq, tmp)], PER[(mr, qq, tmp)], PTS[(mr, qq, tmp)] = load_variant(mr, qq, tmp)
    for qq in PROJ_QQ:
        for tmp in TEMPS:
            V[(mp, qq, tmp)], PER[(mp, qq, tmp)], PTS[(mp, qq, tmp)] = load_variant(mp, qq, tmp)
XV, XPER = {}, {}                                           # random init with a text graph (not in the report tables)
for mr, root in (("lightgcn", "outputs_text"), ("hiter", "outputs_hiter_text")):
    for qq in PROJ_QQ:
        for tmp in TEMPS:
            XV[(mr, qq, tmp)], XPER[(mr, qq, tmp)], _ = load_variant(mr, qq, tmp, root=root)

# comparisons --------------------------------------------------------------------------------------------------------------------------
tres = json.load(open(f"{E}/diag/text_results.json"))
hres = json.load(open(f"{E}/diag/hiter_results.json"))
htres = json.load(open(f"{E}/diag/hiter_text_results.json"))
pfin = json.load(open(f"{E}/diag/paired_final.json"))
n_checked = 0
for (model, qq, tmp), row in V.items():
    per = PER[(model, qq, tmp)]
    row["vs_irt"] = paired(per, per_irt)
    ref = {"lightgcn": tres.get(f"lightgcn qq-{qq} t-{tmp}"), "lightgcn-tproj": tres.get(f"lightgcn-tproj qq-{qq} t-{tmp}"),
           "hiter": hres.get(f"qq-{qq} t-{tmp}"), "hiter-tproj": htres.get(f"hiter-tproj qq-{qq} t-{tmp}")}[model]
    same_cmp(row["vs_irt"], ref["vs_irt"], ci=model == "hiter-tproj")
    n_checked += 1
    if model in HITER_MODELS:
        lg = "lightgcn" if model == "hiter" else "lightgcn-tproj"
        row["hiter_minus_lightgcn"] = paired(per, PER[(lg, qq, tmp)])
        same_cmp(row["hiter_minus_lightgcn"], ref["vs_lightgcn_same"], ci=model == "hiter-tproj")
        n_checked += 1
    if model in ("lightgcn-tproj", "hiter-tproj"):
        rnd = "lightgcn" if model == "lightgcn-tproj" else "hiter"
        row["projection_minus_random_none"] = paired(per, PER[(rnd, "none", tmp)])
        same_cmp(row["projection_minus_random_none"],
                 ref["vs_id_nograph_same_temporal" if model == "lightgcn-tproj" else "vs_hiter_nograph_same_temporal"], ci=model == "hiter-tproj")
        n_checked += 1
    if model in ("lightgcn-tproj", "hiter-tproj"):
        rnd = "lightgcn" if model == "lightgcn-tproj" else "hiter"
        row["projection_minus_random_same_graph"] = paired(per, XPER[(rnd, qq, tmp)])
        if model == "hiter-tproj":
            same_cmp(row["projection_minus_random_same_graph"], ref["vs_hiter_same_graph_temporal"], ci=True)
            n_checked += 1
        xref = (tres if rnd == "lightgcn" else htres)[f"{rnd} qq-{qq} t-{tmp}"]     # the random-init text-graph row's own record
        assert xref["chosen"] == XV[(rnd, qq, tmp)]["chosen"] and abs(xref["refit_test"]["acc_student"] - XV[(rnd, qq, tmp)]["refit_test"]["acc_student"]) < TOL
        same_cmp(paired(XPER[(rnd, qq, tmp)], per_irt), xref["vs_irt"], ci=rnd == "hiter")
        n_checked += 1
    if tmp != "none":
        row["recency_minus_none"] = paired(per, PER[(model, qq, "none")])
    if model in ("lightgcn", "hiter") and qq in ("leaf", "jaccard"):
        row["graph_minus_none"] = paired(per, PER[(model, "none", tmp)])
        if model == "lightgcn":
            same_cmp(row["graph_minus_none"], ref["vs_id_nograph_same_temporal"], ci=False)
        else:                                          # hiter_results.json has no graph comparison; hiter_text_results.json has
            same_cmp(row["graph_minus_none"], htres[f"hiter qq-{qq} t-{tmp}"]["vs_hiter_nograph_same_temporal"], ci=True)
        n_checked += 1
# paired_final.json: final (LightGCN, no graph, loss-month) minus LightGCN signed plain = recency_minus_none of that row
pf = pfin["comparisons"]["LightGCN signed, plain (no QQ, no temporal)"]
same_cmp(V[("lightgcn", "none", "loss-month")]["recency_minus_none"],
         dict(diff=pf["final_minus"], ci95=pf["ci95"], p=pf["wilcoxon_p"], better=pf["final_better"], worse=pf["final_worse"], tied=pf["tied"]), ci=False)
n_checked += 1
print(f"threshold 200: {len(V)} rows loaded and checked; {n_checked} comparisons equal to the results files")

# grid of LightGCN / no graph / loss-month (the 12 points) -------------------------------------------------------------------------------
grid = [dict(point=k, layers=p["layers"], lr=p["lr"], l2=p["l2"], best_epoch=p["best_epoch"], val=p["val"]["acc_student"], val_auc=p["val"]["auc"],
             val_last=p["curve"][-1]["val_acc_student"], last_epoch=p["curve"][-1]["epoch"]) for k, p in
        ((k, PTS[("lightgcn", "none", "loss-month")][k]) for k in GRID_ORDER)]

# parameter counts ----------------------------------------------------------------------------------------------------------------------
def n_params(model, n_users, n_questions, hidden=64, emb_dim=384):
    table = (n_users + n_questions) * hidden if model in ("lightgcn", "hiter") else n_users * hidden + emb_dim * hidden
    return table + (1 if model in HITER_MODELS else 0)


split = json.load(open(f"{E}/diag/split_results.json"))
sizes = {f"S1 {m}": n_params(m, 2854, 919) for m in ROOT}
for st in D.GIVEN_SETTINGS:
    for m in ("lightgcn-tproj", "hiter-tproj"):
        sizes[f"{st} {m}"] = n_params(m, split[st]["_data"]["n_students"], split[st]["_data"]["n_questions"])
sizes["S1 irt"] = 2854 + 919 + 1

# descriptive statistics of the data ------------------------------------------------------------------------------------------------------
def quantiles(x):
    return [float(v) for v in np.quantile(np.asarray(x, dtype=np.float64), [0, 0.25, 0.5, 0.75, 1])]


paths = d["paths"]
depth = np.array([len(p) for p in paths])
leaf_sizes = np.unique(np.array([p[-1] for p in paths]), return_counts=True)[1]
w_refit = D.temporal_weights(s["train_ref"], d["t"][s["train"]], "month")
s_tr = D.stage(d, "trainonly")
w_tr = D.temporal_weights(s_tr["train_ref"], d["t"][s_tr["train"]], "month")
desc = dict(answers_per_question=quantiles(np.bincount(d["q"], minlength=d["n_questions"])),
            test_answers_per_student=quantiles(np.bincount(d["u"][s["test"]], minlength=d["n_users"])),
            date_first=str(d["t"].min())[:19], date_last=str(d["t"].max())[:19], correct_share_all=float(d["y"].mean()),
            subject_path_depth_counts={int(k): int(v) for k, v in zip(*np.unique(depth, return_counts=True))},
            subject_distinct_per_level={lvl: len({p[lvl] for p in paths if len(p) > lvl}) for lvl in range(int(depth.max()))},
            leaf_groups=int(len(leaf_sizes)), leaf_group_size_median=float(np.median(leaf_sizes)), leaf_group_size_max=int(leaf_sizes.max()),
            recency_month_refit=dict(share_weight_1=float((w_refit == 1).mean()), mean_weight=float(w_refit.mean()),
                                     max_delta=int(round(1 / w_refit.min() - 1))),
            recency_month_trainonly=dict(share_weight_1=float((w_tr == 1).mean()), mean_weight=float(w_tr.mean()),
                                         max_delta=int(round(1 / w_tr.min() - 1))))
for st in D.GIVEN_SETTINGS:
    g = D.load_given(st)                                                # md5-checked; it does not read QuizId
    qz = pd.read_feather(D.GIVEN_DATA[st][0], columns=["AnswerId", "QuizId"])
    assert np.array_equal(qz["AnswerId"].to_numpy(), g["AnswerId"].to_numpy()) and qz["QuizId"].notna().all()
    g["QuizId"] = qz["QuizId"].to_numpy()
    cnt = g.groupby("UserId").size()
    srt = g.sort_values(["UserId", "DateAnswered"])
    last_train = srt[srt.Dataset == "train"].groupby("UserId").DateAnswered.max()
    first_test = srt[srt.Dataset == "test"].groupby("UserId").DateAnswered.min()
    att = g.groupby(["UserId", "QuizId"])["Dataset"].nunique()
    desc[st] = dict(answers_per_student=quantiles(cnt), test_answers_per_student=quantiles(g[g.Dataset == "test"].groupby("UserId").size()),
                    answers_per_question=quantiles(g.groupby("QuestionId").size()), n_quizzes=int(g.QuizId.nunique()),
                    n_quiz_attempts=int(len(att)), quiz_attempts_split_across_parts=int((att > 1).sum()),
                    students_with_a_test_answer_before_their_last_train_answer=int((first_test < last_train.reindex(first_test.index)).sum()),
                    date_first=str(g.DateAnswered.min())[:19], date_last=str(g.DateAnswered.max())[:19])
cnt_all = D.load_given("All").groupby("UserId").size()
desc["filtered_is_All_students_with_at_most_250_answers"] = bool(set(D.load_given("filtered").UserId) == set(cnt_all.index[cnt_all <= 250]))
desc["All_answers_equal_T34_answers"] = bool(set(D.load_given("All").AnswerId) == set(D.load_answers().AnswerId))

# output ---------------------------------------------------------------------------------------------------------------------------------
S1 = dict(n_students=data_json["n_evaluated"], n_questions=data_json["n_questions"], n_answers=data_json["n_answers"],
          answers_by_part=data_json["answers_by_part"], correct_share_by_part=data_json["correct_share_by_part"],
          answers_per_student_quantiles=data_json["answers_per_evaluated_student_quantiles"], qq_jaccard=data_json["qq_jaccard"],
          qq_leaf=data_json["qq_leaf"], qq_text=json.load(open(f"{E}/outputs_text/S1/lightgcn-tproj/signed/qq-text__t-none/refit.json"))["qq_info"],
          qq_text_jaccard=json.load(open(f"{E}/outputs_text/S1/lightgcn-tproj/signed/qq-text-jaccard__t-none/refit.json"))["qq_info"],
          baselines={k: dict(refit_test=v["refit"]["test"], val=v["trainonly"]["val"]["acc_student"], C=v["refit"].get("C"))
                     for k, v in base["baselines"].items()})
out = dict(threshold200=dict(data=S1, rows={f"{m} qq-{q} t-{t}": r for (m, q, t), r in V.items()}, grid_lightgcn_none_loss_month=grid,
                            random_init_text_graph_rows={f"{m} qq-{q} t-{t}": r for (m, q, t), r in XV.items()}),
           given_split={st: dict(data=split[st]["_data"], rows={k: v for k, v in split[st].items() if not k.startswith("_")}) for st in D.GIVEN_SETTINGS},
           given_split_qq=split["_qq_info"], parameters=sizes, descriptive=desc)
with open(A.out, "w") as f:
    json.dump(out, f, indent=1)
print(f"wrote {A.out}")

# Markdown tables -------------------------------------------------------------------------------------------------------------------------
f4 = lambda x: f"{x:.4f}"                                                                    # noqa: E731
pw = {0.001: "1e-3", 0.01: "1e-2", 0.0001: "1e-4", 1e-05: "1e-5"}


def sgn(x):
    s_ = f"{abs(x):.4f}"
    return s_ if s_ == "0.0000" else ("+" if x > 0 else "−") + s_


def cmp_cell(c):
    p = c["p"]
    ps = f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"
    return f"{sgn(c['diff'])} [{sgn(c['ci95'][0])}, {sgn(c['ci95'][1])}], p = {ps}"


lines = []
for fam, mr, mp in FAMILIES:
    keys = [(mr, q, t) for q in RANDOM_QQ for t in TEMPS] + [(mp, q, t) for q in PROJ_QQ for t in TEMPS]
    bv = max(V[k]["val"] for k in keys)
    hdr = "| Question init | Question graph | Recency | K | lr | L2 | Best epoch | Val | Train-only test | Refit epochs | **Refit test (per student)** | Refit pooled | Refit AUC |"
    hdr += " Δ LightGCN |" if fam == "HiTER" else ""
    lines += [f"#### {fam}, threshold 200 (the {15}-row table of report/eedi_results_tables.tex)", "", hdr,
              "|" + "---|" * (hdr.count("|") - 1)]
    for k in keys:
        r = V[k]
        init = "random" if k[0] == mr else "projection"
        val = f4(r["val"]) + (" (best)" if r["val"] == bv else "")
        cells = [init, QQ_TEXT[k[1]], TEMP_TEXT[k[2]], str(r["layers"]), pw[r["lr"]], pw[r["l2"]], str(r["best_epoch"]), val,
                 f4(r["trainonly_test"]), str(r["refit_epochs"]), f"**{f4(r['refit_test']['acc_student'])}**", f4(r["refit_test"]["acc_pooled"]),
                 f4(r["refit_test"]["auc"])]
        if fam == "HiTER":
            cells.append(sgn(r["hiter_minus_lightgcn"]["diff"]))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
lines += ["#### Paired per-student comparisons, threshold 200 (refit test; mean difference [95% CI], Wilcoxon p)", "",
          "| Model | Question init | Question graph | Recency | Refit test | vs IRT | vs recency none (same model, init, graph) | graph − no graph (random init, same recency) | HiTER − LightGCN (same row) | projection − random init, no graph (same recency) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for fam, mr, mp in FAMILIES:
    for k in [(mr, q, t) for q in RANDOM_QQ for t in TEMPS] + [(mp, q, t) for q in PROJ_QQ for t in TEMPS]:
        r = V[k]
        lines.append("| " + " | ".join([fam, "random" if k[0] == mr else "projection", QQ_TEXT[k[1]], TEMP_TEXT[k[2]], f4(r["refit_test"]["acc_student"]),
                                       cmp_cell(r["vs_irt"]), cmp_cell(r["recency_minus_none"]) if "recency_minus_none" in r else "—",
                                       cmp_cell(r["graph_minus_none"]) if "graph_minus_none" in r else "—",
                                       cmp_cell(r["hiter_minus_lightgcn"]) if "hiter_minus_lightgcn" in r else "—",
                                       cmp_cell(r["projection_minus_random_none"]) if "projection_minus_random_none" in r else "—"]) + " |")
lines.append("")
lines += ["#### Text initialisation alone, threshold 200: projection init minus random init with the same text question graph and recency "
          "(the random-init rows are not in the report tables)", "",
          "| Model | Question graph | Recency | Random init (same graph): refit test | Projection init: refit test | projection − random (same graph) |",
          "|---|---|---|---|---|---|"]
for fam, mr, mp in FAMILIES:
    for q in PROJ_QQ:
        for t in TEMPS:
            r = V[(mp, q, t)]
            lines.append("| " + " | ".join([fam, QQ_TEXT[q], TEMP_TEXT[t], f4(XV[(mr, q, t)]["refit_test"]["acc_student"]), f4(r["refit_test"]["acc_student"]),
                                           cmp_cell(r["projection_minus_random_same_graph"])]) + " |")
lines.append("")
for st in D.GIVEN_SETTINGS:
    R = split[st]
    keys = [f"{m} t-{t}" for m in ("lightgcn-tproj", "hiter-tproj") for t in TEMPS]
    bv = max(R[k]["val"] for k in keys)
    lines += [f"#### Dataset {st} (given split; projection question init, question graph text ∩ jaccard)", "",
              "| Model | Recency | K | lr | L2 | Best epoch | Val | Train-only test | Refit epochs | **Refit test (per student)** | Refit pooled | Refit AUC | vs IRT | vs recency none | HiTER − LightGCN |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        r = R[k]
        lines.append("| " + " | ".join(["LightGCN" if r["model"] == "lightgcn-tproj" else "HiTER", TEMP_TEXT[r["temporal"]], str(r["layers"]), pw[r["lr"]],
                                       pw[r["l2"]], str(r["best_epoch"]), f4(r["val"]) + (" (best)" if r["val"] == bv else ""), f4(r["trainonly_test"]),
                                       str(r["refit_epochs"]), f"**{f4(r['refit_test']['acc_student'])}**", f4(r["refit_test"]["acc_pooled"]),
                                       f4(r["refit_test"]["auc"]), cmp_cell(r["vs_irt"]),
                                       cmp_cell(r["vs_no_recency"]) if r.get("vs_no_recency") else "—",
                                       cmp_cell(r["vs_lightgcn_same_recency"]) if r.get("vs_lightgcn_same_recency") else "—"]) + " |")
    lines.append("")
with open(A.tables, "w") as f:
    f.write("\n".join(lines))
print(f"wrote {A.tables}")

"""Checks that the numbers written by hand in POSTER_BRIEF.md (everything outside the tables of its section 8.2, which
diag/poster_brief_numbers.py prints) equal the values in diag/poster_brief_numbers.json: each expected number is formatted as the brief
writes it and must occur in the brief; ranges, counts of significant comparisons and "best by validation" claims are recomputed.

  python diag/verify_poster_brief.py POSTER_BRIEF.md diag/poster_brief_numbers.json      (prints "missing: none" when all are found)
"""
import json, sys
doc = open(sys.argv[1]).read()
J = json.load(open(sys.argv[2]))
T = J["threshold200"]; R = T["rows"]; G = J["given_split"]; DS = J["descriptive"]; X = T["random_init_text_graph_rows"]
bad = []
def need(s):
    if s not in doc: bad.append(s)
pct = lambda x: f"{100*x:.2f}"
pt = lambda x: ("+" if x >= 0 else "−") + f"{abs(100*x):.2f}"
d4 = lambda x: ("+" if x >= 0 else "−") + f"{abs(x):.4f}"
ci_pt = lambda c: f"{pt(c['diff'])} [{pt(c['ci95'][0])}, {pt(c['ci95'][1])}]"
# S1 data
dd = T["data"]
for v in (dd["n_students"], dd["n_answers"], dd["answers_by_part"]["train"], dd["answers_by_part"]["val"], dd["answers_by_part"]["test"]):
    need(f"{v:,}")
need(f"**{dd['n_questions']} questions**")
c = dd["correct_share_by_part"]; need(f"({100*c['train']:.1f} % correct)"); need(f"({100*c['val']:.1f} % correct)"); need(f"({100*c['test']:.1f} % correct)")
q = dd["answers_per_student_quantiles"]; need(f"min {q[0]:.0f}, quartiles {q[1]:.0f} / {q[2]:.0f} / {q[3]:.0f}, max {q[4]:.0f}")
q = DS["answers_per_question"]; need(f"min {q[0]:.0f}, quartiles {q[1]:.0f} / {q[2]:,.0f} / {q[3]:,.1f}, max {q[4]:,.0f}")
q = DS["test_answers_per_student"]; need(f"min {q[0]:.0f}, quartiles {q[1]:.0f} / {q[2]:.0f} / {q[3]:.0f}, max {q[4]:.0f}")
need(f"{dd['qq_leaf']['n_pairs']:,} pairs ({100*dd['qq_leaf']['density']:.1f} % of all pairs)")
need(f"{dd['qq_jaccard']['n_pairs']:,} pairs ({100*dd['qq_jaccard']['density']:.1f} %)")
t = dd["qq_text"]; need(f"{t['n_pairs']:,} pairs ({100*t['density']:.1f} %); cosine threshold {t['text_threshold']:.3f}; {t['questions_without_qq_edge']} questions without a link; median degree {t['qq_degree_median']:.0f}, max {t['qq_degree_max']}")
t = dd["qq_text_jaccard"]; need(f"{t['n_pairs']:,} pairs ({100*t['density']:.2f} %); {t['questions_without_qq_edge']} questions without a link; median degree {t['qq_degree_median']:.0f}, max {t['qq_degree_max']}")
t = J["given_split_qq"]; need(f"{t['n_pairs']:,} pairs ({100*t['density']:.2f} %); {t['questions_without_qq_edge']} questions without a link; median degree {t['qq_degree_median']:.0f}, max {t['qq_degree_max']}")
need(f"{t['text_pairs']:,} pairs; threshold {t['text_threshold']:.3f}"); need(f"{t['jaccard_pairs']:,} pairs |")
need(f"{DS['leaf_groups']} finest-level topics"); need(f"median of {DS['leaf_group_size_median']:.0f}"); need(f"(largest: {DS['leaf_group_size_max']})")
dc = DS["subject_path_depth_counts"]; need(f"4 levels ({dc['4']} questions), 5 levels ({dc['5']}) or 6 levels ({dc['6']})")
dl = DS["subject_distinct_per_level"]; need(", ".join(str(dl[str(i)]) for i in range(6)).replace(f"{dl['0']}, ", f"{dl['0']} (root, \"Maths\"), ", 1))
rm = DS["recency_month_refit"]; need(f"{100*rm['share_weight_1']:.1f} % of the training answers have weight 1; mean weight {rm['mean_weight']:.3f}"); need(f"Δ = {rm['max_delta']}")
# given split table
for st in ("All", "filtered"):
    D_ = G[st]["data"]; ds = DS[st]
    need(f"**{D_['n_students']:,}**"); need(f"{D_['n_answers']:,}")
    a = D_["answers_by_part"]; need(f"{a['train']:,} / {a['val']:,} / {a['test']:,}")
    for key in ("answers_per_student", "test_answers_per_student", "answers_per_question"):
        qq = ds[key]; need(" / ".join(f"{v:,.2f}".rstrip("0").rstrip(".") for v in qq))
    need(f"{ds['n_quizzes']} / {ds['n_quiz_attempts']:,}")
    need(f"{D_['n_students_without_val']}")
    b = D_["baselines"]
    need(f"| {b['always_correct']['refit_test']['acc_student']:.4f} | {b['student_rate']['refit_test']['acc_student']:.4f} | {b['question_rate']['refit_test']['acc_student']:.4f} | **{b['irt']['refit_test']['acc_student']:.4f}** / {b['irt']['refit_test']['acc_pooled']:.4f} / {b['irt']['refit_test']['auc']:.4f} | {b['irt']['C']:g} |")
need(f"{DS['All']['students_with_a_test_answer_before_their_last_train_answer']} of the 4,918"); need(f"{DS['filtered']['students_with_a_test_answer_before_their_last_train_answer']} of 2,575")
assert DS["All"]["quiz_attempts_split_across_parts"] == 0 and DS["filtered_is_All_students_with_at_most_250_answers"] and DS["All_answers_equal_T34_answers"]
b = dd["baselines"]
need(f"| {b['always_correct']['refit_test']['acc_student']:.4f} | {b['student_rate']['refit_test']['acc_student']:.4f} | {b['question_rate']['refit_test']['acc_student']:.4f} | **{b['irt']['refit_test']['acc_student']:.4f}** / {b['irt']['refit_test']['acc_pooled']:.4f} / {b['irt']['refit_test']['auc']:.4f} | {b['irt']['C']:g} |")
need(f"{b['irt']['val']:.4f}")
# 11.1
for k, v in (("always correct", b["always_correct"]), ("question rate", b["question_rate"]), ("student rate", b["student_rate"]), ("IRT", b["irt"])):
    need(f"| {k} | {pct(v['refit_test']['acc_student'])} |")
for k, lab in (("lightgcn qq-none t-none", "LightGCN (no add-ons)"), ("lightgcn qq-none t-loss-month", "LightGCN + recency (loss)"),
               ("lightgcn qq-jaccard t-loss-month", "LightGCN + curriculum links (jaccard) + recency (loss) — best LightGCN by validation"),
               ("hiter qq-none t-loss-month", "HiTER + recency (loss)"), ("hiter qq-leaf t-loss-month", "HiTER + curriculum links (leaf) + recency (loss) — best HiTER by validation")):
    need(f"| {lab} | {pct(R[k]['refit_test']['acc_student'])} |")
# best by validation
allv = {k: r["val"] for k, r in R.items()}
assert max(allv, key=allv.get) == "lightgcn qq-jaccard t-loss-month"
assert max((r["val"], k) for k, r in R.items() if k.startswith("hiter"))[1] == "hiter qq-leaf t-loss-month"
assert max(R, key=lambda k: R[k]["refit_test"]["acc_student"]) == "hiter qq-leaf t-loss-month"
# 11.2
for dsname, getter in ((">200", lambda m, t: R[f"{m} qq-text-jaccard t-{t}"]["vs_irt"]),
                       ("All", lambda m, t: G["All"]["rows"][f"{m} t-{t}"]["vs_irt"]), ("filtered", lambda m, t: G["filtered"]["rows"][f"{m} t-{t}"]["vs_irt"])):
    for m in ("lightgcn-tproj", "hiter-tproj"):
        for t in ("none", "loss-month", "edge-month"):
            need(ci_pt(getter(m, t)))
# 11.3
need("| Recency on the loss (vs no recency; no links) | " + ci_pt(R["lightgcn qq-none t-loss-month"]["recency_minus_none"]) + " |")
need("| Recency on the edges (vs no recency; no links) | " + ci_pt(R["lightgcn qq-none t-edge-month"]["recency_minus_none"]) + " |")
need("| Curriculum links, leaf (vs none; no recency) | " + ci_pt(R["lightgcn qq-leaf t-none"]["graph_minus_none"]) + " |")
need("| Curriculum links, leaf (vs none; loss recency) | " + ci_pt(R["lightgcn qq-leaf t-loss-month"]["graph_minus_none"]) + " |")
need("(vs random init, no links; no recency) | " + ci_pt(R["lightgcn-tproj qq-text t-none"]["projection_minus_random_none"]) + " |")
need("(vs random init, no links; loss recency) | " + ci_pt(R["lightgcn-tproj qq-text t-loss-month"]["projection_minus_random_none"]) + " |")
need("(vs random init with the same text links; no recency) | " + ci_pt(R["lightgcn-tproj qq-text t-none"]["projection_minus_random_same_graph"]) + " |")
need("(vs random init with the same text links; loss recency) | " + ci_pt(R["lightgcn-tproj qq-text t-loss-month"]["projection_minus_random_same_graph"]) + " |")
need("| Hyperbolic HiTER (vs LightGCN; no links, loss recency) | " + ci_pt(R["hiter qq-none t-loss-month"]["hiter_minus_lightgcn"]) + " |")
# 11.4
def pfmt(p): return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"
for k in ("hiter qq-none t-none", "hiter qq-none t-loss-month", "hiter qq-leaf t-loss-month", "hiter qq-jaccard t-loss-month", "hiter-tproj qq-text t-loss-month", "hiter-tproj qq-text-jaccard t-loss-month"):
    c = R[k]["hiter_minus_lightgcn"]; need(f"| {ci_pt(c)} | {pfmt(c['p'])} |")
for st in ("All", "filtered"):
    c = G[st]["rows"]["hiter-tproj t-loss-month"]["vs_lightgcn_same_recency"]; need(f"| {ci_pt(c)} | {pfmt(c['p'])} |")
# ranges in findings
def rng(vals): return min(vals), max(vals)
lo, hi = rng([r["vs_irt"]["diff"] for r in R.values()]); assert f"{100*lo:.1f}" == "0.3" and f"{100*hi:.1f}" == "1.1"; assert max(r["vs_irt"]["p"] for r in R.values()) < 0.05
rec = [R[k]["recency_minus_none"] for k in R if k.endswith("loss-month")]; lo, hi = rng([c["diff"] for c in rec]); need(f"{d4(lo)} to {d4(hi)} in all 10"); assert sum(c["p"] < 0.05 for c in rec) == 8
ed = [R[k]["recency_minus_none"] for k in R if k.endswith("edge-month")]; lo, hi = rng([c["diff"] for c in ed]); need(f"between {d4(lo)} and {d4(hi)}; significant only"); assert sum(c["p"] < 0.05 for c in ed) == 1
gr = [R[k]["graph_minus_none"] for k in R if "graph_minus_none" in R[k]]; assert sum(c["p"] < 0.05 for c in gr) == 4
ns = [c["diff"] for c in gr if c["p"] >= 0.05]; lo, hi = rng(ns); need(f"between {d4(lo)} and {d4(hi)} and not significant")
pr = [R[k]["projection_minus_random_none"] for k in R if "projection_minus_random_none" in R[k]]; lo, hi = rng([c["diff"] for c in pr]); need(f"{d4(hi)} to {d4(lo)}".replace("−", "−", 1)); assert max(c["p"] for c in pr) <= 0.011 + 5e-4 and f"{max(c['p'] for c in pr):.2g}" == "0.011"
sg = [R[k]["projection_minus_random_same_graph"] for k in R if "projection_minus_random_same_graph" in R[k]]; lo, hi = rng([c["diff"] for c in sg]); need(f"{d4(hi)} to\n  {d4(lo)} in all 12"); assert f"{max(c['p'] for c in sg):.2g}" == "0.025" and all(c["p"] < 0.05 for c in sg)
hl = [R[k]["hiter_minus_lightgcn"] for k in R if "hiter_minus_lightgcn" in R[k]]; lo, hi = rng([c["diff"] for c in hl]); need(f"between {d4(lo)} and {d4(hi)}; 14 of 15"); assert sum(c["p"] < 0.05 for c in hl) == 1
hs = [G[st]["rows"][f"hiter-tproj t-{t}"]["vs_lightgcn_same_recency"] for st in G for t in ("none", "loss-month", "edge-month")]; lo, hi = rng([c["diff"] for c in hs]); need(f"between {d4(lo)} and {d4(hi)}, all 6 not significant"); assert all(c["p"] >= 0.05 for c in hs)
ga = [r["vs_irt"] for r in G["All"]["rows"].values()]; lo, hi = rng([c["diff"] for c in ga]); need(f"{d4(lo)} to {d4(hi)} (p ≤ {max(c['p'] for c in ga):.1e}".replace("e-04", " × 10⁻⁴"))
gf = [r["vs_irt"] for r in G["filtered"]["rows"].values()]; lo, hi = rng([c["diff"] for c in gf]); need(f"{d4(lo)} to {d4(hi)}; only HiTER"); assert sum(c["p"] < 0.05 for c in gf) == 1
# curvature
cs = sorted(r["curvature_selected"] for k, r in R.items() if "curvature_selected" in r); cr = sorted(r["curvature_refit"] for k, r in R.items() if "curvature_refit" in r)
need(f"between {cs[0]:.4f} and {cs[11]:.4f}"); need(f"Refit curvature: {cr[0]:.4f}–{cr[13]:.4f} in 14 of 15"); need(f"(one: {cr[14]:.3f})")
for st in G:
    sel = sorted(r["curvature_selected"] for r in G[st]["rows"].values() if r["model"] == "hiter-tproj"); ref = sorted(r["curvature_refit"] for r in G[st]["rows"].values() if r["model"] == "hiter-tproj")
    need(f"{ref[0]:.4f}–{ref[-1]:.4f} (\"{st}\")")
    need(f"selected c {sel[0]:.4f}–{sel[-1]:.3f} (\"All\")" if st == "All" else f"{sel[0]:.3f}–{sel[-1]:.3f} (\"filtered\")")
de = [e for r in R.values() for e in r["diverged_points"].values()]; need(f"between epochs {min(de)} and {max(de)} ({len(de)} of 90")
dg = [e for st in G for r in G[st]["rows"].values() for e in (r.get("diverged_at") or {}).values()]; need(f"{len(dg)} of 36 on the given split, epochs {min(dg)}–{max(dg)}")
assert all(r["lr"] == 0.001 for k, r in R.items() if k.startswith("hiter")) and all(r["lr"] == 0.001 for st in G for r in G[st]["rows"].values() if r["model"] == "hiter-tproj")
assert sum(len(r["diverged_points"]) for k, r in R.items() if k.startswith("lightgcn")) == 0
# parameters
P = J["parameters"]; need(f"{P['S1 lightgcn']:,} on"); need(f"{P['S1 lightgcn-tproj']:,} on"); need(f"{P['S1 hiter']:,} (random init) / {P['S1 hiter-tproj']:,}"); need(f"{P['S1 irt']:,} parameters")
# grid
gd = T["grid_lightgcn_none_loss_month"]; need(f"epochs {min(r['best_epoch'] for r in gd)}–{max(r['best_epoch'] for r in gd):,}")
print("missing:", bad if bad else "none")
sys.exit(1 if bad else 0)

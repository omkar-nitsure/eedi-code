"""Eedi T34 data: students, the chronological per-student split, question-question edges, temporal weights, and the tensors of each stage.

Data: Eedi_model_df_T34.ft, one row per answer: UserId, QuestionId, IsCorrect (0/1), DateAnswered (minute resolution), SubjectId (the
question's curriculum path, e.g. "[3, 49, 62, 70]", root -> finest). The file's own train_test / SplitDate / A_scr2 columns are ignored.

Students. Evaluated students: more than MIN_ANSWERS (200) answers (build(min_answers=...), run_eedi.py --min-answers: another
threshold, e.g. 50; every student of the file has at least 50). Setting "S1": only their answers. Setting "S2": also every other
student's answers, all of them training data, never evaluated, temporal weight 1.

Split (evaluated students): each student's answers are grouped by timestamp (answers given in the same minute form one group, never cut;
AnswerId carries no time order in this file) and ordered by time. The two cuts are the pair of group boundaries closest to 80% and 90% of
the student's answers (split_cuts). Hence, per student, every train answer is strictly earlier than every val answer, which is strictly
earlier than every test answer.

Temporal weight of an answer a of student u, for a graph or loss used at reference time t_ref(u): 1 / (1 + delta), delta = whole weeks
floor((t_ref - t_a) / 7 days), or calendar months 12 (y_ref - y_a) + (m_ref - m_a) (the WWW definition). t_ref(u) = u's first validation
answer when the training answers train the model and score validation; u's first test answer when the graph scores the test answers
and in the refit (which trains on train + val). Never-evaluated students' answers (S2): weight 1.

Stages.
  trainonly  training answers = train (+ S2 others); validation pairs scored on the graph of all training answers; test pairs scored on
             the graph of train + val (+ S2 others) answers (the WWW "cutoff" test graph).
  refit      training answers = train + val (+ S2 others); no validation; test pairs scored on the graph of the training answers.
Test (and validation) answers are never in a graph or a loss of their own stage; data.check_stage asserts this.

Question-question edges (optional, static question metadata):
  jaccard  WWW's tag rule (teaqr.data.build_tag_jaccard_edges): pairs sharing >= 1 tag with tag-set Jaccard >= the value that keeps
           ~1% of all pairs (all tag-sharing pairs if fewer share a tag). Tags = the SubjectId path without its first two levels (the
           root, constant, and the 3-valued broad level; for 934 of the 948 questions these are the two finest levels).
  leaf     pairs with the same finest-level subject (the last element of the path).
  text          WWW's text rule (eedi/text.py): pairs whose SBERT question-text cosine is in the top 1% of all pairs.
  text-jaccard  WWW's question graph (teaqr.data.build_qq_edges): pairs in BOTH the text graph and the jaccard graph.
  (TEXT_QQ_RULES are kept apart from QQ_RULES so that the original 120-variant grid, all_variants(), is unchanged.)

Given-split datasets (settings GIVEN_SETTINGS = "All", "filtered"; build_given): Eedi_T34_All.ft / Eedi_T34_filtered.ft, one row per
answer (UserId, QuestionId, AnswerId, IsCorrect, DateAnswered, QuizId, Dataset), with their own split, the column Dataset = train / val /
test, used as given. Every student of the file is evaluated (no threshold, no other students); some students have no validation
answers (493 in each file). The question tags (SubjectId paths) come from Eedi_model_df_T34.ft by QuestionId (the files have none).
The split is not chronological within a student: a training answer can be later than the student's first validation or test answer.
Temporal weights are therefore clipped (recency_clip): delta = max(0, delta), an answer later than its reference time has weight 1.
Reference times as above (first validation answer, first test answer); a student without validation answers has t_val_ref = their
first test answer (the next time the model is used for them). The stages are those above (no other students).
"""
import ast
import hashlib

import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA_PATH = "/users/onitsure/EEDI/data/Eedi_model_df_T34.ft"
DATA_MD5 = "1170c61cf16ce98af6f519ed72cb7bd9"
MIN_ANSWERS = 200
FRACTIONS = (0.8, 0.9)
QQ_TARGET_DENSITY = 0.01
TRAIN, VAL, TEST, OTHER = 0, 1, 2, 3
PART_NAMES = {TRAIN: "train", VAL: "val", TEST: "test", OTHER: "other"}
SETTINGS = ("S1", "S2")
GIVEN_DATA = {"All": ("/users/onitsure/EEDI/data/Eedi_T34_All.ft", "cc233612c09a8ee387dac860466a9a95"),
              "filtered": ("/users/onitsure/EEDI/data/Eedi_T34_filtered.ft", "1060ce415fc6bed781eb01e7707982ad")}
GIVEN_SETTINGS = tuple(GIVEN_DATA)                                     # kept apart from SETTINGS: prepare / all_variants unchanged
GIVEN_PARTS = {"train": TRAIN, "val": VAL, "test": TEST}
QQ_RULES = ("none", "jaccard", "leaf")
TEXT_QQ_RULES = ("text", "text-jaccard")
ALL_QQ_RULES = QQ_RULES + TEXT_QQ_RULES
UNITS = ("week", "month")


def file_md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_answers(path=DATA_PATH, check_md5=True):
    if check_md5:
        got = file_md5(path)
        assert path != DATA_PATH or got == DATA_MD5, f"{path}: md5 {got}, expected {DATA_MD5}"
    df = pd.read_feather(path, columns=["UserId", "QuestionId", "AnswerId", "IsCorrect", "DateAnswered", "SubjectId"])
    assert df[["UserId", "QuestionId", "IsCorrect", "DateAnswered", "SubjectId"]].notna().all().all(), "missing values"
    assert set(df["IsCorrect"].unique()) <= {0, 1}, "IsCorrect is not 0/1"
    assert not df.duplicated(["UserId", "QuestionId"]).any(), "a student answers a question twice"
    assert df["AnswerId"].is_unique
    assert (df.groupby("QuestionId")["SubjectId"].nunique() == 1).all(), "a question has two SubjectIds"
    return df.reset_index(drop=True)


def split_cuts(n, group_starts, fractions=FRACTIONS):
    """Cut positions (c1, c2) for one student's n time-ordered answers: train = [0, c1), val = [c1, c2), test = [c2, n). Candidate cuts
    are the starts of timestamp groups after the first (group_starts, sorted, excluding 0). (c1, c2) = the pair of candidates c1 < c2
    minimising |c1 - f1 n| + |c2 - f2 n|; ties to the earliest c1, then the earliest c2. (On T34 this equals "c1 closest to 80%, then c2
    after it closest to 90%" for 2,852 of the 2,854 evaluated students; for the other two that sequential rule leaves no val/test cut.)"""
    cand = np.asarray(group_starts, dtype=np.int64)
    assert len(cand) >= 2, "fewer than three timestamp groups: no train/val/test split possible"
    cost = np.abs(cand - fractions[0] * n)[:, None] + np.abs(cand - fractions[1] * n)[None, :]
    cost[np.tril_indices(len(cand))] = np.inf                        # only c1 < c2 (candidates are sorted and distinct)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)             # argmin: first in row-major order = earliest c1, then earliest c2
    c1, c2 = int(cand[i]), int(cand[j])
    assert 0 < c1 < c2 < n
    return c1, c2


def chrono_split(df_eval):
    """Part (TRAIN / VAL / TEST) of every answer of the evaluated students (index-aligned with df_eval)."""
    d = df_eval[["UserId", "DateAnswered"]].copy()
    d["_row"] = np.arange(len(d))
    d = d.sort_values(["UserId", "DateAnswered", "_row"], kind="mergesort")
    part = np.full(len(d), -1, dtype=np.int8)
    users = d["UserId"].to_numpy()
    times = d["DateAnswered"].to_numpy()
    rows = d["_row"].to_numpy()
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    ends = np.r_[starts[1:], len(d)]
    for s, e in zip(starts, ends):
        t = times[s:e]
        n = e - s
        group_starts = np.flatnonzero(t[1:] != t[:-1]) + 1
        c1, c2 = split_cuts(n, group_starts)
        p = np.empty(n, dtype=np.int8)
        p[:c1], p[c1:c2], p[c2:] = TRAIN, VAL, TEST
        part[rows[s:e]] = p
    assert (part >= 0).all()
    return part


def subject_paths(df, question_ids):
    q_subj = df.drop_duplicates("QuestionId").set_index("QuestionId")["SubjectId"]
    return [ast.literal_eval(q_subj.loc[q]) for q in question_ids]


def jaccard_qq_edges(tag_sets, target_density=QQ_TARGET_DENSITY):
    """teaqr.data.build_tag_jaccard_edges on precomputed tag sets (same arithmetic): pairs i < j sharing >= 1 tag, Jaccard >= the
    threshold keeping target_density of all pairs. Returns (src, dst, jaccard, threshold)."""
    tag2col = {t: i for i, t in enumerate(sorted({t for tags in tag_sets for t in tags}))}
    rows, cols = [], []
    for qi, tags in enumerate(tag_sets):
        for t in tags:
            rows.append(qi)
            cols.append(tag2col[t])
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(tag_sets), len(tag2col)))
    inter_coo = (M @ M.T).tocoo()
    upper = inter_coo.row < inter_coo.col
    i, j = inter_coo.row[upper], inter_coo.col[upper]
    inter_v = np.asarray(M[i].multiply(M[j]).sum(axis=1)).ravel()
    q_deg = np.asarray(M.sum(axis=1)).ravel()
    union_v = q_deg[i] + q_deg[j] - inter_v
    jaccards = np.where(union_v > 0, inter_v / union_v, 0.0).astype(np.float32)
    pairs = np.stack([i, j], axis=1).astype(np.int64)
    n = len(tag_sets)
    target_n_edges = target_density * (n * (n - 1) // 2)
    threshold = 0.0 if target_n_edges >= len(pairs) else float(np.quantile(jaccards, 1 - target_n_edges / len(pairs)))
    keep = jaccards >= threshold
    return pairs[keep, 0], pairs[keep, 1], jaccards[keep], threshold


def leaf_qq_edges(paths):
    """Pairs i < j with the same finest-level subject (last element of the path)."""
    leaf = np.array([p[-1] for p in paths])
    src, dst = [], []
    for v in np.unique(leaf):
        members = np.sort(np.flatnonzero(leaf == v))
        if len(members) < 2:
            continue
        a, b = np.triu_indices(len(members), k=1)
        src.append(members[a])
        dst.append(members[b])
    if not src:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(src).astype(np.int64), np.concatenate(dst).astype(np.int64)


def build_qq(paths, rule, question_ids=None):
    """Undirected question-question pairs (src < dst) under `rule`, plus a description. The text rules need question_ids (the
    QuestionIds of the question index, to look up the text embeddings)."""
    if rule == "none":
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), {}
    n = len(paths)
    if rule == "jaccard":
        src, dst, _, thr = jaccard_qq_edges([set(p[2:]) for p in paths])
        info = {"jaccard_threshold": thr}
    elif rule == "leaf":
        src, dst = leaf_qq_edges(paths)
        info = {}
    elif rule in TEXT_QQ_RULES:
        from . import text
        assert question_ids is not None and len(question_ids) == n
        t_src, t_dst, _, t_thr = text.text_qq_edges(text.load_embeddings(question_ids))
        info = dict(text.info(), text_threshold=t_thr, text_pairs=int(len(t_src)))
        if rule == "text":
            src, dst = t_src, t_dst
        else:
            j_src, j_dst, _, j_thr = jaccard_qq_edges([set(p[2:]) for p in paths])
            both = np.intersect1d(t_src * n + t_dst, j_src * n + j_dst)              # pair codes i * n + j (i < j), sorted
            src, dst = both // n, both % n
            info.update(jaccard_threshold=j_thr, jaccard_pairs=int(len(j_src)))
        deg = np.bincount(np.concatenate([src, dst]), minlength=n)
        info.update(questions_without_qq_edge=int((deg == 0).sum()), qq_degree_median=float(np.median(deg)), qq_degree_max=int(deg.max()))
    else:
        raise ValueError(rule)
    assert len(src) > 0, f"question-question rule {rule}: no edges"
    assert (src < dst).all()
    info.update(n_pairs=int(len(src)), density=float(len(src) / (n * (n - 1) // 2)))
    return src, dst, info


def week_delta(t_ref, t_a, clip=False):
    """Whole weeks between t_a and t_ref (t_a <= t_ref), as int64. clip: t_a may be later than t_ref, delta = max(0, floor(...))."""
    days = (t_ref - t_a) / np.timedelta64(1, "D")
    if clip:
        return np.maximum(np.floor(days / 7).astype(np.int64), 0)
    assert np.all(days >= 0), "an answer is later than its reference time"
    return np.floor(days / 7).astype(np.int64)


def month_delta(t_ref, t_a, clip=False):
    """Calendar months between t_a and t_ref (WWW: 12 (y_ref - y_a) + (m_ref - m_a)). clip: t_a may be later, delta = max(0, ...)."""
    r, a = pd.DatetimeIndex(t_ref), pd.DatetimeIndex(t_a)
    if clip:
        return np.maximum((12 * (r.year - a.year) + (r.month - a.month)).to_numpy().astype(np.int64), 0)
    assert np.all(np.asarray(t_ref) >= np.asarray(t_a)), "an answer is later than its reference time"
    return (12 * (r.year - a.year) + (r.month - a.month)).to_numpy().astype(np.int64)


def temporal_weights(t_ref, t_a, unit, clip=False):
    """1 / (1 + delta); t_ref NaT (a never-evaluated student) -> weight 1. clip (the given-split datasets): an answer later than its
    reference time has delta 0 (weight 1) instead of failing."""
    t_ref, t_a = np.asarray(t_ref, dtype="datetime64[ns]"), np.asarray(t_a, dtype="datetime64[ns]")
    w = np.ones(len(t_a), dtype=np.float64)
    m = ~np.isnat(t_ref)
    if m.any():
        delta = week_delta(t_ref[m], t_a[m], clip) if unit == "week" else month_delta(t_ref[m], t_a[m], clip)
        assert (delta >= 0).all()
        w[m] = 1.0 / (1.0 + delta)
    return w


def build(setting, qq_rule="none", path=DATA_PATH, min_answers=MIN_ANSWERS, df=None):
    """Everything the stages need for one setting and question-question rule."""
    assert setting in SETTINGS and qq_rule in ALL_QQ_RULES
    df = load_answers(path) if df is None else df
    counts = df.groupby("UserId").size()
    evaluated = np.sort(counts.index[counts > min_answers].to_numpy())
    is_eval = df["UserId"].isin(evaluated).to_numpy()
    d = df if setting == "S2" else df[is_eval]
    d = d.reset_index(drop=True)
    is_eval = d["UserId"].isin(evaluated).to_numpy()

    part = np.full(len(d), OTHER, dtype=np.int8)
    part[is_eval] = chrono_split(d[is_eval])

    user_ids = np.sort(d["UserId"].unique())
    question_ids = np.sort(d["QuestionId"].unique())
    u2idx = {u: i for i, u in enumerate(user_ids)}
    q2idx = {q: i for i, q in enumerate(question_ids)}
    u = d["UserId"].map(u2idx).to_numpy(np.int64)
    q = d["QuestionId"].map(q2idx).to_numpy(np.int64)
    t = d["DateAnswered"].to_numpy("datetime64[ns]")

    # reference times per user: first validation answer, first test answer (NaT for never-evaluated students)
    t_val_ref = np.full(len(user_ids), np.datetime64("NaT"), dtype="datetime64[ns]")
    t_test_ref = t_val_ref.copy()
    for p_code, ref in ((VAL, t_val_ref), (TEST, t_test_ref)):
        m = part == p_code
        first = pd.Series(t[m]).groupby(u[m]).min()
        ref[first.index.to_numpy()] = first.to_numpy("datetime64[ns]")

    paths = subject_paths(d, question_ids)
    qq_src, qq_dst, qq_info = build_qq(paths, qq_rule, question_ids)

    split_fp = hashlib.sha1(np.stack([d["AnswerId"].to_numpy(np.int64), part.astype(np.int64)], 1).tobytes()).hexdigest()
    return dict(setting=setting, qq_rule=qq_rule, min_answers=int(min_answers), n_users=len(user_ids), n_questions=len(question_ids), user_ids=user_ids,
                question_ids=question_ids, u=u, q=q, y=d["IsCorrect"].to_numpy(np.int64), t=t, part=part, answer_id=d["AnswerId"].to_numpy(),
                is_eval_user=np.isin(user_ids, evaluated), n_evaluated=int(len(evaluated)), t_val_ref=t_val_ref, t_test_ref=t_test_ref,
                qq_src=qq_src, qq_dst=qq_dst, qq_info=qq_info, split_fingerprint=split_fp, paths=paths)


def load_given(setting):
    """A given-split dataset (GIVEN_DATA), checked, with each question's SubjectId from Eedi_model_df_T34.ft."""
    path, md5 = GIVEN_DATA[setting]
    got = file_md5(path)
    assert got == md5, f"{path}: md5 {got}, expected {md5}"
    df = pd.read_feather(path, columns=["UserId", "QuestionId", "AnswerId", "IsCorrect", "DateAnswered", "Dataset"])
    assert df.notna().all().all(), "missing values"
    assert set(df["IsCorrect"].unique()) <= {0, 1}, "IsCorrect is not 0/1"
    assert set(df["Dataset"].unique()) == set(GIVEN_PARTS), f"Dataset values {sorted(df['Dataset'].unique())}"
    assert not df.duplicated(["UserId", "QuestionId"]).any(), "a student answers a question twice"
    assert df["AnswerId"].is_unique
    tags = load_answers()                                               # md5-checked; one SubjectId per question (asserted there)
    q_subj = tags.drop_duplicates("QuestionId").set_index("QuestionId")["SubjectId"]
    assert df["QuestionId"].isin(q_subj.index).all(), "a question without a SubjectId in Eedi_model_df_T34.ft"
    df["SubjectId"] = df["QuestionId"].map(q_subj).to_numpy()
    return df.reset_index(drop=True)


def build_given(setting, qq_rule="none", df=None):
    """build() for a given-split dataset (GIVEN_SETTINGS): the file's own split, every student evaluated, clipped temporal weights."""
    assert setting in GIVEN_SETTINGS and qq_rule in ALL_QQ_RULES
    d = load_given(setting) if df is None else df
    part = d["Dataset"].map(GIVEN_PARTS).to_numpy(np.int8)
    user_ids = np.sort(d["UserId"].unique())
    question_ids = np.sort(d["QuestionId"].unique())
    u2idx = {u: i for i, u in enumerate(user_ids)}
    q2idx = {q: i for i, q in enumerate(question_ids)}
    u = d["UserId"].map(u2idx).to_numpy(np.int64)
    q = d["QuestionId"].map(q2idx).to_numpy(np.int64)
    t = d["DateAnswered"].to_numpy("datetime64[ns]")
    for p_code in (TRAIN, TEST):
        assert np.bincount(u[part == p_code], minlength=len(user_ids)).min() > 0, f"a student without {PART_NAMES[p_code]} answers"

    t_val_ref = np.full(len(user_ids), np.datetime64("NaT"), dtype="datetime64[ns]")
    t_test_ref = t_val_ref.copy()
    for p_code, ref in ((VAL, t_val_ref), (TEST, t_test_ref)):
        m = part == p_code
        first = pd.Series(t[m]).groupby(u[m]).min()
        ref[first.index.to_numpy()] = first.to_numpy("datetime64[ns]")
    no_val = np.isnat(t_val_ref)
    t_val_ref[no_val] = t_test_ref[no_val]                              # no validation answers: the first test answer
    assert not np.isnat(t_val_ref).any() and not np.isnat(t_test_ref).any()

    paths = subject_paths(d, question_ids)
    qq_src, qq_dst, qq_info = build_qq(paths, qq_rule, question_ids)

    split_fp = hashlib.sha1(np.stack([d["AnswerId"].to_numpy(np.int64), part.astype(np.int64)], 1).tobytes()).hexdigest()
    path, md5 = GIVEN_DATA[setting]
    return dict(setting=setting, qq_rule=qq_rule, min_answers=None, n_users=len(user_ids), n_questions=len(question_ids), user_ids=user_ids,
                question_ids=question_ids, u=u, q=q, y=d["IsCorrect"].to_numpy(np.int64), t=t, part=part, answer_id=d["AnswerId"].to_numpy(),
                is_eval_user=np.ones(len(user_ids), dtype=bool), n_evaluated=len(user_ids), t_val_ref=t_val_ref, t_test_ref=t_test_ref,
                qq_src=qq_src, qq_dst=qq_dst, qq_info=qq_info, split_fingerprint=split_fp, paths=paths,
                split="given", recency_clip=True, data_path=path, data_md5=md5, n_students_without_val=int(no_val.sum()))


def build_any(setting, qq_rule="none", min_answers=MIN_ANSWERS):
    """build() for S1 / S2, build_given() for the given-split datasets (min_answers must then be the default: no threshold)."""
    if setting in GIVEN_SETTINGS:
        assert min_answers == MIN_ANSWERS, "--min-answers does not apply to the given-split datasets"
        return build_given(setting, qq_rule)
    return build(setting, qq_rule, min_answers=min_answers)


def stage(d, stage_name):
    """Index arrays of one stage. Every 'graph' is a set of answers (rows of d) used as message-passing edges; 'train' are the answers
    the loss is computed on (each epoch some of them are hidden from the graph, train.py); 'val' / 'test' the scored pairs. ref_* are
    the per-answer reference times of the temporal weights."""
    part = d["part"]
    others = part == OTHER
    if stage_name == "trainonly":
        train = np.flatnonzero((part == TRAIN) | others)
        s = dict(train=train, train_ref=d["t_val_ref"][d["u"][train]],
                 val=np.flatnonzero(part == VAL), val_graph=train, val_graph_ref=d["t_val_ref"][d["u"][train]])
        test_graph = np.flatnonzero((part == TRAIN) | (part == VAL) | others)
    elif stage_name == "refit":
        train = np.flatnonzero((part == TRAIN) | (part == VAL) | others)
        s = dict(train=train, train_ref=d["t_test_ref"][d["u"][train]], val=None, val_graph=None, val_graph_ref=None)
        test_graph = train
    else:
        raise ValueError(stage_name)
    s.update(test=np.flatnonzero(part == TEST), test_graph=test_graph, test_graph_ref=d["t_test_ref"][d["u"][test_graph]], name=stage_name)
    check_stage(d, s)
    return s


def check_stage(d, s):
    """No scored answer is in a graph or the loss of its own stage; references are after the answers they weight."""
    test = s["test"]
    assert not np.isin(test, s["train"]).any(), "LEAKAGE: test answers in the training loss"
    assert not np.isin(test, s["test_graph"]).any(), "LEAKAGE: test answers in the test graph"
    if s["val"] is not None:
        val = s["val"]
        assert not np.isin(val, s["train"]).any(), "LEAKAGE: validation answers in the training loss"
        assert not np.isin(val, s["val_graph"]).any(), "LEAKAGE: validation answers in the validation graph"
        assert not np.isin(val, test).any()
    assert (d["part"][s["test"]] == TEST).all()
    if d.get("recency_clip"):
        # given split: answers may be later than their reference time (clipped weights); every student has both reference times
        assert d["is_eval_user"].all()
        for idx, ref in ((s["train"], s["train_ref"]), (s["test_graph"], s["test_graph_ref"])):
            assert not np.isnat(ref).any(), "a student of a given-split dataset lacks a reference time"
        return
    for idx, ref in ((s["train"], s["train_ref"]), (s["test_graph"], s["test_graph_ref"])):
        m = ~np.isnat(ref)
        assert (d["t"][idx][m] < ref[m]).all(), "an answer in a graph or loss is not earlier than its student's reference time"
        assert (~d["is_eval_user"][d["u"][idx][~m]]).all(), "an evaluated student's answer lacks a reference time"

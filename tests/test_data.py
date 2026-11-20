"""Data tests on the real T34 file: students, the chronological split, stages (no leakage), temporal weights, question-question rules.
Run: python tests/test_data.py (from ~/EEDI)."""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, "/users/onitsure/WWW")
from eedi import data as D  # noqa: E402


def brute_cuts(n, gs, f=(0.8, 0.9)):
    best = None
    for c1, c2 in itertools.combinations(gs, 2):
        cost = abs(c1 - f[0] * n) + abs(c2 - f[1] * n)
        if best is None or cost < best[0]:
            best = (cost, int(c1), int(c2))
    return best[1], best[2]


def test_split_cuts_unit():
    assert D.split_cuts(10, [2, 4, 6, 8, 9]) == (8, 9)
    assert D.split_cuts(100, list(range(1, 100))) == (80, 90)
    assert D.split_cuts(100, [10, 79, 81, 95]) == (79, 95)          # (79, 95) and (81, 95) both cost 1 + 5 = 6: the earlier c1 wins
    assert D.split_cuts(256, [163, 191]) == (163, 191)               # student 3738's shape: the last group starts at 191
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(5, 400))
        gs = np.sort(rng.choice(np.arange(1, n), size=int(rng.integers(2, min(n - 1, 60))), replace=False))
        assert D.split_cuts(n, gs) == brute_cuts(n, gs), (n, gs)


def test_students_and_split(df):
    cnt = df.groupby("UserId").size()
    evaluated = set(cnt.index[cnt > 200])
    d1, d2 = D.build("S1", df=df), D.build("S2", df=df)
    assert set(d1["user_ids"]) == evaluated and d1["n_evaluated"] == len(evaluated) == 2854
    assert set(d2["user_ids"]) == set(df["UserId"]) and d2["is_eval_user"].sum() == len(evaluated)
    assert len(d1["part"]) == int(cnt[cnt > 200].sum()) and len(d2["part"]) == len(df)
    assert (d1["part"] != D.OTHER).all()
    ev2 = d2["is_eval_user"][d2["u"]]
    assert (d2["part"][~ev2] == D.OTHER).all() and (d2["part"][ev2] != D.OTHER).all()
    # the evaluated students' split is identical in both settings
    p1 = pd.Series(d1["part"], index=d1["answer_id"]).sort_index()
    p2 = pd.Series(d2["part"], index=d2["answer_id"])[p1.index]
    assert np.array_equal(p1.to_numpy(), p2.to_numpy())
    # per student: non-empty parts, strict time order, no timestamp in two parts, cuts = the brute-force joint rule
    f = pd.DataFrame(dict(u=d1["u"], t=d1["t"], part=d1["part"]))
    rng = np.random.default_rng(1)
    check_brute = set(rng.choice(d1["n_users"], size=300, replace=False).tolist()) | {d1["user_ids"].tolist().index(3738), d1["user_ids"].tolist().index(4193)}
    shares = []
    for u, g in f.groupby("u"):
        parts = [g.t[g.part == c] for c in (D.TRAIN, D.VAL, D.TEST)]
        assert all(len(p) for p in parts), u
        assert parts[0].max() < parts[1].min() and parts[1].max() < parts[2].min(), u
        assert g.groupby("t").part.nunique().max() == 1, u
        shares.append([len(p) / len(g) for p in parts])
        if u in check_brute:
            gg = g.sort_values("t", kind="mergesort")
            t = gg.t.to_numpy()
            gs = np.flatnonzero(t[1:] != t[:-1]) + 1
            assert (len(parts[0]), len(parts[0]) + len(parts[1])) == brute_cuts(len(t), gs), u
    shares = np.array(shares)
    print("  split shares (train, val, test): median", np.round(np.median(shares, 0), 4), "min", np.round(shares.min(0), 4),
          "max", np.round(shares.max(0), 4))
    return d1, d2


def test_stages(d):
    for name in ("trainonly", "refit"):
        s = D.stage(d, name)                                                 # check_stage asserts no leakage
        part = d["part"]
        aid = d["answer_id"]
        if name == "trainonly":
            assert set(aid[s["train"]]) == set(aid[(part == D.TRAIN) | (part == D.OTHER)])
            assert set(aid[s["val"]]) == set(aid[part == D.VAL])
            assert np.array_equal(s["val_graph"], s["train"])
            assert set(aid[s["test_graph"]]) == set(aid[part != D.TEST])
            ref, idx = s["train_ref"], s["train"]
            exp_ref = d["t_val_ref"]
        else:
            assert s["val"] is None
            assert set(aid[s["train"]]) == set(aid[part != D.TEST]) and np.array_equal(s["test_graph"], s["train"])
            ref, idx = s["train_ref"], s["train"]
            exp_ref = d["t_test_ref"]
        assert set(aid[s["test"]]) == set(aid[part == D.TEST])
        # reference times: first val / first test answer of the student, NaT for never-evaluated students
        f = pd.DataFrame(dict(u=d["u"], t=d["t"], part=part))
        first_val = f[f.part == D.VAL].groupby("u").t.min()
        first_test = f[f.part == D.TEST].groupby("u").t.min()
        assert np.array_equal(d["t_val_ref"][first_val.index.to_numpy()], first_val.to_numpy("datetime64[ns]"))
        assert np.array_equal(d["t_test_ref"][first_test.index.to_numpy()], first_test.to_numpy("datetime64[ns]"))
        assert np.isnat(d["t_val_ref"][~d["is_eval_user"]]).all() and not np.isnat(d["t_val_ref"][d["is_eval_user"]]).any()
        exp = exp_ref[d["u"][idx]]
        assert np.array_equal(np.isnat(ref), np.isnat(exp)) and np.array_equal(ref[~np.isnat(ref)], exp[~np.isnat(exp)])


def test_temporal_weights():
    ref = np.array(["2020-01-15T10:00"] * 6, dtype="datetime64[ns]")
    a = np.array(["2020-01-15T09:59", "2020-01-08T10:00", "2020-01-08T10:01", "2019-12-31T23:00", "2019-11-30T10:00", "2019-01-31T10:00"],
                 dtype="datetime64[ns]")
    # days before: ~0, 7.0, 6.999, 14.45, 46, 349 -> weeks 0, 1, 0, 2, 6, 49; calendar months 0, 0, 0, 1, 2, 12
    assert D.week_delta(ref, a).tolist() == [0, 1, 0, 2, 6, 49]
    assert D.month_delta(ref, a).tolist() == [0, 0, 0, 1, 2, 12]
    assert np.allclose(D.temporal_weights(ref, a, "week"), 1 / (1 + np.array([0, 1, 0, 2, 6, 49])))
    assert np.allclose(D.temporal_weights(ref, a, "month"), 1 / (1 + np.array([0, 0, 0, 1, 2, 12])))
    ref2 = ref.copy()
    ref2[[1, 4]] = np.datetime64("NaT")
    w = D.temporal_weights(ref2, a, "week")
    assert w[1] == 1 and w[4] == 1 and np.isclose(w[3], 1 / 3)


def test_qq(df, d):
    paths = d["paths"]
    # leaf rule = all pairs with the same last element (brute force)
    src, dst, info = D.build_qq(paths, "leaf")
    leaf = [p[-1] for p in paths]
    exp = {(i, j) for i in range(len(paths)) for j in range(i + 1, len(paths)) if leaf[i] == leaf[j]}
    assert set(zip(src.tolist(), dst.tolist())) == exp
    # jaccard rule = WWW teaqr.data.build_tag_jaccard_edges on the same tags
    from teaqr.data import build_tag_jaccard_edges
    qdf = pd.DataFrame(dict(QId=np.arange(len(paths)), Tags=["".join(f"<{t}>" for t in p[2:]) for p in paths]))
    w_src, w_dst, w_j = build_tag_jaccard_edges(qdf, list(range(len(paths))))
    s2, d2_, info2 = D.build_qq(paths, "jaccard")
    mine = set(zip(s2.tolist(), d2_.tolist()))
    www = set(zip(w_src.tolist(), w_dst.tolist()))
    assert mine == www, (len(mine), len(www))
    print(f"  question-question: leaf {info}, jaccard {info2} (= WWW's rule, {len(www)} pairs)")


def main():
    df = D.load_answers()
    test_split_cuts_unit()
    print("ok split_cuts")
    d1, d2 = test_students_and_split(df)
    print("ok students and split")
    test_stages(d1)
    test_stages(d2)
    print("ok stages")
    test_temporal_weights()
    print("ok temporal weights")
    test_qq(df, d1)
    test_qq(df, d2)
    print("ok question-question rules")
    print("ALL DATA TESTS PASSED")


if __name__ == "__main__":
    main()

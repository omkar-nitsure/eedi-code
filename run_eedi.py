"""Eedi T34 right/wrong prediction: LightGCN / JGCF variants and baselines (see README.md and eedi/*.py).

  python run_eedi.py prepare                      data summary + the validation / test pair files of both settings (run once, first)
  python run_eedi.py baselines --setting S1      the four baselines, both stages
  python run_eedi.py variant --setting S1 --model lightgcn --design signed --qq leaf --temporal edge-week [--device cuda]
        the 12-point grid on the train-only stage (skipping finished points), then the refit of the point with the best validation
        per-student accuracy (first in grid order among ties) for best_epoch + 1 epochs
  python run_eedi.py list-variants               every variant, one command-line fragment per line
  python run_eedi.py text-embed                   the SBERT embeddings of the question texts -> data/question_text_minilm.npz (once,
        before any run with a text model, lightgcn-tproj / lightgcn-tpca / hiter-tproj / hiter-tpca, or a text question graph,
        --qq text / text-jaccard)
  --min-answers N (prepare, baselines, variant; default 200): evaluated students = those with more than N answers. An output root holds
        one threshold: prepare records it in <setting>/data.json (absent = 200, the roots made before this option) and baselines /
        variant refuse to run on a root prepared with another one (e.g. outputs_t50/: python run_eedi.py prepare --min-answers 50
        --out-root outputs_t50, then the same --min-answers 50 on every baselines / variant command for that root).

Given-split datasets (data.GIVEN_SETTINGS: --setting All / filtered = data/Eedi_T34_All.ft / Eedi_T34_filtered.ft, with their own
        train / val / test split, every student evaluated, clipped temporal weights; data.build_given): prepare --given-split prepares
        them instead of S1 / S2 (one root holds either kind: e.g. outputs_split/); --min-answers does not apply to them.

Outputs (under --out-root, default outputs/): <setting>/<model>/<design>/qq-<rule>__t-<temporal>/trainonly/<point>.json (+ .npz with the
test logits in the order of <setting>/pairs_test.npz) and .../refit.json (+ refit.npz); <setting>/baselines.json; <setting>/data.json.
"""
import argparse
import datetime
import hashlib
import itertools
import json
import os
import platform
import sys

import numpy as np
import torch

from eedi import baselines as B
from eedi import data as D
from eedi import text as TX
from eedi import train as T
from eedi.models import TEXT_MODELS

LAYERS, LRS, L2S = (1, 2, 3), (1e-3, 1e-2), (1e-4, 1e-5)
TEMPORAL_VARIANTS = ("none", "loss-week", "loss-month", "edge-week", "edge-month")
EPOCHS, EVAL_EVERY, HOLDOUT, HIDDEN, SEED = 3000, 10, 0.5, 64, 0      # 3000: see README (epoch budget); 400 was too short


def point_key(layers, lr, l2):
    return f"K{layers}_lr{lr:g}_l2{l2:g}"


GRID_ORDER = [point_key(*p) for p in itertools.product(LAYERS, LRS, L2S)]


def variant_dir(root, setting, model, design, qq, temporal):
    return os.path.join(root, setting, model, design, f"qq-{qq}__t-{temporal}")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def write_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def pairs_hash(d, idx):
    return hashlib.sha1(d["answer_id"][idx].astype(np.int64).tobytes()).hexdigest()


def provenance(d):
    given = dict(split="given", recency_clip=True, n_students_without_val=d["n_students_without_val"]) if d.get("split") == "given" else {}
    return dict(data_path=d.get("data_path", D.DATA_PATH), data_md5=d.get("data_md5", D.DATA_MD5), min_answers=d["min_answers"], **given,
                split_fingerprint=d["split_fingerprint"],
                n_users=d["n_users"], n_questions=d["n_questions"], n_evaluated=d["n_evaluated"], qq_info=d["qq_info"], torch=torch.__version__,
                python=platform.python_version(), host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                written=datetime.datetime.now().isoformat(timespec="seconds"), argv=sys.argv)


def check_threshold(a):
    """The output root was prepared with this run's --min-answers (data.json without the key: 200, made before the option existed).
    Given-split datasets: the root's data.json is of that file (md5), and --min-answers is not used."""
    p = os.path.join(a.out_root, a.setting, "data.json")
    dj = json.load(open(p))
    if a.setting in D.GIVEN_SETTINGS:
        assert a.min_answers == D.MIN_ANSWERS, "--min-answers does not apply to the given-split datasets"
        assert dj.get("split") == "given" and (dj["data_path"], dj["data_md5"]) == D.GIVEN_DATA[a.setting], f"{p} is not of {D.GIVEN_DATA[a.setting]}"
        return
    assert dj.get("split") is None, f"{p} is of a given-split dataset"
    got = dj.get("min_answers", D.MIN_ANSWERS)
    assert got == a.min_answers, f"{p} was prepared with --min-answers {got}, this run uses --min-answers {a.min_answers}"


def cmd_prepare(a):
    if a.given_split:
        assert a.min_answers == D.MIN_ANSWERS, "--min-answers does not apply to the given-split datasets"
    for setting in D.GIVEN_SETTINGS if a.given_split else D.SETTINGS:
        d = D.build_any(setting, min_answers=a.min_answers)
        s_tr, s_rf = D.stage(d, "trainonly"), D.stage(d, "refit")
        out = os.path.join(a.out_root, setting)
        os.makedirs(out, exist_ok=True)
        for name, idx in (("val", s_tr["val"]), ("test", s_tr["test"])):
            write_npz(os.path.join(out, f"pairs_{name}.npz"), answer_id=d["answer_id"][idx], user_id=d["user_ids"][d["u"][idx]],
                      question_id=d["question_ids"][d["q"][idx]], is_correct=d["y"][idx])
        assert np.array_equal(s_tr["test"], s_rf["test"])
        part = d["part"]
        ev = d["is_eval_user"][d["u"]]
        per = {p: np.bincount(d["u"][ev & (part == c)], minlength=d["n_users"])[d["is_eval_user"]] for c, p in D.PART_NAMES.items() if c != D.OTHER}
        tot = per["train"] + per["val"] + per["test"]
        test_q = d["q"][s_tr["test"]]
        summary = dict(provenance(d), setting=setting, n_answers=int(len(part)),
                       answers_by_part={p: int((part == c).sum()) for c, p in D.PART_NAMES.items()},
                       correct_share_by_part={p: float(d["y"][part == c].mean()) if (part == c).any() else None for c, p in D.PART_NAMES.items()},
                       split_share_quantiles={p: np.round(np.quantile(per[p] / tot, [0, .05, .5, .95, 1]), 4).tolist() for p in per},
                       answers_per_evaluated_student_quantiles=np.quantile(tot, [0, .25, .5, .75, 1]).tolist(),
                       test_questions_without_trainonly_training_answers=int((~np.isin(test_q, d["q"][s_tr["train"]])).sum()),
                       test_pairs_hash=pairs_hash(d, s_tr["test"]), val_pairs_hash=pairs_hash(d, s_tr["val"]))
        for rule in ("jaccard", "leaf"):
            summary[f"qq_{rule}"] = D.build_qq(d["paths"], rule)[2]
        if a.given_split:                                                # how many answers the clip affects (later than their reference)
            summary["answers_later_than_reference"] = {
                f"{st_name}_{k}": int((d["t"][st[k]] > st[f"{k}_ref"]).sum()) for st_name, st in (("trainonly", s_tr), ("refit", s_rf))
                for k in ("train", "test_graph")}
        write_json(os.path.join(out, "data.json"), summary)
        print(json.dumps({k: summary[k] for k in ("setting", "n_users", "n_questions", "n_evaluated", "answers_by_part")}), flush=True)


def cmd_baselines(a):
    check_threshold(a)
    d = D.build_any(a.setting, min_answers=a.min_answers)
    out = B.run_all(d, D.stage(d, "trainonly"), D.stage(d, "refit"))
    write_json(os.path.join(a.out_root, a.setting, "baselines.json"), dict(provenance(d), setting=a.setting, baselines=out))
    for k, v in out.items():
        print(f"{a.setting} {k:15s} train-only test acc/student {v['trainonly']['test']['acc_student']:.4f}  "
              f"refit test acc/student {v['refit']['test']['acc_student']:.4f}", flush=True)


def parse_temporal(t):
    if t == "none":
        return "none", None
    mode, unit = t.split("-")
    return mode, unit


def cmd_variant(a):
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)       # multi-threaded CPU backward is otherwise not bit-reproducible (diag/det_diag*.py)
    dev = torch.device(a.device)
    mode, unit = parse_temporal(a.temporal)
    check_threshold(a)
    d = D.build_any(a.setting, a.qq, min_answers=a.min_answers)
    vdir = variant_dir(a.out_root, a.setting, a.model, a.design, a.qq, a.temporal)
    pairs = np.load(os.path.join(a.out_root, a.setting, "pairs_test.npz"))
    cfg_base = dict(setting=a.setting, model=a.model, design=a.design, qq=a.qq, temporal=a.temporal, temporal_mode=mode, unit=unit,
                    hidden=HIDDEN, eval_every=EVAL_EVERY, holdout=HOLDOUT, seed=SEED, device=a.device, threads=a.threads)
    q_feat = None
    if a.model in TEXT_MODELS:
        q_feat = torch.from_numpy(TX.load_embeddings(d["question_ids"]))
        cfg_base["text_features"] = TX.info()
    grid = list(itertools.product(a.layers, a.lrs, a.l2s))

    s_tr = D.stage(d, "trainonly")
    assert np.array_equal(d["answer_id"][s_tr["test"]], pairs["answer_id"]), "test pairs differ from pairs_test.npz"
    st = T.StageTensors(d, s_tr, a.design, mode, unit, dev)
    records = []
    for layers, lr, l2 in grid:
        key = point_key(layers, lr, l2)
        path = os.path.join(vdir, "trainonly", f"{key}.json")
        if os.path.exists(path) and not a.force:
            records.append(json.load(open(path)))
            continue
        r = T.run(st, a.model, layers, lr, l2, epochs=a.epochs, eval_every=EVAL_EVERY, holdout=HOLDOUT, hidden=HIDDEN, seed=SEED,
                  q_feat=q_feat)
        logits = r.pop("test_logits")
        rec = dict(cfg_base, stage="trainonly", layers=layers, lr=lr, l2=l2, epochs=a.epochs, **r, **provenance(d),
                   test_pairs_hash=pairs_hash(d, s_tr["test"]), ok=True)
        write_npz(path[:-5] + ".npz", test_logits=logits)
        write_json(path, rec)
        records.append(rec)
        print(f"[{a.setting} {a.model} {a.design} qq-{a.qq} t-{a.temporal}] {key}: best_epoch {r['best_epoch']} val {r['val']['acc_student']:.4f} "
              f"test {r['test']['acc_student']:.4f} auc {r['test']['auc']:.4f} ({r['elapsed_s']:.0f}s)", flush=True)
    del st
    if a.no_refit:
        return
    best = max(records, key=lambda r: r["val"]["acc_student"])               # first maximum in grid order
    path = os.path.join(vdir, "refit.json")
    if os.path.exists(path) and not a.force:
        return
    s_rf = D.stage(d, "refit")
    st = T.StageTensors(d, s_rf, a.design, mode, unit, dev)
    r = T.run(st, a.model, best["layers"], best["lr"], best["l2"], epochs=best["best_epoch"] + 1, eval_every=EVAL_EVERY, holdout=HOLDOUT,
              hidden=HIDDEN, seed=SEED, use_last_epoch=True, q_feat=q_feat)
    logits = r.pop("test_logits")
    rec = dict(cfg_base, stage="refit", layers=best["layers"], lr=best["lr"], l2=best["l2"], epochs=best["best_epoch"] + 1,
               selected_from=point_key(best["layers"], best["lr"], best["l2"]), selected_val_acc_student=best["val"]["acc_student"],
               **r, **provenance(d), test_pairs_hash=pairs_hash(d, s_rf["test"]), ok=True)
    write_npz(path[:-5] + ".npz", test_logits=logits)
    write_json(path, rec)
    print(f"[{a.setting} {a.model} {a.design} qq-{a.qq} t-{a.temporal}] REFIT {rec['selected_from']} x {rec['epochs']} epochs: "
          f"test {r['test']['acc_student']:.4f} auc {r['test']['auc']:.4f} ({r['elapsed_s']:.0f}s)", flush=True)


def all_variants():
    for setting, model, design, qq, temporal in itertools.product(D.SETTINGS, ("lightgcn", "jgcf"), T.DESIGNS, D.QQ_RULES, TEMPORAL_VARIANTS):
        yield f"--setting {setting} --model {model} --design {design} --qq {qq} --temporal {temporal}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "baselines", "variant", "list-variants", "text-embed"])
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--setting", choices=D.SETTINGS + D.GIVEN_SETTINGS)
    ap.add_argument("--given-split", action="store_true", help="prepare: the given-split datasets (All, filtered) instead of S1 / S2")
    ap.add_argument("--min-answers", type=int, default=D.MIN_ANSWERS, help="evaluated students: more than this many answers")
    ap.add_argument("--model", choices=["lightgcn", "jgcf", "hiter", *TEXT_MODELS])
    ap.add_argument("--design", choices=T.DESIGNS)
    ap.add_argument("--qq", choices=D.ALL_QQ_RULES, default="none")
    ap.add_argument("--temporal", choices=TEMPORAL_VARIANTS, default="none")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    ap.add_argument("--lrs", type=float, nargs="+", default=list(LRS))
    ap.add_argument("--l2s", type=float, nargs="+", default=list(L2S))
    ap.add_argument("--no-refit", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite existing records (never use on the result folders)")
    a = ap.parse_args()
    if a.command == "list-variants":
        print("\n".join(all_variants()))
    elif a.command == "prepare":
        cmd_prepare(a)
    elif a.command == "text-embed":
        print(f"wrote {TX.write_embeddings(force=a.force)}: {TX.info()}")
    elif a.command == "baselines":
        assert a.setting, "--setting"
        cmd_baselines(a)
    else:
        assert a.setting and a.model and a.design, "--setting --model --design"
        cmd_variant(a)


if __name__ == "__main__":
    main()

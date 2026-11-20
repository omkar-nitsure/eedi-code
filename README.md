# Eedi T34: predicting right/wrong answers with LightGCN and JGCF

Started 2026-11-18 on CSCS Clariden. Seed 0 only.

**The recommended final configuration, every option tried, why each choice was made, and all results are in [EXPERIMENTS.md](EXPERIMENTS.md).** This README covers the setup and the implementation.

## Task (decided with the user, 2026-11-18)

- **Data:** `data/Eedi_model_df_T34.ft`, extracted unchanged from `Eedi_model_df_T34.ft.zip` (md5 `1170c61cf16ce98af6f519ed72cb7bd9`, checked by the code). **Not included in the git repository:** place the file there before running.
  - 1,382,727 answers by 4,918 students to 948 questions; 53.7% correct.
  - The file's own `train_test`, `SplitDate` and `A_scr2` columns are ignored.
  - The full Eedi file (`Eedi_model_df.ft`) is **not** usable for this task: `IsCorrect = 1` on all of its rows.
- **Prediction:** for each test answer, whether the student got it right or wrong. "Correct" means a model probability ≥ 0.5 (logit ≥ 0).
- **Main metric:** per-student accuracy. For each student, the share of their test answers whose right/wrong prediction matches what happened; then the mean over students.
  - Also reported: pooled accuracy and AUC.
- **Students:** evaluated students have more than 200 answers (2,854).
  - **S1:** only their answers.
  - **S2:** also the other 2,064 students' answers (233,767). These are training data only, never evaluated, with temporal weight 1.
- **Split:** chronological within each student, 80/10/10.
  - Answers given in the same minute (68% of all answers; usually a quiz page) are never cut apart.
  - The two cuts are the pair of minute-group boundaries closest to 80% and 90% (`data.split_cuts`).
  - For 2,852 students this equals "closest to 80%, then closest to 90%". For the other two, the last group is too large for that sequential rule.
  - Result: 919,001 / 114,946 / 115,013 answers. Correct share: train 54.7%, val 49.6%, test 48.0%.
- **Protocol (as in WWW):**
  - **Train-only:** train on train; choose the grid point and the epoch on validation; test with the train + val answers in the graph.
  - **Refit (the main result):** retrain on train + val with the chosen point for `best_epoch + 1` epochs, then test.
- **Models:**
  - **LightGCN:** from `~/WSDM/wsdm/models.py`; sym-joint normalisation, mean of layers, N(0, 0.1) table.
  - **JGCF:** from `~/WWW/teaqr/model.py`; per-relation normalisation, Jacobi a = b = 1, α = 0.1.
  - Both use free ID embeddings (Eedi questions have no text), 64 dimensions, and a dot-product score.
  - Training: binary cross-entropy, Adam, full batch, 3,000 epochs with validation every 10, WWW's ego L2 (see "Epoch budget").
- **Grid (per variant):** layers / Jacobi order K ∈ {1, 2, 3} × lr ∈ {1e-3, 1e-2} × L2 ∈ {1e-4, 1e-5} = 12 points.
- **Variants:** 2 settings × 2 models × 2 edge designs × 3 question-graph rules × 5 temporal options = 120 variants.
  - **Edge design:**
    - `unsigned`: every answer is an edge;
    - `signed`: wrong answers enter the propagation with weight −1, with the same normalisation.
  - **Question graph** (built from subject tags only):
    - `none`;
    - `jaccard`: WWW's tag rule on the subject path without its first two levels. The ~1% target ends at Jaccard 1.0, which links 2.7% of pairs;
    - `leaf`: same finest-level subject, 3.1% of pairs.
  - **Temporal:**
    - `none`;
    - `loss-week` / `loss-month`: each training answer's loss term weighted 1/(1+Δ) (WWW / REACH);
    - `edge-week` / `edge-month`: the answer edges weighted 1/(1+Δ) in the propagation (WSDM / HiTER).
    - Δ = whole weeks, or calendar months, before the student's reference point. That point is the first validation answer for train-only training and validation, and the first test answer for the test graph and the refit.
  - "What works best" is chosen on validation only; every variant is reported.
- **Baselines:** always "correct"; the student's training accuracy; the question's training accuracy; a student-ability + question-difficulty logistic model (C chosen on validation).

### Two design points that differ from what was first described to the user

1. **Signed edges.** First described as "two edge types, propagated separately and summed". LightGCN and JGCF have no per-relation weights, so that sum loses the right/wrong sign. The signed design is the minimal version that keeps it; the user was told before the code was written.
2. **Hidden scored answers.** Training hides the answers being scored from the graph (WWW's `mp_holdout_frac = 0.5`: each epoch a random half is scored and hidden).
   - In the signed design, a scored answer's own edge would otherwise reveal its label.
   - It is applied to both designs, so they stay comparable.

### Epoch budget: 3,000, not 400 (changed 2026-11-18 before the full run)

Full-batch training makes one Adam step per epoch, so the first plan of 400 epochs was only 400 steps.

The diagnostic `diag/epochs_diag.py` (job 3974288, log `logs/eedi_epochs_3974288.out`, curves in `diag/epochs_out/`) trained both models, both designs and both settings for 3,000 epochs at lr 1e-3, 1e-2, 3e-2 and 1e-1. Settings: K = 2, no question graph, no temporal weighting.

| Configuration | Validation peak (epoch) | At epoch 399 |
|---|---|---|
| LightGCN, lr 1e-2 | 120–140 | already falling |
| LightGCN, lr 1e-3 | 1,100–1,300 | 0.70 signed, 0.65–0.66 unsigned (peak 0.705) |
| JGCF signed, lr 1e-2 | 430–460 | just below the peak |
| JGCF signed, lr 1e-3 | ~2,850 | 0.003 below the peak |
| JGCF unsigned, any lr | 960–2,840 | up to 0.007 below the peak |

A 400-epoch cap would therefore have judged the slow configurations before they converged. The K = 3, leaf, edge-week JGCF point was still rising at 399 (0.665).

Early stopping was also tested on the saved curves and rejected. JGCF at lr 1e-3 plateaus for 1,000+ epochs and then rises again: S2 signed holds 0.7021 from epoch 420 to about 1,400, then reaches 0.7050 at 2,850. Even a patience of 1,000 epochs stops it too early.

So every grid point now trains for a fixed 3,000 epochs. The rest is unchanged: the selection is the first validation maximum, the grid is the same, and the refit runs for `best_epoch + 1` epochs.

### Determinism and runtime

- `run_eedi.py variant` sets `torch.use_deterministic_algorithms(True)`. Without it, the multi-threaded CPU backward and the GPU scatter differ from run to run by about 1e-7 to 1e-6, which can move a tie in the selection.
- With it, reruns are bit-identical:
  - on CPU (`tests/test_train.py`);
  - on GPU 0 against GPU 1 for a full run (check job 3974168).
- Speed:
  - one process alone on a GPU: about 29 ms per epoch (400 epochs in 11.5 s);
  - 4 processes per GPU (16 per node): about 5.4 ms per epoch per node in aggregate for S2.
- The full run: 120 variants × (12 points + refit) at 3,000 epochs comes to about 7 node-hours.

### How the full run is scheduled (`jobs/`)

- **`run_all.sbatch`** (any partition and node count) runs `node_workers.sh` on every node through `srun`. Each node runs 16 workers (4 per GPU, bound to the GPU's socket).
- **Claims (`claims.sh`).** The workers of all jobs share `jobs/tasks_all.txt` through claim directories under `logs/claims/`.
  - Each claim records its owner job incarnation as `<job id>.<restart count>`.
  - When that incarnation is gone (time limit, preemption, requeue, end, or completing), another worker takes the claim over. It holds a per-claim `mkdir` lock and rewrites the owner file in place; the claim directory itself is never removed. The variant then resumes at its first unfinished grid point.
  - A worker killed by a signal (time limit, preemption) leaves its claim to be taken over.
  - A task that really fails is released (if it is still that worker's claim), and the worker stops. A task that fails 3 times is skipped.
  - Incident: the first version moved the claim directory aside and re-created it. In job 3974605 (64 workers starting at once) that race let up to 3 workers run the same variant. This was harmless for the results, which are bit-deterministic with atomic writes, but it wasted GPU time. The lock version was deployed at 23:26 and tested with 64-way races with slow liveness checks.
  - The job that finds everything done runs `check_records.py` and `tables.py`.
- **Partitions.**
  - **debug:** limited to 90 node-minutes per job, one job running at a time. So `debug_chain.sh` (login node) keeps chaining 4-node × 22-minute jobs. It stops once 4 or more nodes of the run are running on other partitions.
  - **preemptable:** `--requeue`.
  - **normal:** fallback jobs.
- **Tests** (2-node debug smokes 3974517 and 3974562):
  - a stale claim is taken over;
  - both nodes run tasks;
  - a failing task is released, retried exactly 3 times, then skipped.
  - The claim helpers also have a login-node test covering 18 cases, including 20-way claim and takeover races.

## Layout

| Path | What |
|---|---|
| `eedi/data.py` | loading, students, split, stages (`check_stage` asserts no leakage), temporal weights, question-graph rules |
| `eedi/graph.py` | WSDM's graph code plus edge signs |
| `eedi/models.py` | LightGCN, JGCF |
| `eedi/train.py` | training loop, hold-out, selection, refit |
| `eedi/metrics.py` | per-student and pooled accuracy, AUC |
| `eedi/baselines.py` | the four baselines |
| `run_eedi.py` | `prepare`, `baselines`, `variant`, `list-variants` |
| `check_records.py` | independent check of all records: metrics recomputed from the saved logits, selection rules, refit length |
| `tables.py` | result tables (`OUT_ROOT/tables/`) |
| `tests/` | `test_data.py`, `test_models.py` (equal to the WSDM / WWW originals; dense reference), `test_metrics.py`, `test_train.py` (loss formula, determinism, label independence), `test_baselines.py` |
| `jobs/` | Slurm scripts (account `a0294`, whole nodes, `--exclusive`) |
| `logs/` | job logs |
| `diag/` | diagnostics: epoch budget (`epochs_diag.py`, curves in `epochs_out/`), determinism (`det_*.py`), spectral radius (`spectral.py`), paired tests (`paired_vs_irt.py`, `paired_final.py` + `.json`), factor effects (`factor_effects.py` → `factor_effects.md`) |
| `EXPERIMENTS.md` | options tried, decisions and their evidence, final configuration, all results |
| `outputs/` | the results: `<setting>/<model>/<design>/qq-<rule>__t-<temporal>/{trainonly/<point>.json + .npz, refit.json + .npz}`, `<setting>/{data.json, pairs_val.npz, pairs_test.npz, baselines.json}`, `tables/` |

**Not in the git repository** (`.gitignore`):
- `data/`;
- `outputs/S*/pairs_*.npz` (data: ids and labels of the validation and test answers; `run_eedi.py prepare` regenerates them);
- the train-only test logits `outputs/**/trainonly/*.npz` (584 MB; rerunning a variant into a fresh `--out-root` regenerates them bit-identically; `check_records.py` needs them);
- `backups/` and `__pycache__/`.

## Commands

```bash
PY=~/venvs/cqa/bin/python; cd ~/EEDI
for t in metrics models data baselines train; do $PY tests/test_$t.py; done   # in a job (see jobs/check.sbatch)
$PY run_eedi.py prepare                                                     # once, before any run
$PY run_eedi.py baselines --setting S1
$PY run_eedi.py variant --setting S1 --model jgcf --design signed --qq leaf --temporal edge-week --device cuda
$PY -I check_records.py outputs --expect-full
$PY tables.py outputs
```

Finished grid points are skipped. **Never pass `--force` on `outputs/`.**

## Results (full run finished 2026-11-19 00:16)

The recommended final configuration (S1, LightGCN, signed, no question graph, loss-month; refit test 0.7010 vs IRT 0.6910) and how it was chosen are in [EXPERIMENTS.md](EXPERIMENTS.md). This section is the overview written right after the run.

- **Completeness:** 120 of 120 variants and 1,560 records (12 grid points + refit each). `check_records.py outputs --expect-full` returned CHECK_OK.
- **Where the tables are:**
  - `outputs/tables/summary.md`: baselines; plain models; the variant chosen on validation per model and per model × design; all variants.
  - `outputs/tables/all_variants.csv`.
  - `outputs/tables/baselines.csv`.
- **Metric:** per-student accuracy on the refit test answers, the main result. Every choice was made on validation.

### Main comparison

| | S1 (>200 answers only) | S2 (+ other students as training nodes) |
|---|---|---|
| always "correct" | 0.4874 | 0.4874 |
| student's training accuracy | 0.6241 | 0.6241 |
| question's training accuracy | 0.6187 | 0.6217 |
| IRT (student ability + question difficulty) | 0.6910 | 0.6920 |
| LightGCN plain, signed / unsigned | 0.6981 / 0.6962 | 0.7000 / 0.6995 |
| JGCF plain, signed / unsigned | 0.6985 / 0.6877 | 0.7004 / 0.6954 |
| **LightGCN, variant chosen on validation** | **0.7018** (signed, leaf, loss-week) | **0.7014** (signed, none, loss-week) |
| **JGCF, variant chosen on validation** | **0.7009** (signed, none, loss-week) | **0.7009** (signed, none, loss-week) |

Paired per-student comparison against IRT: `diag/paired_vs_irt.py`, job 3975038, results in `diag/paired_vs_irt.json`.

- The variants chosen on validation are 0.009–0.011 above IRT. The 95% bootstrap interval excludes 0 and the Wilcoxon test gives p < 1e-12. About 1,150–1,190 students are better and 810–890 worse.
- Every plain signed model is 0.007–0.008 above IRT.
- JGCF unsigned plain on S1 is 0.003 below IRT: the interval excludes 0, but the Wilcoxon p is 0.24.

### Effects of the variant factors (refit test, means over the other factors)

- **Signed vs unsigned edges:** signed is better. For LightGCN the gain is +0.002; for JGCF it is +0.04, most of it from the broken JGCF unsigned + question-graph cells described below.
- **Temporal weighting:**
  - Loss weighting helps. Monthly decay against no weighting: validation higher in 24 of 24 paired variants and refit test higher in 24 of 24, mean +0.003. Weekly decay: +0.0015 on refit test, higher in 19 of 24.
  - Edge weighting does about nothing: +0.0006 to +0.0013.
- **Question graph:** about 0 for LightGCN; +0.002 for JGCF signed; harmful for JGCF unsigned (see below).
- **S2 vs S1:** +0.0018 (higher in 51 of 60 variant pairs).
- **Validation vs train-only test gap:** about 0.01 for every family except JGCF unsigned, where it is 0.03, and 0.12 with a question graph.

### JGCF unsigned + question graph is ill-conditioned (not a code bug)

- **Symptoms:** validation is only 0.64–0.66. Train-only test falls to 0.49–0.58 because the test graph has more answer edges. Three of these variants select an epoch at the 3,000-epoch cap.
- **Cause:** JGCF's per-relation normalisation (as in WWW) sums the separately normalised answer and question-question relations at question nodes. `diag/spectral.py` (job 3975026) measures the operator's spectral radius:

| Graph | JGCF (per-relation) | LightGCN (joint) |
|---|---|---|
| no question graph | 1.00 unsigned, 0.42–0.46 signed | ≤ 1.00 |
| question graph, unsigned | **1.60** | ≤ 1.00 |
| question graph, signed | **1.13** | ≤ 1.00 |

- **Why it matters:** the Jacobi polynomials assume eigenvalues in [−1, 1], so with K up to 3 the dominant direction is amplified several-fold.
- **Same construction in WWW:** `teaqr/model.py`'s JGCF with question-question edges uses this normalisation too, so it may be worth checking there.

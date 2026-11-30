# Poster brief: predicting students' right/wrong answers on Eedi with graph neural networks (flat and hyperbolic)

This document is the full source of content for a **4-slide deck that will be merged into one conference poster**. It is written for
Claude Design (or any designer) together with the code repository. It contains **everything**: problem, motivation, data, method with
the full mathematics, the hyperbolic approach, the experimental protocol, all results that may appear on the poster, the statistics
behind them, suggested visuals with ready-to-plot numbers, and guidelines on what to show and what to leave out. The slides should show
only a small, well-chosen part of it.

Every number in this document was generated or checked by `diag/poster_brief_numbers.py` (output: `diag/poster_brief_numbers.json`) from
the committed experiment records; the tables of section 8.2 are printed by that script, and `diag/verify_poster_brief.py` checks the other numbers against its output. If a number on a slide disagrees with this
document, this document (and the JSON) wins.

---

## 0. Instructions for the slide designer (read first)

### 0.1 Scope (fixed by the authors)

* **Topic: Eedi only.** The poster is about predicting whether a student will answer a maths question correctly, on the Eedi data. The
  repository's code comments mention two other projects of the authors (named "WWW" and "WSDM" in the code, e.g. "WWW's text rule",
  "WSDM's encoder"): **do not mention them, their tasks, their datasets or their results anywhere on the slides.** Where a component
  came from them, describe the component itself (this document does so) without naming the project. (Conference names in literature
  references, e.g. "LKGR, WSDM 2022", are ordinary citations and are fine.)
* **Results to show: only these three datasets** (section 3):
  1. **"> 200 answers"**: students with more than 200 answers, our own chronological split (internal name S1, "threshold 200";
     tables `report/eedi_results_tables.tex`);
  2. **"All"**: all students, the split given with the data file (`report/eedi_results_tables_split.tex`, Table 1);
  3. **"filtered"**: the students with 50 to 250 answers, the split given with the data file (same file, Table 2).
* **Do not show anything from the "threshold 50" experiments** (students with more than 50 answers; `report/eedi_results_tables_t50.*`,
  `outputs_t50/`, `diag/t50_results.json`). They are deliberately excluded and are not described in this document.
* Also not for the poster (earlier exploration, kept in the repository): the JGCF model, unsigned graphs, week-based recency, the
  setting "S2" (students with ≤ 200 answers added as training-only data), and the PCA-based question initialisation. Section 9.3 lists
  them for completeness only; do not put them on slides unless the authors ask.
* **One of the four slides must be about the hyperbolic approach** (HiTER, section 6).

### 0.2 The advisor's guidance (must be followed)

> "The slides need to be less mathematical and more visual, so that they can be understood by a novice."

What this means in practice:

* **Pictures before formulas.** Every idea on a slide should have a diagram, icon sequence or chart. Text is for labels and one-line
  take-aways.
* **At most one or two small formulas on the whole poster**, and only if they are explained in words next to them (for example the
  recency weight `1 / (1 + months ago)`, which is easy to read). All other mathematics stays in this document (and the paper); the
  slides use plain-language descriptions such as "each student's profile is the average of the questions they answered, each question's
  profile is the average of the students who answered it, repeated three times".
* **Plain words instead of jargon.** Use the "say this" column of the glossary (section 12). Examples: "embedding" → "learned profile
  (a list of numbers)"; "bipartite graph" → "network of students and questions"; "message passing" → "students and questions exchange
  information along their links"; "curvature" → "how strongly the space bends"; "per-student accuracy" → "on average, the share of each
  student's future answers we predict correctly".
* **Numbers as percentages with 1 decimal** on slides (70.1 %, +1.0 point vs IRT); keep 4 decimals only in tables meant for experts (if
  any). Differences in **percentage points ("points")**.
* **One message per slide**, written as a headline sentence (examples in section 10).

### 0.3 What MUST be on the poster

1. The task in one sentence, with a picture: "Given a student's past answers, predict whether they will answer a new question correctly."
2. Why it matters (one line or icons): personalised practice, adaptive testing, early warning for teachers.
3. The data: Eedi diagnostic maths questions; the three datasets with student / question / answer counts; the time-ordered split (a
   timeline picture: past answers → train, then validation, then test).
4. The idea of the method: a **network of students and questions** in which a correct answer is a "+" link and a wrong answer a "−"
   link; profiles are refined by exchanging information along links (LightGCN); the prediction compares a student's profile with a
   question's profile.
5. The three add-ons and what they mean: **recency** (recent answers count more), **question links** (questions on the same curriculum
   topic, or with similar text, are linked), **question text** (questions start from a text representation instead of a random one).
6. The hyperbolic slide: why curved space is attractive for hierarchies, what changes in the model (the same network model on a curved
   surface whose bend is learned), and the finding (the model chooses an almost flat space, and its accuracy equals the flat model's).
7. The headline result on "> 200 answers": graph models beat the standard IRT model by about **1 point** of accuracy
   (70.1 % vs 69.1 %, 95 % CI of the gain [0.8, 1.2] points), and recency weighting is the add-on that helps most.
8. The cross-dataset result: with the same configuration, the gain over IRT holds on "All" (+0.3 to +0.5 points) but **disappears on
   "filtered"** (students with 50 to 250 answers: no model beats IRT).
9. Honest caveats in small print: one random seed; differences between model variants are small (tenths of a point); statistical tests
   are paired per student.

### 0.4 What can be shortened, merged or skipped

* The full results tables (section 8) are for reference: on slides use **charts** (section 11) or **one small table** at most.
* Validation accuracy, train-only test accuracy, pooled accuracy and AUC: skip on slides (mention "AUC shows the same picture" at most).
  The main metric is the refit test per-student accuracy.
* Hyperparameter grid, epochs, learning rates, L2: one footnote line at most ("hyperparameters chosen on validation data only").
* The two question-graph rules "leaf" and "jaccard" can be merged on slides into "curriculum links"; "text" and "text ∩ jaccard" into
  "text-similarity links".
* Edge-month recency (recency applied to the network links instead of the training loss) can be dropped from charts if space is tight:
  say "applying recency to the loss works best".
* The full Lorentz-model mathematics of section 6.3 must **not** go on the slides.
* Statistical details (bootstrap, Wilcoxon): one footnote line.
* Divergence of HiTER at the larger learning rate: optional footnote.

### 0.5 Things to avoid (would be wrong or misleading)

* Do **not** claim the hyperbolic model is better. Across the 21 HiTER-vs-LightGCN comparisons (15 on "> 200", 6 on the given split),
  20 differences are not statistically significant, and one is +0.15 points (finding F5 in section 8.3; chart data in 11.4). The correct message is "same accuracy;
  the learned curvature goes to almost zero (almost flat space)".
* Do **not** claim question text helps. Starting the questions from their text is **worse** than starting them at random on "> 200"
  (−0.2 to −0.5 points, all significant).
* Do **not** claim the graph models beat IRT on "filtered": they do not.
* Do **not** mix the datasets in one ranking: "> 200 answers" uses a chronological split we made; "All" and "filtered" use the split
  given with the files (not chronological for some students), and their numbers are not directly comparable.
* Do **not** present results from more than one seed: there is one seed (0).
* Do **not** present the validation-best row as if it had been chosen on the test data: selection is always on validation data.
* Do **not** show any "threshold 50" number, or any WWW/WSDM content.

### 0.6 Facts the authors still have to confirm or decide (do not invent)

1. **Author names, affiliations, logos, poster title, acknowledgements, funding:** not in the repository.
2. **Whether to name the hyperbolic model "HiTER" and cite its paper:** HiTER is the authors' hyperbolic encoder, which may be under
   double-blind review; the citation and the name on the poster are the authors' decision. The underlying geometry is that of LKGR
   (Chen et al., WSDM 2022) and HRCF (Yang et al., The Web Conference 2022), which can be cited.
3. **Where the given split ("All", "filtered") comes from and why "filtered" keeps the students with 50 to 250 answers:** the files
   came with their own split; the repository only shows *what* they contain (section 3.4), not *who* made the split or why.
4. **How the question texts were produced:** `data/Eddi_text_extracted_questions.csv` (column `complete_question`: the question, its
   four answer options and a verbal description of any diagram) was provided as a file; how it was extracted (e.g. from the question
   images) is not recorded in the repository.
5. **Why the given-split experiments use projection initialisation with the text ∩ jaccard question graph:** this configuration was
   fixed in advance by the authors (it was not tuned on those datasets); the reason should be stated by the authors if asked.
6. Dataset licence wording on the poster (the NeurIPS 2020 Education Challenge data are released under CC BY-NC-ND 4.0 according
   to the challenge page; data rows must not be shown or redistributed on the poster anyway).

---

## 1. Summary (the story in one paragraph)

Online maths platforms such as Eedi ask students multiple-choice "diagnostic" questions. Knowing in advance whether a student will
answer a question correctly lets a platform pick practice at the right level and warn teachers early. We predict right/wrong for each
future answer of each student from their past answers. We model the data as a **network of students and questions** where each answer
is a link, **positive if the answer was correct and negative if it was wrong**, and train **LightGCN**, a simple graph neural network
that refines a learned profile of every student and question by repeatedly averaging over its neighbours. We add three optional
ingredients: **recency weighting** (recent answers count more), **question–question links** (same curriculum topic or similar text) and
**text-based question initialisation** (a sentence-embedding of the question text). We also run the same model in **hyperbolic space**
(HiTER: LightGCN in the Lorentz model with a learned curvature), motivated by the tree-like curriculum. On the students with more than
200 answers (2,854 students, 1.15 million answers, chronological split), the best graph models predict **70.1–70.2 %** of a student's future
answers correctly on average versus **69.1 %** for item response theory (IRT), a gain of about **1 point** (paired 95 % CI
[0.8, 1.2] points for the main configuration, p = 3 × 10⁻¹⁹). Recency weighting of the training loss is the most useful add-on
(+0.3 points); question links add little; text initialisation hurts (−0.3 points). The hyperbolic model learns a curvature close to
zero (almost flat space) and matches LightGCN (differences between −0.18 and +0.15 points; 20 of 21 not significant). On the
dataset split provided with the files, the gain over IRT holds for all students ("All": +0.3 to +0.5 points, significant) but not for
students with only 50–250 answers ("filtered": no model beats IRT).

**Take-home messages (candidates for the poster's "Conclusions" box):**

1. A signed student–question network + LightGCN beats the classic IRT ability/difficulty model by ~1 point for students with long
   histories.
2. "Recent answers matter more": weighting the training answers by recency is the single most helpful add-on.
3. Curved (hyperbolic) space does not help here: given the choice, the model flattens its space and performs like the flat model.
4. Question text as a starting point hurts when every question has many answers; curriculum links help a little at most.
5. With short histories (50–250 answers per student) the graph models lose their advantage over IRT.

---

## 2. Problem and motivation

### 2.1 The task

* **Input:** the past answers of students to multiple-choice maths questions: who answered which question, when, and whether the
  answer was correct.
* **Output:** for each future answer (a student–question pair in that student's future), a prediction **correct / wrong** (and a score:
  the logit of the probability of a correct answer).
* This is called *student performance prediction* or *knowledge tracing* in the education literature; here it is treated as **link
  sign prediction** in a student–question network.
* Every evaluated student has a past (training answers) and a future (test answers): it is a "warm-start" problem (no new students
  at test time; the questions are shared by many students).

### 2.2 Why it matters (motivation for the poster)

* **Personalised practice:** choose questions that are neither too easy nor too hard for each student.
* **Adaptive testing:** ask fewer questions to estimate a student's level.
* **Teacher support:** flag students likely to struggle on an upcoming topic, before they do.
* **Diagnostic questions:** on Eedi each wrong option reveals a specific misconception, so knowing who will answer wrongly is useful
  for targeted feedback.
* **Why a graph:** students who answer the same questions in the same way are similar; questions answered correctly by the same
  students are similar; the network captures this "collaborative" signal (as recommender systems do for users and products) and adds
  structure that the standard IRT model cannot use (similar questions, the order of answers in time).
* **Why hyperbolic:** a curriculum is a tree (Maths → topic → sub-topic → skill); trees fit naturally in hyperbolic space, where the
  room available grows exponentially with the distance from the centre, like the number of nodes in a tree. Hyperbolic graph models
  have helped recommender systems with hierarchical data; we test whether they help here.

### 2.3 Main metric (and why)

**Per-student accuracy** = the average over students of the share of each student's test answers predicted correctly (a prediction is
"correct" when the predicted probability is ≥ 0.5 and the student answered correctly, or < 0.5 and the student answered wrongly).
Every student counts equally, however many answers they have. In words for the poster: *"on average, we predict X % of each student's
future answers correctly."* Also reported: pooled accuracy (all test answers together) and AUC (threshold-free ranking quality). Formulas
in section 7.4.

---

## 3. Data

### 3.1 Source

* **Eedi** (eedi.com), an online platform of crowd-sourced *diagnostic questions* in mathematics for students roughly 7 to 18 years old.
  Each question is multiple-choice with 4 options, exactly one correct; each wrong option corresponds to a known misconception.
* Our file `Eedi_model_df_T34.ft` ("T34") contains exactly the answer records of **Tasks 3 and 4 of the NeurIPS 2020 Education
  Challenge** (Wang et al., 2020, "Diagnostic Questions: The NeurIPS 2020 Education Challenge", arXiv:2007.12061): **948 questions,
  4,918 students, 1,382,727 answers** (counts verified on our file and equal to the challenge's published counts). Answers from
  **6 September 2019 to 1 May 2020**; **53.7 %** of all answers are correct.
* Per answer: student id, question id, correct (0/1), date and time (minute resolution), and the question's **curriculum path**
  (SubjectId: a list of subject ids from the root to the finest level; an illustrative reading would be Maths → Number → Fractions →
  Adding fractions — the file holds ids only, so do not present these names as real data).
* **Question text** (separate file, 948 rows): the question, its four options and a description in words of any diagram
  (column `complete_question`). Used for the text-based question links and the text-based initialisation.
* The data must not be redistributed: show **no raw data rows or question texts** on the poster (a made-up illustrative example is fine).

### 3.2 Curriculum tree (question metadata)

On the 919 questions of the "> 200 answers" dataset: paths have 4 levels (905 questions), 5 levels (12) or 6 levels (2). Distinct
subjects per level: 1 (root, "Maths"), 3, 33, 56, 5, 1. There are **53 finest-level topics ("leaf" subjects)**, with a median of 15
questions each (largest: 58). Visual idea: a small tree icon Maths → 3 areas → 33 → 56 topics.

### 3.3 Dataset 1: "> 200 answers" (our chronological split) — internal name S1, threshold 200

* **Who:** the **2,854 students with more than 200 answers** (58 % of the 4,918 students), and only their answers.
* **Size:** **919 questions**, **1,148,960 answers** (83 % of all answers).
* **Answers per student:** min 201, quartiles 271 / 367 / 533, max 827.
* **Answers per question:** min 1, quartiles 460 / 1,521 / 1,941.5, max 2,326 (median about 1,500 answers per question).
* **Split (per student, by time):** each student's answers are ordered by time and cut at **80 % / 90 %**: the first 80 % are training,
  the next 10 % validation, the last 10 % test. Answers given in the same minute form a group that is never cut (the cut points are the
  group boundaries closest to 80 % and 90 %). So for every student, every training answer is earlier than every validation answer,
  which is earlier than every test answer: **we always predict the future from the past.**
  * train **919,001** answers (54.7 % correct), validation **114,946** (49.6 % correct), test **115,013** (48.0 % correct).
  * test answers per student: min 2, quartiles 27 / 37 / 53, max 92.
  * Note: later answers are harder (correct share falls from 54.7 % to 48.0 %), so "always predict correct" scores only 48.7 %.
* All 2,854 students are evaluated (each has test answers).
* Visual idea: one student's timeline as a row of green/red dots (correct/wrong), split into "past (train 80 %)", "validation 10 %",
  "future (test 10 %)".

### 3.4 Datasets 2 and 3: "All" and "filtered" (split given with the files)

Two further files came with **their own split** (a column train / val / test per answer), used **exactly as given**:

| | **All** | **filtered** |
|---|---|---|
| File | `Eedi_T34_All.ft` | `Eedi_T34_filtered.ft` |
| Students (all evaluated) | **4,918** | **2,575** |
| Questions | 948 | 948 |
| Answers | **1,382,727** (exactly the T34 answers) | **349,196** |
| Train / validation / test answers | 1,102,851 / 126,034 / 153,842 (79.8 / 9.1 / 11.1 %) | 267,483 / 33,019 / 48,694 (76.6 / 9.5 / 13.9 %) |
| Correct share train / val / test | 54.9 / 49.2 / 49.0 % | 55.9 / 51.2 / 52.6 % |
| Answers per student (min / quartiles / max) | 50 / 124 / 239 / 411.75 / 827 | 50 / 79.5 / 129 / 186 / 250 |
| Test answers per student (min / quartiles / max) | 1 / 17 / 29 / 42 / 169 | 1 / 13 / 17 / 25.5 / 115 |
| Answers per question (min / quartiles / max) | 4 / 320.75 / 1,684 / 2,345.5 / 2,966 | 2 / 84.75 / 327 / 588 / 1,075 |
| Students without validation answers | 493 | 493 |
| Quizzes / quiz attempts (student × quiz) | 120 / 101,034 | 117 / 26,480 |
| Answer dates | 2019-09-06 to 2020-05-01 | 2019-09-06 to 2020-04-29 |

What we established about these files (all checked in code):

* **"All" contains exactly the same answers as T34** (same answer ids, same labels).
* **"filtered" is exactly the students of "All" with at most 250 answers** (every student has at least 50), with the same answers and the
  same split labels. "Filtered" therefore means "students with 50 to 250 answers" — the students with *short* histories. (Why this
  range was chosen is for the authors to state, section 0.6.)
* **The split assigns whole quiz attempts:** all answers of one student in one quiz are in the same part (0 of 101,034 attempts are
  split). The same quiz can be training for one student and test for another.
* **The split is not strictly chronological:** 389 of the 4,918 students ("All"; 142 of 2,575 in "filtered") have a test answer earlier
  than their last training answer. Hence the recency weights are clipped (an answer later than the reference time gets weight 1,
  section 5.4).
* 493 students have no validation answers (in both files); for model selection they simply do not contribute to validation; their
  recency reference time is their first test answer.

Poster wording suggestion: "> 200 answers: students with long histories, predict the last 10 % of each history"; "All: every student,
provided split"; "filtered: students with 50–250 answers (short histories), provided split".

### 3.5 Question–question links per dataset (for the methods that use them)

| Rule | "> 200 answers" (919 questions) | given split (948 questions) |
|---|---|---|
| leaf (same finest topic) | 13,124 pairs (3.1 % of all pairs) | not used |
| jaccard (same tag set, see 5.3) | 11,317 pairs (2.7 %) | 11,670 pairs |
| text (top 1 % text similarity) | 4,219 pairs (1.0 %); cosine threshold 0.691; 47 questions without a link; median degree 5, max 61 | 4,489 pairs; threshold 0.689 |
| text ∩ jaccard (both) | 1,584 pairs (0.38 %); 83 questions without a link; median degree 3, max 16 | 1,642 pairs (0.37 %); 80 questions without a link; median degree 3, max 16 |

---

## 4. Method overview (for the "method" slide)

Pipeline in five pictures (suggested left-to-right strip):

1. **Answers → network.** Students on one side, questions on the other; every past answer is a link: **green "+" if correct, red "−"
   if wrong** (use a colour-blind-safe pair, e.g. blue/orange, plus the +/− symbol).
2. **Optional: question–question links** (dashed lines between questions): same curriculum topic, or similar text.
3. **Starting profiles.** Every student and every question gets a learned list of 64 numbers (its "profile"). Questions can instead
   start from their text (a sentence-embedding of the question, turned into 64 numbers by a learned map).
4. **Exchange information along links (3 rounds).** Each node's new profile is the weighted average of its neighbours' profiles; a
   wrong answer passes the profile with a minus sign. After 3 rounds a student's profile reflects the questions they got right and
   wrong, the other students who answered those questions, and so on. The final profile is the average over the rounds.
5. **Predict.** The score of (student, question) = how well the two profiles agree (dot product); score → probability of a correct
   answer (sigmoid). Predict "correct" if the probability is ≥ 50 %.

Training: the model learns the starting profiles so that the predictions match the training answers; **recent answers can be given
more weight** (recency). Models compared:

| Model | Space | Notes |
|---|---|---|
| **LightGCN** | flat (Euclidean) | the graph neural network above |
| **HiTER** | hyperbolic (curved), curvature learned | the same exchange of information, done on a curved surface (section 6) |
| IRT (baseline) | — | classic "ability minus difficulty" model: one number per student, one per question |
| student rate, question rate, always correct (baselines) | — | trivial reference points |

---

## 5. Method in full (for the paper / expert readers; not for slides)

Notation: students u ∈ U (|U| = n_u), questions q ∈ Q (|Q| = n_q), answers (u, q, y, t) with y ∈ {0, 1} (1 = correct) and time t.
Hidden size d = 64.

### 5.1 The signed student–question graph

* Nodes: all students and questions of the dataset (one index, students then questions).
* Answer edges: every answer used as an edge of the current graph gives two messages, u → q and q → u, with **sign s = +1 if correct,
  s = −1 if wrong** ("signed" design), and weight a (a = 1, or the recency weight in the "edge" recency variant).
* Question–question edges (optional): both directions, a = 1, s = +1.
* Normalisation (LightGCN's symmetric normalisation, "sym_joint"): the weight of the message j → v is

  w_vj = s_vj · a_vj / √(d_v · d_j),  with d_v = Σ of a over all messages into v (all relations).

  **Degrees ignore the sign**, so the signed graph has the normalisation of the unsigned one; signed and unsigned differ only in the
  sign of the wrong-answer messages.
* Propagation matrix Â (n × n, n = n_u + n_q) with entries w_vj.

### 5.2 LightGCN (flat)

* Initial profiles E⁽⁰⁾ ∈ ℝ^{n×d}: a free table, entries drawn from N(0, 0.1²) (ID initialisation, "random init").
* K propagation layers without weights or non-linearities: **E⁽ᵏ⁺¹⁾ = Â E⁽ᵏ⁾**, k = 0 … K−1.
* Output: the mean over layers, **z = (1 / (K+1)) Σ_{k=0}^{K} E⁽ᵏ⁾**.
* Score (logit) of a pair: **ℓ_uq = z_u · z_q**; probability p_uq = σ(ℓ_uq) = 1 / (1 + e^{−ℓ_uq}); prediction "correct" iff ℓ_uq ≥ 0.
* K ∈ {1, 2, 3} is a hyperparameter (chosen on validation).
* Parameters: (n_u + n_q) · 64 (241,472 on "> 200 answers").

### 5.3 Question–question graphs (static question metadata)

* **none:** no question–question edges.
* **leaf:** link two questions if they have the same finest-level curriculum subject (the last element of the path).
* **jaccard:** each question's tag set = its curriculum path without its first two levels (the root, constant, and the 3-valued broad
  area; for 934 of the 948 questions these are the two finest levels). Link pairs sharing ≥ 1 tag whose Jaccard similarity
  |A ∩ B| / |A ∪ B| is at least the value that keeps about 1 % of all pairs (all tag-sharing pairs if fewer share a tag). On these data
  the threshold is **1.0**, i.e. the rule links questions with **identical tag sets**.
* **text:** SBERT embedding x_q of each question's text (section 5.5); link pairs whose cosine similarity x_i · x_j is in the **top 1 %**
  of all question pairs (threshold = the 99th percentile of all pairs' cosines; 0.691 on "> 200 answers", 0.689 on the given split).
* **text ∩ jaccard:** pairs in both the text graph and the jaccard graph.
* Poster wording: "curriculum links" (leaf, jaccard), "text-similarity links" (text), "text + curriculum links" (text ∩ jaccard).

### 5.4 Recency weighting (temporal weights)

* Weight of a training answer a of student u: **w_a = 1 / (1 + Δ)**, Δ = number of calendar months between the answer and the
  student's reference time: Δ = 12 (y_ref − y_a) + (m_ref − m_a) (year, month). An answer in the same month has weight 1, one month
  earlier 1/2, two months 1/3, …
* **Reference time:** the student's first validation answer when the model is trained on the training answers and scores validation;
  the student's first test answer for the test graph and in the refit (trained on train + validation). That is, "how long before the
  moment of prediction was this answer given".
* Given split: Δ is clipped at 0 (an answer later than the reference time — possible because that split is not chronological — gets
  weight 1); a student without validation answers uses their first test answer as the reference.
* Two ways to use the weights:
  * **loss (month):** each training answer's loss term is multiplied by w_a (recent answers matter more for learning);
  * **edge (month):** the answer edges' weights in the graph are a = w_a (old answers pass less information).
  * **none:** all weights 1.
* On "> 200 answers" (refit stage): 14.8 % of the training answers have weight 1; mean weight 0.414; the oldest answers are Δ = 7
  months old (weight 1/8).
* Poster visual: a timeline with dots fading from dark (this month, weight 1) to light (7 months ago, weight 1/8).

### 5.5 Question initialisation from text ("projection")

* Text of question q: its `complete_question` string (question + four options + verbal description of any diagram).
* Sentence embedding x_q ∈ ℝ^384: Sentence-BERT model **all-MiniLM-L6-v2** (Reimers & Gurevych, 2019), unit length, computed once and
  fixed (never fine-tuned).
* **Projection init:** the initial question profiles are a learned linear map of the fixed text embeddings:
  **E⁽⁰⁾_q = W x_q**, W ∈ ℝ^{64×384} learned (no bias; PyTorch's default initialisation). Student profiles stay a free table.
  The question profiles are therefore *constrained* to be a linear function of their text.
* Parameters: n_u · 64 + 384 · 64 (207,232 on "> 200 answers": fewer than the ID model, since questions have no free table).
* "random" (ID) init = free question table, as in 5.2.

### 5.6 Training

* Loss over the training answers scored in an epoch (set S):
  **𝓛 = (1/|S|) Σ_{(u,q)∈S} w_a · BCE(σ(ℓ_uq), y_uq) + λ · (Σ_{(u,q)∈S} (‖E⁽⁰⁾_u‖² + ‖E⁽⁰⁾_q‖²)) / |S|**,
  with BCE(p, y) = −[y log p + (1 − y) log(1 − p)], w_a = recency weight (loss variant) or 1, λ = L2 strength. The L2 term penalises the
  layer-0 profiles of the scored pairs.
* **Message-passing hold-out (no label leakage):** in every epoch a fresh random half of the training answers is *scored* and *hidden
  from the graph*; the graph of that epoch consists of the other half (plus question–question edges). A scored answer's own edge (whose
  sign is its label) is therefore never visible when it is scored — exactly as for validation and test answers, whose edges are never
  in the graph.
* Optimiser: Adam, full batch (all scored answers in one step per epoch), up to 3,000 epochs; validation every 10 epochs on the graph of
  all training answers.
* Determinism: `torch.use_deterministic_algorithms`; one seed (0) for everything.
* Hardware: one NVIDIA GH200 GPU per run (CSCS Alps/Clariden). A 3,000-epoch run (K = 3, lr 10⁻³) takes about 4 minutes for LightGCN
  and about 15 minutes for HiTER (median; HiTER runs in float64).

### 5.7 Model selection, refit and test (protocol)

1. **Grid** (12 points): K ∈ {1, 2, 3} × learning rate ∈ {10⁻³, 10⁻²} × L2 λ ∈ {10⁻⁴, 10⁻⁵}; each point trained 3,000 epochs on the
   training answers; validation per-student accuracy every 10 epochs.
2. **Selection on validation only:** the grid point and the epoch with the highest validation per-student accuracy (first maximum).
3. **Refit (main result):** retrain from scratch with the selected hyperparameters on **train + validation** answers for
   best_epoch + 1 epochs, then score the test answers **once** on the graph of all train + validation answers.
4. Also recorded: the "train-only" test accuracy (the selected train-only model scoring the test answers on the train + validation graph).
5. Test answers are never in any graph or loss of their stage (asserted in code, `data.check_stage`).

Run counts: "> 200 answers": 30 variants (2 models × [3 random-init graphs + 2 projection-init graphs] × 3 recency modes) × (12 grid
points + 1 refit) = 390 runs. Given split: 2 datasets × 2 models × 3 recency modes × 13 = 156 runs.

### 5.8 Baselines

* **always correct:** predict "correct" for every answer.
* **student rate:** predict correct iff the student's share of correct training answers is ≥ 0.5.
* **question rate:** predict correct iff the question's share of correct training answers is ≥ 0.5.
* **IRT** (item response theory, 1PL / Rasch-type): logistic regression on one-hot student + one-hot question features with an
  intercept, i.e. **logit p_uq = θ_u − b_q + c** (student ability θ_u, question difficulty b_q). L2-regularised; the inverse strength C ∈
  {0.01, 0.1, 1, 10, 100} chosen on validation per-student accuracy, then refit on train + validation. Chosen C: 100 on "> 200 answers",
  1 on "All", 100 on "filtered". IRT is the standard model in educational measurement and the main baseline. 3,774 parameters on
  "> 200 answers".

---

## 6. The hyperbolic approach: HiTER (one full slide)

### 6.1 Intuition (what to put on the slide)

* **Why curved space?** A curriculum is a tree: Maths → 3 areas → 33 → 56 topics → questions. In ordinary flat space, a tree's
  branches get crowded as it grows: the number of nodes grows exponentially with depth, but the room available grows only polynomially.
  In **hyperbolic space** the room grows exponentially with the distance from the centre, so trees fit without crowding (picture: the
  Poincaré disk, with a tree whose branches get smaller towards the rim but all stay well separated — in the spirit of M. C. Escher's
  "Circle Limit" prints; draw an original picture, do not reproduce the artwork).
* **What changes in the model?** Nothing in the idea: the same network, the same exchange of information along links, the same score.
  Only the space where the profiles live is curved. The model **learns how strongly the space bends** (the curvature): a curvature of 0
  is flat space, where HiTER is exactly LightGCN.
* **How to average on a curved surface** (picture): to combine neighbours, flatten the surface locally around the node (the tangent
  plane, like a flat map of a small part of the globe), average the neighbours there, and fold the result back onto the surface.
* **What we found:**
  1. Starting from curvature 1, the learned curvature **falls to the smallest allowed value (≈ 0.01)** in 20 of the 21 final (refit)
     models (the exception ends at 0.25): **the model chooses an almost flat space.**
  2. **Accuracy is the same as LightGCN's**: differences between −0.18 and +0.15 points; 20 of 21 comparisons not significant.
  3. HiTER is less stable (all runs at the larger learning rate 10⁻² blow up) and slower (about 15 vs 4 minutes per run).
* **Take-away for the slide:** "Given the choice, the model prefers (almost) flat space: for predicting right/wrong answers, the
  curriculum hierarchy does not need hyperbolic geometry."
* Visual suggestions: (a) Poincaré disk with a small tree vs a flat plane with the same tree crowded; (b) the tangent-plane
  averaging picture; (c) a "curvature dial" going from 1 (strongly curved, start) to ≈ 0.01 (almost flat, learned); (d) the paired
  HiTER − LightGCN differences with CIs around 0 (chart data in section 11.4).

### 6.2 Implementation summary

* HiTER = LightGCN's propagation carried out in the **Lorentz (hyperboloid) model** of hyperbolic space, with the aggregation of LKGR
  (Chen et al., WSDM 2022; the same Lorentz operations as HRCF, Yang et al., The Web Conference 2022) and a **trainable curvature**.
* Same graph (signed edges, same normalised weights w_vj), same question graphs, recency modes, loss, hold-out, grid and protocol as
  LightGCN.
* Differences: float64 arithmetic; initialisation; the curvature parameter; the output is mapped back to the flat tangent space at the
  origin before the dot product.

### 6.3 Full mathematics (not for slides)

* **Lorentz model.** Minkowski inner product ⟨x, y⟩_L = −x₀y₀ + Σ_{i=1}^{d} x_i y_i on ℝ^{d+1}. Hyperboloid of curvature −1/K:
  ℍ^d_K = { x ∈ ℝ^{d+1} : ⟨x, x⟩_L = −K, x₀ > 0 }. We write **c = 1/K** (the code's curvature parameter; c → 0 is flat space).
  Origin o = (√K, 0, …, 0). A tangent vector at the origin has time coordinate 0, so a d-vector v is used as (0, v).
* **Distance:** d(x, y) = √K · arcosh(−⟨x, y⟩_L / K).
* **Exponential map** (tangent vector u at x → point on the hyperboloid):
  exp_x(u) = cosh(‖u‖_L / √K) · x + √K · sinh(‖u‖_L / √K) · u / ‖u‖_L,  ‖u‖_L = √⟨u, u⟩_L.
* **Logarithmic map** (point y → tangent vector at x pointing to y, of length d(x, y)):
  log_x(y) = d(x, y) · (y + c⟨x, y⟩_L x) / ‖y + c⟨x, y⟩_L x‖_L.
* **Layer 0:** x_v⁽⁰⁾ = exp_o((0, E⁽⁰⁾_v)), with E⁽⁰⁾ the free table (or [students; W x_q] for projection init).
* **Aggregation (LKGR "general point aggregation" with anchor):** for every node v with neighbours j and normalised weights w_vj
  (section 5.1, signs included),
  **x_v⁽ᵏ⁺¹⁾ = exp_{x_v⁽ᵏ⁾}( Σ_j w_vj · log_{x_v⁽ᵏ⁾}(x_j⁽ᵏ⁾) + (1 − Σ_j w_vj) · log_{x_v⁽ᵏ⁾}(o) )**.
  The neighbours are moved to the tangent space at x_v, averaged with the weights, the remaining weight mass pulls towards the origin,
  and the result is mapped back to the hyperboloid.
* **Output (layer mean in the tangent space at the origin):** z_v = exp_o( (1/(K+1)) Σ_{k=0}^{K} log_o(x_v⁽ᵏ⁾) ); the model returns
  log_o(z_v), and the **score is ℓ_uq = log_o(z_u) · log_o(z_q)** (Euclidean dot product of the tangent vectors at the origin).
* **Curvature:** c is a trainable scalar, initialised at 1.0, clamped to c ≥ 0.01 after each backward pass and before the optimiser
  step (as in LKGR); the recorded value after the last optimiser step can therefore be slightly below 0.01 (≈ 0.008).
* **Flat limit:** as c → 0 (K → ∞), exp and log maps become vector addition / subtraction, the aggregation becomes Σ_j w_vj E_j (the
  anchor term vanishes at the origin), and HiTER becomes LightGCN.
* **Initialisation:** Xavier-uniform with ReLU gain on an (n, d + 1) table per node type (students, questions), first (time) column
  dropped (entry RMS ≈ 0.064 for 919 questions and d = 64). Projection init: question rows W x_q as for LightGCN, in float64.
* **Numerical safeguards** (as in the official LKGR/HRCF code): cosh/sinh arguments clamped to [−15, 15], arcosh in float64, ε = 10⁻¹⁵
  in float64, squared distances clamped at 50, norms clamped to [10⁻¹⁵, 10⁶].
* **Loss, L2, hold-out, grid, protocol:** identical to LightGCN (L2 on the layer-0 tangent vectors E⁽⁰⁾ of the scored pairs).
* Parameters: LightGCN's + 1 (the curvature): 241,473 (random init) / 207,233 (projection init) on "> 200 answers".

### 6.4 HiTER facts and numbers

* **Learned curvature** (selected train-only model / refit model), "> 200 answers": in 12 of the 15 configurations the selected model's
  c is between 0.0076 and 0.0089, i.e. at the lower bound. Exceptions (selected c): random init + jaccard + loss recency 0.236 (the only
  configuration selected with K = 1; refit 0.247); projection + text + loss 0.064 (refit 0.0078); projection + text ∩ jaccard + loss
  0.039 (refit 0.0082). Refit curvature: 0.0078–0.0090 in 14 of 15 configurations.
* Given split: selected c 0.0086–0.093 ("All") and 0.047–0.049 ("filtered"); refit c 0.0078–0.0089 ("All") and 0.0081–0.0083 ("filtered").
* With c ≈ 0.008, K = 1/c ≈ 125 (radius √K ≈ 11): the space is very weakly curved. (Interpretation, not a measured quantity: the
  learned geometry is close to flat; the identical accuracies are consistent with this.)
* **Stability:** every HiTER run with learning rate 10⁻² stopped with a non-finite loss between epochs 79 and 204 (90 of 90 such runs on
  "> 200 answers"; 36 of 36 on the given split, epochs 85–129); none was selected (all selected HiTER points use lr 10⁻³). No LightGCN
  run diverged.
* **Accuracy vs LightGCN** (paired, same configuration): finding F5 (section 8.3), the tables of section 8.2, chart data 11.4.

---

## 7. Experiments

### 7.1 Configurations

* **"> 200 answers"** (30 configurations): model ∈ {LightGCN, HiTER} × question side ∈ {random init with question graph none / leaf /
  jaccard; projection (text) init with question graph text / text ∩ jaccard} × recency ∈ {none, loss (month), edge (month)}. All with
  signed edges.
* **Given split ("All", "filtered")** (6 configurations each): model ∈ {LightGCN, HiTER} × recency ∈ {none, loss, edge}, all with
  **projection init and the text ∩ jaccard question graph** (fixed in advance; section 0.6), signed edges.
* Baselines on every dataset: always correct, student rate, question rate, IRT.

### 7.2 Questions the experiments answer

1. Do graph models beat IRT? (vs IRT columns)
2. Does recency weighting help, and how (loss vs edge)? (vs recency none)
3. Do question–question links help? (graph vs no graph)
4. Does question text help as initialisation? (projection vs random)
5. Does hyperbolic geometry help? (HiTER vs LightGCN)
6. Do the conclusions transfer to all students and to students with short histories? (given split)

### 7.3 Statistical comparison (paired, per student)

For two methods A and B on the same test answers: for each student u, the difference δ_u = acc_u(A) − acc_u(B) of their per-student
accuracies.

* **Mean difference** δ̄ = (1/|U|) Σ_u δ_u (= difference of per-student accuracies).
* **95 % bootstrap CI:** 10,000 resamples of the students with replacement (seed 0), 2.5 % and 97.5 % quantiles of the resampled means.
* **Wilcoxon signed-rank test** on the non-zero δ_u (two-sided p-value).
* Counts of students for whom A is better / worse / tied.
* (The CIs of the comparisons first computed in `diag/text_results.json`, `diag/hiter_results.json` and `diag/paired_final.json` used
  one random stream for all their comparisons; this document uses a fresh seed-0 stream per comparison, as `diag/threshold_results.py`
  and `diag/hiter_text_results.py` do. The mean differences, p-values and counts are identical; the CI bounds differ by at most
  0.00011.)

### 7.4 Metrics (formulas)

* Prediction ŷ_uq = 1[ℓ_uq ≥ 0] (probability ≥ 0.5). Test answers of student u: T_u.
* **Per-student accuracy (main):** acc_student = (1/|U|) Σ_u (1/|T_u|) Σ_{q∈T_u} 1[ŷ_uq = y_uq].
* **Pooled accuracy:** share of all test answers predicted correctly.
* **AUC:** ROC AUC of the scores over all test answers (Mann–Whitney U, ties count one half).

---

## 8. Results (all numbers that may appear on the poster)

Reading guide: **"Refit test (per student)" is the main number.** "Val" = validation per-student accuracy of the selected point (what
selection used); "(best)" marks the highest validation in the table, i.e. the configuration one would pick by validation. Differences
are in accuracy units (0.0099 = 0.99 points). "Δ LightGCN" = HiTER minus the LightGCN row with the same configuration.

### 8.1 Baselines (refit test)

| Dataset | always correct | student rate | question rate | IRT (per student / pooled / AUC) | IRT C |
|---|---|---|---|---|---|
| > 200 answers | 0.4874 | 0.6241 | 0.6187 | **0.6910** / 0.6900 / 0.7418 | 100 |
| All | 0.5107 | 0.6244 | 0.6246 | **0.6883** / 0.6889 / 0.7441 | 1 |
| filtered | 0.5327 | 0.6224 | 0.6233 | **0.6828** / 0.6850 / 0.7473 | 100 |

(IRT validation per-student accuracy on "> 200 answers": 0.6952.)

### 8.2 Full tables (printed by `diag/poster_brief_numbers.py`)

#### LightGCN, threshold 200 (the 15-row table of report/eedi_results_tables.tex)

| Question init | Question graph | Recency | K | lr | L2 | Best epoch | Val | Train-only test | Refit epochs | **Refit test (per student)** | Refit pooled | Refit AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | none | none | 3 | 1e-3 | 1e-4 | 1840 | 0.7052 | 0.6925 | 1841 | **0.6981** | 0.6977 | 0.7508 |
| random | none | loss (month) | 3 | 1e-3 | 1e-4 | 1440 | 0.7075 | 0.6953 | 1441 | **0.7010** | 0.7009 | 0.7541 |
| random | none | edge (month) | 2 | 1e-3 | 1e-4 | 1130 | 0.7050 | 0.6943 | 1131 | **0.6990** | 0.6983 | 0.7507 |
| random | leaf | none | 3 | 1e-3 | 1e-4 | 1680 | 0.7053 | 0.6941 | 1681 | **0.6998** | 0.6993 | 0.7512 |
| random | leaf | loss (month) | 3 | 1e-3 | 1e-4 | 1400 | 0.7078 | 0.6955 | 1401 | **0.7011** | 0.7011 | 0.7546 |
| random | leaf | edge (month) | 3 | 1e-3 | 1e-4 | 1880 | 0.7056 | 0.6936 | 1881 | **0.6994** | 0.6991 | 0.7518 |
| random | jaccard | none | 3 | 1e-3 | 1e-4 | 1820 | 0.7054 | 0.6931 | 1821 | **0.6988** | 0.6986 | 0.7511 |
| random | jaccard | loss (month) | 3 | 1e-3 | 1e-5 | 1400 | 0.7080 (best) | 0.6954 | 1401 | **0.7010** | 0.7011 | 0.7542 |
| random | jaccard | edge (month) | 3 | 1e-3 | 1e-4 | 1860 | 0.7057 | 0.6938 | 1861 | **0.6986** | 0.6985 | 0.7517 |
| projection | text | none | 3 | 1e-3 | 1e-4 | 1690 | 0.7012 | 0.6899 | 1691 | **0.6949** | 0.6936 | 0.7434 |
| projection | text | loss (month) | 3 | 1e-3 | 1e-4 | 1680 | 0.7037 | 0.6914 | 1681 | **0.6976** | 0.6969 | 0.7467 |
| projection | text | edge (month) | 3 | 1e-3 | 1e-4 | 1850 | 0.7017 | 0.6910 | 1851 | **0.6957** | 0.6947 | 0.7449 |
| projection | text ∩ jaccard | none | 3 | 1e-3 | 1e-4 | 1740 | 0.7013 | 0.6899 | 1741 | **0.6947** | 0.6935 | 0.7436 |
| projection | text ∩ jaccard | loss (month) | 3 | 1e-3 | 1e-4 | 1570 | 0.7037 | 0.6921 | 1571 | **0.6976** | 0.6971 | 0.7471 |
| projection | text ∩ jaccard | edge (month) | 3 | 1e-2 | 1e-4 | 230 | 0.7019 | 0.6919 | 231 | **0.6956** | 0.6946 | 0.7449 |

#### HiTER, threshold 200 (the 15-row table of report/eedi_results_tables.tex)

| Question init | Question graph | Recency | K | lr | L2 | Best epoch | Val | Train-only test | Refit epochs | **Refit test (per student)** | Refit pooled | Refit AUC | Δ LightGCN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | none | none | 3 | 1e-3 | 1e-4 | 1840 | 0.7046 | 0.6938 | 1841 | **0.6985** | 0.6981 | 0.7512 | +0.0004 |
| random | none | loss (month) | 3 | 1e-3 | 1e-4 | 1860 | 0.7072 | 0.6953 | 1861 | **0.7018** | 0.7017 | 0.7544 | +0.0009 |
| random | none | edge (month) | 2 | 1e-3 | 1e-4 | 1350 | 0.7049 | 0.6947 | 1351 | **0.6987** | 0.6982 | 0.7519 | −0.0002 |
| random | leaf | none | 3 | 1e-3 | 1e-4 | 1870 | 0.7050 | 0.6941 | 1871 | **0.6994** | 0.6989 | 0.7517 | −0.0004 |
| random | leaf | loss (month) | 3 | 1e-3 | 1e-5 | 1690 | 0.7074 (best) | 0.6951 | 1691 | **0.7021** | 0.7020 | 0.7546 | +0.0009 |
| random | leaf | edge (month) | 2 | 1e-3 | 1e-4 | 1180 | 0.7054 | 0.6952 | 1181 | **0.7000** | 0.6994 | 0.7516 | +0.0006 |
| random | jaccard | none | 3 | 1e-3 | 1e-4 | 1860 | 0.7053 | 0.6942 | 1861 | **0.6993** | 0.6989 | 0.7516 | +0.0005 |
| random | jaccard | loss (month) | 1 | 1e-3 | 1e-5 | 530 | 0.7073 | 0.6968 | 531 | **0.7006** | 0.7007 | 0.7541 | −0.0003 |
| random | jaccard | edge (month) | 3 | 1e-3 | 1e-4 | 2140 | 0.7055 | 0.6935 | 2141 | **0.6992** | 0.6990 | 0.7523 | +0.0006 |
| projection | text | none | 3 | 1e-3 | 1e-4 | 2120 | 0.7012 | 0.6904 | 2121 | **0.6955** | 0.6944 | 0.7439 | +0.0006 |
| projection | text | loss (month) | 3 | 1e-3 | 1e-4 | 2790 | 0.7041 | 0.6931 | 2791 | **0.6984** | 0.6978 | 0.7477 | +0.0009 |
| projection | text | edge (month) | 3 | 1e-3 | 1e-4 | 2190 | 0.7022 | 0.6929 | 2191 | **0.6964** | 0.6955 | 0.7455 | +0.0007 |
| projection | text ∩ jaccard | none | 3 | 1e-3 | 1e-4 | 2400 | 0.7012 | 0.6893 | 2401 | **0.6937** | 0.6931 | 0.7437 | −0.0010 |
| projection | text ∩ jaccard | loss (month) | 3 | 1e-3 | 1e-4 | 2360 | 0.7043 | 0.6932 | 2361 | **0.6991** | 0.6985 | 0.7483 | +0.0015 |
| projection | text ∩ jaccard | edge (month) | 3 | 1e-3 | 1e-4 | 2110 | 0.7023 | 0.6926 | 2111 | **0.6964** | 0.6956 | 0.7455 | +0.0008 |

#### Paired per-student comparisons, threshold 200 (refit test; mean difference [95% CI], Wilcoxon p)

| Model | Question init | Question graph | Recency | Refit test | vs IRT | vs recency none (same model, init, graph) | graph − no graph (random init, same recency) | HiTER − LightGCN (same row) | projection − random init, no graph (same recency) |
|---|---|---|---|---|---|---|---|---|---|
| LightGCN | random | none | none | 0.6981 | +0.0070 [+0.0048, +0.0092], p = 3.1e-10 | — | — | — | — |
| LightGCN | random | none | loss (month) | 0.7010 | +0.0099 [+0.0078, +0.0120], p = 3.4e-19 | +0.0029 [+0.0015, +0.0043], p = 8.0e-04 | — | — | — |
| LightGCN | random | none | edge (month) | 0.6990 | +0.0079 [+0.0060, +0.0099], p = 2.3e-14 | +0.0009 [−0.0001, +0.0019], p = 0.12 | — | — | — |
| LightGCN | random | leaf | none | 0.6998 | +0.0087 [+0.0066, +0.0108], p = 7.3e-16 | — | +0.0017 [+0.0007, +0.0027], p = 1.0e-03 | — | — |
| LightGCN | random | leaf | loss (month) | 0.7011 | +0.0101 [+0.0079, +0.0122], p = 8.0e-20 | +0.0014 [+0.0001, +0.0026], p = 0.072 | +0.0001 [−0.0005, +0.0007], p = 0.93 | — | — |
| LightGCN | random | leaf | edge (month) | 0.6994 | +0.0084 [+0.0061, +0.0107], p = 6.4e-13 | −0.0003 [−0.0014, +0.0008], p = 0.86 | +0.0005 [−0.0008, +0.0018], p = 0.47 | — | — |
| LightGCN | random | jaccard | none | 0.6988 | +0.0077 [+0.0056, +0.0099], p = 1.1e-11 | — | +0.0007 [0.0000, +0.0015], p = 0.26 | — | — |
| LightGCN | random | jaccard | loss (month) | 0.7010 | +0.0099 [+0.0078, +0.0121], p = 7.8e-18 | +0.0022 [+0.0008, +0.0036], p = 0.0094 | 0.0000 [−0.0007, +0.0007], p = 0.75 | — | — |
| LightGCN | random | jaccard | edge (month) | 0.6986 | +0.0076 [+0.0053, +0.0099], p = 4.9e-11 | −0.0001 [−0.0010, +0.0007], p = 0.82 | −0.0003 [−0.0016, +0.0010], p = 0.75 | — | — |
| LightGCN | projection | text | none | 0.6949 | +0.0039 [+0.0015, +0.0062], p = 6.7e-04 | — | — | — | −0.0031 [−0.0052, −0.0011], p = 6.0e-04 |
| LightGCN | projection | text | loss (month) | 0.6976 | +0.0065 [+0.0041, +0.0090], p = 5.6e-07 | +0.0026 [+0.0011, +0.0042], p = 8.7e-04 | — | — | −0.0034 [−0.0054, −0.0014], p = 4.3e-04 |
| LightGCN | projection | text | edge (month) | 0.6957 | +0.0047 [+0.0023, +0.0071], p = 8.1e-05 | +0.0008 [−0.0002, +0.0018], p = 0.089 | — | — | −0.0032 [−0.0053, −0.0011], p = 4.9e-04 |
| LightGCN | projection | text ∩ jaccard | none | 0.6947 | +0.0037 [+0.0013, +0.0061], p = 9.4e-04 | — | — | — | −0.0033 [−0.0055, −0.0012], p = 7.5e-04 |
| LightGCN | projection | text ∩ jaccard | loss (month) | 0.6976 | +0.0066 [+0.0041, +0.0091], p = 1.9e-07 | +0.0029 [+0.0014, +0.0044], p = 0.0011 | — | — | −0.0034 [−0.0052, −0.0014], p = 1.9e-04 |
| LightGCN | projection | text ∩ jaccard | edge (month) | 0.6956 | +0.0046 [+0.0022, +0.0069], p = 6.9e-05 | +0.0009 [−0.0001, +0.0019], p = 0.27 | — | — | −0.0034 [−0.0055, −0.0013], p = 6.1e-04 |
| HiTER | random | none | none | 0.6985 | +0.0074 [+0.0055, +0.0094], p = 1.7e-13 | — | — | +0.0004 [−0.0008, +0.0016], p = 0.73 | — |
| HiTER | random | none | loss (month) | 0.7018 | +0.0108 [+0.0086, +0.0130], p = 2.8e-20 | +0.0034 [+0.0020, +0.0047], p = 8.1e-06 | — | +0.0009 [−0.0002, +0.0019], p = 0.13 | — |
| HiTER | random | none | edge (month) | 0.6987 | +0.0077 [+0.0056, +0.0097], p = 5.5e-13 | +0.0002 [−0.0006, +0.0010], p = 0.75 | — | −0.0002 [−0.0014, +0.0009], p = 0.41 | — |
| HiTER | random | leaf | none | 0.6994 | +0.0083 [+0.0062, +0.0104], p = 4.9e-15 | — | +0.0009 [0.0000, +0.0018], p = 0.02 | −0.0004 [−0.0014, +0.0006], p = 0.31 | — |
| HiTER | random | leaf | loss (month) | 0.7021 | +0.0110 [+0.0088, +0.0132], p = 7.3e-21 | +0.0027 [+0.0014, +0.0040], p = 0.0018 | +0.0002 [−0.0006, +0.0010], p = 0.63 | +0.0009 [−0.0001, +0.0019], p = 0.086 | — |
| HiTER | random | leaf | edge (month) | 0.7000 | +0.0090 [+0.0070, +0.0109], p = 2.8e-19 | +0.0006 [−0.0003, +0.0016], p = 0.35 | +0.0013 [+0.0002, +0.0023], p = 0.046 | +0.0006 [−0.0008, +0.0019], p = 0.52 | — |
| HiTER | random | jaccard | none | 0.6993 | +0.0083 [+0.0062, +0.0104], p = 1.3e-15 | — | +0.0008 [+0.0001, +0.0016], p = 0.021 | +0.0005 [−0.0005, +0.0016], p = 0.26 | — |
| HiTER | random | jaccard | loss (month) | 0.7006 | +0.0096 [+0.0076, +0.0116], p = 1.1e-20 | +0.0013 [−0.0001, +0.0028], p = 0.11 | −0.0012 [−0.0024, 0.0000], p = 0.074 | −0.0003 [−0.0014, +0.0007], p = 0.36 | — |
| HiTER | random | jaccard | edge (month) | 0.6992 | +0.0082 [+0.0059, +0.0105], p = 1.6e-11 | −0.0001 [−0.0012, +0.0010], p = 0.88 | +0.0005 [−0.0007, +0.0018], p = 0.57 | +0.0006 [−0.0006, +0.0018], p = 0.38 | — |
| HiTER | projection | text | none | 0.6955 | +0.0044 [+0.0022, +0.0067], p = 4.4e-05 | — | — | +0.0006 [−0.0005, +0.0017], p = 0.19 | −0.0030 [−0.0049, −0.0011], p = 0.0014 |
| HiTER | projection | text | loss (month) | 0.6984 | +0.0074 [+0.0050, +0.0099], p = 3.3e-09 | +0.0030 [+0.0013, +0.0047], p = 6.6e-04 | — | +0.0009 [−0.0002, +0.0020], p = 0.21 | −0.0034 [−0.0052, −0.0015], p = 4.0e-04 |
| HiTER | projection | text | edge (month) | 0.6964 | +0.0054 [+0.0032, +0.0075], p = 3.6e-06 | +0.0009 [−0.0001, +0.0019], p = 0.082 | — | +0.0007 [−0.0007, +0.0021], p = 0.63 | −0.0023 [−0.0041, −0.0005], p = 0.0061 |
| HiTER | projection | text ∩ jaccard | none | 0.6937 | +0.0027 [+0.0003, +0.0052], p = 0.014 | — | — | −0.0010 [−0.0020, 0.0000], p = 0.1 | −0.0047 [−0.0068, −0.0026], p = 1.5e-05 |
| HiTER | projection | text ∩ jaccard | loss (month) | 0.6991 | +0.0081 [+0.0057, +0.0105], p = 2.7e-10 | +0.0054 [+0.0037, +0.0071], p = 8.5e-10 | — | +0.0015 [+0.0005, +0.0025], p = 0.0011 | −0.0027 [−0.0045, −0.0009], p = 0.0016 |
| HiTER | projection | text ∩ jaccard | edge (month) | 0.6964 | +0.0054 [+0.0031, +0.0076], p = 2.7e-06 | +0.0027 [+0.0013, +0.0041], p = 4.8e-04 | — | +0.0008 [−0.0003, +0.0020], p = 0.16 | −0.0023 [−0.0042, −0.0004], p = 0.011 |

#### Text initialisation alone, threshold 200: projection init minus random init with the same text question graph and recency (the random-init rows are not in the report tables)

| Model | Question graph | Recency | Random init (same graph): refit test | Projection init: refit test | projection − random (same graph) |
|---|---|---|---|---|---|
| LightGCN | text | none | 0.6992 | 0.6949 | −0.0042 [−0.0063, −0.0022], p = 7.8e-06 |
| LightGCN | text | loss (month) | 0.7010 | 0.6976 | −0.0035 [−0.0055, −0.0015], p = 3.1e-04 |
| LightGCN | text | edge (month) | 0.6990 | 0.6957 | −0.0032 [−0.0053, −0.0012], p = 6.5e-04 |
| LightGCN | text ∩ jaccard | none | 0.6989 | 0.6947 | −0.0042 [−0.0063, −0.0021], p = 4.1e-05 |
| LightGCN | text ∩ jaccard | loss (month) | 0.7007 | 0.6976 | −0.0031 [−0.0050, −0.0012], p = 8.0e-04 |
| LightGCN | text ∩ jaccard | edge (month) | 0.6989 | 0.6956 | −0.0033 [−0.0054, −0.0012], p = 3.4e-04 |
| HiTER | text | none | 0.6986 | 0.6955 | −0.0031 [−0.0050, −0.0012], p = 0.0011 |
| HiTER | text | loss (month) | 0.7009 | 0.6984 | −0.0024 [−0.0043, −0.0005], p = 0.025 |
| HiTER | text | edge (month) | 0.6996 | 0.6964 | −0.0032 [−0.0050, −0.0014], p = 1.5e-04 |
| HiTER | text ∩ jaccard | none | 0.6984 | 0.6937 | −0.0047 [−0.0068, −0.0026], p = 1.1e-05 |
| HiTER | text ∩ jaccard | loss (month) | 0.7019 | 0.6991 | −0.0028 [−0.0045, −0.0010], p = 9.5e-04 |
| HiTER | text ∩ jaccard | edge (month) | 0.6991 | 0.6964 | −0.0026 [−0.0045, −0.0008], p = 0.0034 |

#### Dataset All (given split; projection question init, question graph text ∩ jaccard)

| Model | Recency | K | lr | L2 | Best epoch | Val | Train-only test | Refit epochs | **Refit test (per student)** | Refit pooled | Refit AUC | vs IRT | vs recency none | HiTER − LightGCN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGCN | none | 3 | 1e-3 | 1e-4 | 1230 | 0.6927 | 0.6880 | 1231 | **0.6913** | 0.6918 | 0.7443 | +0.0030 [+0.0006, +0.0053], p = 3.8e-04 | — | — |
| LightGCN | loss (month) | 3 | 1e-3 | 1e-4 | 1530 | 0.6949 | 0.6890 | 1531 | **0.6936** | 0.6941 | 0.7471 | +0.0053 [+0.0027, +0.0079], p = 8.2e-07 | +0.0023 [+0.0007, +0.0039], p = 0.004 | — |
| LightGCN | edge (month) | 3 | 1e-3 | 1e-4 | 1270 | 0.6934 | 0.6888 | 1271 | **0.6925** | 0.6928 | 0.7458 | +0.0042 [+0.0019, +0.0065], p = 7.3e-06 | +0.0012 [+0.0001, +0.0024], p = 0.01 | — |
| HiTER | none | 3 | 1e-3 | 1e-4 | 2030 | 0.6941 | 0.6877 | 2031 | **0.6915** | 0.6917 | 0.7449 | +0.0032 [+0.0007, +0.0055], p = 3.3e-04 | — | +0.0002 [−0.0011, +0.0016], p = 0.94 |
| HiTER | loss (month) | 3 | 1e-3 | 1e-4 | 2380 | 0.6952 (best) | 0.6885 | 2381 | **0.6938** | 0.6946 | 0.7474 | +0.0054 [+0.0029, +0.0079], p = 2.6e-07 | +0.0023 [+0.0007, +0.0038], p = 0.0049 | +0.0001 [−0.0009, +0.0012], p = 0.72 |
| HiTER | edge (month) | 3 | 1e-3 | 1e-4 | 1760 | 0.6941 | 0.6893 | 1761 | **0.6923** | 0.6930 | 0.7461 | +0.0039 [+0.0017, +0.0062], p = 1.9e-05 | +0.0008 [−0.0004, +0.0020], p = 0.11 | −0.0003 [−0.0011, +0.0007], p = 0.86 |

#### Dataset filtered (given split; projection question init, question graph text ∩ jaccard)

| Model | Recency | K | lr | L2 | Best epoch | Val | Train-only test | Refit epochs | **Refit test (per student)** | Refit pooled | Refit AUC | vs IRT | vs recency none | HiTER − LightGCN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGCN | none | 3 | 1e-3 | 1e-4 | 1300 | 0.6780 | 0.6786 | 1301 | **0.6818** | 0.6851 | 0.7444 | −0.0010 [−0.0051, +0.0033], p = 0.55 | — | — |
| LightGCN | loss (month) | 3 | 1e-2 | 1e-4 | 120 | 0.6774 | 0.6752 | 121 | **0.6807** | 0.6845 | 0.7443 | −0.0021 [−0.0067, +0.0024], p = 0.43 | −0.0012 [−0.0045, +0.0022], p = 0.97 | — |
| LightGCN | edge (month) | 3 | 1e-3 | 1e-4 | 1350 | 0.6776 | 0.6793 | 1351 | **0.6820** | 0.6849 | 0.7444 | −0.0008 [−0.0050, +0.0036], p = 0.63 | +0.0002 [−0.0014, +0.0017], p = 0.86 | — |
| HiTER | none | 3 | 1e-3 | 1e-4 | 2210 | 0.6811 | 0.6797 | 2211 | **0.6824** | 0.6849 | 0.7430 | −0.0004 [−0.0047, +0.0039], p = 0.79 | — | +0.0005 [−0.0018, +0.0029], p = 0.71 |
| HiTER | loss (month) | 3 | 1e-3 | 1e-5 | 2160 | 0.6796 | 0.6782 | 2161 | **0.6788** | 0.6824 | 0.7411 | −0.0040 [−0.0087, +0.0007], p = 0.045 | −0.0036 [−0.0069, −0.0004], p = 0.033 | −0.0018 [−0.0055, +0.0019], p = 0.17 |
| HiTER | edge (month) | 3 | 1e-3 | 1e-4 | 2290 | 0.6815 (best) | 0.6789 | 2291 | **0.6807** | 0.6839 | 0.7430 | −0.0021 [−0.0064, +0.0022], p = 0.38 | −0.0017 [−0.0035, +0.0001], p = 0.27 | −0.0013 [−0.0036, +0.0009], p = 0.74 |

### 8.3 Findings in words (with the evidence)

**F1. Graph models beat IRT on "> 200 answers" by about 0.3–1.1 points; every one of the 30 configurations is significantly better
than IRT.**
* The best-by-validation LightGCN (random init, jaccard links, loss recency; validation 0.7080, the highest of all 30 configurations):
  test **0.7010**, +0.0099 vs IRT [0.0078, 0.0121], p = 7.8 × 10⁻¹⁸.
* The best-by-validation HiTER (random init, leaf links, loss recency; validation 0.7074): test **0.7021** (the highest test value of
  all rows), +0.0110 vs IRT [0.0088, 0.0132], p = 7.3 × 10⁻²¹.
* The simplest strong configuration, LightGCN without question links and with loss recency (the configuration recommended in the first
  study, `EXPERIMENTS.md`): **0.7010**, +0.0099 [0.0078, 0.0120], p = 3.4 × 10⁻¹⁹; better for 1,154 students, worse for 812, tied for 888.
* Smallest gains: the projection-init rows without recency (+0.0027 to +0.0044); still significant (p ≤ 0.014).
* Against the trivial baselines the main configuration gains +7.7 points (student rate), +8.2 (question rate), +21.4 (always correct).

**F2. Recency on the loss helps; recency on the edges barely does.**
* loss (month) − none: +0.0013 to +0.0054 in all 10 model × question-side combinations; significant (p < 0.05) in 8 of 10
  (exceptions: LightGCN leaf +0.0014, p = 0.072; HiTER jaccard +0.0013, p = 0.11).
* LightGCN, no question links: +0.0029 [0.0015, 0.0043], p = 8.0 × 10⁻⁴; HiTER, no question links: +0.0034, p = 8.1 × 10⁻⁶.
* edge (month) − none: between −0.0003 and +0.0027; significant only for HiTER projection text ∩ jaccard (+0.0027, p = 4.8 × 10⁻⁴).
* "All": loss − none +0.0023 for both models (p = 0.004 / 0.0049); edge − none +0.0012 (LightGCN, p = 0.01), +0.0008 (HiTER, p = 0.11).
* "filtered": recency does not help (LightGCN loss −0.0012, p = 0.97; HiTER loss −0.0036, p = 0.033, i.e. worse).

**F3. Question–question links add little.** Random init, link graph − no graph (same recency): LightGCN leaf without recency +0.0017
(p = 0.001); HiTER leaf none +0.0009 (p = 0.02), leaf edge +0.0013 (p = 0.046), jaccard none +0.0008 (p = 0.021); the other 8
comparisons are between −0.0012 and +0.0007 and not significant. With loss recency, links never help significantly.

**F4. Text initialisation hurts on "> 200 answers".**
* Text initialisation alone (projection init − random init with the **same** text or text ∩ jaccard links and recency): −0.0024 to
  −0.0047 in all 12 comparisons, all significant (p ≤ 0.025); e.g. LightGCN, text links, no recency: −0.0042 [−0.0063, −0.0022],
  p = 7.8 × 10⁻⁶ (table "Text initialisation alone" in section 8.2; the random-init rows with text links are not in the report tables).
* Projection-init configurations (text init + text links) − random init without links (same model and recency): −0.0023 to −0.0047 in
  all 12 comparisons, all significant (p ≤ 0.011); e.g. LightGCN, text links, no recency: −0.0031 [−0.0052, −0.0011], p = 6.0 × 10⁻⁴.
* Interpretation (hypothesis, not tested): with ~1,500 answers per question, a free question profile can learn each question's
  difficulty from the answers, whereas the projection restricts question profiles to a linear function of the fixed text embedding.

**F5. Hyperbolic = flat in accuracy.** HiTER − LightGCN (same configuration): on "> 200 answers" between −0.0010 and +0.0015; 14 of 15
not significant; the exception is projection init + text ∩ jaccard + loss recency (+0.0015 [0.0005, 0.0025], p = 0.0011). Given split:
between −0.0018 and +0.0005, all 6 not significant. The learned curvature goes to the lower bound (section 6.4).

**F6. Transfer to the given split.** Same configuration family (projection init, text ∩ jaccard links):
* "All" (4,918 students): every configuration beats IRT: +0.0030 to +0.0054 (p ≤ 3.8 × 10⁻⁴); best by validation HiTER + loss recency
  (validation 0.6952): test **0.6938**, +0.0054 [0.0029, 0.0079], p = 2.6 × 10⁻⁷ (IRT 0.6883).
* "filtered" (2,575 students with 50–250 answers): **no configuration beats IRT**: −0.0040 to −0.0004; only HiTER + loss recency
  differs significantly by the Wilcoxon test, and it is worse (−0.0040, p = 0.045; its bootstrap CI [−0.0087, +0.0007] includes 0);
  best by validation HiTER + edge recency (validation 0.6815): test 0.6807, −0.0021 [−0.0064, +0.0022], p = 0.38 (IRT 0.6828).
* Interpretation (hypothesis): "filtered" has 4 times fewer answers in total (349 k vs 1.38 M) and a median of 327 answers per question
  instead of 1,684, so there is much less collaborative signal for the graph models, while IRT's two numbers per student/question are
  easy to estimate. The datasets differ in more than one way (students, history lengths, split), so the cause is not isolated.

**F7. Early stopping matters.** For LightGCN (no links, loss recency) the 12 grid points peak at epochs 70–1,450 and then overfit: e.g.
K = 3, lr 10⁻³, L2 10⁻⁴ reaches validation 0.7075 at epoch 1,440 and falls to 0.6878 at epoch 2,999 (data in section 11.6).

---

## 9. Background (for completeness; normally not on the poster)

### 9.1 What the code comments call "WWW" and "WSDM"

Some components were taken over from the authors' other projects and are labelled with those projects' names in code comments: the
jaccard and text question-graph rules, the message-passing hold-out, the recency definition, the projection of text embeddings, the
HiTER encoder. On the poster, describe the components (as above) without these names.

### 9.2 Earlier design decisions on "> 200 answers" (first study, `EXPERIMENTS.md`)

All refit test, paired per student; "final" = LightGCN, signed, no question links, loss (month) recency, test 0.7010:

| Comparison (final minus …) | Other's test | Difference [95 % CI] | p |
|---|---|---|---|
| LightGCN signed, no recency (= section 8, where the CI is [0.0015, 0.0043] with the per-comparison stream) | 0.6981 | +0.0029 [0.0016, 0.0044] | 8.0 × 10⁻⁴ |
| LightGCN **unsigned**, no links, loss (month) | 0.6992 | +0.0018 [0.0008, 0.0028] | 0.0019 |
| LightGCN unsigned, no recency | 0.6962 | +0.0048 [0.0032, 0.0063] | 2.9 × 10⁻⁸ |
| LightGCN signed, loss (**week**) | 0.7012 | −0.0002 [−0.0015, 0.0011] | 0.80 |
| JGCF signed, no links, loss (month) | 0.7001 | +0.0008 [−0.0001, 0.0018] | 0.13 |
| S2 (≤ 200-answer students added as training data) | 0.7020 | −0.0010 [−0.0022, 0.0002] | 0.19 |

So: **signed edges help** (+0.18 points over unsigned with the same recency), months and weeks are equivalent, the spectral model JGCF
is not better, and adding the students with fewer answers as training data does not change the result significantly. (These CIs are
from `diag/paired_final.json`, one random stream for all comparisons.) The signed design is used in all poster results; a one-line
mention "wrong answers as negative links (+0.2 points over unsigned)" is optional.

### 9.3 Excluded from the poster (by the authors' decision)

* Threshold-50 experiments (students with > 50 answers): excluded entirely.
* JGCF, unsigned graphs, week recency, setting S2, PCA initialisation from text: exploration only.

---

## 10. Suggested 4-slide structure (each slide = one quarter of the poster)

Design system suggestions for the merged poster:
* 2 × 2 grid, read left-to-right, top-to-bottom: (1) Problem & data, (2) Method, (3) Hyperbolic, (4) Results & conclusions. Each slide
  must stand alone and also read as a poster panel (same title style, same colours, numbered panels).
* Consistent colours on every chart: **LightGCN (flat)** one hue, **HiTER (hyperbolic)** a second hue, **IRT** grey, trivial baselines
  light grey; correct answers / "+" links blue, wrong answers / "−" links orange (colour-blind safe); recency as a light-to-dark ramp.
* Large fonts (poster distance), little text, every chart with a one-sentence headline.

### Slide 1 — "Can we predict tomorrow's right and wrong answers?" (problem, motivation, data)

* Headline: *Predict whether a student will answer a new maths question correctly, from their past answers.*
* Visual: a student icon with a timeline of past answers (blue ✓ / orange ✗) and a "?" on a future question.
* Why: 3 icons — personalised practice, adaptive tests, early warning for teachers.
* Data card: Eedi diagnostic questions (NeurIPS 2020 Education Challenge data), Sep 2019 – May 2020, 948 questions, 4,918 students,
  1.38 M answers; curriculum tree icon (Maths → 3 → 33 → 56 topics).
* Three dataset badges: "> 200 answers" (2,854 students, 1.15 M answers, last 10 % of each history is the test), "All" (4,918
  students, provided split), "filtered" (2,575 students with 50–250 answers, provided split).
* Metric in words: "average share of each student's future answers predicted correctly".

### Slide 2 — "Students and questions as a signed network" (method)

* Headline: *A correct answer is a "+" link, a wrong answer a "−" link; a graph neural network learns from the network.*
* Visual strip (section 4): network → 3 rounds of information exchange → profiles → score → probability.
* Add-ons as three small panels with icons: recency (fading timeline, "1 / (1 + months ago)"), question links (curriculum / text
  similarity), question text (text → sentence-embedding → profile).
* Baseline box: IRT = "ability − difficulty" (one number per student, one per question).
* Footnote: hyperparameters and stopping epoch chosen on validation data only; final model retrained on train + validation; test used
  once.

### Slide 3 — "Does curved space help?" (hyperbolic, HiTER)

* Headline: *Trees fit better in hyperbolic space — but our model chooses (almost) flat space.*
* Visual 1: Poincaré disk with a curriculum tree vs a crowded flat tree.
* Visual 2: "average on the flat map, fold back to the curved surface" (tangent plane picture).
* Visual 3: curvature dial 1 → ≈ 0.01 (learned, all datasets).
* Chart: HiTER − LightGCN with 95 % CIs for the main configurations (section 11.4): all bars straddle 0 except one small positive.
* One line: "same accuracy, 3–4× slower, less stable".

### Slide 4 — "Results: +1 point over IRT for long histories" (results & conclusions)

* Headline: *Graph models beat IRT for students with long histories; recency helps; the gain vanishes for short histories.*
* Chart A (section 11.1): accuracy on "> 200 answers": always correct 48.7 %, question rate 61.9 %, student rate 62.4 %, IRT 69.1 %,
  LightGCN 69.8 %, LightGCN + recency 70.1 %, HiTER + recency 70.2 % (zoomed axis from 60 % or a "gain over IRT" chart; never a
  truncated bar axis without saying so).
* Chart B (section 11.2): gain over IRT with 95 % CIs on the three datasets for the same configuration family.
* Chart C (optional, section 11.3): effect of each add-on (recency, links, text) in points.
* Conclusions box: the 5 take-home messages of section 1.
* Small print: one seed; paired per-student bootstrap CIs and Wilcoxon tests; code repository link / QR code.

---

## 11. Chart data (ready to plot)

All values are refit test per-student accuracies (in %, rounded to 2 decimals here; round to 1 on slides) or paired differences in
points with 95 % CIs. Source: `diag/poster_brief_numbers.json`.

### 11.1 Headline bar chart, "> 200 answers"

| Method | Accuracy (%) |
|---|---|
| always correct | 48.74 |
| question rate | 61.87 |
| student rate | 62.41 |
| IRT | 69.10 |
| LightGCN (no add-ons) | 69.81 |
| LightGCN + recency (loss) | 70.10 |
| LightGCN + curriculum links (jaccard) + recency (loss) — best LightGCN by validation | 70.10 |
| HiTER + recency (loss) | 70.18 |
| HiTER + curriculum links (leaf) + recency (loss) — best HiTER by validation | 70.21 |

### 11.2 Gain over IRT across datasets (projection init + text ∩ jaccard links), points [95 % CI]

| Dataset | LightGCN, no recency | LightGCN + loss recency | LightGCN + edge recency | HiTER, no recency | HiTER + loss recency | HiTER + edge recency |
|---|---|---|---|---|---|---|
| > 200 answers | +0.37 [+0.13, +0.61] | +0.66 [+0.41, +0.91] | +0.46 [+0.22, +0.69] | +0.27 [+0.03, +0.52] | +0.81 [+0.57, +1.05] | +0.54 [+0.31, +0.76] |
| All | +0.30 [+0.06, +0.53] | +0.53 [+0.27, +0.79] | +0.42 [+0.19, +0.65] | +0.32 [+0.07, +0.55] | +0.54 [+0.29, +0.79] | +0.39 [+0.17, +0.62] |
| filtered | −0.10 [−0.51, +0.33] | −0.21 [−0.67, +0.24] | −0.08 [−0.50, +0.36] | −0.04 [−0.47, +0.39] | −0.40 [−0.87, +0.07] | −0.21 [−0.64, +0.22] |

Suggested form: a forest plot (dot + CI line), one panel per dataset, a vertical line at 0 labelled "IRT". For "> 200 answers" the
random-init configurations do better (up to +1.10 points; 11.1 and section 8); this table uses the projection + text ∩ jaccard family
because it is the one run on all three datasets.

### 11.3 Effect of each add-on on "> 200 answers" (LightGCN, random init unless stated), points [95 % CI]

| Add-on (compared with) | Difference |
|---|---|
| Recency on the loss (vs no recency; no links) | +0.29 [+0.15, +0.43] |
| Recency on the edges (vs no recency; no links) | +0.09 [−0.01, +0.19] |
| Curriculum links, leaf (vs none; no recency) | +0.17 [+0.07, +0.27] |
| Curriculum links, leaf (vs none; loss recency) | +0.01 [−0.05, +0.07] |
| Text initialisation + text links (vs random init, no links; no recency) | −0.31 [−0.52, −0.11] |
| Text initialisation + text links (vs random init, no links; loss recency) | −0.34 [−0.54, −0.14] |
| Text initialisation alone (vs random init with the same text links; no recency) | −0.42 [−0.63, −0.22] |
| Text initialisation alone (vs random init with the same text links; loss recency) | −0.35 [−0.55, −0.15] |
| Hyperbolic HiTER (vs LightGCN; no links, loss recency) | +0.09 [−0.02, +0.19] |

### 11.4 HiTER − LightGCN, points [95 % CI] (same configuration)

| Dataset | Configuration | Difference | p |
|---|---|---|---|
| > 200 answers | random init, no links, no recency | +0.04 [−0.08, +0.16] | 0.73 |
| > 200 answers | random init, no links, loss recency | +0.09 [−0.02, +0.19] | 0.13 |
| > 200 answers | random init, leaf links, loss recency | +0.09 [−0.01, +0.19] | 0.086 |
| > 200 answers | random init, jaccard links, loss recency | −0.03 [−0.14, +0.07] | 0.36 |
| > 200 answers | projection, text links, loss recency | +0.09 [−0.02, +0.20] | 0.21 |
| > 200 answers | projection, text ∩ jaccard, loss recency | +0.15 [+0.05, +0.25] | 0.0011 |
| All | projection, text ∩ jaccard, loss recency | +0.01 [−0.09, +0.12] | 0.72 |
| filtered | projection, text ∩ jaccard, loss recency | −0.18 [−0.55, +0.19] | 0.17 |

(All 21 values are in the tables of section 8.)

### 11.5 Learned curvature (HiTER)

Initial c = 1.0. Refit c: "> 200 answers" 0.0078–0.0090 in 14 of 15 configurations (one: 0.247); "All" 0.0078–0.0089; "filtered" 0.0081–0.0083. Lower bound 0.01 (clamped before each step, so values slightly below 0.01 after the last step).

### 11.6 Validation curve facts (LightGCN, no links, loss recency, "> 200 answers"; 12 grid points)

| K | learning rate | L2 | best epoch | best validation | validation at the last epoch (2,999) |
|---|---|---|---|---|---|
| 1 | 10⁻³ | 10⁻⁴ | 510 | 0.7071 | 0.6421 |
| 1 | 10⁻³ | 10⁻⁵ | 470 | 0.7070 | 0.6397 |
| 1 | 10⁻² | 10⁻⁴ | 70 | 0.7060 | 0.6135 |
| 1 | 10⁻² | 10⁻⁵ | 70 | 0.7056 | 0.6034 |
| 2 | 10⁻³ | 10⁻⁴ | 960 | 0.7073 | 0.6637 |
| 2 | 10⁻³ | 10⁻⁵ | 960 | 0.7072 | 0.6581 |
| 2 | 10⁻² | 10⁻⁴ | 110 | 0.7072 | 0.6248 |
| 2 | 10⁻² | 10⁻⁵ | 100 | 0.7074 | 0.6098 |
| 3 | 10⁻³ | 10⁻⁴ | 1,440 | 0.7075 | 0.6878 |
| 3 | 10⁻³ | 10⁻⁵ | 1,450 | 0.7074 | 0.6791 |
| 3 | 10⁻² | 10⁻⁴ | 170 | 0.7070 | 0.6352 |
| 3 | 10⁻² | 10⁻⁵ | 150 | 0.7068 | 0.6131 |

Selected: K = 3, lr 10⁻³, L2 10⁻⁴ (highest validation, 0.7075 at epoch 1,440); refit for 1,441 epochs. Possible visual: validation accuracy vs epoch rising then falling (the curves are in the records `outputs/S1/lightgcn/signed/qq-none__t-loss-month/trainonly/*.json`, field `curve`).

---

## 12. Glossary (say this on slides)

| Term | Say this |
|---|---|
| student–question bipartite graph | network of students and questions; a link = an answer |
| signed edge | a "+" link for a correct answer, a "−" link for a wrong one |
| embedding | learned profile (a list of 64 numbers) |
| message passing / propagation / layer | students and questions exchange information along their links (one round = one layer) |
| LightGCN | a simple graph neural network that averages neighbours' profiles |
| logit / dot product | how well a student's profile matches a question's profile |
| recency weighting (loss) | recent answers count more when learning |
| question–question edges | links between questions on the same topic or with similar text |
| projection init / SBERT | questions start from a summary of their text (a sentence embedding) |
| hyperbolic space | a curved space in which trees fit without crowding |
| curvature | how strongly the space bends (0 = flat) |
| Lorentz / hyperboloid model | (do not use on slides) |
| tangent space, exp / log map | a flat local map of the curved surface; going to it and back |
| IRT | the standard test model: student ability minus question difficulty |
| per-student accuracy | average share of each student's future answers predicted correctly |
| refit | the final model retrained on all past data (train + validation) |
| 95 % CI | range in which the true difference lies with 95 % confidence |
| paired comparison | both methods compared on the same students |

---

## 13. Code map (repository)

| What | Where |
|---|---|
| Data loading, split, question graphs, recency weights, stages, leakage checks | `eedi/data.py` |
| Question text embeddings and text graph | `eedi/text.py` |
| Graph construction and normalisation | `eedi/graph.py` |
| LightGCN, HiTER, projection/PCA variants | `eedi/models.py` |
| Lorentz-model operations | `eedi/lorentz.py` |
| Training loop, hold-out, selection, refit | `eedi/train.py` |
| Metrics | `eedi/metrics.py` |
| Baselines (IRT etc.) | `eedi/baselines.py` |
| Command-line entry point | `run_eedi.py` |
| Results tables (LaTeX/PDF) | `report/eedi_results_tables.{tex,pdf}` ("> 200 answers"), `report/eedi_results_tables_split.{tex,pdf}` (given split) |
| Result summaries with paired tests | `diag/hiter_results.json`, `diag/text_results.json`, `diag/hiter_text_results.json`, `diag/split_results.json`, `diag/paired_final.json` |
| All numbers of this brief | `diag/poster_brief_numbers.py` → `diag/poster_brief_numbers.json` |
| First study (design decisions, LightGCN/JGCF) | `EXPERIMENTS.md`, `README.md` (written before HiTER, text and the given split; this brief is the up-to-date summary) |

Note: `report/eedi_results_tables_t50.*`, `outputs_t50/` and `diag/t50_results.json` are the excluded threshold-50 experiments.

---

## 14. References (for the poster's reference box; pick a few)

* X. He et al. *LightGCN: Simplifying and Powering Graph Convolution Network for
  Recommendation.* SIGIR 2020.
* Y. Chen et al. *Modeling Scale-free Graphs with Hyperbolic Geometry for
  Knowledge-aware Recommendation* (LKGR). WSDM 2022.
* M. Yang et al. *HRCF: Enhancing Collaborative Filtering via Hyperbolic Geometric Regularization.*
  The Web Conference 2022.
* Z. Wang et al. *Diagnostic Questions: The NeurIPS 2020 Education Challenge.* arXiv:2007.12061, 2020.
* N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019 (model all-MiniLM-L6-v2).
* G. Rasch. *Probabilistic Models for Some Intelligence and Attainment Tests.* 1960 (IRT / Rasch model).
* HiTER: the authors' own hyperbolic encoder (citation per section 0.6).

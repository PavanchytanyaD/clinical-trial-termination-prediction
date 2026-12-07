# Model development

How the termination model is built, tuned, calibrated and checked. The
pipeline stages are described in [README.md](README.md); this page covers
the modelling choices and the results.

**Results below:** one local run of the full pipeline (registry skipped,
2026-12-05) on the real AACT data version `20261115`: 24,235
interventional trials registered in 2019, of which 16,808 have finished
(18.4% stopped: terminated, withdrawn or suspended). Numbers will move when
the pipeline runs on a larger data version.

## 1. Task and data

- **Label:** 1 if a finished trial stopped early (terminated, withdrawn,
  suspended), 0 if it completed. Trials still running are left out.
- **Only what is known at registration.** Completion dates, actual
  enrollment, results and `why_stopped` are excluded by the data pipeline
  (`LEAKAGE_EXCLUDED` in `src/features/structured_features.py`).
- **Time split** by registration date: oldest 60% train (10,084 trials,
  Jan to Jul 2019), next 20% validation (3,362, Jul to Oct), newest 20%
  test (3,362, Oct to Dec). The test set is only used once, after
  selection. Every choice below (features, families, search spaces, blend
  weights) was made on the validation set only.

## 2. Features

| Group | Count | Source |
|---|---|---|
| Structured | 155 | design, phase, size, eligibility, sponsor, countries, interventions, therapeutic area (data pipeline, one-hot with fixed categories) |
| Text (PCA) | 96 | BioBERT embeddings of title, brief summary, detailed description, inclusion, exclusion and outcomes, 16 PCA components per field |
| Text score | 1 | a text-only model's score on the full BioBERT vectors (below) |

**Text features.** The data pipeline embeds each field with
`dmis-lab/biobert-base-cased-v1.2` (not fine-tuned; long texts split into
overlapping 512-token windows and mean-pooled). Six fields of 768 numbers
are too many next to 155 structured features on 10k training trials, so
`load_data` reduces each field to 16 PCA components, fitted on the training
split only. In a quick check of 8, 16, 32 and 64 per field, logistic
regression barely moved (validation PR-AUC 0.455 to 0.467, best at 32) and
the NN did best at 16 (single seed, so noisy); 16 is the default. The fitted PCAs are saved
with the model (`text_pca.joblib`) so inference applies the same reduction.

**Text score** (`txt_score`, `data.embeddings.text_score` in params.yaml).
PCA keeps the directions with the most variance, not the ones that predict
stopping. So a scaled logistic regression is also trained on the full
vectors of all six fields side by side (4,608 numbers), with a very strong
L2 penalty (C = 0.0001, best of 0.00003 to 0.01). On its own it reaches
validation PR-AUC 0.387 (random 0.188); the best single field, outcomes,
0.357. Its score becomes one feature:

- **Out-of-fold on the training set** (5 folds): each training trial is
  scored by a model that did not see it, so the model trained on top sees
  honest scores. Validation and test are scored by the model fitted on all
  training trials.
- The fitted scorer is saved in `text_pca.joblib`, so serving computes
  `txt_score` from the same raw vectors it already receives.
- Trees use it much better than the 96 PCA columns: XGBoost over 60 Optuna
  trials, median validation PR-AUC 0.481 with the score vs 0.463 with the
  PCA columns (best 0.491 vs 0.469). Giving XGBoost both was worse (best
  0.469): the 96 weak columns dilute the strong one.

**Extra registration-time fields** from the AACT studies table (acronym,
title lengths, expanded access, unapproved device, US export, IPD sharing
plan, days from submission to posting) were tried and not kept: each moved
validation PR-AUC by less than 0.005 (3-seed average), within noise, and
would have needed new inputs at serving.

## 3. Models

| Entry | Model | Features | Class imbalance |
|---|---|---|---|
| `logreg` | scaled logistic regression | structured | `class_weight="balanced"` |
| `xgboost` | gradient-boosted trees | structured | `scale_pos_weight` |
| `xgboost_text` | same as `xgboost` | structured + text | `scale_pos_weight` |
| `xgboost_textscore` | same as `xgboost` | structured + text score | `scale_pos_weight` |
| `lightgbm_text` | LightGBM (leaf-wise boosted trees) | structured + text | `scale_pos_weight` |
| `nn` | feed-forward network | structured + text | balanced sample weights |
| `blend` | weighted average of `xgboost_textscore` and `nn` probabilities | each member's own features | from the members |

**LightGBM** (`build_lightgbm`): grows trees leaf by leaf, so with many
small steps (learning rate 0.006 to 0.008, 1,000 to 1,500 trees, 32 to 64
leaves) it gets more out of the 96 PCA text columns than XGBoost's
depth-wise trees (Optuna best 0.486 vs 0.469 on the same features).

**Blend** (`Blend` in `models.py`): averages the stop probabilities of the
best `xgboost_textscore` and `nn` models, each reading its own columns. It
reuses their trained models (no retraining) and searches only the weights.
It is a plain Python class in `model_pipeline/`, which the serving image
copies, so it loads like the other models.

`xgboost_text` is there to separate the two changes the NN brings (a new
model type and the text), so the comparison shows which one helps.

**Neural network** (`build_nn` in `model_pipeline/models.py`): standard
scaling, then an `MLPClassifier` (ReLU, Adam, L2 penalty `alpha`, early
stopping on 10% of the training set). Two findings shaped it:

1. **It overfits fast.** Without early stopping, validation PR-AUC fell
   from 0.466 to 0.416; with it, training stops after about 20 epochs. The
   best settings use small layers and a strong L2 penalty (alpha 0.3 to 3),
   much stronger than sklearn's default of 0.0001.
2. **One network is noisy.** The same settings with 5 different seeds gave
   validation PR-AUC from 0.441 to 0.479. The model is therefore an average
   of 5 networks with different seeds (soft voting), which scored above
   the mean single network every time (0.474 vs 0.463, 0.482 vs 0.454).

It stays a plain scikit-learn object: it saves with joblib and fits the
existing training, bias, SHAP and registry code without changes.

## 4. Hyperparameter tuning

Optuna search per entry (`params.yaml` → `models`, `model_pipeline/tuning.py`):
grid sampler for `search: grid`, seeded TPE sampler for `search: tpe`; every
trial a nested MLflow run, best trial chosen by validation PR-AUC. (The
table below is from the earlier random-search runs; the spaces are the
same.)

| Entry | Trials | Best val PR-AUC | Mean val PR-AUC | Space |
|---|---|---|---|---|
| logreg | 4 (grid) | 0.456 | 0.455 | C |
| xgboost | 12 | 0.471 | 0.456 | trees, depth, learning rate, subsample, column sample, min child weight |
| xgboost_text | 12 | 0.475 | 0.458 | same |
| xgboost_textscore | 24 | 0.489 | 0.483 | trees, depth, learning rate, subsample, column sample, min child weight, gamma |
| lightgbm_text | 16 | 0.486 | 0.482 | trees, leaves, learning rate, subsample, column sample, min child samples, L2 |
| nn | 16 | 0.480 | 0.458 | layers {32, 64, 128, 256, 128-64}, alpha {0.3, 1, 3, 10}, learning rate {1e-4, 3e-4, 1e-3}, batch {128, 256} |
| blend | 3 (grid) | 0.495 | 0.494 | weights 0.5/0.5, 0.6/0.4, 0.7/0.3 (best 0.7 XGBoost + text score, 0.3 NN) |

**Stronger tuning (Optuna, 60 trials per setup, validation only).** Used
to find where the good settings are; the pipeline then searches a small
space around them (params.yaml), so a run stays about 6 minutes.

| Setup | Optuna best | Optuna median | Kept |
|---|---|---|---|
| XGBoost, structured + text PCA | 0.469 | 0.463 | no change: the existing 12-trial search already found 0.475 |
| XGBoost, structured + text score | 0.491 | 0.481 | yes, `xgboost_textscore` |
| XGBoost, structured + text PCA + text score | 0.469 | 0.459 | no |
| LightGBM, structured + text PCA | 0.486 | 0.477 | yes, `lightgbm_text` |
| LightGBM, structured + text score | 0.490 | 0.483 | no: same as XGBoost with the score, adds nothing to the blend |
| NN, wider random search (40 trials, up to 2 layers, batch 64) | 0.482 | 0.464 | no change: no better than the current 16 trials (0.480) |

**Validation noise.** The 0.475 of `xgboost_text` is a lucky draw: its
next best trial is 0.462, and 60 Optuna trials did not beat it. With 631
stopped validation trials, PR-AUC moves by about 0.01 between seeds and
settings, so only gains seen across many trials (the medians above) are
treated as real.

Best NN: one hidden layer of 64, alpha 0.3, learning rate 0.001, batch 128.
The top five NN trials are within 0.005 of each other (one layer of 32 to
256, alpha 0.3 to 3, learning rate 0.001 mostly), so the result does not
hinge on one exact setting. Per-hyperparameter sensitivity is in
`reports/sensitivity/hyperparameter_sensitivity.csv`.

## 5. Results

**Validation** (all candidates, before mitigation):

| Model | Features | Val PR-AUC (random 0.188) | Val ROC-AUC (random 0.5) | Largest gating gap | Selection score |
|---|---|---|---|---|---|
| logreg | structured | 0.455 | 0.747 | 0.193 | 0.359 |
| xgboost | structured | 0.472 | 0.758 | 0.210 | 0.367 |
| xgboost_text (previous model) | structured + text | 0.475 | 0.764 | 0.166 | 0.392 |
| xgboost_textscore | structured + text score | 0.489 | 0.771 | 0.192 | 0.393 |
| lightgbm_text | structured + text | 0.486 | 0.768 | 0.170 | 0.400 |
| **lightgbm_text+reweighted** (selected) | structured + text | 0.486 | 0.767 | **0.165** | **0.403** |
| nn | structured + text | 0.480 | 0.766 | 0.190 | 0.385 |
| blend | both | **0.495** | **0.775** | 0.189 | 0.400 |

Gaps are the region PR-AUC gap (non-US trials) for every row.

**Test** (used once, after selection):

| Model | Test PR-AUC (random 0.185) | Test ROC-AUC (random 0.5) | Test Precision@10% | Test recall | Test precision | Region gap (recall / PR-AUC) |
|---|---|---|---|---|---|---|
| Before: xgboost_text | 0.470 | 0.785 | 0.548 | 0.773 | 0.332 | 0.154 / 0.168 |
| **After: lightgbm_text+reweighted** | **0.481** | **0.787** | 0.551 | 0.577 | 0.420 | 0.192 / 0.174 |

Random baseline for PR-AUC = the share of stopped trials (0.188 validation, 0.185 test), not 0.5; 0.5 is the random baseline of ROC-AUC. Threshold 0.5 on the raw score.

- **Selected: LightGBM + text, reweighted.** It is not the most accurate
  candidate (the blend is, 0.495), but it has the smallest region gap of
  the strong candidates, and the selection score (PR-AUC − 0.5 × gap)
  ranks it first (0.403 vs 0.400 for the blend).
- **Gain over the previous model:** test PR-AUC +0.011 (0.470 → 0.481),
  ROC-AUC +0.002. On validation +0.011 (0.475 → 0.486), and the previous
  0.475 was itself a lucky trial, so the typical gain is larger (mean of
  16 LightGBM trials 0.482 vs mean of 12 XGBoost + text trials 0.458).
- **Recall at threshold 0.5 dropped** (0.77 → 0.58) while precision rose
  (0.33 → 0.42): LightGBM's raw scores are lower (mean 0.29 vs 0.41 on
  validation), so fewer trials reach 0.5. The ranking is better; the
  threshold is a team setting that could be lowered for more recall.
- **Bias:** the test region recall gap is 0.04 larger (0.15 → 0.19), still
  an alert, below the 0.25 block level; the PR-AUC gap is about the same.
- **Not selected but strongest on accuracy:** the blend. If the team wants
  accuracy over the region gap, lowering `gate.bias_penalty` below about
  0.37 would select it.

## 6. Calibration

The models are trained with the classes balanced, so their scores run far
above the real stop rate: the selected LightGBM's mean validation score is
0.29 (the previous XGBoost's 0.41) against a stop rate of 0.19. A raw
score of 0.6 is not a 60% chance.

The `calibrate` stage fits a sigmoid (Platt) and an isotonic calibrator on
the validation scores and keeps the one with the lower 5-fold
cross-validated Brier score: **isotonic** (0.1277 vs 0.1282 for sigmoid).

| Test set, LightGBM + text, reweighted | Raw score | Calibrated |
|---|---|---|
| Brier score | 0.152 | **0.124** |
| Expected calibration error (10 bins) | 0.137 | **0.029** |
| Mean predicted risk (stop rate 0.185) | 0.32 | 0.21 |

Decisions do not change: a trial is flagged when the raw score reaches the
threshold, as in every gate and bias check. The calibrated probability is
the risk shown to a reviewer. The calibrator is packaged with the model
(`calibrator.joblib`). Reliability charts: `reports/calibration/` and
`reports/test/test_reliability.png`.

**Caveat:** isotonic calibration gives the very top scores a probability
of 1.0 (the highest bin of the validation set stopped every time). The
reviewer UI should show these as "very high" rather than "100%", or the
team can switch to sigmoid, which was almost as good (Brier 0.1282).

## 7. Lead time and error analysis

The model scores a trial at registration, so for a stopped trial it flags
the warning comes `stop date - registration date` ahead of the stop. Stop
dates come from the AACT studies table, never as a feature. Only trials
with an actual completion (or primary completion) date are measured: for
170 of the 622 stopped test trials (mostly withdrawn and suspended) the
only date is the record's last update, which can be years after the stop.

| Test set, LightGBM + text, reweighted | |
|---|---|
| Stopped trials flagged | 359 of 622 (recall 0.577) |
| Flagged with an actual stop date (measured) | 250 |
| Median lead time | **36.8 months** (IQR 24.9 to 49.3) |
| Flagged more than 12 months ahead | **92%** |
| Registered after they had already stopped | 0 |

**Recall by time from registration to stop** (trials with an actual stop
date):

| Time to stop | Stopped trials | Recall |
|---|---|---|
| 0 to 6 months | 36 | 0.14 |
| 6 to 12 months | 48 | 0.31 |
| 12 to 24 months | 82 | 0.48 |
| 24 to 36 months | 93 | 0.68 |
| 36+ months | 187 | 0.68 |

Recall is lower in every band than the previous model's at the same 0.5
threshold (it flags fewer trials, section 5); the pattern is the same.

The model is weakest on trials that stop within a year. These often stop
for reasons that don't show up at registration (funding, a sponsor
decision, slow early enrollment), so registration-time features can't see
them. Trials that run for years before stopping are caught well. The agent
and a future model that reads trial updates can cover the early stops.

**Recall by final status:** withdrawn 0.66 (205 trials), terminated 0.54
(391), suspended 0.42 (26). Withdrawn trials (never enrolled anyone) are
the easiest to spot.

**False positives:** of the 25 completed trials with the highest scores,
17 have academic or other non-industry sponsors, 13 are cancer trials and
6 are phase 2 (`top_false_positives.csv`). In the training set, cancer
trials stopped 34% of the time and phase 2 cancer trials 44%, against 18%
overall. So the model is following a real pattern, and these trials are
worth a reviewer's look rather than being clear mistakes. The lists of top false
positives and false negatives are in `reports/lead_time/` for manual
review.

## 8. Sensitivity and bias (summary)

- **SHAP** (LightGBM + text, reweighted, 300 validation trials, in
  log-odds): the structured features carry 1.45 of the total mean |SHAP|,
  and the six text fields 3.54 together (brief summary 0.67, outcomes
  0.65, title 0.61, inclusion 0.61, detailed description 0.51, exclusion
  0.49). The text adds real signal spread over all fields. The top single
  features are start year, FDA-regulated drug, two brief summary
  components and healthy volunteers. Full table:
  `reports/sensitivity/`.
- **Bias:** in the first version of the gate (best minus worst group, any
  slice could block) **every candidate failed** (`block_bias_gap` 0.25):
  the largest gap was in `start_era` (recall gap 0.59 to 0.74). With only
  2019 registrations, start date is tightly linked to stopping, so that
  slice mostly measures the data, not unfair treatment. The gate is now
  reworked (README, "Bias gate"): the gap is overall minus the worst
  qualified group with a 90% bootstrap interval, only `region`, `phase`
  and `sponsor_class` can block, and `therapeutic_area`, `gender`,
  `age_group` and `start_era` raise alerts. On the same 2019 data rebuilt
  on 2026-11-15 (24,235 trials, structured features only, since BioBERT
  vectors need the GPU stage), all 16 candidates pass with an alert: the
  largest gating gap is region PR-AUC (non-US trials), 0.16 to 0.21, lower
  bounds 0.12 to 0.15. Per-group thresholds shrink it (NN 0.186 to 0.167)
  at a PR-AUC cost (0.467 to 0.449), and the select stage weighs both:
  `nn+reweighted` was selected (validation PR-AUC 0.469, test 0.483, ROC-AUC
  0.772). In the current run (with text features, 28 candidates) all pass
  with a region alert (gaps 0.13 to 0.21); the selected LightGBM has 0.165
  on validation and 0.19 (recall) on test. Full tables:
  `reports/bias/bias_report.md` and `reports/selection.md`.

## 9. Limitations and next steps

- One registration year (2019): the test set is three months after the
  training set, and stops are only seen up to the snapshot date. A
  multi-year data version would give a fairer test and longer horizons.
- Differences of about 0.01 PR-AUC between the strong candidates are
  within validation noise; a larger data version should settle which one
  is really best. The blend (best validation and the strongest candidate
  on accuracy) is ready if the team weighs accuracy over the region gap.
- The text score uses a linear model on frozen BioBERT vectors; a small
  network on the full vectors, or fine-tuning, may add more.
- BioBERT is used as is. Fine-tuning it on the label, or a model built for
  clinical text, could add more from the text.
- Inference (S5) has to apply the same steps: embed the six fields,
  `text_pca.joblib`, the model, then `calibrator.joblib`.

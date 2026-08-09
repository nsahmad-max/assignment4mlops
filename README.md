# ADSP 31021 — Assignment 4: Model Monitoring
Cancer Mortality Regression with Evidently AI Drift & Performance Monitoring

## Overview

This project trains a regression model to predict county-level cancer
mortality (`TARGET_deathRate`) from the `cancer_reg.csv` dataset, evaluates
it on a held-out test set, then deliberately injects three controlled
"data drift" scenarios into the test set to see whether Evidently AI
correctly detects the input drift and whether/how the model's predictions
change in response.

## Repository / Drive Structure

This was built to run in **Google Colab with Google Drive mounted**. Expected layout:

```
/content/drive/MyDrive/
├── cancer_reg.csv                     <- raw dataset (place here before running)
└── cancer_data/
    ├── processed/                     <- created by step2
    │   ├── X_train_raw.csv / X_test_raw.csv
    │   ├── y_train.csv / y_test.csv
    │   ├── X_train_processed.csv / X_test_processed.csv
    │   ├── preprocessor.joblib
    │   └── feature_list.json
    ├── models/                        <- created by step3
    │   ├── baseline_model.joblib
    │   └── model_card.json
    ├── reports/                       <- created by step4 & step7
    │   ├── 06-08_*.png (baseline eval plots)
    │   ├── baseline_evaluation_metrics.json
    │   ├── 09-10_*.png (scenario comparison plots)
    │   └── scenario_scoring_results.json
    ├── scenarios/                      <- created by step6
    │   ├── scenario_A.csv
    │   ├── scenario_AB.csv
    │   └── scenario_ABC.csv
    └── monitoring/                     <- created by step5 & step8
        ├── reference_dataset.csv
        ├── evidently_report_original_test.html / .json
        ├── evidently_report_Scenario_A.html / .json
        ├── evidently_report_Scenario_AB.html / .json
        ├── evidently_report_Scenario_ABC.html / .json
        └── drift_detection_summary.csv / .json
```

Scripts (run in order, one Colab cell each, or as standalone `.py` files):

| Script | Points | What it does |
|---|---|---|
| `step1_eda.py` | 10 | Load data, validate, EDA plots, document exclusions |
| `step2_preprocessing.py` | 10 | Clean invalid values, train/test split, impute+scale (fit on train only) |
| `step3_baseline_model.py` | 15 | Train RandomForestRegressor, save model + model card |
| `step4_baseline_evaluation.py` | 10 | Evaluate on held-out test set: RMSE/MAE/R², diagnostic plots |
| `step5_evidently_setup.py` | 15 | Build Evidently reference dataset, baseline drift+performance report |
| `step6_scenario_datasets.py` | 10 | Build & validate Scenario A / A+B / A+B+C test sets |
| `step7_scenario_scoring.py` | 10 | Score model on all 4 datasets, compare accuracy |
| `step8_monitoring_analysis.py` | 15 | Run Evidently on each scenario, analyze detection results |

## Setup & Execution

1. Upload `cancer_reg.csv` to `/content/drive/MyDrive/cancer_reg.csv`.
2. In a Colab cell: `!pip install evidently` (everything else is preinstalled in Colab).
3. Run each `stepN_*.py` file's contents in order (top to bottom) — each script mounts
   Drive automatically if needed and creates its own output folders.
4. All scripts use a **fixed random seed (`random_state=42`)** for the train/test split
   and model training, so results are reproducible run to run.

Outside Colab, `pip install -r requirements.txt` and edit the hardcoded
`/content/drive/MyDrive/...` paths at the top of each script to local paths.

## Assumptions & Feature Handling Decisions

- **Excluded from modeling:** `Geography` (unique text identifier), `binnedInc`
  (derived decile-bin of `medIncome`, redundant), `PctSomeCol18_24` (~75% missing —
  imputing would badly distort it).
- **Invalid values treated as missing, not dropped:** `MedianAge > 100` (30 rows,
  max was 624 — clear data-entry error) and `AvgHouseholdSize < 1` (61 rows,
  implausible) were nulled out then median-imputed, preserving the full sample.
- **Missing values:** median imputation, **fit on training data only**.
- **Scaling:** `StandardScaler`, **fit on training data only** — the fitted
  `ColumnTransformer` from Step 2 is reused, never re-fit, in every later step
  (baseline scoring, Evidently reference dataset, all 3 scenarios).
- **Split:** 80/20, `random_state=42`.
- **Model:** `RandomForestRegressor` (`n_estimators=300, max_depth=12,
  min_samples_leaf=3, random_state=42`). Chosen over linear regression
  specifically because its nonlinearity produces more realistic, non-additive
  drift behavior to analyze (see Results below).
- **Monitoring reference dataset:** training data, in **raw (unscaled) units** —
  keeps drift reports human-readable (e.g. dollars, not z-scores) and matches
  the units the scenario perturbations are specified in.

## Results Summary

**Baseline model performance (held-out test set):**

| Metric | Value |
|---|---|
| RMSE | 19.093 |
| MAE | 14.029 |
| R² | 0.554 |

Note: in-sample training R² was 0.865 — the ~0.31 gap to held-out R² indicates
some overfitting at `max_depth=12`. Documented as an operational lesson below
rather than re-tuned, since the assignment's goal is the monitoring workflow,
not maximizing accuracy.

**Scenario-based accuracy (Step 7):**

| Dataset | RMSE | MAE | R² | Pred. mean |
|---|---|---|---|---|
| Original | 19.093 | 14.029 | 0.554 | 179.586 |
| Scenario A | 20.871 | 15.850 | 0.468 | 185.155 |
| Scenario A+B | **22.001** | **17.014** | **0.408** | 187.658 |
| Scenario A+B+C | 21.493 | 16.561 | 0.435 | 185.631 |

**Evidently drift detection (Step 8)** — all perturbed columns and model
predictions were clearly flagged as drifted in every relevant scenario, with
drift scores 3–79x above the 0.1 default threshold:

| Scenario | Column | Drift score | Detected |
|---|---|---|---|
| A | medIncome | 3.39 | Yes |
| A | prediction | 0.30 | Yes |
| A+B | medIncome | 3.39 | Yes |
| A+B | povertyPercent | 3.18 | Yes |
| A+B | prediction | 0.42 | Yes |
| A+B+C | medIncome | 3.39 | Yes |
| A+B+C | povertyPercent | 3.18 | Yes |
| A+B+C | AvgHouseholdSize | 7.89 | Yes |
| A+B+C | prediction | 0.32 | Yes |

## Discussion Questions

**How did each controlled input change affect model accuracy?**
Each scenario increased RMSE and decreased R² relative to the original test
set. Scenario A (income shift alone) already degraded R² from 0.554 to
0.468. Adding the poverty shift (A+B) degraded it further to 0.408 — the
worst of the three. Adding the household-size shift on top (A+B+C) partially
*improved* accuracy relative to A+B (R² 0.435), which was the most
interesting finding of the exercise (see below).

**Which scenario caused the largest change in prediction behavior?**
**Scenario A+B**, not the full A+B+C stack — despite A+B+C having strictly
more perturbations applied. This is a genuine non-monotonic, tree-ensemble-
specific effect: shifting `AvgHouseholdSize` moves rows into a different
region of the Random Forest's decision splits, and for this model those new
leaf predictions happen to partially offset the income/poverty distortion.
This is **not** evidence that household-size drift is safe to ignore — it's
evidence that a nonlinear model's sensitivity to combined input drift isn't
simply additive. A linear model would very likely show monotonic degradation
instead.

**Did Evidently detect the intended input changes? Why or why not?**
Yes, unambiguously, in every scenario. The synthetic shifts (−$40,000 income,
+20-point poverty, +2 household size) are all large relative to each column's
natural standard deviation, so the Wasserstein-distance-based drift scores
(3.18–7.89) landed far above the 0.1 default threshold — nowhere near a
borderline call.

**Did the model output distribution change even when accuracy did not change
significantly?**
Prediction drift was detected in all three scenarios, but its magnitude did
not track input drift magnitude or accuracy loss in a simple way — e.g.
A+B's prediction drift score (0.42) was higher than A+B+C's (0.32), mirroring
the same non-monotonic pattern seen in the accuracy metrics. This is the key
practical lesson: **input drift and output drift are correlated but distinct
signals**, and monitoring only one can miss real problems the other would
catch.

**What monitoring checks would you keep if deploying this model in production?**
- `DataDriftPreset` on all input features, checked against a reference
  dataset representative of training-time conditions.
- An explicit prediction-drift check (adding the prediction column to the
  monitored numerical columns, as done in Step 8) — separate from input
  drift, since the two don't always move together for a nonlinear model.
- `RegressionPreset` (RMSE/MAE/R²) whenever ground truth becomes available,
  even on a delay, to catch accuracy decay that drift metrics alone might miss.

**What additional safeguards would you add before using this model for
real-world decisions?**
- Range/sanity checks on raw inputs (e.g. reject or flag negative income,
  household size outside a plausible range) *before* scoring — Scenario A
  alone pushes some counties to negative median income, which is nonsensical
  and should be caught upstream, not just observed as drift after the fact.
- Address the train/test R² gap (0.865 vs. 0.554) via hyperparameter tuning
  or cross-validation before treating this as a production-ready baseline.
- Human review triggers when drift is detected on a feature with high
  feature importance (e.g. `medIncome`, `PctBachDeg25_Over`), since those are
  the inputs most likely to meaningfully move predictions.
- Periodic retraining schedule and a documented rollback plan, given cancer
  incidence/mortality statistics and census estimates are updated infrequently
  and can go stale.

## Operational Lessons Learned

1. **Overfitting gap (train R²=0.865 vs. test R²=0.554)** was visible from
   the very first evaluation step — a reminder to check this gap before
   treating a baseline as "done," even when the assignment's focus is
   monitoring rather than accuracy.
2. **NaN-aware validation matters.** An early version of the Step 6 scenario
   validation used plain `==` comparisons and falsely flagged unmodified
   columns as "changed" on rows that already had missing values (`NaN != NaN`
   in pandas). Fixed by treating "NaN stayed NaN" as a pass. A good concrete
   example of why validation code needs its own testing, not just the
   pipeline it's validating.
3. **Non-monotonic drift response** (Scenario A+B+C outperforming A+B) is a
   reminder that nonlinear models don't respond to compounding data quality
   issues in an intuitive, additive way — a monitoring dashboard that only
   shows "how many features drifted" without also tracking output drift
   could easily miss this kind of interaction effect.
4. **Evidently's API changed substantially at v0.7** — most tutorials found
   online use the deprecated `Dashboard`/`ColumnMapping` API. This project
   uses the current `Report`/`Dataset`/`DataDefinition`/`presets` API
   throughout (v0.7.21 at time of writing).

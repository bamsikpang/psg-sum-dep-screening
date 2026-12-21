# Sleep-laboratory screening model for elevated depressive symptoms

Code and final model for **"Opportunistic case finding for depressive symptoms using routinely collected sleep
laboratory data: development and external validation of a machine learning model"** (manuscript under review). The
model estimates the probability that a patient undergoing polysomnography (PSG) has clinically
significant depressive symptoms, using only demographic, anthropometric, sleep-questionnaire (PSQI) and PSG summary
variables that are routinely collected in sleep-laboratory practice. No depression or anxiety questionnaire is used as
a predictor.

> **Not a diagnostic device.** This is a research tool released for transparency and reproducibility. It flags
> patients who may benefit from further depression assessment; it does not diagnose depression and has not been
> cleared or approved by any regulatory authority. Do not use it for clinical decisions without local validation.

> **No data are included.** The patient-level data of both cohorts are not public and are not part of this
> repository. `example_input.csv` contains synthetic values only.

## Outcome

Clinically significant depressive symptoms at the time of PSG:

* development cohort: SCL-90-R Depression subscale T score ≥ 63 (age- and sex-standardized Korean norms);
* external cohort: BDI-II ≥ 20 (records with BDI-II 14–19 were excluded a priori; outcome-enriched sample).

## Cohorts

| Cohort | Role | n | With symptoms |
|---|---|---|---|
| Korea University Anam Hospital (KUAH), de-duplicated (most recent PSG per participant) | development | 2,729 | 254 |
| &nbsp;&nbsp;KUAH training partition | model, predictor and threshold selection | 2,186 | 202 |
| &nbsp;&nbsp;KUAH internal hold-out (fixed 20% split, random_state = 42) | evaluation only | 543 | 52 |
| Chonnam National University Hospital (CNUH) | external validation only | 173 | 68 |

Primary analyses use complete cases on all 23 candidate predictors. The training/hold-out split is the one drawn in
the original analysis (`train_test_split`, random_state = 42); records removed later by data
corrections or de-duplication simply drop out of their partition.

## Predictors

23 candidate predictors (routine sleep-laboratory summary data) were reduced by **iterative variance-inflation-factor
(VIF) elimination in the training partition only**: at each step the candidate with the highest VIF was removed until
every VIF ≤ 10. 6 candidates were removed:

| Step | Removed | VIF at removal |
|---|---|---|
| 1 | `TWT %TIB` | 330,298.7 |
| 2 | `Stage N1N2 % TST` | 15,892.2 |
| 3 | `Sleep efficiency %` | 1,245.9 |
| 4 | `TST` | 153.1 |
| 5 | `Supine_%` | 94.6 |
| 6 | `LMS_total_I` | 61.5 |

The final model uses these **17 predictors, in this order** (the column names are those expected by `predict.py`):

| # | Column | Predictor | Unit / coding | Standardized LDA coefficient |
|---|---|---|---|---|
| 1 | `age` | Age | years | -0.393 |
| 2 | `sex` | Sex | 0 = male, 1 = female | -0.038 |
| 3 | `BMI` | Body mass index | kg/m^2 | +0.090 |
| 4 | `neckcir_sitting` | Neck circumference | cm, sitting | -0.437 |
| 5 | `wasistcir` | Waist circumference | cm | +0.569 |
| 6 | `PSQI` | Pittsburgh Sleep Quality Index (global) | PSQI global score, 0-21 | +1.113 |
| 7 | `TIB` | Time in bed | minutes | -0.126 |
| 8 | `WASO %TIB` | Wake after sleep onset | fraction of TIB, 0-1 | -0.138 |
| 9 | `Sleep Latency` | Sleep latency | minutes | +0.171 |
| 10 | `REM Latency` | Stage R latency | minutes | +0.254 |
| 11 | `Stage N3 Sleep % TST` | Stage N3 sleep | fraction of TST, 0-1 | +0.092 |
| 12 | `REM sleep % TST` | Stage R sleep | fraction of TST, 0-1 | +0.021 |
| 13 | `Total AHI_Total` | Apnea-hypopnea index | events/hour | -0.283 |
| 14 | `HI_total` | Hypopnea index | events/hour | +0.051 |
| 15 | `LowestO2SatInTIB` | Lowest SpO2 in TIB | % (SpO2 nadir) | +0.043 |
| 16 | `Lateral_%` | Lateral sleeping position | % of time in lateral position, 0-100 | -0.112 |
| 17 | `PLMS_total_I` | Periodic limb movements in sleep index | events/hour | -0.117 |

Units matter: `WASO %TIB`, `Stage N3 Sleep % TST` and `REM sleep % TST` are **fractions (0–1)**, whereas `Lateral_%`
is a **percentage (0–100)**, as in the training data. `predict.py` rejects fractions above 1 and warns when `Lateral_%`
looks like a fraction. Positive coefficients increase the predicted probability (per training-set SD).

## Modelling pipeline

* 11 candidate algorithms (ShrinkageLDA, ElasticNetLogistic, LogisticRegression, QuadraticLogistic, HistGradientBoosting, RBF_SVM, ExtraTrees, XGBoost, LightGBM, CatBoost, RandomForest) were compared by repeated nested cross-validation
  in the training partition: 5 outer folds × 3 repeats,
  3 inner folds, Optuna TPE with 60 trials per optimization.
  Standardization and class-imbalance handling were fitted inside the training portion of each split only.
* The algorithm with the highest out-of-fold (OOF) AUROC was selected as prespecified: **shrinkage linear discriminant
  analysis** (OOF AUROC 0.797). It was retuned on the full training partition
  (5-fold CV) and refitted: random oversampling to a minority:majority ratio of
  0.5, shrinkage = 0.01, solver `lsqr`.
* Operating threshold: **0.2458902**, the threshold giving sensitivity 0.80 in the training OOF predictions
  (the Youden-index threshold, 0.2455, is almost identical). A record is flagged if p ≥ threshold.
  Model and threshold were fixed before the hold-out and external data were evaluated; no recalibration.

## Performance (threshold 0.2459; 95% CIs: AUROC 2,000 bootstrap resamples, proportions Wilson)

| Data set | n | Prevalence | AUROC | AUPRC | Sensitivity | Specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|---|
| Development (training OOF) | 2,186 | 9.2% | 0.797 (0.765–0.829) | 0.341 | 0.802 (0.742–0.851) | 0.658 (0.637–0.679) | 0.193 (0.168–0.221) | 0.970 (0.960–0.978) |
| Internal hold-out (KUAH) | 543 | 9.6% | 0.786 (0.719–0.842) | 0.290 | 0.808 (0.681–0.892) | 0.623 (0.580–0.665) | 0.185 (0.140–0.241) | 0.968 (0.943–0.983) |
| External validation (CNUH) | 173 | 39.3% | 0.721 (0.639–0.798) | 0.652 | 0.706 (0.589–0.801) | 0.590 (0.495–0.680) | 0.527 (0.426–0.627) | 0.756 (0.653–0.836) |

The external sample was enriched for the outcome and excluded intermediate BDI-II scores, so its PPV and NPV do not
represent an unselected sleep-clinic population, and its AUROC may differ across the full symptom spectrum.

## Using the model

```bash
pip install -r requirements.txt          # numpy and pandas are enough for the default mode
python predict.py example_input.csv predictions.csv            # parameters from model/model_parameters.json
python predict.py example_input.csv predictions.csv --joblib   # same result from the scikit-learn pipeline
```

The input CSV needs the 17 predictor columns above (extra columns such as an ID are kept in the output). The output
adds `prob` (predicted probability) and `flag` (1 if `prob` ≥ 0.2459, else 0). Records with any missing
predictor receive no probability or flag, as in the primary analysis.

Files:

* `model/model_parameters.json` – feature order and units, scaler means/SDs, LDA coefficients and intercept, thresholds,
  VIF selection table, hyperparameters and software versions. The probability is
  `p = 1 / (1 + exp(-(intercept + Σ coef_j · (x_j − mean_j) / sd_j)))`, so the model can be reimplemented without Python.
* `model/final_shrinkage_lda.joblib` – the fitted imbalanced-learn pipeline (scaler → random oversampler → LDA). Load it
  with the scikit-learn / imbalanced-learn versions in `requirements.txt`. The oversampler's record of which training
  rows it duplicated (`sample_indices_`) was removed; it is not used for prediction and predictions are identical.
  Only load pickle files from sources you trust.
* `predict.py`, `example_input.csv` (3 synthetic records).

## Training the model

`code/` contains the two scripts that build the model; figure, table and secondary-analysis scripts of the paper are
not included. They need the (non-public) cohort data, one CSV per cohort with one row per participant, an identifier
column `number`, the outcome `DEP label` (0/1) and the 23 candidate predictors (units as above). Python 3.10.16,
packages in `requirements.txt`.

```
python code/preprocess.py --dev development.csv --ext external.csv --out work
python code/train.py --work work --out results
```

1. `preprocess.py` – outcome and predictor checks, complete-case exclusion on the 23 candidates, development split
   (the fixed split in optional `set`/`order` columns, otherwise a new stratified 80:20 split with random_state 42),
   and iterative VIF ≤ 10 elimination in the training set → `work/selected_features.json`,
   `work/vif_selection.csv`. Repeat records must be resolved beforehand (the paper kept the most recent PSG).
2. `train.py` – the model-training part of the paper's analysis script, unchanged: comparison of 11 algorithms by
   repeated nested CV (5 × 3 outer, 3 inner folds, 60 Optuna trials; imbalance handling tuned jointly), final tuning
   and refit of the best algorithm on the training set, thresholds from its training OOF predictions, and scoring of
   the hold-out and external cohorts. `--algorithms ShrinkageLDA` runs the selected algorithm only (about a minute;
   the full comparison takes hours).

Run on the study data with the paper's fixed split, these scripts reproduce the released model exactly (identical
selected predictors, OOF predictions, hyperparameters, thresholds and predicted probabilities).
`build_release.py` regenerates `model/`, this README, `requirements.txt` and `.gitignore` from the analysis outputs and
checks the exported parameters against the pipeline.

## Citation

Please cite the article above; the journal reference will be added here on publication.

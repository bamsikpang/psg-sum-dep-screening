"""Build the GitHub release of the final model (run in psg_env_original after the analysis; does not refit anything).

Reads (all in the analysis folder one level up; none of them is copied except the analysis scripts):
  results/ANALYSIS_METADATA.json, results/models/FINAL_<algorithm>_M4.joblib, selected_features.json,
  results_tables/VIF_SELECTION.csv, MODEL_SPECIFICATION.csv, TABLE3_ALGORITHMS.csv, TABLE4_FINAL_PERFORMANCE.csv,
  results/csv/DATA_SPLIT_SUMMARY.csv, results/csv/FINAL_PREDICTIONS_Internal_Holdout.csv (verification only)
Writes (this folder): model/, code/, requirements.txt, README.md, .gitignore
Operating threshold = sensitivity-0.80 threshold from training-set OOF predictions (02_final_analysis.py SELECTED).
All counts and performance numbers in README.md and model_parameters.json are read from the files above.
The release contains NO patient-level data.
"""
import copy
import importlib.metadata as md
import json
import platform
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, TAB = ROOT / "results", ROOT / "results_tables"
OPERATING = "Sensitivity_0.80"

meta = json.load(open(RES / "ANALYSIS_METADATA.json", encoding="utf-8"))
sel = json.load(open(ROOT / "selected_features.json", encoding="utf-8"))
ALGO, FEATS = meta["selected_algorithm"], meta["selected_features"]
CANDS, REMOVED = sel["candidates"], sel["removed_in_order"]
assert ALGO == "ShrinkageLDA"
assert FEATS == sel["selected_features"] == [c for c in CANDS if c not in REMOVED]
assert meta["feature_count"] == len(FEATS)
vif = pd.read_csv(TAB / "VIF_SELECTION.csv", encoding="utf-8-sig")
assert vif["Selected"].sum() == len(FEATS) and len(vif) == len(CANDS)
assert vif.loc[vif["Selected"], "VIF_final_model"].max() <= sel["vif_cutoff"]
N_CAND, N_SEL = len(CANDS), len(FEATS)

split = pd.read_csv(RES / "csv" / "DATA_SPLIT_SUMMARY.csv", encoding="utf-8-sig").set_index("Dataset")
N_TR, N_HO, N_EXT = (int(split.loc[k, "N"]) for k in ["KUAH_training", "KUAH_internal_holdout", "CNUH_external"])
perf = pd.read_csv(TAB / "TABLE4_FINAL_PERFORMANCE.csv", encoding="utf-8-sig").set_index("Dataset")
assert np.allclose(perf["Threshold"], meta["all_thresholds"][OPERATING])
assert [int(perf.loc[k, "N"]) for k in ["Development OOF", "Internal hold-out", "External"]] == [N_TR, N_HO, N_EXT]
algos = pd.read_csv(TAB / "TABLE3_ALGORITHMS.csv", encoding="utf-8-sig")
spec = pd.read_csv(TAB / "MODEL_SPECIFICATION.csv", encoding="utf-8-sig").set_index("Predictor")

# ------------------------------------------------------------------ model
src = RES / "models" / f"FINAL_{ALGO}_M4.joblib"
pipe = joblib.load(src)
sc, lda = pipe.named_steps["scaler"], pipe.named_steps["model"]
assert list(sc.feature_names_in_) == FEATS
bp = meta["best_hyperparameters"]
assert (lda.solver, lda.shrinkage) == ("lsqr", bp["shrinkage"])
# The fitted RandomOverSampler keeps `sample_indices_`, the training-row positions it duplicated, which encode which
# training rows were outcome-positive. It is not used for prediction (samplers are skipped by predict_proba), so the
# released copy drops it. Everything else in the pipeline is aggregate (means, variances, class means, covariance).
rel = copy.deepcopy(pipe)
smp = rel.named_steps["sampler"]
if hasattr(smp, "sample_indices_"):
    del smp.sample_indices_
(HERE / "model").mkdir(exist_ok=True)
joblib.dump(rel, HERE / "model" / "final_shrinkage_lda.joblib")

thr = meta["all_thresholds"]
UNITS = {  # unit / coding of each predictor as stored in the training data (checked against training ranges)
    "age": "years", "sex": "0 = male, 1 = female", "BMI": "kg/m^2", "neckcir_sitting": "cm, sitting",
    "wasistcir": "cm", "PSQI": "PSQI global score, 0-21", "TIB": "minutes",
    "WASO %TIB": "fraction of TIB, 0-1", "Sleep Latency": "minutes", "REM Latency": "minutes",
    "Stage N3 Sleep % TST": "fraction of TST, 0-1", "REM sleep % TST": "fraction of TST, 0-1",
    "Total AHI_Total": "events/hour", "HI_total": "events/hour", "LowestO2SatInTIB": "% (SpO2 nadir)",
    "Lateral_%": "% of time in lateral position, 0-100", "PLMS_total_I": "events/hour",
}
LABEL = {"age": "Age", "sex": "Sex", "BMI": "Body mass index", "neckcir_sitting": "Neck circumference",
         "wasistcir": "Waist circumference", "PSQI": "Pittsburgh Sleep Quality Index (global)", "TIB": "Time in bed",
         "WASO %TIB": "Wake after sleep onset", "Sleep Latency": "Sleep latency", "REM Latency": "Stage R latency",
         "Stage N3 Sleep % TST": "Stage N3 sleep", "REM sleep % TST": "Stage R sleep",
         "Total AHI_Total": "Apnea-hypopnea index", "HI_total": "Hypopnea index",
         "LowestO2SatInTIB": "Lowest SpO2 in TIB", "Lateral_%": "Lateral sleeping position",
         "PLMS_total_I": "Periodic limb movements in sleep index"}
assert set(UNITS) == set(FEATS) == set(LABEL)

pyver = platform.python_version()
params = {
    "model": f"Shrinkage linear discriminant analysis (scikit-learn LinearDiscriminantAnalysis, solver='{lda.solver}', "
             f"shrinkage={lda.shrinkage}), trained after standardization and class-imbalance handling "
             f"({bp.get('imbalance_method')}, sampling_strategy={bp.get('sampling_strategy')}) of the training data",
    "outcome": "Clinically significant depressive symptoms (development: SCL-90-R Depression T score >= 63; "
               "external validation: BDI-II >= 20)",
    "predictor_selection": {
        "rule": f"iterative VIF elimination (remove highest VIF until all VIF <= {sel['vif_cutoff']:g}), "
                f"{sel['selection_data']} only",
        "n_candidates": N_CAND, "n_selected": N_SEL,
        "summary": f"{N_SEL} of {N_CAND} candidate predictors retained",
        "candidates": CANDS, "removed_in_order": REMOVED,
        "vif_table": [{k: (None if pd.isna(v) else (bool(v) if k == "Selected" else v)) for k, v in r.items()}
                      for r in vif.to_dict("records")],
    },
    "features_in_order": FEATS,
    "feature_units": UNITS,
    "scaler_mean": sc.mean_.tolist(),
    "scaler_scale": sc.scale_.tolist(),
    "lda_coef": lda.coef_.ravel().tolist(),
    "lda_intercept": float(lda.intercept_[0]),
    "probability": "p = 1 / (1 + exp(-(intercept + sum(coef_j * (x_j - mean_j) / scale_j))))",
    "operating_threshold": thr[OPERATING],
    "operating_threshold_rule": "threshold giving sensitivity 0.80 in development training-set out-of-fold "
                                "predictions; flag if p >= threshold",
    "other_development_thresholds": {k: v for k, v in thr.items() if k != OPERATING},
    "sex_coding": {"0": "male", "1": "female"},
    "best_hyperparameters": bp,
    "software": {"python": pyver, **{p: md.version(p) for p in
                                     ["scikit-learn", "imbalanced-learn", "numpy", "pandas", "joblib", "scipy"]}},
}
json.dump(params, open(HERE / "model" / "model_parameters.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# ------------------------------------------------------------------ training code (no data)
# code/ holds only the preprocessing and training scripts (preprocess.py, train.py), maintained in this folder;
# figure, table and secondary-analysis scripts of the paper are not released.
CODE = ["preprocess.py", "train.py"]
for f in CODE:
    assert (HERE / "code" / f).exists(), f"code/{f} missing"
for stale in (HERE / "code").iterdir():
    if stale.name not in CODE:
        if stale.is_dir():
            shutil.rmtree(stale)
        else:
            stale.unlink()

# ------------------------------------------------------------------ requirements (versions in this environment)
PRED = ["numpy", "pandas"]
JOBLIB = ["scikit-learn", "imbalanced-learn", "joblib", "scipy"]
ANALYSIS = ["optuna", "xgboost", "lightgbm", "catboost"]
pin = lambda ps: "\n".join(f"{p}=={md.version(p)}" for p in ps)
(HERE / "requirements.txt").write_text(
    f"# Versions installed in the environment used for the analysis (Python {pyver}).\n"
    f"# predict.py, default parameter-file mode\n{pin(PRED)}\n"
    f"# predict.py --joblib (the pickled pipeline should be loaded with these exact versions)\n{pin(JOBLIB)}\n"
    f"# training the model (code/preprocess.py, code/train.py; also needs the packages above)\n{pin(ANALYSIS)}\n",
    encoding="utf-8")
(HERE / ".gitignore").write_text(
    "# never commit data or analysis outputs\ndata/\nresults/\nresults_tables/\nfigures/\n*.xlsx\n*.xls\n"
    "work/\n*.csv\n!example_input.csv\npredictions*.csv\n__pycache__/\n*.pyc\n.ipynb_checkpoints/\n", encoding="utf-8")

# ------------------------------------------------------------------ verification: JSON formula == pipeline == saved
ho = pd.read_csv(RES / "csv" / "FINAL_PREDICTIONS_Internal_Holdout.csv")
X = ho[FEATS].to_numpy(float)
p_json = expit(params["lda_intercept"] + ((X - sc.mean_) / sc.scale_) @ lda.coef_.ravel())
p_pipe = pipe.predict_proba(ho[FEATS])[:, 1]
p_rel = joblib.load(HERE / "model" / "final_shrinkage_lda.joblib").predict_proba(ho[FEATS])[:, 1]
d1, d2, d3 = (float(np.abs(a - b).max()) for a, b in [(p_json, p_pipe), (p_pipe, ho["prob"]), (p_rel, p_pipe)])
assert max(d1, d2) < 1e-9 and d3 == 0.0, (d1, d2, d3)
assert np.allclose(spec.loc[FEATS, "Standardized_coefficient"], lda.coef_.ravel())
ex = pd.read_csv(HERE / "example_input.csv")
assert [c for c in ex.columns if c != "id"] == FEATS, "example_input.csv must hold exactly the selected predictors"
print(f"verification passed on {len(ho)} hold-out records: max|JSON-pipeline| = {d1:.2e}, "
      f"max|pipeline-saved| = {d2:.2e}, released joblib identical")
print("example probabilities:", np.round(pipe.predict_proba(ex[FEATS])[:, 1], 4))

# ------------------------------------------------------------------ README
f3 = lambda v: f"{v:.3f}"
def ci(r, k):
    lo, hi = ("AUROC_CI_low", "AUROC_CI_high") if k == "AUROC" else (f"{k}_low", f"{k}_high")
    return f"{f3(r[k])} ({f3(r[lo])}–{f3(r[hi])})"
perf_rows = "\n".join(
    f"| {name} | {int(r['N']):,} | {r['Prevalence'] * 100:.1f}% | {ci(r, 'AUROC')} | {f3(r['AUPRC'])} | "
    f"{ci(r, 'Sensitivity')} | {ci(r, 'Specificity')} | {ci(r, 'PPV')} | {ci(r, 'NPV')} |"
    for name, r in [("Development (training OOF)", perf.loc["Development OOF"]),
                    ("Internal hold-out (KUAH)", perf.loc["Internal hold-out"]),
                    ("External validation (CNUH)", perf.loc["External"])])
feat_rows = "\n".join(
    f"| {i} | `{f}` | {LABEL[f]} | {UNITS[f]} | {spec.loc[f, 'Standardized_coefficient']:+.3f} |"
    for i, f in enumerate(FEATS, 1))
vif_rows = "\n".join(
    f"| {int(r['Step'])} | `{r['Candidate']}` | {r['VIF_at_removal']:,.1f} |"
    for _, r in vif.dropna(subset=["Step"]).sort_values("Step").iterrows())
top = algos.iloc[0]
assert top["Algorithm"] == ALGO
pos = {k: int(split.loc[k, "Positive_N"]) for k in split.index}
README = f"""# Sleep-laboratory screening model for elevated depressive symptoms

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
| Korea University Anam Hospital (KUAH), de-duplicated (most recent PSG per participant) | development | {N_TR + N_HO:,} | {pos['KUAH_training'] + pos['KUAH_internal_holdout']} |
| &nbsp;&nbsp;KUAH training partition | model, predictor and threshold selection | {N_TR:,} | {pos['KUAH_training']} |
| &nbsp;&nbsp;KUAH internal hold-out (fixed {meta['test_size']:.0%} split, random_state = {meta['random_state']}) | evaluation only | {N_HO:,} | {pos['KUAH_internal_holdout']} |
| Chonnam National University Hospital (CNUH) | external validation only | {N_EXT:,} | {pos['CNUH_external']} |

Primary analyses use complete cases on all {N_CAND} candidate predictors. The training/hold-out split is the one drawn in
the original analysis (`train_test_split`, random_state = {meta['random_state']}); records removed later by data
corrections or de-duplication simply drop out of their partition.

## Predictors

{N_CAND} candidate predictors (routine sleep-laboratory summary data) were reduced by **iterative variance-inflation-factor
(VIF) elimination in the training partition only**: at each step the candidate with the highest VIF was removed until
every VIF ≤ {sel['vif_cutoff']:g}. {N_CAND - N_SEL} candidates were removed:

| Step | Removed | VIF at removal |
|---|---|---|
{vif_rows}

The final model uses these **{N_SEL} predictors, in this order** (the column names are those expected by `predict.py`):

| # | Column | Predictor | Unit / coding | Standardized LDA coefficient |
|---|---|---|---|---|
{feat_rows}

Units matter: `WASO %TIB`, `Stage N3 Sleep % TST` and `REM sleep % TST` are **fractions (0–1)**, whereas `Lateral_%`
is a **percentage (0–100)**, as in the training data. `predict.py` rejects fractions above 1 and warns when `Lateral_%`
looks like a fraction. Positive coefficients increase the predicted probability (per training-set SD).

## Modelling pipeline

* {len(algos)} candidate algorithms ({', '.join(algos['Algorithm'])}) were compared by repeated nested cross-validation
  in the training partition: {meta['outer_folds']} outer folds × {meta['outer_repeats']} repeats,
  {meta['inner_folds']} inner folds, Optuna TPE with {meta['optuna_trials_per_optimization']} trials per optimization.
  Standardization and class-imbalance handling were fitted inside the training portion of each split only.
* The algorithm with the highest out-of-fold (OOF) AUROC was selected as prespecified: **shrinkage linear discriminant
  analysis** (OOF AUROC {f3(top['AUROC'])}). It was retuned on the full training partition
  ({meta['final_tuning_folds']}-fold CV) and refitted: random oversampling to a minority:majority ratio of
  {bp['sampling_strategy']}, shrinkage = {bp['shrinkage']}, solver `lsqr`.
* Operating threshold: **{thr[OPERATING]:.7f}**, the threshold giving sensitivity 0.80 in the training OOF predictions
  (the Youden-index threshold, {thr['Youden']:.4f}, is almost identical). A record is flagged if p ≥ threshold.
  Model and threshold were fixed before the hold-out and external data were evaluated; no recalibration.

## Performance (threshold {thr[OPERATING]:.4f}; 95% CIs: AUROC 2,000 bootstrap resamples, proportions Wilson)

| Data set | n | Prevalence | AUROC | AUPRC | Sensitivity | Specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|---|
{perf_rows}

The external sample was enriched for the outcome and excluded intermediate BDI-II scores, so its PPV and NPV do not
represent an unselected sleep-clinic population, and its AUROC may differ across the full symptom spectrum.

## Using the model

```bash
pip install -r requirements.txt          # numpy and pandas are enough for the default mode
python predict.py example_input.csv predictions.csv            # parameters from model/model_parameters.json
python predict.py example_input.csv predictions.csv --joblib   # same result from the scikit-learn pipeline
```

The input CSV needs the {N_SEL} predictor columns above (extra columns such as an ID are kept in the output). The output
adds `prob` (predicted probability) and `flag` (1 if `prob` ≥ {thr[OPERATING]:.4f}, else 0). Records with any missing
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
column `number`, the outcome `DEP label` (0/1) and the {N_CAND} candidate predictors (units as above). Python {pyver},
packages in `requirements.txt`.

```
python code/preprocess.py --dev development.csv --ext external.csv --out work
python code/train.py --work work --out results
```

1. `preprocess.py` – outcome and predictor checks, complete-case exclusion on the {N_CAND} candidates, development split
   (the fixed split in optional `set`/`order` columns, otherwise a new stratified 80:20 split with random_state 42),
   and iterative VIF ≤ {sel['vif_cutoff']:g} elimination in the training set → `work/selected_features.json`,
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
"""
(HERE / "README.md").write_text(README, encoding="utf-8")
print("wrote README.md, requirements.txt, .gitignore, model/, code/")

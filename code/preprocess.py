"""Step 1 – analysis cohorts and VIF-based predictor selection.

Input (not distributed): one CSV per cohort with one row per participant and the columns
    number      participant identifier (any unique value)
    DEP label   outcome, 0/1 (development: SCL-90-R Depression T >= 63; external: BDI-II >= 20)
    the 23 candidate predictors listed in CANDIDATES (units: see README)
    set, order  optional, development file only: fixed split membership ('train' / 'holdout') and row order.
                The paper used a fixed 80:20 stratified split (random_state 42); without these columns the script
                draws a new stratified 80:20 split with the same seed, which will not reproduce the paper's members.
Duplicate records must already be resolved upstream (the paper kept the most recent PSG per participant).

Processing
  1. outcome check (0/1), numeric conversion of predictors
  2. complete-case exclusion on the 23 candidates (no imputation; outcomes are never imputed)
  3. development split (fixed, or stratified 80:20 with random_state 42)
  4. iterative VIF elimination in the TRAINING SET ONLY: VIF_j = 1 / (1 - R^2_j) from an OLS regression of candidate
     j on all other current candidates; the candidate with the highest VIF is removed and VIFs are recomputed until
     every VIF <= 10.

Usage
  python preprocess.py --dev development.csv --ext external.csv --out work
Outputs (in --out): development.csv (with set/order), external.csv, selected_features.json, vif_selection.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ID_COL, LABEL_COL = "number", "DEP label"
RANDOM_STATE, TEST_SIZE, VIF_CUTOFF = 42, 0.20, 10.0
CANDIDATES = ["age", "sex", "BMI", "neckcir_sitting", "wasistcir", "PSQI", "TIB", "TST", "TWT %TIB", "WASO %TIB",
              "Sleep Latency", "REM Latency", "Sleep efficiency %", "Stage N1N2 % TST", "Stage N3 Sleep % TST",
              "REM sleep % TST", "Total AHI_Total", "HI_total", "LowestO2SatInTIB", "Supine_%", "Lateral_%",
              "LMS_total_I", "PLMS_total_I"]


def clean(df: pd.DataFrame, name: str) -> pd.DataFrame:
    missing_cols = [c for c in [ID_COL, LABEL_COL] + CANDIDATES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name}: missing columns {missing_cols}")
    df = df.copy()
    y = pd.to_numeric(df[LABEL_COL], errors="raise")
    if y.isna().any() or not set(y.unique()) <= {0, 1}:
        raise ValueError(f"{name}: {LABEL_COL} must be 0/1 without missing values")
    df[LABEL_COL] = y.astype(int)
    for c in CANDIDATES:
        conv = pd.to_numeric(df[c], errors="coerce")
        bad = df[c].notna() & conv.isna()
        if bad.any():
            raise ValueError(f"{name}: non-numeric values in {c} ({int(bad.sum())} rows)")
        df[c] = conv
    if df[ID_COL].duplicated().any():
        raise ValueError(f"{name}: duplicated {ID_COL}; resolve repeat records first")
    n0 = len(df)
    df = df.dropna(subset=CANDIDATES).reset_index(drop=True)
    print(f"{name}: {n0} rows, {n0 - len(df)} excluded for missing predictors, {len(df)} retained "
          f"({int(df[LABEL_COL].sum())} with the outcome)")
    return df


def vifs(X: pd.DataFrame) -> pd.Series:
    A = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
    out = {}
    for j, c in enumerate(X.columns):
        y = A[:, j]
        Z = np.column_stack([np.ones(len(y)), np.delete(A, j, axis=1)])
        r2 = 1 - (y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]).var() / y.var()
        out[c] = np.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2)
    return pd.Series(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, help="development cohort CSV")
    ap.add_argument("--ext", required=True, help="external validation cohort CSV")
    ap.add_argument("--out", default="work", help="output folder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dev = clean(pd.read_csv(a.dev), "development")
    ext = clean(pd.read_csv(a.ext), "external")

    if {"set", "order"} <= set(dev.columns):
        print("development: using the fixed split in columns set/order")
    else:
        tr_idx, ho_idx = train_test_split(dev.index, test_size=TEST_SIZE, stratify=dev[LABEL_COL],
                                          random_state=RANDOM_STATE)
        dev["set"] = "train"
        dev.loc[ho_idx, "set"] = "holdout"
        dev["order"] = 0
        dev.loc[tr_idx, "order"] = range(len(tr_idx))
        dev.loc[ho_idx, "order"] = range(len(ho_idx))
        print(f"development: new stratified {1 - TEST_SIZE:.0%}:{TEST_SIZE:.0%} split (random_state {RANDOM_STATE})")
    dev = dev.sort_values(["set", "order"], ascending=[False, True]).reset_index(drop=True)
    print(dev.groupby("set")[LABEL_COL].agg(N="size", cases="sum"))

    # ---- VIF elimination on the training set only
    X = dev.loc[dev["set"] == "train", CANDIDATES].astype(float)
    v0 = vifs(X)
    cur, log = list(CANDIDATES), []
    while True:
        v = vifs(X[cur])
        if v.max() <= VIF_CUTOFF:
            break
        log.append({"Step": len(log) + 1, "Candidate": v.idxmax(), "VIF_at_removal": v.max()})
        cur.remove(v.idxmax())
    vf = vifs(X[cur])
    tab = pd.DataFrame({"Candidate": CANDIDATES, "VIF_all_23": v0.values})
    tab = tab.merge(pd.DataFrame(log, columns=["Step", "Candidate", "VIF_at_removal"]), on="Candidate", how="left")
    tab["Selected"] = tab["Candidate"].isin(cur)
    tab["VIF_final_model"] = tab["Candidate"].map(vf)

    cols = [ID_COL, "set", "order", LABEL_COL] + CANDIDATES
    dev[cols].to_csv(out / "development.csv", index=False)
    ext[[ID_COL, LABEL_COL] + CANDIDATES].to_csv(out / "external.csv", index=False)
    tab.to_csv(out / "vif_selection.csv", index=False)
    json.dump({"vif_cutoff": VIF_CUTOFF, "selection_data": f"development training set (n = {len(X)})",
               "candidates": CANDIDATES, "removed_in_order": [r["Candidate"] for r in log], "selected_features": cur},
              open(out / "selected_features.json", "w"), indent=1)
    print(f"removed (in order): {[r['Candidate'] for r in log]}")
    print(f"selected {len(cur)} predictors; max VIF {vf.max():.2f}")


if __name__ == "__main__":
    main()

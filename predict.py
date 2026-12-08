"""Apply the final model to new sleep-laboratory records.

usage:  python predict.py input.csv output.csv [--joblib]

input.csv must contain the 17 predictor columns listed in model/model_parameters.json
(names, units and coding in README.md). Records with any missing predictor get no flag (prob = NaN),
as in the primary analysis. By default the probability is computed from the plain parameters in
model_parameters.json (numpy only); --joblib uses the saved scikit-learn pipeline instead.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = json.load(open(HERE / "model" / "model_parameters.json", encoding="utf-8"))
FEATS = P["features_in_order"]
FRACTIONS = ["WASO %TIB", "Stage N3 Sleep % TST", "REM sleep % TST"]  # 0-1 in the training data
PERCENT = ["Lateral_%"]                                             # 0-100 in the training data


def predict(df: pd.DataFrame, use_joblib: bool = False) -> pd.DataFrame:
    missing_cols = [c for c in FEATS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"missing predictor columns: {missing_cols}")
    X = df[FEATS].apply(pd.to_numeric, errors="coerce")
    if (X[FRACTIONS] > 1).any().any():
        raise ValueError(f"{FRACTIONS} must be fractions between 0 and 1 (e.g. 0.12, not 12)")
    pc = X[PERCENT].dropna()
    if len(pc) and (pc <= 1).all().all():
        print("warning: Lateral_% looks like a fraction; it must be a percentage (0-100)")
    complete = X.notna().all(axis=1).to_numpy()
    prob = np.full(len(df), np.nan)
    if complete.any():
        if use_joblib:
            import joblib
            pipe = joblib.load(HERE / "model" / "final_shrinkage_lda.joblib")
            prob[complete] = pipe.predict_proba(X[complete])[:, 1]
        else:
            z = (X[complete].to_numpy(float) - np.array(P["scaler_mean"])) / np.array(P["scaler_scale"])
            prob[complete] = 1 / (1 + np.exp(-(P["lda_intercept"] + z @ np.array(P["lda_coef"]))))
    out = df.copy()
    out["prob"] = prob
    out["flag"] = np.where(complete, (prob >= P["operating_threshold"]).astype(float), np.nan)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    res = predict(pd.read_csv(sys.argv[1]), use_joblib="--joblib" in sys.argv)
    res.to_csv(sys.argv[2], index=False)
    print(f"{int(res['flag'].eq(1).sum())} flagged / {int(res['flag'].notna().sum())} complete records "
          f"(threshold {P['operating_threshold']:.3f}); {int(res['flag'].isna().sum())} records without a flag")

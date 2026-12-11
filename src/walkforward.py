"""Expanding-window walk-forward validation by quarter.
Computes rank-IC between predicted probability and realized forward return per
quarter. Positive rank-IC in most folds is the standard credibility check.
"""
import json, joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import src.config as cfg
from scipy.stats import spearmanr


def walkforward(min_train_rows: int = 5_000, max_folds: int = 20, solver: str = "lbfgs"):
    """Expanding-window walk-forward. Uses LogisticRegression with a fast solver
    to keep runtime reasonable; set min_train_rows higher for full-scale runs.
    """
    df = pd.read_parquet(cfg.DATA_PROC/"df_combined.parquet")
    spec = joblib.load(cfg.MODELS_DIR/"feature_spec.joblib")
    num_cols = spec["num_cols"]; tcol = spec["target_col"]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    df["quarter"] = df["Date"].dt.to_period("Q")
    quarters = sorted(df["quarter"].unique())
    results = []
    for qi, q in enumerate(quarters):
        train_mask = df["quarter"] < q
        test_mask  = df["quarter"] == q
        if train_mask.sum() < min_train_rows: continue
        X_tr = df.loc[train_mask, num_cols].fillna(0).astype(float)
        y_tr = df.loc[train_mask, tcol].astype(int)
        X_te = df.loc[test_mask, num_cols].fillna(0).astype(float)
        y_te = df.loc[test_mask, "fwd_ret"]
        if X_te.empty: continue
        scaler = StandardScaler(); X_tr_s = scaler.fit_transform(X_tr); X_te_s = scaler.transform(X_te)
        m = LogisticRegression(max_iter=150, class_weight="balanced", C=0.5, solver=solver)
        m.fit(X_tr_s, y_tr)
        p = m.predict_proba(X_te_s)[:,1]
        try:
            ic, pval = spearmanr(p, y_te)
            ic = float(ic) if ic is not None else 0.0
            pval = float(pval) if pval is not None else 1.0
        except Exception:
            ic, pval = 0.0, 1.0
        results.append({"quarter":str(q),"n":int(len(X_te)),"rank_ic":ic,"pval":pval,
                        "positive_rate":float((p>=0.55).mean())})
        print(f"  {q}: rank-IC = {ic:+.3f} (p={pval:.3f}), n={len(X_te):,}")
        if len(results) >= max_folds: break
    out = pd.DataFrame(results)
    out.to_csv(cfg.REPORTS/"walkforward_rank_ic.csv", index=False)
    if "rank_ic" in out.columns and len(out) > 0:
        pos = int((out["rank_ic"]>0).sum())
        print(f"Walk-forward done: {pos}/{len(out)} folds positive IC")
    else:
        print(f"Walk-forward done: {len(out)} folds")
    return out

if __name__ == "__main__":
    walkforward()

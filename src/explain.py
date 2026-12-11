"""SHAP explainability for the flagship model (XGBoost if available, else RF).
Saves global feature-importance summary to reports/shap_summary.csv.
"""
import json, joblib
import pandas as pd
import numpy as np
import src.config as cfg


def compute_shap_summary(max_rows: int = 30_000):
    try:
        import shap
    except ImportError:
        print("shap not installed; skipping. pip install shap"); return None
    models = joblib.load(cfg.MODELS_DIR/"models.joblib")
    spec = joblib.load(cfg.MODELS_DIR/"feature_spec.joblib")
    num_cols = spec["num_cols"]
    # prefer xgb
    m = models.get("xgb") or models.get("rf") or models.get("dt") or next(iter(models.values()))
    te = pd.read_parquet(cfg.DATA_PROC/"test.parquet")
    X = te[num_cols].fillna(0).astype(float).iloc[:max_rows]
    print(f"Computing SHAP values for {len(X):,} rows × {len(num_cols)} features …")
    if "xgb" in models or hasattr(m,"tree_") or hasattr(m,"get_booster"):
        explainer = shap.TreeExplainer(m)
    else:
        explainer = shap.KernelExplainer(m.predict_proba, shap.sample(X,200))
    sv = explainer.shap_values(X)
    if isinstance(sv,list): sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    s = pd.DataFrame({"feature":num_cols,"mean_abs_shap":mean_abs}).sort_values(
        "mean_abs_shap",ascending=False)
    s.to_csv(cfg.REPORTS/"shap_summary.csv",index=False)
    print(f"Top-10 features:"); print(s.head(10).to_string(index=False))
    return s

if __name__ == "__main__":
    compute_shap_summary()

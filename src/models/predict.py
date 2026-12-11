"""Score a feature frame (val or test) with all trained models; attach prob columns."""
import joblib
import pandas as pd
import numpy as np
import src.config as cfg

def predict(df: pd.DataFrame, flag_model: str = None, threshold: float = None):
    models = joblib.load(cfg.MODELS_DIR/"models.joblib")
    spec = joblib.load(cfg.MODELS_DIR/"feature_spec.joblib")
    num_cols = spec["num_cols"]; tcol = spec["target_col"]
    X = df[num_cols].fillna(0).astype(float)
    out = df.copy()
    for name, m in models.items():
        out[f"prob_{name}"] = m.predict_proba(X)[:,1]
    metrics = json_load()
    if flag_model is None:
        flag_model = metrics.get("best_model", next(iter(models)))
    if threshold is None:
        threshold = float(metrics.get("best_threshold", 0.50))
    out["prob"] = out[f"prob_{flag_model}"]
    out["signal"] = (out["prob"] >= threshold).astype(int)
    return out, (flag_model, threshold)

def json_load():
    import json
    fp = cfg.REPORTS/"metrics.json"
    if fp.exists(): return json.load(open(fp))
    return {}

if __name__ == "__main__":
    te = pd.read_parquet(cfg.DATA_PROC/"test.parquet")
    out, name = predict(te)
    print(f"Flagship model: {name}, signals: {out['signal'].sum():,} / {len(out):,}")
    out.to_parquet(cfg.DATA_PROC/"test_scored.parquet", index=False)

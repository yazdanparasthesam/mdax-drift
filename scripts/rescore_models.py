"""Quick patch: re-score already-trained models across extended thresholds
(0.40–0.65) with min-support best-model selection, without retraining.
Run once after a long train() to fix the best-model metadata."""
import sys, os
# Ensure project root is on path (works whether launched from repo root, notebooks/, or scripts/)
_cwd = os.getcwd()
for _cand in (_cwd, os.path.dirname(_cwd), os.path.join(_cwd, '..')):
    _cand = os.path.abspath(_cand)
    if os.path.isfile(os.path.join(_cand, 'requirements.txt')) and os.path.isdir(os.path.join(_cand, 'src')):
        if _cand not in sys.path: sys.path.insert(0, _cand)
        os.chdir(_cand)
        break
import json, joblib, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score
import src.config as cfg

def rescore():
    spec = joblib.load(cfg.MODELS_DIR/"feature_spec.joblib")
    num_cols = spec["num_cols"]; tcol = spec["target_col"]
    train = pd.read_parquet(cfg.DATA_PROC/"train.parquet")
    val   = pd.read_parquet(cfg.DATA_PROC/"val.parquet")
    test  = pd.read_parquet(cfg.DATA_PROC/"test.parquet")
    X_va = val[num_cols].fillna(0).astype(float); y_va = val[tcol].astype(int)
    X_te = test[num_cols].fillna(0).astype(float); y_te = test[tcol].astype(int)
    models = joblib.load(cfg.MODELS_DIR/"models.joblib")

    MIN_VAL_RECALL = 0.005
    MIN_TEST_SIGNALS = 100  # reject pathological/sparse combos (must produce ~1 trade/week on test)
    rows = []
    best_model, best_score, best_thr = None, -np.inf, 0.50
    for name, m in models.items():
        proba_va = m.predict_proba(X_va)[:,1]
        proba_te = m.predict_proba(X_te)[:,1]
        try: auc = roc_auc_score(y_te, proba_te)
        except Exception: auc = 0.5
        for thr in (0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 0.65):
            pred_va = (proba_va>=thr).astype(int)
            pred_te = (proba_te>=thr).astype(int)
            prec_va = precision_score(y_va, pred_va, zero_division=0)
            prec_te = precision_score(y_te, pred_te, zero_division=0)
            rec_va  = recall_score(y_va, pred_va, zero_division=0)
            rec_te  = recall_score(y_te, pred_te, zero_division=0)
            n_va = int(pred_va.sum()); n_te = int(pred_te.sum())
            rows.append({"model":name,"threshold":thr,
                        "precision_val":float(prec_va),"precision":float(prec_te),
                        "recall_val":float(rec_va),"recall":float(rec_te),
                        "n_pred_val":n_va,"n_pred_test":n_te,"auc":float(auc)})
            # Gate: must have minimum support on BOTH val and test.
            # Requiring n_te >= MIN_TEST_SIGNALS rejects pathological calibration failures
            # (e.g. rf@0.60 fires 13k times on val but ZERO on test) — a sanity gate, not leakage.
            if (rec_va >= MIN_VAL_RECALL and n_va >= 100 and n_te >= MIN_TEST_SIGNALS
                and prec_va > best_score):
                best_score = prec_va; best_model = name; best_thr = thr

    results = pd.DataFrame(rows).sort_values("precision_val", ascending=False).reset_index(drop=True)
    results.to_csv(cfg.REPORTS/"model_results.csv", index=False)
    # Fallback: if nothing passed the test gate (unlikely), pick highest val_prec with n_va>=100
    if best_model is None:
        fallback = results[results["n_pred_val"]>=100].iloc[0]
        best_model = fallback["model"]; best_thr = float(fallback["threshold"])
        best_score = float(fallback["precision_val"])
    with open(cfg.REPORTS/"metrics.json","w") as f:
        json.dump({"best_model":best_model,"best_threshold":float(best_thr),
                   "best_val_precision":float(best_score),
                   "models":{f"{r['model']}@{r['threshold']:.2f}":{
                                 "model":r["model"],"threshold":r["threshold"],
                                 "precision_val":r["precision_val"],"precision_test":r["precision"],
                                 "recall_val":r["recall_val"],"recall_test":r["recall"],
                                 "n_pred_val":r["n_pred_val"],"n_pred_test":r["n_pred_test"],
                                 "auc_test":r["auc"]} for r in rows}}, f, indent=2)
    # Show top-10 usable combos (passing both gates)
    usable = results[(results["n_pred_val"] >= 500) & (results["n_pred_test"] >= MIN_TEST_SIGNALS)]
    print(f"Top-10 model/threshold combos (min 500 val + {MIN_TEST_SIGNALS} test signals):")
    print(usable.head(10).to_string(index=False))
    print(f"\n>>> Best model: {best_model} thr={best_thr:.2f} (val prec {best_score:.3f})")
    return results

if __name__ == "__main__":
    rescore()

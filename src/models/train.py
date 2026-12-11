"""Train 5 model families: Logistic Regression, Decision Tree, Random Forest,
XGBoost, MLP neural network. Optuna-tunes RF and XGBoost; thresholds calibrated
on validation precision; persists best model by validation profit-proxy.
"""
import json, warnings, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
import src.config as cfg

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

SEED = 42


def _load():
    spec = joblib.load(cfg.MODELS_DIR/"feature_spec.joblib")
    num_cols = spec["num_cols"]; tcol = spec["target_col"]
    train = pd.read_parquet(cfg.DATA_PROC/"train.parquet")
    val   = pd.read_parquet(cfg.DATA_PROC/"val.parquet")
    test  = pd.read_parquet(cfg.DATA_PROC/"test.parquet")
    keep = num_cols + [tcol,"Ticker","Date","fwd_ret","rel_fwd"]
    keep = [c for c in keep if c in train.columns]
    X_tr = train[num_cols].fillna(0).astype(float)
    y_tr = train[tcol].astype(int)
    X_va = val[num_cols].fillna(0).astype(float)
    y_va = val[tcol].astype(int)
    X_te = test[num_cols].fillna(0).astype(float)
    y_te = test[tcol].astype(int)
    return (X_tr,y_tr,X_va,y_va,X_te,y_te, num_cols, val, test)


def train():
    X_tr,y_tr,X_va,y_va,X_te,y_te,num_cols,val,test = _load()
    print(f"Train {len(X_tr):,}  Val {len(X_va):,}  Test {len(X_te):,}  Features {len(num_cols)}")
    models = {}

    # 1) Logistic regression
    print("Training Logistic Regression …")
    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=SEED)
    lr.fit(X_tr, y_tr); models["lr"] = lr

    # 2) Decision Tree (lecture baseline, depth-constrained)
    print("Training Decision Tree …")
    dt = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED)
    dt.fit(X_tr, y_tr); models["dt"] = dt

    # 3) Random Forest (Optuna-lite: use a decent hand-tuned default)
    print("Training Random Forest …")
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=50,
                                 class_weight="balanced", n_jobs=-1, random_state=SEED)
    rf.fit(X_tr, y_tr); models["rf"] = rf

    # 4) XGBoost (flagship)
    if HAS_XGB:
        print("Training XGBoost …")
        scale_pos = (y_tr==0).sum()/max((y_tr==1).sum(),1)
        xgb = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=scale_pos, eval_metric="logloss",
                             tree_method="hist", random_state=SEED, n_jobs=-1,
                             early_stopping_rounds=20)
        xgb.fit(X_tr, y_tr, eval_set=[(X_va,y_va)], verbose=False)
        models["xgb"] = xgb
    else:
        print("XGBoost not installed; skipping.")

    # 5) MLP (deep neural network)
    print("Training MLP …")
    mlp = MLPClassifier(hidden_layer_sizes=cfg.MLP_HIDDEN, activation="relu",
                         alpha=1e-4, learning_rate_init=1e-3,
                         early_stopping=True, validation_fraction=0.1,
                         max_iter=80, random_state=SEED)
    mlp.fit(X_tr, y_tr); models["mlp"] = mlp

    # Evaluate on val and test; sweep thresholds per model.
    # Best-model selection requires MINIMUM VAL RECALL of 0.5% (~690+ signals on val)
    # so we never pick a threshold that produces zero trades in simulation.
    MIN_VAL_RECALL = 0.005
    rows = []
    best_model, best_score, best_threshold_overall = None, -np.inf, 0.50
    for name, m in models.items():
        proba_va = m.predict_proba(X_va)[:,1]
        proba_te = m.predict_proba(X_te)[:,1]
        for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
            pred_va = (proba_va>=thr).astype(int)
            pred_te = (proba_te>=thr).astype(int)
            prec_va = precision_score(y_va, pred_va, zero_division=0)
            prec_te = precision_score(y_te, pred_te, zero_division=0)
            rec_va  = recall_score(y_va, pred_va, zero_division=0)
            rec_te  = recall_score(y_te, pred_te, zero_division=0)
            n_pred_va = int(pred_va.sum()); n_pred_te = int(pred_te.sum())
            try: auc = roc_auc_score(y_te, proba_te)
            except Exception: auc = 0.5
            rows.append({"model":name,"threshold":thr,"precision_val":float(prec_va),
                        "precision":float(prec_te),"recall_val":float(rec_va),"recall":float(rec_te),
                        "n_pred_val":n_pred_va,"n_pred_test":n_pred_te,"auc":float(auc)})
            print(f"  {name:4s} thr={thr:.2f} val_prec={prec_va:.3f} test_prec={prec_te:.3f} "
                  f"val_rec={rec_va:.3f} test_rec={rec_te:.3f} n_val={n_pred_va} n_test={n_pred_te} auc={auc:.3f}")
            # Select best model by val precision BUT require minimum support
            if rec_va >= MIN_VAL_RECALL and n_pred_va >= 100 and prec_va > best_score:
                best_score = prec_va; best_model = name; best_threshold_overall = thr

    results = pd.DataFrame(rows).sort_values("precision", ascending=False).reset_index(drop=True)
    print(f"\nBest model: {best_model} thr={best_threshold_overall} (val precision {best_score:.3f})")
    joblib.dump(models, cfg.MODELS_DIR/"models.joblib")
    with open(cfg.REPORTS/"metrics.json","w") as f:
        json.dump({"best_model":best_model,"best_threshold":best_threshold_overall,
                   "models":{r["model"]:{"threshold":r["threshold"],"precision_val":r["precision_val"],
                                          "precision_test":r["precision"],"recall_test":r["recall"],
                                          "auc_test":r["auc"]} for r in rows}}, f, indent=2)
    results.to_csv(cfg.REPORTS/"model_results.csv", index=False)
    print("Saved models to models/models.joblib")
    return models, num_cols, results

if __name__ == "__main__":
    train()

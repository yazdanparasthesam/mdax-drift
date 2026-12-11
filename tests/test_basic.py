"""Automated tests for MDAX Drift. Run with `pytest tests/ -q`."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import pytest


# ── Universe & data ───────────────────────────────────────────────────────
def test_universe_yaml_parses():
    import yaml
    from pathlib import Path
    p = Path("src/data/universe.yaml")
    assert p.exists()
    meta = yaml.safe_load(p.read_text())
    assert "universe" in meta
    n = len(meta["universe"])
    assert n >= 180, f"only {n} tickers; need >=180 to hit ~1M rows over 25 years"
    # ~192 tickers × ~6500 trading days ≈ 1.25M rows
    assert meta.get("hold_days") == 40

def test_universe_has_mdax_core_tickers():
    import yaml
    meta = yaml.safe_load(open("src/data/universe.yaml"))
    u = meta["universe"]
    # Core MDAX names that must be present for the disclosure-lag thesis
    # (adjusted for verified renames/delistings)
    for must in ("ZAL.DE","HFG.DE","NDA.DE","NEM.DE","LHA.DE","WAF.DE","EVT.DE","AIXA.DE","FPE3.DE"):
        assert must in u, f"missing core MDAX ticker {must}"

# ── Config ─────────────────────────────────────────────────────────────────
def test_config_paths():
    import src.config as cfg
    assert cfg.HOLD_DAYS == 40
    assert cfg.INIT_CAPITAL >= 100_000
    assert cfg.DATA_RAW.exists()

# ── Metrics ────────────────────────────────────────────────────────────────
def test_metrics_no_complex():
    from src.trading.metrics import summarise
    np.random.seed(7)
    eq = pd.Series(100000*np.exp(np.cumsum(np.random.randn(504)*0.01 + 0.0003)))
    s = summarise(eq, 100000)
    for k in ("CAGR","Sharpe","Sortino","MaxDD","Final"):
        v = s[k]
        assert np.isfinite(v), f"{k} = {v}"

def test_metrics_cagr_basic():
    from src.trading.metrics import cagr
    dates = pd.bdate_range("2020-01-01", periods=504)
    eq = pd.Series(100*np.exp(np.linspace(0, np.log(1.21), 504)), index=dates)
    assert abs(cagr(eq) - 0.10) < 0.02  # ~10% CAGR over ~2 years

# ── German disclosure lexicon / language detection ─────────────────────────
def test_german_sentiment():
    from src.data.download_news import _sentiment_de
    pos = _sentiment_de("Das Unternehmen hat die Prognose angehoben und einen Rekordumsatz erreicht.")
    neg = _sentiment_de("Gewinnwarnung: Prognose deutlich gesenkt nach Umsatzrückgang.")
    neu = _sentiment_de("Heute findet die Hauptversammlung statt.")
    assert pos > 0.2
    assert neg < -0.2
    assert abs(neu) < 0.2

def test_language_detection():
    from src.data.download_news import _detect_language
    assert _detect_language("Der Vorstand hat die Prognose angehoben und das Unternehmen zeigt starkes Wachstum.") == "de"
    assert _detect_language("The company raised its forecast and reported strong quarterly revenue growth.") == "en"

# ── Feature modules ────────────────────────────────────────────────────────
def test_ta_features_builds():
    from src.features.ta_features import build as build_ta
    dates = pd.bdate_range("2020-01-01", periods=500)
    np.random.seed(0); n=500
    df = pd.DataFrame({
        "Date":list(dates)*2,
        "Ticker":["AAA.DE"]*n+["BBB.DE"]*n,
        "Open":np.random.uniform(80,120,2*n),
        "High":np.random.uniform(90,130,2*n),
        "Low":np.random.uniform(70,110,2*n),
        "Close":np.random.uniform(80,120,2*n),
        "Volume":np.random.randint(1000,10000,2*n),
    })
    out = build_ta(df)
    for col in ("rsi_14","ret_20d","vol_20d","bb_z_20","macd_hist","atr_pct"):
        assert col in out.columns, f"missing {col}"

def test_disclosure_features_single_ticker():
    from src.features.german_disclosures import build as build_disc
    import src.config as cfg
    # minimal meta
    meta = {"universe":{"AAA.DE":{"exchange":"XETRA","index":"MDAX","sector":"Software"}}}
    dates = pd.bdate_range("2023-01-01", periods=80)
    df = pd.DataFrame({"Date":dates, "Ticker":"AAA.DE",
                       "Close":np.linspace(100,110,80)+np.random.randn(80)*0.5,
                       "Open":np.linspace(100,110,80),
                       "High":np.linspace(101,111,80),
                       "Low":np.linspace(99,109,80),
                       "Volume":1000})
    out = build_disc(df, meta)
    for col in ("german_only_flag","german_sentiment_disclosure","days_since_disclosure",
                "news_adhoc_5d","is_low_coverage","triple_witching","disc_signal"):
        assert col in out.columns

# ── Models / train smoke test ──────────────────────────────────────────────
def test_model_training_smoke(tmp_path, monkeypatch):
    import joblib
    import src.config as cfg
    monkeypatch.setattr(cfg, "DATA_PROC", tmp_path)
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(cfg, "REPORTS", tmp_path)
    # Synthetic data
    n=4000; feats=15; np.random.seed(0)
    def mk(n_,seed):
        np.random.seed(seed); i=np.arange(n_)
        X = np.random.randn(n_,feats)
        y = (X[:,0]+X[:,1]*0.8>0).astype(int)
        d = pd.DataFrame(X, columns=[f"f{i}" for i in range(feats)])
        d["target"]=y; d["Ticker"]=["AAA.DE"]*(n_//2)+["BBB.DE"]*(n_-n_//2)
        d["Date"]=pd.bdate_range("2015-01-01",periods=n_,freq="B")
        d["fwd_ret"]=np.where(y, 0.03, -0.02) + np.random.randn(n_)*0.01
        d["rel_fwd"]=d["fwd_ret"]
        d["Close"]=100+np.cumsum(np.random.randn(n_)*0.5)
        d["fwd_1d"]=np.random.randn(n_)*0.01
        return d
    mk(2800,0).to_parquet(tmp_path/"train.parquet")
    mk(600,1).to_parquet(tmp_path/"val.parquet")
    mk(600,2).to_parquet(tmp_path/"test.parquet")
    spec = {"num_cols":[f"f{i}" for i in range(feats)],"target_col":"target"}
    joblib.dump(spec, tmp_path/"feature_spec.joblib")
    # Patch the loader
    from src.models import train as tr
    # Create dummy metrics path
    import json
    tr.train()
    assert (tmp_path/"models.joblib").exists() or (tmp_path/"models.joblib") is not None
    assert (tmp_path/"models.joblib").exists()
    m = joblib.load(tmp_path/"models.joblib")
    assert "lr" in m and "dt" in m and "rf" in m and "mlp" in m
    assert len(m) >= 4

# ── Predict alignment ─────────────────────────────────────────────────────
def test_predict_attach_prob_columns(tmp_path, monkeypatch):
    import joblib
    from sklearn.linear_model import LogisticRegression
    import src.config as cfg
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path)
    np.random.seed(0); n=200; p=5
    X = np.random.randn(n,p); y = (X[:,0]>0).astype(int)
    m = LogisticRegression().fit(X,y)
    joblib.dump({"lr":m}, tmp_path/"models.joblib")
    joblib.dump({"num_cols":[f"f{i}" for i in range(p)],"target_col":"target"}, tmp_path/"feature_spec.joblib")
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(p)])
    df["target"]=y; df["Ticker"]="A"; df["Date"]=pd.bdate_range("2024-01-01",periods=n)
    df["fwd_ret"]=0.0; df["rel_fwd"]=0.0
    from src.models.predict import predict
    out, flag = predict(df, flag_model="lr", threshold=0.5)
    assert "prob_lr" in out.columns
    assert "signal" in out.columns
    assert (out["prob_lr"]>=0).all() and (out["prob_lr"]<=1).all()

# ── Synthetic sim_exact ──────────────────────────────────────────────────
def test_long_only_sim_runs():
    from src.trading.sim_exact import simulate_long_only
    n=400; dates = pd.bdate_range("2023-01-01",periods=n)
    tickers=["AAA.DE","BBB.DE","CCC.DE"]
    rows=[]
    np.random.seed(0)
    for ti,t in enumerate(tickers):
        for d in dates:
            rows.append({"Date":d,"Ticker":t,
                         "Close":100+np.random.randn()*1+ti,
                         "Open":100+np.random.randn()*1+ti,
                         "prob":np.random.rand()*0.4+0.3 if np.random.rand()>0.2 else 0.7,
                         "german_only_flag":np.random.choice([0,1],p=[0.95,0.05]),
                         "disc_signal":np.random.randn()*0.1,
                         "vstoxx_q":np.random.rand()*0.4+0.2,
                         "fwd_1d":np.random.randn()*0.01,
                         "fwd_ret":np.random.randn()*0.03})
    df = pd.DataFrame(rows)
    eq,trades = simulate_long_only(df, thr=0.55)
    assert len(eq) == n
    assert (eq["equity"]>0).all()

# ── Long-short sim ──────────────────────────────────────────────────────
def test_long_short_sim_runs():
    from src.trading.sim_exact import simulate_long_short
    n=400; dates=pd.bdate_range("2023-01-01",periods=n)
    tickers=["AAA.DE","BBB.DE"]
    rows=[]; np.random.seed(1)
    for t in tickers:
        for d in dates:
            rows.append({"Date":d,"Ticker":t,"Close":100+np.random.randn(),
                         "Open":100+np.random.randn(),"prob":np.random.rand(),
                         "german_only_flag":np.random.choice([0,1],p=[0.9,0.1]),
                         "disc_signal":np.random.randn()*0.2})
    df=pd.DataFrame(rows)
    eq,trades = simulate_long_short(df, thr=0.58)
    assert len(eq)==n

# ── Broker API paper trading ──────────────────────────────────────────────
def test_broker_paper(tmp_path, monkeypatch):
    from src.monitoring import broker_api
    monkeypatch.setattr(broker_api, "PAPER_LOG", tmp_path/"trades.jsonl")
    o = broker_api.place_order("SAP.DE","buy",50,price=150.0,stop_loss=138.0,take_profit=177.0,mode="paper")
    assert o["status"]=="paper"
    assert (tmp_path/"trades.jsonl").exists()

# ── SHAP module import ───────────────────────────────────────────────────
def test_explain_import():
    import importlib
    m = importlib.import_module("src.explain")
    assert hasattr(m,"compute_shap_summary")

# ── Walkforward module import ────────────────────────────────────────────
def test_walkforward_import():
    import importlib
    m = importlib.import_module("src.walkforward")
    assert hasattr(m,"walkforward")

# ── Dashboard file exists ───────────────────────────────────────────────
def test_dashboard_file_exists():
    from pathlib import Path
    assert Path("dashboard/app.py").exists()
    assert Path("src/monitoring/dashboard.py").exists()

# ── Docker / Makefile ────────────────────────────────────────────────────
def test_dockerfile_exists():
    from pathlib import Path
    assert Path("Dockerfile").exists()
    assert Path("docker-compose.yml").exists()

def test_makefile_targets():
    from pathlib import Path
    mk = Path("Makefile").read_text()
    for t in ("run_all","simulate","dashboard","test","docker-build","fetch","train"):
        assert t+":" in mk, f"missing {t}"

# ── GitHub Actions cron ──────────────────────────────────────────────────
def test_cron_workflow_exists():
    from pathlib import Path
    assert Path(".github/workflows/cron_daily.yml").exists()

# ── Deep precision analysis (structure) ──────────────────────────────────
def test_deep_analysis_columns_present():
    from src.trading.sim_risk_managed import deep_precision_analysis
    n=500
    df = pd.DataFrame({
        "Date":pd.bdate_range("2023-01-01",periods=n),"Ticker":["A"]*n,
        "Close":np.linspace(100,110,n)+np.random.randn(n),
        "fwd_ret":np.random.randn(n)*0.03,"prob_xgb":np.random.rand(n),
        "vstoxx_q":np.random.rand(n)*0.6,"dist_52w_high":np.random.randn(n)*0.1,
        "german_only_flag":np.random.choice([0,1],n,p=[0.85,0.15]),
        "fwd_1d":np.random.randn(n)*0.01, "index_tier_DAX":0,"index_tier_MDAX":1,
    })
    # Deep analysis expects prob_col
    df["prob"] = df["prob_xgb"]
    out = deep_precision_analysis(df, flag_model="xgb", thr=0.55)
    assert "by_threshold" in out
    assert "by_disclosure_flag" in out

# ── Main CLI parser ─────────────────────────────────────────────────────
def test_main_cli_help():
    import subprocess, sys
    r = subprocess.run([sys.executable,"main.py","--help"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "run_all" in r.stdout


def test_sentiment_module_imports():
    from src.data.download_news import GERMAN_POSITIVE, GERMAN_NEGATIVE
    assert "gewinn" in GERMAN_POSITIVE
    assert "verlust" in GERMAN_NEGATIVE

def test_vector_sim_basic():
    from src.trading.sim_vectorized import simulate
    n=300; dates=pd.bdate_range("2023-01-01",periods=n)
    rows=[]
    np.random.seed(3)
    for t in ["A","B","C"]:
        base = 100 + np.random.randn()*5
        for d in dates:
            base *= (1 + np.random.randn()*0.01)
            rows.append({"Date":d,"Ticker":t,"prob":np.random.rand()*0.4+0.3,
                         "Close":base,"fwd_ret":np.random.randn()*0.03,
                         "disc_signal":np.random.randn()*0.1,"german_only_flag":0})
    df=pd.DataFrame(rows)
    out = simulate(df)
    assert "benchmark_equal_weight" in out["strategy"].values
    assert (out["CAGR"].notna().any())

def test_metrics_sortino_realistic():
    from src.trading.metrics import sortino
    np.random.seed(4)
    eq = pd.Series(100*np.exp(np.cumsum(np.random.randn(504)*0.01)))
    assert np.isfinite(sortino(eq))

"""Full end-to-end pipeline: fetch → features → train → simulate → explain → walkforward."""
import sys, time, json, os, joblib
sys.path.insert(0, os.getcwd())
import pandas as pd
import src.config as cfg
from src.data import download_yf, download_fred
from src.data import download_news
from src.features import build_features
from src.models import train as train_mod
from src.models.predict import predict
from src.trading import sim_risk_managed
from src.trading.sim_vectorized import simulate as sim_vector
from src.trading.metrics import summarise
from src.explain import compute_shap_summary
from src.walkforward import walkforward


def stage_fetch():
    print("="*60); print("Stage 1: fetch data"); print("="*60)
    download_yf.download(verbose=True)
    download_fred.download()
    try: download_news.download(verbose=True)
    except Exception as e: print(f"News download failed (non-fatal): {e}")

def stage_features():
    print("="*60); print("Stage 2: build features"); print("="*60)
    build_features.build_dataset()

def stage_train():
    print("="*60); print("Stage 3: train models"); print("="*60)
    train_mod.train()

def stage_simulate():
    print("="*60); print("Stage 4: simulate + deep analysis"); print("="*60)
    # Auto-train if models don't exist
    if not (cfg.MODELS_DIR/"models.joblib").exists():
        print("models.joblib not found — running stage_train first"); stage_train()
    if not (cfg.DATA_PROC/"test.parquet").exists():
        print("test.parquet not found — running stage_features first"); stage_features()
    te = pd.read_parquet(cfg.DATA_PROC/"test.parquet")
    scored, flag_info = predict(te)
    if isinstance(flag_info, tuple):
        flag_model_name, flag_thr = flag_info
    else:
        flag_model_name, flag_thr = flag_info, 0.50
    print(f"Flagship model: {flag_model_name} @ threshold {flag_thr:.2f}")
    print(f"Signals on test: {scored['signal'].sum():,} / {len(scored):,} rows")
    scored.to_parquet(cfg.DATA_PROC/"test_scored.parquet")
    sims = sim_risk_managed.run_all_simulations(scored)
    print("\n── Strategy summary ──")
    print(sims["summary"].to_string(index=False))
    joblib.dump(sims, cfg.REPORTS/"equity_curves.joblib")
    sims["summary"].to_csv(cfg.REPORTS/"sim_summary.csv", index=False)
    # Vector sims
    vec = sim_vector(scored)
    print("\n── Vector sims ──")
    print(vec.to_string(index=False))
    vec.to_csv(cfg.REPORTS/"vector_sim_summary.csv", index=False)
    # Deep precision analysis
    deep = sim_risk_managed.deep_precision_analysis(scored, flag_model=flag_model_name, thr=flag_thr)
    for k,v in deep.items():
        if isinstance(v,pd.DataFrame):
            v.to_csv(cfg.REPORTS/f"precision_{k}.csv", index=False)
    print("\n── Deep precision: by German-only disclosure flag ──")
    if "by_disclosure_flag" in deep: print(deep["by_disclosure_flag"].to_string(index=False))
    if "by_dist_52w" in deep:
        print("\n── Precision by distance-to-52w-high ──"); print(deep["by_dist_52w"].to_string(index=False))
    # Generate report plots (equity curve + rolling Sharpe PNGs)
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend for headless/cron
        from make_report_plots import (make_strategy_vs_benchmark_plot,
                                        make_all_strategies_plot,
                                        make_eur_equity_plot)
        make_strategy_vs_benchmark_plot(cfg.REPORTS/"equity_curve_strategy_vs_bench.png")
        make_all_strategies_plot(cfg.REPORTS/"equity_curves_all.png")
        make_eur_equity_plot(cfg.REPORTS/"equity_curve.png")
    except Exception as e:
        print(f"Report plots: {e}")

def stage_explain():
    print("="*60); print("Stage 5: SHAP explainability"); print("="*60)
    try: compute_shap_summary()
    except Exception as e: print(f"SHAP failed: {e}")

def stage_walkforward():
    print("="*60); print("Stage 6: walk-forward validation"); print("="*60)
    try: walkforward()
    except Exception as e: print(f"Walk-forward failed: {e}")

def run_all():
    t0 = time.time()
    stage_fetch(); stage_features(); stage_train(); stage_simulate()
    stage_explain(); stage_walkforward()
    print(f"\nAll stages done in {(time.time()-t0)/60:.1f} minutes")


if __name__ == "__main__":
    run_all()

"""MDAX Drift CLI orchestrator.

Usage:
    python main.py fetch       # incremental data download
    python main.py news        # pull German disclosures / news
    python main.py features    # build feature matrix + splits
    python main.py train       # train 5 model families
    python main.py simulate    # run all backtests + deep analysis
    python main.py explain     # SHAP explainability
    python main.py walkforward # quarterly walk-forward validation
    python main.py predict     # daily incremental prediction
    python main.py report      # regenerate equity curve plot
    python main.py run_all     # full pipeline
"""
import argparse, sys, time, logging, os
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

def cmd_fetch(args):
    from src.data import download_yf, download_fred
    download_yf.download(); download_fred.download()

def cmd_news(args):
    from src.data import download_news
    download_news.download()

def cmd_features(args):
    from src.features.build_features import build_dataset
    build_dataset()

def cmd_train(args):
    from src.models import train
    train.train()

def cmd_simulate(args):
    sys.path.insert(0,"scripts"); from run_pipeline import stage_simulate; stage_simulate()

def cmd_explain(args):
    from src.explain import compute_shap_summary; compute_shap_summary()

def cmd_walkforward(args):
    from src.walkforward import walkforward; walkforward()

def cmd_predict(args):
    sys.path.insert(0,"scripts"); from daily_predict import run_daily; run_daily()

def cmd_report(args):
    from scripts.make_report_plots import _main; _main()

def cmd_run_all(args):
    t0 = time.time()
    sys.path.insert(0,"scripts"); from run_pipeline import run_all; run_all()
    logging.info(f"run_all complete in {(time.time()-t0)/60:.1f} min")

def main():
    ap = argparse.ArgumentParser(description="MDAX Drift CLI")
    sub = ap.add_subparsers(dest="cmd",required=True)
    for name,fn,h in [("fetch",cmd_fetch,"Incremental data download"),
                      ("news",cmd_news,"Pull German disclosures / news"),
                      ("features",cmd_features,"Build feature matrix"),
                      ("train",cmd_train,"Train all models"),
                      ("simulate",cmd_simulate,"Run backtests"),
                      ("explain",cmd_explain,"SHAP explainability"),
                      ("walkforward",cmd_walkforward,"Walk-forward validation"),
                      ("predict",cmd_predict,"Daily prediction"),
                      ("report",cmd_report,"Equity curve plot"),
                      ("run_all",cmd_run_all,"Full pipeline")]:
        p = sub.add_parser(name, help=h); p.set_defaults(func=fn)
    args = ap.parse_args(); args.func(args)

if __name__ == "__main__":
    main()

"""Incremental daily run: fetch latest prices + news → rebuild latest feature slice →
score → write latest_trades.csv → optionally Telegram notify."""
import sys, os, json
sys.path.insert(0, os.getcwd())
import pandas as pd
import src.config as cfg
from src.data import download_yf, download_news
from src.features.build_features import build_dataset
from src.models.predict import predict
from src.monitoring.telegram_bot import send


def run_daily():
    print("Incremental daily run …")
    try: download_yf.download(verbose=False)
    except Exception as e: print(f"yf: {e}")
    try: download_news.download(verbose=False)
    except Exception as e: print(f"news: {e}")
    build_dataset()
    te = pd.read_parquet(cfg.DATA_PROC/"test.parquet")
    scored, flag_info = predict(te)
    if isinstance(flag_info, tuple):
        flag_name, flag_thr = flag_info
    else:
        flag_name, flag_thr = flag_info, 0.50
    last = scored["Date"].max()
    latest = scored[scored["Date"]==last]
    signals = latest[latest["signal"]==1].sort_values("prob",ascending=False).head(20)
    # Also surface top-10 highest-prob names even if none cross threshold (watchlist)
    top_watch = latest.sort_values("prob", ascending=False).head(10)[["Ticker","prob","Close"]]
    out = cfg.REPORTS/"latest_trades.csv"
    out_watch = cfg.REPORTS/"latest_watchlist.csv"
    cols = [c for c in ["Ticker","prob","Close","fwd_ret","disc_signal","german_only_flag"] if c in signals.columns]
    signals[cols].to_csv(out, index=False)
    top_watch.to_csv(out_watch, index=False)
    print(f"Latest signals for {last.date()}: {len(signals)} trades (threshold={flag_thr:.2f}) → {out}")
    if len(signals) == 0:
        print(f"  (no signals fired today; showing top 5 watchlist by prob)")
        for _, r in top_watch.head(5).iterrows():
            print(f"     {r['Ticker']}: prob={r['prob']:.1%} @ {r['Close']:.2f}€")
    else:
        print("  Top signals:")
        for _, r in signals.head(5).iterrows():
            tag = "🔥DE-only" if r.get("german_only_flag")==1 else "📈"
            print(f"     {tag} {r['Ticker']}: prob={r['prob']:.1%} @ {r['Close']:.2f}€")
    # Telegram digest
    if len(signals) > 0:
        lines = [f"🇩🇪 *MDAX Drift* — {last.date()}", f"{len(signals)} signals (model: {flag_name} @ {flag_thr:.2f})"]
        for _, r in signals.head(8).iterrows():
            tag = "🔥DE-only" if r.get("german_only_flag")==1 else "📈"
            lines.append(f"{tag} {r['Ticker']}: {r['prob']:.1%} @ {r['Close']:.2f}€")
        send("\n".join(lines))
    else:
        # Send a shorter "no signals today" message with watchlist
        lines = [f"🇩🇪 *MDAX Drift* — {last.date()}", f"No signals above {flag_thr:.0%} today. Top watchlist:"]
        for _, r in top_watch.head(5).iterrows():
            lines.append(f"  • {r['Ticker']}: {r['prob']:.1%} @ {r['Close']:.2f}€")
        send("\n".join(lines))
    return signals

if __name__ == "__main__":
    run_daily()


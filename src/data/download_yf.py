"""Download daily OHLCV for all German equities in the universe via yfinance.
Incremental: only fetches dates newer than the last stored row per ticker.
"""
import time, yaml
import pandas as pd
import yfinance as yf
from pathlib import Path
import src.config as cfg

def _load_universe():
    with open(cfg.UNIVERSE_FILE) as f:
        return yaml.safe_load(f)

def _existing_last_day(path: Path, ticker: str):
    fp = path / f"{ticker}.parquet"
    if fp.exists():
        df = pd.read_parquet(fp, columns=["Date"])
        return df["Date"].max()
    return None

def download(verbose: bool = True):
    meta = _load_universe()
    universe = meta["universe"]
    tickers = list(universe.keys())
    start = meta.get("start_date", "2000-01-01")
    raw = cfg.DATA_RAW / "prices"
    raw.mkdir(parents=True, exist_ok=True)

    # Benchmarks (macro handled by download_fred.py)
    tickers_all = list(dict.fromkeys(tickers + ["^MDAXI", "^GDAXI"]))

    for i, t in enumerate(tickers_all, 1):
        fp = raw / f"{_safe(t)}.parquet"
        last = _existing_last_day(raw, _safe(t))
        if last is not None:
            start_dl = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if pd.Timestamp(start_dl) >= pd.Timestamp.today().normalize():
                if verbose and i % 25 == 0: print(f"[{i}/{len(tickers_all)}] {t} already up-to-date")
                continue
        else:
            start_dl = start
        try:
            df = yf.download(t, start=start_dl, auto_adjust=True, progress=False, threads=False)
            if df is None or df.empty:
                if verbose: print(f"[{i}/{len(tickers_all)}] {t}: no data from {start_dl}")
                continue
            df = df.reset_index()
            # Flatten MultiIndex columns (yfinance 1.x returns ('Close','TICKER') for single tickers)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df["Ticker"] = t
            if fp.exists():
                old = pd.read_parquet(fp)
                df = pd.concat([old, df], ignore_index=True).drop_duplicates(subset=["Date"]).sort_values("Date")
            df.to_parquet(fp, index=False)
            if verbose and i % 25 == 0:
                print(f"[{i}/{len(tickers_all)}] {t}: {len(df):,} rows up to {df['Date'].max().date()}")
            time.sleep(0.05)
        except Exception as e:
            if verbose: print(f"[{i}/{len(tickers_all)}] {t}: ERROR {e}")
    print("Prices download complete.")
    return load_all()

def _safe(t):
    return t.replace("^","IDX_").replace("=","EQ_").replace("/","_")

def load_all():
    raw = cfg.DATA_RAW / "prices"
    frames = []
    for fp in raw.glob("*.parquet"):
        try:
            frames.append(pd.read_parquet(fp))
        except Exception:
            pass
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)

if __name__ == "__main__":
    download()

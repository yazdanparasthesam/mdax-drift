"""Download macro data from FRED and yfinance.

Verified-working symbols (tested 2026):
  - ^STOXX50E (EuroStoxx 50 index)
  - ^GDAXI (DAX index)
  - ^MDAXI (MDAX index)
  - ^VIX (US VIX — as global vol proxy; ^V2TX/VDAX not available on yfinance)
  - EURUSD=X (EUR/USD)
  - GC=F (Gold futures)
  - ^TNX (US 10Y yield)
  - FRED: DGS10 (US 10Y)
  - IRLTLT01DEM156N (Germany 10Y government bond yield — may be unavailable, fallback handled)

VSTOXX/VDAX are not directly available via yfinance; we compute a DAX-realized-vol
proxy `dax_vol_20d` in macro_features.py instead.
"""
import pandas as pd
import pandas_datareader.data as web
import yfinance as yf
from datetime import datetime
import src.config as cfg

FRED_SERIES = {
    "DGS10": "us_10y",
}

YF_SYMBOLS = {
    "^STOXX50E": "stoxx50",
    "^GDAXI": "dax_index",
    "^MDAXI": "mdax_index",
    "^VIX": "vix",
    "EURUSD=X": "eurusd",
    "GC=F": "gold",
    "^TNX": "us_10y_yf",
    "^FVX": "us_5y",
    "DX-Y.NYB": "usd_index",
}


def download():
    out = cfg.DATA_RAW / "macro.parquet"
    start = "2000-01-01"
    end = datetime.today().strftime("%Y-%m-%d")
    frames = []

    # FRED
    for sid, name in FRED_SERIES.items():
        try:
            s = web.DataReader(sid, "fred", start, end)
            s.columns = [name]
            frames.append(s)
        except Exception as e:
            print(f"FRED {sid}: {e}")

    # German 10Y from FRED (may fail; gracefully skip)
    try:
        s = web.DataReader("IRLTLT01DEM156N", "fred", start, end)
        s.columns = ["de_10y"]
        frames.append(s)
    except Exception as e:
        print(f"FRED DE 10Y (skipped): {e}")

    # yfinance macro symbols
    for sym, col in YF_SYMBOLS.items():
        try:
            df = yf.download(sym, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            if df is not None and not df.empty:
                cl = df["Close"].copy()
                if isinstance(cl, pd.DataFrame):
                    cl = cl.iloc[:, 0]
                cl = cl.rename(col)
                frames.append(cl)
        except Exception as e:
            print(f"yf macro {sym}: {e}")

    if not frames:
        print("No macro data fetched.")
        return
    # Merge on date index
    macro = pd.concat(frames, axis=1)
    macro = macro.ffill().reset_index().rename(columns={"Date": "index"}).rename(columns={"index": "Date"})
    macro["Date"] = pd.to_datetime(macro["Date"])
    macro.to_parquet(out, index=False)
    print(f"Macro: {len(macro):,} rows, cols={list(macro.columns)} saved to {out}")
    return macro


if __name__ == "__main__":
    download()

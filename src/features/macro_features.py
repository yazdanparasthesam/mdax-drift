"""Macro features: VIX regime, EURUSD, gold, DAX realized vol proxy (instead of VSTOXX).
Since VSTOXX/VDAX are not available via yfinance, we compute a 20-day realized volatility
on the DAX index as our German-volatility regime proxy (`dax_vol_20d`), and percentile-rank
it over a rolling 252-day window (`vol_q`). US VIX is also included as a global-vol overlay.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import src.config as cfg


def build(df: pd.DataFrame) -> pd.DataFrame:
    mfp = cfg.DATA_RAW / "macro.parquet"
    default_cols = ["vix","dax_vol_20d","vol_q","eurusd_ret_20d","dax_ret_20d","gold_ret_20d","stoxx_ret_20d","us_10y"]
    for c in default_cols:
        df[c] = np.nan
    if not mfp.exists():
        return df
    macro = pd.read_parquet(mfp)
    macro["Date"] = pd.to_datetime(macro["Date"])
    # Compute realized vol from DAX daily returns
    if "dax_index" in macro.columns:
        macro["dax_ret"] = macro["dax_index"].pct_change()
        macro["dax_vol_20d"] = macro["dax_ret"].rolling(20).std() * np.sqrt(252)
        macro["dax_ret_20d"] = macro["dax_index"].pct_change(20)
    if "stoxx50" in macro.columns:
        macro["stoxx_ret_20d"] = macro["stoxx50"].pct_change(20)
    if "eurusd" in macro.columns:
        macro["eurusd_ret_20d"] = macro["eurusd"].pct_change(20)
    if "gold" in macro.columns:
        macro["gold_ret_20d"] = macro["gold"].pct_change(20)
    df = df.merge(macro, on="Date", how="left")
    # Volatility percentile regime (using dax_vol_20d if VIX not available, otherwise VIX)
    vol_col = "dax_vol_20d" if "dax_vol_20d" in df.columns else ("vix" if "vix" in df.columns else None)
    if vol_col:
        df["vol_q"] = df.groupby("Ticker")[vol_col].transform(
            lambda x: x.rolling(252, min_periods=60).rank(pct=True))
        # Also expose as vstoxx_q for backward compatibility with the rest of the code
        df["vstoxx_q"] = df["vol_q"]
    else:
        df["vol_q"] = 0.5
        df["vstoxx_q"] = 0.5
    # Make sure all referenced numeric macro cols exist
    for c in ("us_10y","de_10y"):
        if c not in df.columns: df[c] = np.nan
    # Forward fill within ticker
    for c in df.columns:
        if c not in ("Date","Ticker"):
            if df[c].dtype.kind in "fi":
                df[c] = df.groupby("Ticker")[c].ffill()
    return df

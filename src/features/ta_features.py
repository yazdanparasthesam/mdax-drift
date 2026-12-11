"""Technical analysis features for daily OHLCV panel."""
import numpy as np
import pandas as pd

def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["Ticker","Date"]).copy()
    g = df.groupby("Ticker", group_keys=False)

    # Returns over multiple windows
    for w in (1, 2, 3, 5, 10, 20, 40, 60):
        df[f"ret_{w}d"] = g["Close"].pct_change(w)
    df["ret_accel"] = df["ret_20d"] - df["ret_60d"]

    # Volatility
    df["log_ret"] = np.log(g["Close"].pct_change().add(1))
    df["vol_20d"] = g["log_ret"].transform(lambda x: x.rolling(20).std() * np.sqrt(252))
    df["vol_60d"] = g["log_ret"].transform(lambda x: x.rolling(60).std() * np.sqrt(252))
    df["atr"] = (df["High"] - df["Low"]).rolling(14).mean()
    df["atr_pct"] = df["atr"] / df["Close"]

    # Position relative to range
    df["high_52w"]  = g["Close"].transform(lambda x: x.rolling(252, min_periods=40).max())
    df["low_52w"]   = g["Close"].transform(lambda x: x.rolling(252, min_periods=40).min())
    df["dist_52w_high"] = df["Close"]/df["high_52w"] - 1
    df["dist_52w_low"]  = df["Close"]/df["low_52w"] - 1
    df["sma_20"]  = g["Close"].transform(lambda x: x.rolling(20).mean())
    df["sma_50"]  = g["Close"].transform(lambda x: x.rolling(50).mean())
    df["sma_200"] = g["Close"].transform(lambda x: x.rolling(200).mean())
    df["close_sma_20"]  = df["Close"]/df["sma_20"] - 1
    df["close_sma_50"]  = df["Close"]/df["sma_50"] - 1
    df["close_sma_200"] = df["Close"]/df["sma_200"] - 1

    # RSI
    delta = g["Close"].diff()
    up = delta.clip(lower=0); down = -delta.clip(upper=0)
    roll_up = up.groupby(df["Ticker"]).transform(lambda x: x.ewm(alpha=1/14).mean())
    roll_dn = down.groupby(df["Ticker"]).transform(lambda x: x.ewm(alpha=1/14).mean())
    rs = roll_up / roll_dn.replace(0, np.nan)
    df["rsi_14"] = 100 - 100/(1+rs)

    # Bollinger
    sma = g["Close"].transform(lambda x: x.rolling(20).mean())
    std = g["Close"].transform(lambda x: x.rolling(20).std())
    df["bb_z_20"] = (df["Close"] - sma) / std

    # MACD
    ema12 = g["Close"].transform(lambda x: x.ewm(span=12).mean())
    ema26 = g["Close"].transform(lambda x: x.ewm(span=26).mean())
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df.groupby("Ticker")["macd"].transform(lambda x: x.ewm(span=9).mean())
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Volume
    df["ln_volume"] = np.log1p(df["Volume"])
    df["vol_z_60"]  = g["Volume"].transform(lambda x: (x - x.rolling(60).mean()) / x.rolling(60).std().replace(0, np.nan))
    df["volume_spike"] = (df["Volume"] > 2.0 * g["Volume"].transform(lambda x: x.rolling(20).mean())).astype(int)

    # Growing moving average (sma20 rising)
    df["growing_moving_average"] = (df["sma_20"] > g["sma_20"].shift(5)).astype(int)

    return df

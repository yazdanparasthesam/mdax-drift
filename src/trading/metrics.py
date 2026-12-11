"""Performance metrics for equity curves — CAGR, Sharpe, Sortino, MaxDD, Calmar."""
import numpy as np
import pandas as pd

def cagr(eq: pd.Series) -> float:
    if len(eq) < 2: return np.nan
    years = len(eq) / 252
    if years <= 0: return np.nan
    start, end = eq.iloc[0], eq.iloc[-1]
    if start <= 0: return np.nan
    return (end/start)**(1/years) - 1

def sharpe(eq: pd.Series, rf: float = 0.0) -> float:
    rets = eq.pct_change().dropna()
    if len(rets) < 2: return np.nan
    ex = rets - rf/252
    std = ex.std()
    if std == 0 or np.isnan(std): return np.nan
    return ex.mean()/std * np.sqrt(252)

def sortino(eq: pd.Series, rf: float = 0.0) -> float:
    rets = eq.pct_change().dropna()
    if len(rets) < 2: return np.nan
    ex = rets - rf/252
    down = ex[ex < 0]
    if len(down) < 2 or down.std() == 0: return np.nan
    return ex.mean()/down.std() * np.sqrt(252)

def max_drawdown(eq: pd.Series) -> float:
    roll_max = eq.cummax()
    dd = eq/roll_max - 1
    return dd.min()

def win_rate(eq: pd.Series) -> float:
    rets = eq.pct_change().dropna()
    return float((rets>0).mean()) if len(rets) else np.nan

def summarise(eq: pd.Series, initial_capital: float = 100_000) -> dict:
    eq = eq.dropna()
    if len(eq) < 2:
        return {"CAGR":np.nan,"Sharpe":np.nan,"Sortino":np.nan,"MaxDD":np.nan,
                "Final":eq.iloc[-1] if len(eq) else initial_capital,
                "WinRate":np.nan,"Calmar":np.nan}
    c = cagr(eq); s = sharpe(eq); so = sortino(eq); mdd = max_drawdown(eq); wr = win_rate(eq)
    calmar = c/abs(mdd) if mdd and mdd != 0 else np.nan
    return {"CAGR":c,"Sharpe":s,"Sortino":so,"MaxDD":mdd,"Final":float(eq.iloc[-1]),
            "WinRate":wr,"Calmar":calmar,"Initial":initial_capital}

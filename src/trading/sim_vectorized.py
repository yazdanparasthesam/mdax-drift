"""Vectorized flat-bet simulation across probability thresholds.
Approximates performance without iterating through days (fast sanity check).
"""
import numpy as np
import pandas as pd
import src.config as cfg
from src.trading.metrics import summarise


def simulate(scored: pd.DataFrame, thresholds=(0.45,0.50,0.52,0.55,0.60)) -> pd.DataFrame:
    """For each threshold, select rows where prob>=threshold, compute average
    forward return net of 2*commission bps, convert to equity curve."""
    results = []
    # equal-weight benchmark (daily realized returns — not forward-looking)
    scored2 = scored.sort_values(["Ticker","Date"]).copy()
    scored2["daily_ret"] = scored2.groupby("Ticker")["Close"].pct_change()
    bench_daily = scored2.groupby("Date")["daily_ret"].mean().reindex(
        pd.bdate_range(scored["Date"].min(), scored["Date"].max())
    ).fillna(0)
    bench_eq = (1+bench_daily).cumprod() * cfg.INIT_CAPITAL
    results.append({
        "strategy":"benchmark_equal_weight", "threshold":"-",
        **summarise(bench_eq, cfg.INIT_CAPITAL)
    })

    for thr in thresholds:
        mask = scored["prob"] >= thr
        if not mask.any():
            results.append({"strategy":"vector", "threshold":thr, "CAGR":np.nan})
            continue
        sel = scored[mask].copy()
        # net return: fwd_40d minus round-trip cost
        cost = 2*cfg.COMMISSION_BPS/10000
        sel["net_ret"] = sel["fwd_ret"] - cost
        # weight by conviction: prob minus thr plus disclosure signal multiplier
        conv = (sel["prob"] - thr).clip(lower=0)
        disc_mult = 1.0 + sel.get("disc_signal",0).fillna(0).abs() * 0.5  # upweight disclosure signals
        weights = conv * disc_mult
        weights = weights / weights.sum() if weights.sum()>0 else np.ones(len(weights))/len(weights)
        # Aggregate to daily portfolio return
        sel["weighted_ret"] = sel["net_ret"] * weights.values
        port = sel.groupby("Date")["weighted_ret"].sum().reindex(
            pd.date_range(scored["Date"].min(), scored["Date"].max(), freq="B")
        ).fillna(0)
        # Use realized daily returns (not forward-looking) for stocks in the selected set
        sel2 = sel.assign(w=weights).sort_values(["Ticker","Date"])
        sel2["daily_ret"] = sel2.groupby("Ticker")["Close"].pct_change()
        daily_ret = sel2.groupby("Date", group_keys=False).apply(
            lambda g: float((g["daily_ret"].fillna(0).values * g["w"].values).sum()) - cost/40,
            include_groups=False
        ).reindex(pd.bdate_range(scored["Date"].min(), scored["Date"].max())).fillna(0)
        eq = (1+daily_ret).cumprod() * cfg.INIT_CAPITAL
        stats = summarise(eq, cfg.INIT_CAPITAL)
        stats.update({"strategy":"vector","threshold":thr, "n_signals":int(mask.sum())})
        results.append(stats)
    return pd.DataFrame(results)

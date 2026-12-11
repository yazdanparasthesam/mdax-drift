"""Generate publication-quality equity curve + rolling Sharpe plots for the report."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import joblib
import src.config as cfg


def _rolling_sharpe(ret: pd.Series, window: int = 60) -> pd.Series:
    """Annualized rolling Sharpe (assuming 252 trading days)."""
    roll_mean = ret.rolling(window).mean() * 252
    roll_std = ret.rolling(window).std() * np.sqrt(252)
    return roll_mean / roll_std.replace(0, np.nan)


def make_strategy_vs_benchmark_plot(save_path=None):
    """Two-panel plot: (1) normalized equity curves strategy vs benchmark,
    (2) rolling 60-day Sharpe ratio for both."""
    sims = joblib.load(cfg.REPORTS / "equity_curves.joblib")

    bench = sims["benchmark"]
    strategy = sims.get("long_only")

    if strategy is None or bench is None:
        print("Need benchmark + long_only equity curves to plot."); return

    # Align dates
    all_dates = bench.index.union(strategy.index).sort_values()
    bench = bench.reindex(all_dates).ffill()
    strategy = strategy.reindex(all_dates).ffill()

    # Normalize to base=1 at start
    bench_n = bench / bench.iloc[0]
    strat_n = strategy / strategy.iloc[0]

    # Daily returns for rolling Sharpe
    bench_ret = bench.pct_change().fillna(0)
    strat_ret = strategy.pct_change().fillna(0)
    bench_sharpe = _rolling_sharpe(bench_ret, 60)
    strat_sharpe = _rolling_sharpe(strat_ret, 60)

    # Two-panel figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1.3]})

    # ── Top panel: normalized equity curves
    ax1.plot(strat_n.index, strat_n.values, color="#1f77b4", lw=1.8,
             label="Strategy (Risk-managed)")
    ax1.plot(bench_n.index, bench_n.values, color="#ff9800", lw=1.4, alpha=0.8,
             label="Benchmark (Equal-weight EU mid-caps)")
    ax1.axhline(1.0, color="gray", ls="--", lw=0.7, alpha=0.6)
    ax1.set_title("Equity Curve: Strategy vs Benchmark (EU mid-caps, equal-weight)", fontsize=14)
    ax1.set_ylabel("Equity (Base=1)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax1.grid(alpha=0.3)
    ax1.set_ylim(min(strat_n.min(), bench_n.min())*0.97,
                 max(strat_n.max(), bench_n.max())*1.03)

    # ── Bottom panel: rolling Sharpe
    ax2.plot(strat_sharpe.index, strat_sharpe.values, color="#1f77b4", lw=1.2,
             label="Strategy Sharpe (60d)")
    ax2.plot(bench_sharpe.index, bench_sharpe.values, color="#ff9800", lw=1.0, alpha=0.8,
             label="Benchmark Sharpe (60d)")
    ax2.axhline(0, color="#d32f2f", ls="--", lw=1.0, alpha=0.7)
    ax2.set_title("Rolling Sharpe Ratio (60 days)", fontsize=12)
    ax2.set_ylabel("Sharpe", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax2.grid(alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=0, ha="center")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    plt.show()


def make_all_strategies_plot(save_path=None):
    """Single-panel chart of ALL strategies vs benchmark (colors as in notebook 04)."""
    sims = joblib.load(cfg.REPORTS / "equity_curves.joblib")
    fig, ax = plt.subplots(figsize=(13,6))
    colors = {"benchmark":"gray","long_only":"#1f77b4","long_only_high_thr":"#2ca02c",
              "disclosure_only":"#ff7f0e","long_short":"#d62728"}
    styles = {"benchmark":"--"}
    for name in ["benchmark","long_only","long_only_high_thr","disclosure_only","long_short"]:
        if name not in sims: continue
        s = sims[name]
        if s is None: continue
        s_n = s / s.iloc[0]
        ax.plot(s_n.index, s_n.values,
                color=colors.get(name,"black"),
                lw=1.6 if name=="long_only" else 1.2,
                ls=styles.get(name,"-"),
                label=name,
                alpha=0.9 if name in ("benchmark","long_only") else 0.75)
    ax.axhline(1.0, color="gray", ls=":", lw=0.6)
    ax.set_title("All Strategies — Normalized Equity Curves (2023+, base=1)", fontsize=13)
    ax.set_ylabel("Equity (Base=1)"); ax.set_xlabel("Date")
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    plt.show()


def make_eur_equity_plot(save_path=None):
    """Raw EUR equity curves (not normalized) for all strategies."""
    sims = joblib.load(cfg.REPORTS / "equity_curves.joblib")
    fig, ax = plt.subplots(figsize=(13,6))
    colors = {"benchmark":"gray","long_only":"#1f77b4","long_only_high_thr":"#2ca02c",
              "disclosure_only":"#ff7f0e","long_short":"#d62728"}
    styles = {"benchmark":"--"}
    for name in ["benchmark","long_only","long_only_high_thr","disclosure_only","long_short"]:
        if name not in sims or sims[name] is None: continue
        s = sims[name]
        ax.plot(s.index, s.values,
                color=colors.get(name,"black"),
                lw=1.8 if name=="long_only" else 1.2,
                ls=styles.get(name,"-"),
                label=name,
                alpha=0.9 if name in ("benchmark","long_only") else 0.8)
    ax.set_title("Out-of-sample equity curves (2023+)", fontsize=14)
    ax.set_ylabel("Equity (€)"); ax.set_xlabel("Date")
    ax.legend(fontsize=10, loc="upper left"); ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,p: f"{x/1000:.0f}k" if abs(x)<1e6 else f"{x/1e6:.1f}M"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    plt.show()


if __name__ == "__main__":
    make_strategy_vs_benchmark_plot(cfg.REPORTS/"equity_curve_strategy_vs_bench.png")
    make_all_strategies_plot(cfg.REPORTS/"equity_curves_all.png")
    make_eur_equity_plot(cfg.REPORTS/"equity_curve.png")

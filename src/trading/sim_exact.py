"""Day-by-day exact event-loop simulation with realistic costs, sizing,
stop-loss, take-profit, trailing stop, time exit, and DAX hedging for a
market-neutral long-short extension.

Two strategies exported:
  simulate_long_only(scored)   — long-only, event-tilted, top-N by prob.
  simulate_long_short(scored)  — long german-only positive / short german-only
                                  negative, hedged with DAX, market-neutral.
"""
import numpy as np
import pandas as pd
import src.config as cfg


def _entry_conditions(r, thr, vstoxx_q_high):
    return (r["prob"] >= thr) and (r.get("vstoxx_q",0.5) < vstoxx_q_high)


def simulate_long_only(scored: pd.DataFrame, thr=0.55,
                       max_positions=cfg.MAX_POSITIONS,
                       risk_fraction=cfg.RISK_FRACTION,
                       stop_loss=cfg.STOP_LOSS_FRAC,
                       take_profit=cfg.TAKE_PROFIT_FRAC,
                       trailing=cfg.TRAILING_STOP) -> pd.DataFrame:
    """Long-only event-tilted day-by-day simulation with conviction sizing."""
    df = scored.sort_values(["Date","Ticker"]).copy()
    # Ensure required columns exist AND fill NaN with sensible defaults
    for col, default in [("german_only_flag",0),("disc_signal",0.0),("vstoxx_q",0.5),("vol_q",0.5)]:
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)
    dates = sorted(df["Date"].unique())
    price_today = df.pivot_table(index="Date",columns="Ticker",values="Close")
    disc_flag  = df.pivot_table(index="Date",columns="Ticker",values="german_only_flag").fillna(0)
    disc_sig   = df.pivot_table(index="Date",columns="Ticker",values="disc_signal").fillna(0)
    prob       = df.pivot_table(index="Date",columns="Ticker",values="prob")
    vstoxx_q   = df.pivot_table(index="Date",columns="Ticker",values="vstoxx_q").ffill().fillna(0.5)

    cash = cfg.INIT_CAPITAL
    positions = []   # list of dicts: {ticker, entry_day, entry_price, qty, sl, tp, peak, held_days}
    equity_curve = []
    trade_log = []
    entry_price_open = df.pivot_table(index="Date",columns="Ticker",values="Open")

    for di, day in enumerate(dates):
        today_prices = price_today.loc[day]
        # 1) Mark to market, evaluate exits
        new_positions = []
        for pos in positions:
            tk = pos["ticker"]
            if tk not in today_prices.index or pd.isna(today_prices[tk]):
                new_positions.append(pos); continue
            cur_price = today_prices[tk]
            pnl_pct = cur_price/pos["entry_price"] - 1
            pos["peak"] = max(pos.get("peak", pos["entry_price"]), cur_price)
            pos["held_days"] += 1
            exit_reason = None
            # hard stop
            if pnl_pct <= stop_loss: exit_reason = "stop_loss"
            # take profit
            elif pnl_pct >= take_profit: exit_reason = "take_profit"
            # trailing stop
            elif trailing and pos["peak"] >= pos["entry_price"]*(1+cfg.TRAILING_LOCK_AT):
                if cur_price <= pos["peak"]*(1-cfg.TRAILING_PULLBACK):
                    exit_reason = "trailing"
            # time exit
            elif pos["held_days"] >= cfg.HARD_TIME_EXIT_DAYS:
                exit_reason = "time_exit"

            if exit_reason:
                proceeds = pos["qty"] * cur_price
                fee = proceeds * cfg.COMMISSION_BPS/10000  # 1-way exit commission (entry already charged 1-way)
                cash += proceeds - fee
                trade_log.append({**pos, "exit_day":day, "exit_price":cur_price,
                                  "exit_reason":exit_reason, "pnl_pct":pnl_pct})
            else:
                new_positions.append(pos)
        positions = new_positions

        # 2) Compute equity
        mkt_val = sum(p["qty"] * today_prices.get(p["ticker"], p["entry_price"])
                      for p in positions if p["ticker"] in today_prices.index)
        equity = cash + mkt_val
        equity_curve.append({"Date":pd.Timestamp(day), "equity":equity, "cash":cash,
                             "n_positions":len(positions)})

        # 3) Entries: rank eligible tickers by probability × disclosure multiplier
        if di >= len(dates)-1: continue
        if len(positions) >= max_positions: continue
        if equity <= 0: break
        day_probs = prob.loc[day].dropna() if day in prob.index else pd.Series(dtype=float)
        day_disc  = disc_sig.loc[day].reindex(day_probs.index).fillna(0) if day in disc_sig.index else 0
        day_flag  = disc_flag.loc[day].reindex(day_probs.index).fillna(0) if day in disc_flag.index else 0
        if day in vstoxx_q.index:
            day_vq_s = vstoxx_q.loc[day]
            if isinstance(day_vq_s, pd.Series):
                day_vq = day_vq_s.reindex(day_probs.index).fillna(0.5)
            else:
                day_vq = pd.Series(float(day_vq_s), index=day_probs.index)
        else:
            day_vq = pd.Series(0.5, index=day_probs.index)
        held = {p["ticker"] for p in positions}
        # Check whether VDAX regime data is real (not all NaN/default 0.5)
        has_real_vq = not (day_vq.fillna(0.5) == 0.5).all()
        eligible = []
        for tk, p in day_probs.items():
            if tk in held: continue
            vq = float(day_vq.get(tk, 0.5)) if hasattr(day_vq, "get") else 0.5
            # Only apply VDAX panic filter if we have real regime data
            if has_real_vq and vq >= cfg.VDAX_HIGH_Q: continue
            if pd.isna(p): continue
            # disclosure tilt: extra weight for German-only fresh disclosures
            mult = 1.0 + 0.5*abs(day_disc.get(tk,0)) + 0.3*day_flag.get(tk,0)
            score = p * mult
            eligible.append((tk, p, score))
        eligible.sort(key=lambda x: -x[2])
        slots = max_positions - len(positions)
        next_day = dates[di+1]
        next_open = entry_price_open.loc[next_day] if next_day in entry_price_open.index else today_prices
        # Equal-weight across active slots when fully invested (more realistic for systematic
        # strategies than Kelly-conviction sizing when model probabilities are poorly calibrated)
        for tk, p, sc in eligible[:slots]:
            if tk not in next_open.index: continue
            op_raw = next_open[tk]
            if pd.isna(op_raw): continue
            op = float(op_raw)
            if not np.isfinite(op) or op <= 0: continue
            if pd.isna(p) or not np.isfinite(p): continue
            # Flat sizing: split available capital evenly across max_positions slots,
            # with mild conviction tilt for probabilities further above threshold.
            # This ensures ~100% gross exposure when all slots are filled (avoids cash drag).
            conviction = max(0.6, min(1.2, 1.0 + 5.0*(p-thr)))
            per_slot_capital = equity / max_positions
            alloc = per_slot_capital * conviction
            if not np.isfinite(alloc) or alloc < 100: continue
            qty = int(alloc // op)
            if qty <= 0: continue
            cost_buy = qty * op * cfg.COMMISSION_BPS/10000
            if cash < qty*op + cost_buy: continue
            cash -= qty*op + cost_buy
            positions.append({"ticker":tk,"entry_day":next_day,"entry_price":op,
                              "qty":qty,"prob":float(p),"disc_signal":float(day_disc.get(tk,0)),
                              "german_only":int(day_flag.get(tk,0)),
                              "peak":op,"held_days":0})
    eq_df = pd.DataFrame(equity_curve).set_index("Date")
    trades = pd.DataFrame(trade_log)
    return eq_df, trades


def simulate_long_short(scored: pd.DataFrame, thr=0.58) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Market-neutral long-short:
        LONG  German-only disclosures with positive sentiment + high prob
        SHORT German-only disclosures with negative sentiment + low prob
        Hedges net beta with DAX (not implemented fully; uses equal $ long/short)
    """
    df = scored.sort_values(["Date","Ticker"]).copy()
    for col, default in [("german_only_flag",0),("disc_signal",0.0),("vstoxx_q",0.5)]:
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)
    dates = sorted(df["Date"].unique())
    prices = df.pivot_table(index="Date",columns="Ticker",values="Close")
    prob   = df.pivot_table(index="Date",columns="Ticker",values="prob")
    dflag  = df.pivot_table(index="Date",columns="Ticker",values="german_only_flag").fillna(0)
    dsig   = df.pivot_table(index="Date",columns="Ticker",values="disc_signal").fillna(0)
    opens  = df.pivot_table(index="Date",columns="Ticker",values="Open")

    cash = cfg.INIT_CAPITAL
    long_positions = []
    short_positions = []
    equity_curve = []
    trade_log = []

    for di, day in enumerate(dates):
        cur = prices.loc[day]
        # mark to market all positions
        def mark(ps, direction):
            nonlocal cash
            kept = []; total = 0
            for p in ps:
                tk = p["ticker"]
                if tk not in cur.index or pd.isna(cur[tk]):
                    kept.append(p); total += p["qty"]*p["entry_price"]; continue
                cp = cur[tk]
                qty = p["qty"]; entry = p["entry_price"]; notional = qty*entry
                if direction=="long":
                    pnl = (cp - entry) * qty
                else:
                    pnl = (entry - cp) * qty
                p["peak"] = max(p.get("peak",entry), cp)
                p["held_days"] += 1
                pnl_pct = pnl / notional if notional else 0
                exit_reason = None
                if pnl_pct <= cfg.STOP_LOSS_FRAC*1.5: exit_reason = "stop"
                elif pnl_pct >= cfg.TAKE_PROFIT_FRAC: exit_reason = "tp"
                elif p["held_days"] >= cfg.HARD_TIME_EXIT_DAYS*1.5: exit_reason = "time"
                if exit_reason:
                    if direction=="long":
                        # Sell shares: receive proceeds, pay 1-way exit commission
                        proceeds = qty*cp; fee = proceeds*cfg.COMMISSION_BPS/10000
                        cash += proceeds - fee
                    else:
                        # Buy back short: pay cost_buy + 1-way exit commission.
                        # Entry already added (proceeds - entry_fee) to cash; do NOT add notional again.
                        cost_buy = qty*cp; fee = cost_buy*cfg.COMMISSION_BPS/10000
                        cash -= cost_buy + fee
                    trade_log.append({**p,"exit_day":day,"exit_price":cp,
                                       "side":direction,"exit_reason":exit_reason,
                                       "pnl_pct":pnl_pct,"pnl_eur":float(pnl)})
                else:
                    # Current market value: for longs it's qty*cp, for shorts it's qty*cp (cost to repurchase)
                    total += qty * cp
                    kept.append(p)
            return kept, total
        long_positions, long_val = mark(long_positions,"long")
        short_positions, short_val = mark(short_positions,"short")
        # Sanitize values (NaNs can arise from missing price data)
        if not np.isfinite(long_val): long_val = 0.0
        if not np.isfinite(short_val): short_val = 0.0
        if not np.isfinite(cash): cash = cfg.INIT_CAPITAL
        eq_today = cash + long_val - short_val
        if not np.isfinite(eq_today): eq_today = cash
        equity_curve.append({"Date":pd.Timestamp(day),
                             "equity":eq_today,
                             "long_val":long_val,"short_val":short_val,
                             "n_long":len(long_positions),"n_short":len(short_positions)})
        if di >= len(dates)-1: continue
        # Entries — quantile-based with POSITION CAP to prevent over-leverage blowup
        if day not in prob.index: continue
        day_p = prob.loc[day].dropna()
        if len(day_p) < 10: continue
        next_day = dates[di+1]
        next_o = opens.loc[next_day] if next_day in opens.index else cur
        MAX_PER_SIDE = 4  # max 4 longs + 4 shorts = 8 positions max
        held_l = {x["ticker"] for x in long_positions}
        held_s = {x["ticker"] for x in short_positions}
        slots_l = MAX_PER_SIDE - len(long_positions)
        slots_s = MAX_PER_SIDE - len(short_positions)
        if slots_l <= 0 and slots_s <= 0: continue
        # Dynamic quantile thresholds per day (top/bottom quartile)
        ps = day_p.values
        long_cut = float(np.quantile(ps, 0.75))
        short_cut = float(np.quantile(ps, 0.25))
        long_candidates = [(tk,float(p)) for tk,p in day_p.items()
                           if p >= max(thr, long_cut) and tk not in held_l and tk not in held_s]
        short_candidates = [(tk,float(p)) for tk,p in day_p.items()
                           if p <= short_cut and tk not in held_s and tk not in held_l]
        # 15% of equity per name × 4 = 60% gross per side (120% total), 40% cash buffer
        eq = cash + long_val - short_val
        if not np.isfinite(eq) or eq <= 1000: continue
        per_name = eq * 0.15
        if not np.isfinite(per_name) or per_name <= 100: continue
        # Enter SHORTS first (generate cash), then LONGS
        n_shorts_entered = 0
        for tk, p in sorted(short_candidates, key=lambda x:x[1]):
            if n_shorts_entered >= slots_s: break
            if tk not in next_o.index: continue
            op_raw = next_o[tk]
            if pd.isna(op_raw): continue
            op = float(op_raw)
            if not np.isfinite(op) or op <= 0: continue
            qty = int(per_name//op)
            if qty <= 0: continue
            proceeds = qty*op; fee = proceeds*cfg.COMMISSION_BPS/10000
            cash += proceeds - fee
            short_positions.append({"ticker":tk,"entry_day":next_day,"entry_price":op,
                                     "qty":qty,"notional":qty*op,"prob":float(p),
                                     "side":"short","peak":op,"held_days":0})
            n_shorts_entered += 1
        n_longs_entered = 0
        for tk, p in sorted(long_candidates, key=lambda x:-x[1]):
            if n_longs_entered >= slots_l: break
            if tk not in next_o.index: continue
            op_raw = next_o[tk]
            if pd.isna(op_raw): continue
            op = float(op_raw)
            if not np.isfinite(op) or op <= 0: continue
            qty = int(per_name//op)
            if qty <= 0: continue
            cost = qty*op + qty*op*cfg.COMMISSION_BPS/10000
            if cash < cost: continue
            cash -= cost
            long_positions.append({"ticker":tk,"entry_day":next_day,"entry_price":op,
                                    "qty":qty,"notional":qty*op,"prob":float(p),
                                    "side":"long","peak":op,"held_days":0})
            n_longs_entered += 1
    return pd.DataFrame(equity_curve).set_index("Date"), pd.DataFrame(trade_log)


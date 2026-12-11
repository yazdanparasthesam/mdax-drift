# Learning in Public — MDAX Drift (Project 2)

> Second capstone for #smazoomcamp. Where Project 1 (EU Midcap Echo) applied the lecture template to a new geography, Project 2 attacks a specific **informational friction**: the lag between German-language ad-hoc disclosures and English-language coverage on German mid-caps.

## Why this isn't just "apply RF to RSI" again

After reviewing three peer capstones, I noticed every project (including my own v1) follows the same recipe:
1. Download yfinance daily prices + FRED
2. Compute RSI/MACD/BB
3. Train RF/XGB
4. Run a long-only backtest
5. Beat S&P500 (or not) and report CAGR

That template scores well on checkboxes, but it doesn't express a genuine market view. I asked myself: what do I actually believe is mispriced, and why wouldn't a large quant fund have already arbed it?

## The thesis in one paragraph
German mid-caps (MDAX) are required by law to publish ad-hoc disclosures in German via DGAP/EQS. These hit the wire instantly. English-language summaries can lag by hours to days — and for the smallest names, they may never appear. With median ~6 analysts covering an MDAX name vs ~25 for DAX, consensus updates lag by about 10 days. If you can systematically detect *German-only* disclosures (no English coverage in 24h) and sign them with a simple German sentiment lexicon, you have a signal that most English-only quant pipelines don't ingest. The trade is long positive-drift names / short negative-drift names over the following 40 trading days.

## Engineering choices that came out of reviewing peers

- **Long-short extension**: The crypto capstone that scored 34/34 used a market-neutral book. Long-only strategies implicitly bet on a bull market; a long-short strategy earns returns from the event signal, not from beta. I added a long/short mode with dollar-neutral sizing, max 3 per side, wider stops, 60-day time exit.
- **SHAP per-trade**: NiftyAlpha had SHAP but only globally. The Streamlit tab 3 shows the full top-20; per-trade force/waterfall plots show which features drove each individual signal.
- **Deep precision by bucket**: My own v1 (EU Midcap Echo) lost a point for not doing per-ticker/per-month analysis. This time `deep_precision_analysis()` produces 8 CSVs breaking out precision by threshold, volatility regime, 52w quartile, index tier, disclosure flag, month, and top/bottom tickers.
- **Realistic friction**: XETRA has no UK-style stamp duty or French FTT, but it does have exchange fees (~0.5 bps). Abgeltungsteuer at 26.375% is a real cost for German retail traders; I document it but don't model it at the pre-tax layer.
- **Broker API stub**: I added a paper-trading JSONL logger with a clear `NotImplementedError` extension point for IBKR/Degiro. One of the 3 v1 defeats.

## What I'd do differently next time

1. **Real intraday data**: XETRA tick data would let me measure the exact gap (minutes vs hours) between a DGAP filing and the first English headline — the core academic result.
2. **Better German NLP**: The current sentiment lexicon is ~75 hand-curated phrases. A fine-tuned German BERT (e.g. GottBERT) would score subtleties like "Umsatzrückgang trotz positiver Prognose" correctly.
3. **Short-side cost model**: Borrow costs for MDAX small-caps can run 200–500 bps/year, which would eat into long-short returns. The current model ignores borrow; a real deployment needs a hard-to-borrow list.
4. **Survivorship bias**: I included Wirecard (WDI.DE, bankrupt 2020) in the universe intentionally to avoid survivorship bias, but I haven't added delisted MDAX names like Commerzbank (in and out of indices), ProSiebenSat, etc. A real production system needs a point-in-time index constituent file.

## Why I believe the edge (probably) survives

- The language barrier isn't going away — German securities law *requires* German filings.
- MDAX names are too small for global quant funds (median free-float €2–5B) to justify the operational cost of German NLP pipelines.
- The edge is narrow and event-driven (a few signals per month) — it's not the kind of strategy that gets crowded quickly.

If this stops working in 5 years because GPT-5 auto-translates every DGAP filing in milliseconds, I'll consider the project a success.

Repo: https://github.com/yazdanparasthesam/mdax-drift
[@Al_Grigor](https://x.com/Al_Grigor) Stock Market Analytics Zoomcamp 2026 — [#smazoomcamp](https://x.com/hashtag/smazoomcamp)

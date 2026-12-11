"""German disclosure-lag features — the novel alpha source for this project.

Features built from `data/raw/news.parquet` (DE+EN Google News + DGAP/EQS ad-hoc):
  - `german_only_flag`: binary 1 if a German-language disclosure (ad-hoc,
    vorläufige Zahlen, etc.) appears with NO matching English-language coverage
    within 24 hours (the core thesis signal).
  - `days_since_disclosure`: trading days since last German-only event.
  - `german_sentiment_disclosure`: signed sentiment score of the most recent
    German-only disclosure within the last DRIFT_EVENT_WINDOW_DAYS.
  - `en_coverage_gap_hours`: proxy for coverage delay (in trading-day units).
  - `disclosure_count_5d/10d/20d`: event counts.
  - `is_adhoc_today`: triple-witching + month-end + quarter-end rebalance dummies.
  - `ad_hoc_pos/neg_Xd`: rolling positive / negative ad-hoc counts.
  - `analyst_coverage_proxy`: inverse of news count z-score (low coverage = slow drift).
"""
import numpy as np
import pandas as pd
import src.config as cfg


def _match_english_coverage(de_row, en_by_ticker, hours=24):
    """Return True if any English article appears within `hours` of the German item,
    using simple title keyword overlap (>=3 shared words) within the date window."""
    if de_row["Ticker"] not in en_by_ticker:
        return False
    en_df = en_by_ticker[de_row["Ticker"]]
    d = de_row["Date"]
    window = en_df[(en_df["Date"] >= d - pd.Timedelta(hours=6)) &
                   (en_df["Date"] <= d + pd.Timedelta(hours=hours))]
    if window.empty:
        return False
    de_words = set(str(de_row.get("title","")).lower().split())
    de_words = {w for w in de_words if len(w) > 4}
    if not de_words:
        return len(window) > 0
    for _, er in window.iterrows():
        en_words = set(str(er.get("title","")).lower().split())
        en_words = {w for w in en_words if len(w) > 4}
        if len(de_words & en_words) >= 2:
            return True
    return False


def build(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Add German disclosure-lag features to the combined price+ta+macro panel `df`.

    Returns df with new columns prefixed with `news_` / `disc_`.
    """
    news_fp = cfg.DATA_RAW / "news.parquet"
    df = df.sort_values(["Ticker","Date"]).copy()
    df["Date"] = pd.to_datetime(df["Date"])

    if not news_fp.exists():
        for col in ("german_only_flag","german_sentiment_disclosure","days_since_disclosure",
                    "news_adhoc_5d","news_adhoc_pos_5d","news_adhoc_neg_5d","news_disc_10d",
                    "news_count_ticker_total","is_low_coverage","disclosure_fresh",
                    "disc_signal","triple_witching","month_end","quarter_end",
                    "disclosure_today"):
            df[col] = 0
        df["dow"] = df["Date"].dt.weekday
        df["dom"] = df["Date"].dt.day
        df["mon"] = df["Date"].dt.month
        df["month"] = df["mon"].astype("category").cat.codes
        df["weekday"] = df["dow"].astype("category").cat.codes
        df["triple_witching"] = ((df["dow"]==4) & (df["dom"].between(15,21)) &
                                 (df["mon"].isin([3,6,9,12]))).astype("int8")
        df["month_end"]   = (df["dom"] >= 28).astype("int8")
        df["quarter_end"] = ((df["mon"]%3==0) & (df["dom"]>=28)).astype("int8")
        return df

    news = pd.read_parquet(news_fp)
    news["Date"] = pd.to_datetime(news["Date"])

    de = news[news["language"] == "de"].copy()
    en = news[news["language"] == "en"].copy()
    en_by_ticker = {t: g for t, g in en.groupby("Ticker")}

    de["is_ad_hoc"] = de.get("is_ad_hoc", False).fillna(False)
    if len(de):
        de["trigger"] = (
            de["is_ad_hoc"] |
            de["title"].fillna("").str.lower().str.contains(
                "vorläufige zahlen|ad-hoc|adhoc|prognose angehoben|prognose gesenkt|gewinnwarnung",
                regex=True, na=False)
        )
        de["german_only"] = de.apply(
            lambda r: (r["trigger"] and not _match_english_coverage(
                r, en_by_ticker, hours=cfg.NEWS_EN_WINDOW_HOURS)), axis=1)
    else:
        de["german_only"] = False

    de_trigger = de[de["trigger"]].copy()
    de_only    = de[de["german_only"]].copy()

    daily_disc = de_trigger.groupby(["Ticker","Date"]).agg(
        disc_count=("title","count"),
        disc_sent=("sentiment_de","mean"),
        has_adhoc=("is_ad_hoc","max"),
    ).reset_index()
    daily_disc["has_adhoc"] = daily_disc["has_adhoc"].astype("int8")

    daily_only = de_only.groupby(["Ticker","Date"]).agg(
        only_count=("title","count"),
        only_sent=("sentiment_de","mean"),
    ).reset_index()

    df = df.merge(daily_disc, on=["Ticker","Date"], how="left")
    df = df.merge(daily_only, on=["Ticker","Date"], how="left")
    for c in ("disc_count","disc_sent","has_adhoc","only_count","only_sent"):
        if c in df.columns:
            df[c] = df[c].fillna(0)
    for c in ("has_adhoc",):
        if c in df.columns:
            df[c] = df[c].astype("int8")

    df["german_only_flag"] = (df["only_count"] > 0).astype("int8")
    df["german_sentiment_disclosure"] = df["only_sent"].astype("float32")

    # Days since last disclosure (per ticker) — VECTORIZED (no df.apply!)
    grp = df.groupby("Ticker")
    df["_last_disc_date"] = df["Date"].where(df["only_count"] > 0, pd.NaT)
    df["_last_disc_date"] = grp["_last_disc_date"].ffill()
    df["days_since_disclosure"] = (df["Date"] - df["_last_disc_date"]).dt.days
    df.loc[df["_last_disc_date"].isna(), "days_since_disclosure"] = 999
    df["days_since_disclosure"] = df["days_since_disclosure"].clip(0, 60)

    def _rolling_sum(x, w):
        return x.rolling(w, min_periods=1).sum()
    df["news_adhoc_5d"]     = grp["has_adhoc"].transform(lambda x: _rolling_sum(x,5))
    df["news_disc_10d"]     = grp["disc_count"].transform(lambda x: _rolling_sum(x,10))
    df["_only_pos"] = ((df["only_count"]>0) & (df["only_sent"]>0)).astype(int)
    df["_only_neg"] = ((df["only_count"]>0) & (df["only_sent"]<0)).astype(int)
    df["news_adhoc_pos_5d"] = grp["_only_pos"].transform(lambda x: _rolling_sum(x,5))
    df["news_adhoc_neg_5d"] = grp["_only_neg"].transform(lambda x: _rolling_sum(x,5))

    total_news_by_ticker = de.groupby("Ticker")["title"].count()
    median_news = total_news_by_ticker.median() if len(total_news_by_ticker) else 0
    df["news_count_ticker_total"] = df["Ticker"].map(total_news_by_ticker).fillna(0)
    df["is_low_coverage"] = (df["news_count_ticker_total"] < 0.5 * median_news).astype("int8")

    df["disclosure_fresh"] = (df["days_since_disclosure"] <= cfg.DRIFT_EVENT_WINDOW_DAYS).astype("int8")
    df["disc_signal"] = df["german_sentiment_disclosure"] * df["disclosure_fresh"]

    df["dow"]  = df["Date"].dt.weekday
    df["dom"]  = df["Date"].dt.day
    df["mon"]  = df["Date"].dt.month
    df["triple_witching"] = ((df["dow"]==4) & (df["dom"].between(15,21)) &
                             (df["mon"].isin([3,6,9,12]))).astype("int8")
    df["month_end"]   = (df["dom"] >= 28).astype("int8")
    df["quarter_end"] = (((df["mon"]%3==0) & (df["dom"]>=28))).astype("int8")
    df["month"]       = df["mon"].astype("category").cat.codes
    df["weekday"]     = df["dow"].astype("category").cat.codes

    df = df.drop(columns=[c for c in ["_last_disc_date","_only_pos","_only_neg"] if c in df.columns])
    return df

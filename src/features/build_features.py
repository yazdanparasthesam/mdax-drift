"""Master feature builder: combines prices + TA + macro + German disclosures,
defines feature sets, and writes train/val/test parquet splits (strict temporal).
"""
import yaml, json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import src.config as cfg
from src.features.ta_features import build as build_ta
from src.features.macro_features import build as build_macro
from src.features.german_disclosures import build as build_disclosures


def get_feature_lists():
    TARGET   = ["target"]
    # Columns that MUST NOT be used as features: identifiers, raw prices, and all forward-looking returns
    TO_DROP  = ["Date","Ticker","Open","High","Low","Close","Adj Close","Volume",
                "log_ret","high_52w","low_52w","sma_20","sma_50","sma_200",
                "macd","macd_signal","atr","Dividends","Stock Splits",
                "disc_count","disc_sent","has_adhoc","only_count","only_sent",
                "news_count_ticker_total","dow","dom","mon",
                "up20","rel_fwd","bench_fwd","bench_ret_1d",
                "fwd_ret","fwd_1d","fwd_5d","fwd_20d","fwd_40d"]
    DUMMIES  = ["month","weekday","sector"]   # sector is from meta
    return TARGET, TO_DROP, DUMMIES


def build_dataset():
    print("Loading prices …")
    prices_dir = cfg.DATA_RAW / "prices"
    meta = yaml.safe_load(open(cfg.UNIVERSE_FILE))
    universe = meta["universe"]
    frames = []
    for t in universe:
        safe = t.replace("^","IDX_").replace("=","EQ_").replace("/","_")
        fp = prices_dir / f"{safe}.parquet"
        if fp.exists():
            try:
                px = pd.read_parquet(fp)
                px["Ticker"] = t
                px["sector"] = universe[t].get("sector","General")
                frames.append(px)
            except Exception: pass
    if not frames:
        raise RuntimeError("No price parquets found. Run src/data/download_yf.py first.")
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    print(f"Combined panel: {len(df):,} rows x {df.shape[1]} columns ({df['Ticker'].nunique()} tickers)")

    # TA features
    print("Adding technical features …")
    df = build_ta(df)
    # Macro
    print("Adding macro features …")
    df = build_macro(df)
    # German disclosure lag features (novel alt-data)
    print("Adding German disclosure-lag features …")
    df = build_disclosures(df, meta)

    # Benchmark (MDAX) return for relative target
    bench_fp = prices_dir / "IDX_MDAXI.parquet"
    if bench_fp.exists():
        bench = pd.read_parquet(bench_fp)[["Date","Close"]].rename(columns={"Close":"bench_close"})
        bench["Date"] = pd.to_datetime(bench["Date"])
        bench["bench_fwd"] = bench["bench_close"].shift(-cfg.HOLD_DAYS) / bench["bench_close"] - 1
        bench["bench_ret_1d"] = bench["bench_close"].pct_change()
        df = df.merge(bench[["Date","bench_fwd","bench_ret_1d"]], on="Date", how="left")
    else:
        df["bench_fwd"] = 0.0
        df["bench_ret_1d"] = 0.0

    # Target: stock outperforms MDAX over HOLD_DAYS AND is positive
    df["fwd_ret"]  = df.groupby("Ticker")["Close"].transform(lambda x: x.shift(-cfg.HOLD_DAYS) / x - 1)
    df["rel_fwd"]  = df["fwd_ret"] - df["bench_fwd"]
    df["target"] = ((df["fwd_ret"] > 0) & (df["rel_fwd"] > 0)).astype(int)
    # (Notebook 04 also uses simpler `up20` binary for precision diagnostics.)
    df["up20"]   = (df["fwd_ret"] > 0).astype(int)

    # Forward return per stock for simulation
    for h in (1,5,20,40):
        df[f"fwd_{h}d"] = df.groupby("Ticker")["Close"].transform(lambda x: x.shift(-h)/x - 1)

    # Exchange / index dummy
    df["index_tier"] = df["Ticker"].map(lambda t: universe[t].get("index","OTHER"))

    # Hard safety: drop any rows dated in the future (yfinance occasionally returns
    # stale/extrapolated dates for some indices or delisted tickers).
    today = pd.Timestamp.today().normalize()
    future_rows = (df["Date"] > today).sum()
    if future_rows > 0:
        print(f"WARNING: dropping {future_rows:,} rows with Date > today ({today.date()})")
        df = df[df["Date"] <= today].copy()

    # Drop rows with NaN target (end of panel) or burn-in (first 252 rows per ticker)
    df = df.dropna(subset=["target"])
    df = df.groupby("Ticker", group_keys=False).apply(lambda g: g.iloc[252:])
    df = df.dropna(subset=["vol_20d","rsi_14"])

    # Build dummies
    df = pd.get_dummies(df, columns=["month","weekday","index_tier","sector"],
                        drop_first=False, dummy_na=False, dtype="int8")

    # Train/val/test split (FIXED-DATE temporal split, not proportional)
    val_start  = pd.Timestamp(cfg.VAL_START)
    test_start = pd.Timestamp(cfg.TEST_START)
    train = df[df["Date"] <  val_start].copy()
    val   = df[(df["Date"] >= val_start)  & (df["Date"] < test_start)].copy()
    test  = df[df["Date"] >= test_start].copy()

    TARGET, TO_DROP, DUMMIES = get_feature_lists()
    # NUMERIC = all numeric non-target non-drop columns
    def num_cols(d):
        return [c for c in d.columns
                if c not in TARGET and c not in TO_DROP
                and d[c].dtype in (np.float32,np.float64,np.int8,np.int16,np.int32,np.int64,bool)]

    num = num_cols(train)
    print(f"Features: {len(num)} numeric")

    # Scale numeric features from train ONLY
    scaler = StandardScaler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train.loc[:,num] = scaler.fit_transform(train[num].astype(float))
        val.loc[:,num]   = scaler.transform(val[num].astype(float))
        test.loc[:,num]  = scaler.transform(test[num].astype(float))

    # Safety cast: bool -> int8, float64 -> float32, object -> numeric where possible
    # (saves ~50% memory and prevents pyarrow serialization errors)
    for frame in (train, val, test, df):
        for c in frame.columns:
            if frame[c].dtype == bool:
                frame[c] = frame[c].astype("int8")
            elif frame[c].dtype == np.float64:
                frame[c] = frame[c].astype(np.float32)
            elif frame[c].dtype == object and c not in ("Date","Ticker"):
                try:
                    frame[c] = pd.to_numeric(frame[c])
                except Exception:
                    pass

    # Persist
    cfg.DATA_PROC.mkdir(parents=True, exist_ok=True)
    train.to_parquet(cfg.DATA_PROC/"train.parquet")
    val.to_parquet(cfg.DATA_PROC/"val.parquet")
    test.to_parquet(cfg.DATA_PROC/"test.parquet")
    df.to_parquet(cfg.DATA_PROC/"df_combined.parquet")

    import joblib
    joblib.dump({"scaler":scaler,"num_cols":num,"target_col":TARGET[0]}, cfg.MODELS_DIR/"feature_spec.joblib")

    summary = {
        "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
        "train_start": str(train["Date"].min().date()), "train_end": str(train["Date"].max().date()),
        "val_start":   str(val["Date"].min().date()),   "val_end":   str(val["Date"].max().date()),
        "test_start":  str(test["Date"].min().date()),  "test_end":  str(test["Date"].max().date()),
        "n_tickers": int(df["Ticker"].nunique()),
        "n_features": len(num),
        "target_positive_rate_train": float(train[TARGET[0]].mean()),
        "target_positive_rate_val":   float(val[TARGET[0]].mean()),
        "target_positive_rate_test":  float(test[TARGET[0]].mean()),
    }
    with open(cfg.REPORTS/"feature_summary.json","w") as f: json.dump(summary,f,indent=2)
    print(json.dumps(summary, indent=2))
    return df, train, val, test, num, scaler

if __name__ == "__main__":
    build_dataset()


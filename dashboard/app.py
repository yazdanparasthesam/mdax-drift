"""Streamlit dashboard — 3 tabs: Live Signals / Backtest Performance / SHAP Explainability.
Run with:  streamlit run dashboard/app.py
"""
import sys; sys.path.insert(0,".")
import json, joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import src.config as cfg

st.set_page_config(page_title="MDAX Drift — German Disclosure-Lag Strategy",
                   page_icon="🇩🇪", layout="wide")
st.title("🇩🇪 MDAX Drift — German Disclosure-Lag Strategy")
st.caption("Out-of-sample backtest · live signals · SHAP explainability")

# Load data
@st.cache_data(show_spinner=False)
def load():
    data = {}
    sp = cfg.DATA_PROC/"test_scored.parquet"
    if sp.exists():
        data["scored"] = pd.read_parquet(sp)
    try:
        with open(cfg.REPORTS/"metrics.json") as f: data["metrics"] = json.load(f)
    except Exception: data["metrics"]={}
    try: data["shap"] = pd.read_csv(cfg.REPORTS/"shap_summary.csv")
    except Exception: data["shap"]=None
    # Load equity curves from reports/equity_curves.joblib (created by scripts)
    try:
        data["equities"] = joblib.load(cfg.REPORTS/"equity_curves.joblib")
    except Exception: data["equities"]={}
    return data

data = load()

tab1, tab2, tab3 = st.tabs(["🔔 Live Signals","📈 Backtest Performance","🔍 SHAP Explainability"])

with tab1:
    st.subheader("Latest signals (most recent test date)")
    if "scored" in data and not data["scored"].empty:
        df = data["scored"]
        last = df["Date"].max()
        latest = df[df["Date"]==last].copy()
        thr = st.slider("Probability threshold", 0.45, 0.75, 0.55, 0.01)
        signals = latest[latest["prob"]>=thr].sort_values("prob",ascending=False).head(30)
        # Color: green = german-only positive, red = german-only negative, blue = regular
        def color(r):
            if r.get("german_only_flag")==1 and r.get("disc_signal",0)>0: return "background:#d4edda"
            if r.get("german_only_flag")==1 and r.get("disc_signal",0)<0: return "background:#f8d7da"
            return "background:#e2ecff"
        cols = ["Ticker","prob","Close","fwd_ret","disc_signal","german_only_flag",
                "rsi_14","dist_52w_high","vstoxx_q"]
        cols = [c for c in cols if c in signals.columns]
        st.dataframe(signals[cols].style.applymap(color, subset=cols)
                     .format({"prob":"{:.2%}","Close":"{:.2f}€","fwd_ret":"{:.1%}","disc_signal":"{:.2f}","rsi_14":"{:.0f}"}),
                     width=1200)
        st.caption(f"Green = German-only positive disclosure · Red = German-only negative · Blue = standard signal")
    else:
        st.info("No scored test panel found. Run `python main.py train && python main.py simulate` first.")

with tab2:
    st.subheader("Out-of-sample equity curves (2023+)")
    eq = data.get("equities",{})
    if eq:
        fig = go.Figure()
        for name in ("benchmark","long_only","disclosure_only","long_short"):
            s = eq.get(name)
            if s is not None:
                fig.add_trace(go.Scatter(x=s.index,y=s.values,name=name,mode="lines"))
        fig.update_layout(height=500, yaxis_title="Equity (€)", xaxis_title="Date")
        st.plotly_chart(fig, use_container_width=True)
        summary = eq.get("summary")
        if summary is not None:
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Strategies run", f"{len(summary)}")
            if "long_only_stats" in eq:
                s = eq["long_only_stats"]
                c2.metric("CAGR", f"{s['CAGR']:.1%}")
                c3.metric("Sharpe", f"{s['Sharpe']:.2f}")
                c4.metric("MaxDD", f"{s['MaxDD']:.1%}")
                c5.metric("Final €", f"{s['Final']:,.0f}")
            st.dataframe(summary, width=1200)
    else:
        st.info("Run `python main.py simulate` to generate equity curves.")

with tab3:
    st.subheader("SHAP Feature Importance (XGBoost / Random Forest)")
    shap = data.get("shap")
    if shap is not None:
        top = shap.head(20)
        fig = go.Figure(go.Bar(y=top["feature"],x=top["mean_abs_shap"],orientation="h"))
        fig.update_layout(yaxis=dict(autorange="reversed"), height=600,
                          title="Top-20 mean |SHAP| value (flagship model)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(shap.head(30), width=800)
    else:
        st.info("Run `python main.py explain` to compute SHAP values.")

from __future__ import annotations
import logging
from datetime import date
import pandas as pd
import streamlit as st

from scanner import ScanConfig, run_scan, backtest_ticker, backtest_summary

st.set_page_config(page_title="Early Breakout Scanner", page_icon="📈", layout="wide")
logging.basicConfig(level=logging.INFO)
st.title("📈 Early Breakout Detection System")
st.caption("Research scanner for early setups — not a buy/sell recommendation. Yahoo Finance data may be delayed, incomplete, or rate-limited.")

with st.sidebar:
    st.header("Scan settings")
    min_cap = st.number_input("Minimum market cap ($B)", min_value=1.0, max_value=5000.0, value=5.0, step=1.0)
    max_symbols = st.slider("Maximum universe symbols", 50, 1000, 800, 50)
    do_intraday = st.checkbox("Request 5-minute intraday confirmation", value=False,
                              help="Intraday requests are slower and may be unavailable/delayed. Turn on for a scan when needed.")
    st.caption("Universe: current S&P 500 + Nasdaq-100 members. ETFs are excluded by using index constituent lists.")
    scan_button = st.button("🔄 Run / refresh scan", type="primary", use_container_width=True)
    st.divider()
    st.subheader("Historical event study")
    bt_ticker = st.text_input("Ticker", value="NVDA").upper().strip()
    bt_start = st.date_input("Start date", value=date(2018, 1, 1))
    bt_pct = st.number_input("Breakout target (%)", min_value=1.0, max_value=30.0, value=5.0, step=1.0) / 100
    bt_days = st.slider("Forward horizon (trading days)", 1, 10, 5)
    bt_button = st.button("Run ticker backtest", use_container_width=True)

if "scan" not in st.session_state:
    st.session_state.scan = pd.DataFrame()
if "scan_time" not in st.session_state:
    st.session_state.scan_time = None

if scan_button:
    progress = st.progress(0, text="Preparing current index universe…")
    status = st.empty()
    def update(i, total, ticker):
        progress.progress(min(i / max(total, 1), 1.0), text=f"Scanning {ticker} ({i}/{total})")
        status.caption(f"Processed {i} of {total} symbols. This may take several minutes.")
    try:
        with st.spinner("Downloading Yahoo Finance data. Please avoid repeated refreshes; requests may be throttled."):
            st.session_state.scan = run_scan(
                ScanConfig(min_market_cap=int(min_cap * 1e9), max_symbols=max_symbols),
                include_intraday=do_intraday, progress_callback=update
            )
        st.session_state.scan_time = pd.Timestamp.now(tz="America/Los_Angeles")
        progress.progress(1.0, text="Scan complete")
    except Exception as exc:
        st.error(f"Scan failed: {exc}")
        st.info("Try again later, reduce the universe size, or disable intraday requests. Yahoo Finance is an unofficial data source.")

df = st.session_state.scan
if st.session_state.scan_time is not None:
    st.caption(f"Last scan: {st.session_state.scan_time.strftime('%Y-%m-%d %H:%M %Z')} · Latest available daily bars; not guaranteed real-time.")

if not df.empty:
    a, b, c, d = st.columns(4)
    a.metric("Stocks passing filters", f"{len(df):,}")
    b.metric("Strong candidates", int((df["Early Breakout Score"] >= 80).sum()))
    c.metric("Watchlist", int(((df["Early Breakout Score"] >= 65) & (df["Early Breakout Score"] < 80)).sum()))
    d.metric("Median score", f"{df['Early Breakout Score'].median():.1f}")
    st.subheader("Candidate scanner")
    f1, f2, f3 = st.columns(3)
    min_score = f1.slider("Minimum score", 0, 100, 0)
    classification = f2.multiselect("Classification", sorted(df["Classification"].dropna().unique()),
                                    default=sorted(df["Classification"].dropna().unique()))
    search = f3.text_input("Find ticker / company").strip().lower()
    view = df[(df["Early Breakout Score"] >= min_score) & df["Classification"].isin(classification)].copy()
    if search:
        view = view[view["Ticker"].str.lower().str.contains(search) | view["Company"].str.lower().str.contains(search)]
    sort_col = st.selectbox("Sort by", ["Early Breakout Score", "RVOL", "Dollar-Volume Expansion",
                                        "Buying Pressure", "RS vs SPY", "Distance to Resistance", "Market Cap ($B)"])
    view = view.sort_values(sort_col, ascending=(sort_col == "Distance to Resistance"), na_position="last")
    display_cols = ["Ticker", "Company", "Market Cap ($B)", "Price", "RVOL",
                    "Dollar-Volume Expansion", "Buying Pressure", "RS vs SPY", "RS vs QQQ",
                    "Distance to Resistance", "Early Breakout Score", "Classification",
                    "Intraday Confirmation", "Signal Explanation"]
    st.dataframe(view[display_cols], use_container_width=True, hide_index=True,
                 column_config={
                     "Price": st.column_config.NumberColumn(format="$%.2f"),
                     "Market Cap ($B)": st.column_config.NumberColumn(format="$%.1fB"),
                     "RVOL": st.column_config.NumberColumn(format="%.2fx"),
                     "Dollar-Volume Expansion": st.column_config.NumberColumn(format="%.2fx"),
                     "Buying Pressure": st.column_config.NumberColumn(format="%.2f"),
                     "RS vs SPY": st.column_config.NumberColumn(format="%.1%"),
                     "RS vs QQQ": st.column_config.NumberColumn(format="%.1%"),
                     "Distance to Resistance": st.column_config.NumberColumn(format="%.1%"),
                     "Early Breakout Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                 })
    st.download_button("⬇️ Export filtered results CSV", view.drop(columns=["_components"], errors="ignore").to_csv(index=False),
                       file_name="early_breakout_candidates.csv", mime="text/csv")
    with st.expander("Scoring methodology"):
        st.markdown("""
        **0–100 heuristic score:** daily volume/RVOL 15; volume trend 10; dollar-volume expansion 8;
        close-location buying-pressure proxy 12; 20-session relative strength vs SPY/QQQ 15;
        trend alignment 10; ATR contraction 10; proximity to resistance 10; avoiding recent extension 10.

        80–100 = strong early candidate; 65–79 = watchlist; below 65 = low priority.
        A high score is not a confirmed breakout. Scores are screening heuristics, not calibrated probabilities.
        """)
else:
    st.info("No scan results loaded. Click **Run / refresh scan** in the sidebar. A full scan can take several minutes.")

if bt_button:
    try:
        with st.spinner(f"Downloading history and evaluating {bt_ticker}…"):
            events = backtest_ticker(bt_ticker, start=str(bt_start), breakout_pct=bt_pct, horizon=bt_days)
            summary = backtest_summary(events)
        st.subheader(f"Historical event study: {bt_ticker}")
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Signals (score ≥65)", summary["signals"])
        x2.metric("Hit rate", "—" if pd.isna(summary["hit_rate"]) else f"{summary['hit_rate']:.1%}")
        x3.metric("Median forward max return", "—" if pd.isna(summary["median_max_return"]) else f"{summary['median_max_return']:.1%}")
        x4.metric("Median forward min return", "—" if pd.isna(summary["median_adverse_return"]) else f"{summary['median_adverse_return']:.1%}")
        st.caption(f"Hit = future high reaches +{bt_pct:.0%} within {bt_days} sessions after signal-date close. Not a portfolio backtest.")
        st.dataframe(events.tail(100), use_container_width=True, hide_index=True)
        st.download_button("Download event-study CSV", events.to_csv(index=False),
                           file_name=f"{bt_ticker}_event_study.csv", mime="text/csv")
    except Exception as exc:
        st.error(f"Backtest failed: {exc}")

st.divider()
st.caption("Data quality: Yahoo Finance is unofficial; delayed quotes, partial candles, corporate-action adjustments, missing metadata, and rate limits can occur. Not suitable for execution-grade real-time trading.")

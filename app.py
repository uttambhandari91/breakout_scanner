from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from scanner import scan_universe

NY = ZoneInfo("America/New_York")

st.set_page_config(
    page_title="500-Stock Intraday Breakout Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("📈 500-Stock US Intraday Breakout Scanner")
st.caption("Yahoo Finance data • 500 US-listed symbols • 5-minute breakout detection")
st.caption("Your 102 priority symbols are combined with current S&P 500 constituents to create a 500-symbol universe. This is a broad large-cap universe, not every US-listed stock.")

with st.sidebar:
    st.header("Scanner settings")
    auto_refresh = st.checkbox("Auto-refresh every 5 minutes", value=True)
    show_all = st.checkbox("Show all scanned stocks", value=False)
    st.caption("Yahoo Finance data is unofficial and may be delayed, incomplete, or rate-limited.")
    st.divider()
    st.markdown("**Signal rules**")
    st.write("- Completed 5-minute candle")
    st.write("- Same-time-slot relative volume ≥ 1.5")
    st.write("- Daily close above MA20 and MA20 above MA50")
    st.write("- Break above previous 20-session resistance")
    st.write("- 2R target; no overnight positions")

if auto_refresh:
    st_autorefresh(interval=5 * 60 * 1000, key="nasdaq300_refresh")

@st.cache_data(ttl=240, show_spinner=False)
def get_cached_scan():
    return scan_universe()

col1, col2 = st.columns([1, 5])
with col1:
    refresh_now = st.button("🔄 Scan now", type="primary", use_container_width=True)
with col2:
    st.caption("The scan refreshes every 5 minutes when automatic refresh is enabled.")

if refresh_now:
    get_cached_scan.clear()

with st.spinner("Downloading daily and 5-minute data for 500 stocks in batches..."):
    try:
        results, status = get_cached_scan()
    except Exception as exc:
        st.error(f"Scanner error: {exc}")
        st.stop()

checked_at = status.get("checked_at")
if checked_at:
    st.caption(f"Last scan: {checked_at.strftime('%Y-%m-%d %H:%M:%S %Z')}")

if status.get("message"):
    if status.get("market_open"):
        st.success(status["message"])
    else:
        st.info(status["message"])

if status.get("market_close_time"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Stocks in universe", status.get("universe_count", 0))
    c2.metric("Stocks with results", status.get("rows_returned", 0))
    c3.metric(
        "Planned exit time (ET)",
        status["force_exit_time"].strftime("%H:%M")
    )

if status.get("universe_tickers"):
    with st.expander(f"View the complete scan universe ({len(status['universe_tickers'])} tickers)"):
        tickers = status["universe_tickers"]
        st.write(", ".join(tickers))
        st.download_button(
            "Download 500-stock ticker list",
            data=("\n".join(tickers)).encode("utf-8"),
            file_name="scanner_500_tickers.txt",
            mime="text/plain",
        )

errors = status.get("symbols_with_download_errors", [])
if errors:
    with st.expander(f"Symbols with missing Yahoo data ({len(errors)})"):
        st.write(", ".join(errors))

if results.empty:
    st.warning(
        "No scan results are available. Check that the market is open, "
        "then try again. Yahoo Finance may also have temporarily limited requests."
    )
    st.stop()

confirmed = results[results["Classification"] == "Confirmed breakout"]
approaching = results[results["Classification"] == "Approaching resistance"]
stale = results[results["Classification"] == "Stale data"]

m1, m2, m3 = st.columns(3)
m1.metric("Confirmed breakouts", len(confirmed))
m2.metric("Approaching resistance", len(approaching))
m3.metric("Stale data", len(stale))

st.subheader("🚀 Confirmed breakout signals")
if confirmed.empty:
    st.info("No confirmed breakouts currently meet all scanner conditions.")
else:
    st.dataframe(
        confirmed,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=100, format="%.1f"
            )
        }
    )

st.subheader("👀 Approaching resistance")
if approaching.empty:
    st.info("No bullish-trend stocks are currently within 1.5% below resistance.")
else:
    st.dataframe(
        approaching,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=100, format="%.1f"
            )
        }
    )

if show_all:
    st.subheader("All scanned stocks")
    st.dataframe(results, use_container_width=True, hide_index=True)

csv = results.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download scan results (CSV)",
    data=csv,
    file_name=f"us500_breakout_scan_{datetime.now(NY).strftime('%Y%m%d_%H%M')}.csv",
    mime="text/csv"
)

with st.expander("How to interpret the scanner"):
    st.markdown(
        """
        - **Confirmed breakout:** A completed 5-minute candle crossed above the
          previous 20 completed daily-session high, the daily trend filter is
          bullish, and same-time-slot relative volume is at least 1.5.
        - **Approaching resistance:** Price is up to 1.5% below that resistance
          and the daily trend filter is bullish.
        - **Stale data:** The latest completed 5-minute candle is more than
          15 minutes old. A stale row is never labeled a confirmed breakout.
        - **Entry:** The latest completed 5-minute close when the signal is detected.
        - **Stop loss:** 1.5 times the recent 5-minute true-range estimate below entry,
          with a small minimum risk floor.
        - **Target:** Two times the entry-to-stop risk.
        - **Exit by:** 15 minutes before the official exchange close, including
          scheduled early-close sessions.

        The levels are estimates for research, not orders. The scanner does not
        monitor a broker position or execute trades.
        """
    )

st.warning(
    "Important: Yahoo Finance through yfinance is not a guaranteed real-time "
    "market-data service. Prices and volume may be delayed or missing. Confirm "
    "quotes with your broker before making any trading decision. A 5-minute "
    "breakout signal is not a guarantee of follow-through."
)

st.caption(
    "This scanner is a screening tool only. It does not place orders, manage "
    "positions, or guarantee an exit before the close."
)

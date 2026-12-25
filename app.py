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
    st.write("- Historical signals are never current entry signals")
    st.write("- 2R target; no overnight positions")

if auto_refresh:
    st_autorefresh(interval=5 * 60 * 1000, key="us500_refresh")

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
    st.caption(f"Last scanner refresh: {checked_at.strftime('%Y-%m-%d %H:%M:%S %Z')}")

if status.get("message"):
    if status.get("market_open"):
        st.success(status["message"])
    else:
        st.info(status["message"])

if status.get("market_close_time"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Stocks in universe", status.get("universe_count", 0))
    c2.metric("Stocks with results", status.get("rows_returned", 0))
    c3.metric("Today's planned exit (ET)", status["force_exit_time"].strftime("%H:%M"))
else:
    c1, c2 = st.columns(2)
    c1.metric("Stocks in universe", status.get("universe_count", 0))
    c2.metric("Historical rows", status.get("historical_rows", 0))

if status.get("universe_tickers"):
    with st.expander(f"View the complete scan universe ({len(status['universe_tickers'])} tickers)"):
        tickers = status["universe_tickers"]
        st.write(", ".join(tickers))
        st.download_button(
            "Download 500-stock ticker list", data="\n".join(tickers).encode("utf-8"),
            file_name="scanner_500_tickers.txt", mime="text/plain"
        )

errors = status.get("symbols_with_download_errors", [])
if errors:
    with st.expander(f"Symbols with missing Yahoo data ({len(errors)})"):
        st.write(", ".join(errors))

if results.empty:
    st.warning(
        "No usable stock data was returned. This may happen if Yahoo Finance is temporarily "
        "unavailable, rate-limiting requests, or returning incomplete intraday history. "
        "Try Scan now in a few minutes."
    )
    st.stop()

current = results[results["Data Type"] == "Current session"]
historical = results[results["Data Type"] == "Historical only"]
confirmed = current[current["Classification"] == "Confirmed breakout"]
approaching = current[current["Classification"] == "Approaching resistance"]
stale = current[current["Classification"] == "Stale data"]
historical_breakouts = historical[historical["Classification"] == "Historical breakout"]
historical_approaching = historical[historical["Classification"] == "Historical approaching resistance"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Today's confirmed breakouts", len(confirmed))
m2.metric("Today's approaching resistance", len(approaching))
m3.metric("Today's stale rows", len(stale))
m4.metric("Historical rows", len(historical))

st.subheader("🚀 Today's confirmed breakout signals")
if confirmed.empty:
    st.info("No current-session confirmed breakouts meet all scanner conditions. Historical signals are not counted here.")
else:
    st.dataframe(confirmed, use_container_width=True, hide_index=True,
                 column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f")})

st.subheader("👀 Today's approaching resistance")
if approaching.empty:
    st.info("No current-session bullish-trend stocks are currently within 1.5% below resistance.")
else:
    st.dataframe(approaching, use_container_width=True, hide_index=True,
                 column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f")})

if not historical.empty:
    st.divider()
    st.subheader("🗂️ Previous-session results — historical only")
    st.warning("These results are from the latest available completed trading session. They are for research only, not current buy or entry signals.")
    h1, h2 = st.columns(2)
    h1.metric("Historical breakout patterns", len(historical_breakouts))
    h2.metric("Historical approaching resistance", len(historical_approaching))
    if not historical_breakouts.empty:
        st.markdown("**Historical breakout patterns**")
        st.dataframe(historical_breakouts, use_container_width=True, hide_index=True)
    if not historical_approaching.empty:
        st.markdown("**Historical approaching resistance**")
        st.dataframe(historical_approaching, use_container_width=True, hide_index=True)
    if show_all:
        with st.expander("All historical rows"):
            st.dataframe(historical, use_container_width=True, hide_index=True)

if show_all:
    st.subheader("All current-session scanned stocks")
    st.dataframe(current, use_container_width=True, hide_index=True)

csv = results.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download scan results (CSV)", data=csv,
    file_name=f"us500_breakout_scan_{datetime.now(NY).strftime('%Y%m%d_%H%M')}.csv",
    mime="text/csv"
)

with st.expander("How to interpret the scanner"):
    st.markdown(
        """
        - **Today's confirmed breakout:** A completed 5-minute candle crossed above the previous 20 completed daily-session high, the daily trend filter is bullish, same-time-slot relative volume is at least 1.5, and the data belongs to today's session.
        - **Today's approaching resistance:** Current-session price is up to 1.5% below resistance and the daily trend filter is bullish.
        - **Historical breakout:** The pattern occurred in the latest available prior session (or after today's session ended). It is displayed for research only and is not a current entry signal.
        - **Stale data:** The latest completed current-session 5-minute candle is more than 15 minutes old.
        - **Entry / stop / target:** Calculated only for current-session confirmed breakouts. Historical rows intentionally have no entry, stop, or target values.
        - **Data age:** Measured from the expected end of the latest completed 5-minute candle, not from an independently verified Yahoo feed timestamp.

        The scanner does not monitor a broker position or execute trades. Yahoo Finance through yfinance is not a guaranteed real-time market-data service.
        """
    )

st.warning(
    "Important: Yahoo Finance through yfinance is not a guaranteed real-time market-data service. "
    "Prices and volume may be delayed or missing. Confirm quotes with your broker before making "
    "any trading decision. A 5-minute breakout signal is not a guarantee of follow-through."
)
st.caption("This scanner is a screening tool only. It does not place orders, manage positions, or guarantee an exit before the close.")

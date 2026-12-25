from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo
import os

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from scanner import scan_universe

NY = ZoneInfo("America/New_York")

st.set_page_config(
    page_title="300-Stock Intraday Breakout Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 300-Stock US Intraday Breakout Dashboard")
st.caption(
    "Twelve Data • 300 US large-cap symbols • rotating 5-minute candles • "
    "current-session signals only"
)

def get_api_key() -> str:
    """Read the Twelve Data key from Streamlit Secrets or an environment variable."""
    try:
        secret_value = st.secrets.get("TWELVE_DATA_API_KEY", "")
        if secret_value:
            return str(secret_value).strip()
    except Exception:
        pass
    return os.getenv("TWELVE_DATA_API_KEY", "").strip()


with st.sidebar:
    st.header("Dashboard settings")
    auto_refresh = st.checkbox("Auto-refresh every 1 minute", value=True)
    show_all = st.checkbox("Show all current-session rows", value=False)
    st.divider()
    st.markdown("**Breakout rules**")
    st.write("- Completed 5-minute candle from today's regular session")
    st.write("- Same-time-slot 5-minute RVOL ≥ 1.5")
    st.write("- Previous completed daily close above MA20")
    st.write("- MA20 above MA50")
    st.write("- Break above previous 20-session resistance")
    st.write("- Approaching resistance: within 1.5% below")
    st.write("- Entry, stop, and 2R target only for fresh confirmed breakouts")
    st.write("- No overnight positions; planned exit 15 minutes before close")
    st.divider()
    st.markdown("**Twelve Data Basic limits**")
    st.write("- 8 API credits per minute")
    st.write("- 800 API credits per UTC day")
    st.write("- 8 trial WebSocket credits; this dashboard uses REST 5-minute candles")
    st.caption(
        "The free US real-time feed is a venue sample, not the consolidated US market tape. "
        "Prices and volume may differ from your broker."
    )

if auto_refresh:
    st_autorefresh(interval=60 * 1000, key="twelve_data_300_refresh")

api_key = get_api_key()
if not api_key:
    st.error("Your Twelve Data API key is not configured.")
    st.markdown(
        """
        **Add your API key to Streamlit Community Cloud:**

        1. Open your app in Streamlit Community Cloud.
        2. Open **Settings → Secrets**.
        3. Add the following line, replacing the placeholder with your own key:

        ```toml
        TWELVE_DATA_API_KEY = "YOUR_TWELVE_DATA_API_KEY"
        ```

        4. Save the Secrets settings and restart the app.

        For local use, add the same setting to `.streamlit/secrets.toml`, or set the
        `TWELVE_DATA_API_KEY` environment variable.
        """
    )
    st.stop()

refresh_col, info_col = st.columns([1, 5])
with refresh_col:
    manual_refresh = st.button("🔄 Scan now", type="primary", use_container_width=True)
with info_col:
    st.caption(
        "The dashboard checks for new data every minute. The API scheduler enforces "
        "Twelve Data's free-plan limits even if you press Scan now repeatedly."
    )

try:
    with st.spinner("Updating the rotating 300-stock scan within Twelve Data's free limits..."):
        results, status = scan_universe(api_key)
except Exception as exc:
    st.error(f"Scanner error: {exc}")
    st.stop()

checked_at = status.get("checked_at")
if checked_at:
    st.caption(f"Dashboard refresh: {checked_at.strftime('%Y-%m-%d %H:%M:%S %Z')}")

if status.get("message"):
    if status.get("market_open"):
        st.success(status["message"])
    else:
        st.info(status["message"])

# Dashboard overview
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Stock universe", status.get("universe_count", 0))
m2.metric(
    "Daily baselines ready",
    f"{status.get('daily_baselines_ready', 0)}/{status.get('daily_baselines_total', 300)}",
)
m3.metric("Today's intraday updates", status.get("intraday_symbols_updated_today", 0))
m4.metric("API credits used today", status.get("api_calls_today", 0))
m5.metric("API credits remaining", status.get("api_credits_remaining", 0))

st.progress(
    min(
        1.0,
        status.get("daily_baselines_ready", 0)
        / max(1, status.get("daily_baselines_total", 300)),
    ),
    text="Daily baseline preparation",
)

if status.get("market_close_time"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Market open (ET)", status["market_open_time"].strftime("%H:%M"))
    c2.metric("Market close (ET)", status["market_close_time"].strftime("%H:%M"))
    c3.metric("Planned exit (ET)", status["force_exit_time"].strftime("%H:%M"))

if status.get("universe_tickers"):
    with st.expander(f"View the 300-stock universe ({len(status['universe_tickers'])} tickers)"):
        tickers = status["universe_tickers"]
        st.write(", ".join(tickers))
        st.download_button(
            "Download 300-stock ticker list",
            data="\\n".join(tickers).encode("utf-8"),
            file_name="us300_ticker_universe.txt",
            mime="text/plain",
        )

st.divider()
st.subheader("🚀 Current-session confirmed breakouts")
if results.empty:
    st.info(
        "No current-session 5-minute rows are available yet. This can happen before the first "
        "completed candle, while the 300-stock rotation is still running, when the market is "
        "closed, or when Twelve Data has reached its free-plan limit. Yesterday's candles are "
        "never substituted for today's data."
    )
    if status.get("last_error"):
        st.warning(status["last_error"])
    if status.get("symbols_with_download_errors"):
        with st.expander(
            f"Symbols with unavailable data or errors ({len(status['symbols_with_download_errors'])})"
        ):
            st.write(", ".join(status["symbols_with_download_errors"]))
    st.stop()

confirmed = results[results["Classification"] == "Confirmed breakout"]
approaching = results[results["Classification"] == "Approaching resistance"]
stale = results[results["Classification"] == "Stale data"]
no_signal = results[results["Classification"] == "No signal"]

s1, s2, s3, s4 = st.columns(4)
s1.metric("Confirmed breakouts", len(confirmed))
s2.metric("Approaching resistance", len(approaching))
s3.metric("Stale current-session rows", len(stale))
s4.metric("No signal", len(no_signal))

if confirmed.empty:
    st.info("No fresh confirmed breakouts currently meet all entry conditions.")
else:
    st.dataframe(
        confirmed,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=100, format="%.1f"
            )
        },
    )

st.subheader("👀 Approaching resistance")
if approaching.empty:
    st.info("No fresh bullish-trend stocks are currently within 1.5% below resistance.")
else:
    st.dataframe(
        approaching,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=100, format="%.1f"
            )
        },
    )

if not stale.empty:
    with st.expander(f"Stale current-session data — not entry signals ({len(stale)})"):
        st.warning(
            "These rows contain today's candles, but the latest completed candle is more than "
            "15 minutes old. They cannot be classified as confirmed breakouts."
        )
        st.dataframe(stale, use_container_width=True, hide_index=True)

if show_all and not no_signal.empty:
    with st.expander(f"All other current-session rows ({len(no_signal)})"):
        st.dataframe(no_signal, use_container_width=True, hide_index=True)

csv = results.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download today's scan results (CSV)",
    data=csv,
    file_name=f"us300_current_session_{datetime.now(NY).strftime('%Y%m%d_%H%M')}.csv",
    mime="text/csv",
)

with st.expander("How the 300-stock rotation works"):
    st.markdown(
        f"""
        - The scanner retains your 102 priority symbols, then adds S&P 500 constituents
          until it has exactly 300 unique tickers.
        - Daily technical baselines are retrieved once for each session date and cached.
        - The scanner requests no more than 8 API credits per minute and reserves 20
          credits from the Basic plan's 800-credit daily allowance.
        - It uses about 301 daily-history credits (300 stocks plus SPY), leaving at
          most 479 credits for intraday requests under the 780-credit safety cap.
        - During the first live setup, daily baselines and intraday updates are
          interleaved at up to 4 requests each per minute. That initial 300-symbol
          intraday pass can take about 75 minutes.
        - Once daily baselines are ready, the scanner can use up to 8 intraday credits
          per minute. The remaining daily allowance is not enough to refresh all
          300 symbols repeatedly throughout the day.
        - A full 300-symbol pass at 8 symbols per minute is about 38 minutes in theory;
          the free daily credit cap means the real scan cadence is slower and some
          rows will be stale. Stale rows are never confirmed breakout signals.
        - Only completed candles from today's regular session can appear in the tables.
          The app never displays prior-session patterns as current signals.
        - Same-time-slot RVOL compares the latest completed 5-minute candle with the
          median volume for that same time slot on prior sessions.
        - Entry, stop, and 2R target estimates are shown only for fresh confirmed
          breakouts. They are screening estimates, not orders.
        """
    )

if status.get("last_error"):
    with st.expander("Most recent data/API message"):
        st.warning(status["last_error"])

if status.get("symbols_with_download_errors"):
    with st.expander(
        f"Symbols with unavailable data or errors ({len(status['symbols_with_download_errors'])})"
    ):
        st.write(", ".join(status["symbols_with_download_errors"]))

st.warning(
    "Data limitation: Twelve Data's free US real-time feed is sourced from venues representing "
    "about 5% of US trading volume, not the consolidated tape. The rotating REST scan is not "
    "instantaneous and does not stream all 300 stocks simultaneously. Verify prices and volume "
    "with your broker before making a trading decision."
)
st.caption(
    "This dashboard is a screening tool only. It does not place orders, manage positions, "
    "guarantee execution prices, or guarantee an exit before the market close."
)


from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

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

st.caption(
    "Yahoo Finance data • 500 US-listed symbols • "
    "5-minute breakout + retest confirmation"
)

st.caption(
    "Your 102 priority symbols are combined with current S&P 500 constituents to create "
    "a 500-symbol universe. This is a broad large-cap universe, not every US-listed stock."
)

# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("Scanner settings")

    auto_refresh = st.checkbox(
        "Auto-refresh every 5 minutes",
        value=True
    )

    show_all = st.checkbox(
        "Show all scanned stocks",
        value=False
    )

    st.caption(
        "Yahoo Finance data is unofficial and may be delayed, incomplete, or rate-limited."
    )

    st.divider()

    st.markdown("**Seven-step confirmation rules**")

    st.write("1. Resistance tested at least twice")
    st.write("2. Completed 5-minute close above resistance")
    st.write("3. Breakout-candle RVOL ≥ 1.5×")
    st.write("4. Retest holds and rebounds")
    st.write("5. Stock and SPY daily trends are bullish")
    st.write("6. Two later 5-minute bars hold the level")
    st.write("7. Stop below breakout/retest structure; target 2R")

    st.caption(
        "BRVol is not calculated because its exact indicator formula/provider definition "
        "was not supplied. The scanner uses measurable same-slot RVOL ≥ 1.5×."
    )


# --------------------------------------------------
# AUTOMATIC REFRESH
# --------------------------------------------------

if auto_refresh:

    st_autorefresh(
        interval=5 * 60 * 1000,
        key="us500_refresh"
    )


# --------------------------------------------------
# CACHED SCANNER
# --------------------------------------------------

@st.cache_data(ttl=240, show_spinner=False)
def get_cached_scan():

    return scan_universe()


# --------------------------------------------------
# MANUAL SCAN BUTTON
# --------------------------------------------------

col1, col2 = st.columns([1, 5])

with col1:

    refresh_now = st.button(
        "🔄 Scan now",
        type="primary",
        use_container_width=True
    )

with col2:

    st.caption(
        "The scan refreshes every 5 minutes when automatic refresh is enabled."
    )

if refresh_now:

    get_cached_scan.clear()


# --------------------------------------------------
# RUN SCANNER
# --------------------------------------------------

with st.spinner(
    "Downloading daily and 5-minute data for 500 stocks in batches..."
):

    try:

        results, status = get_cached_scan()

    except Exception as exc:

        st.error(f"Scanner error: {exc}")
        st.stop()


# --------------------------------------------------
# SCAN STATUS
# --------------------------------------------------

checked_at = status.get("checked_at")

if checked_at:

    st.caption(
        f"Last scanner refresh: "
        f"{checked_at.strftime('%Y-%m-%d %H:%M:%S %Z')}"
    )


if status.get("message"):

    if status.get("market_open"):

        st.success(status["message"])

    else:

        st.info(status["message"])


if status.get("market_close_time"):

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Stocks in universe",
        status.get("universe_count", 0)
    )

    c2.metric(
        "Stocks with results",
        status.get("rows_returned", 0)
    )

    c3.metric(
        "Today's planned exit (ET)",
        status["force_exit_time"].strftime("%H:%M")
    )

else:

    c1, c2 = st.columns(2)

    c1.metric(
        "Stocks in universe",
        status.get("universe_count", 0)
    )

    c2.metric(
        "Historical rows",
        status.get("historical_rows", 0)
    )


# --------------------------------------------------
# SPY MARKET STATUS
# --------------------------------------------------

if status.get("market_supportive") is True:

    st.success("SPY daily trend filter: supportive")

elif status.get("market_supportive") is False:

    st.warning(
        "SPY daily trend filter: not supportive — new entries are filtered out"
    )


# --------------------------------------------------
# STOCK UNIVERSE
# --------------------------------------------------

if status.get("universe_tickers"):

    with st.expander(
        f"View the complete scan universe "
        f"({len(status['universe_tickers'])} tickers)"
    ):

        tickers = status["universe_tickers"]

        st.write(", ".join(tickers))

        st.download_button(
            "Download 500-stock ticker list",
            data="\n".join(tickers).encode("utf-8"),
            file_name="scanner_500_tickers.txt",
            mime="text/plain"
        )


# --------------------------------------------------
# DOWNLOAD ERRORS
# --------------------------------------------------

errors = status.get("symbols_with_download_errors", [])

if errors:

    with st.expander(
        f"Symbols with missing Yahoo data ({len(errors)})"
    ):

        st.write(", ".join(errors))


# --------------------------------------------------
# CHECK RESULTS
# --------------------------------------------------

if results.empty:

    st.warning(
        "No usable stock data was returned. Yahoo Finance may be temporarily unavailable, "
        "rate-limiting requests, or returning incomplete intraday history. "
        "Try Scan now later."
    )

    st.stop()


# --------------------------------------------------
# SEPARATE CURRENT AND HISTORICAL RESULTS
# --------------------------------------------------

current = results[
    results["Data Type"] == "Current session"
].copy()

historical = results[
    results["Data Type"] == "Historical only"
].copy()


# --------------------------------------------------
# BREAKOUT CLASSIFICATIONS
# --------------------------------------------------

confirmed = current[
    current["Classification"] == "Confirmed retest entry"
]

retest_wait = current[
    current["Classification"] == "Retest awaiting 2-bar confirmation"
]

breakout_wait = current[
    current["Classification"] == "Breakout awaiting retest"
]

approaching = current[
    current["Classification"] == "Approaching resistance"
]

stale = current[
    current["Classification"] == "Stale data"
]


historical_confirmed = historical[
    historical["Classification"] == "Historical confirmed retest"
]

historical_breakouts = historical[
    historical["Classification"] == "Historical breakout awaiting retest"
]


# --------------------------------------------------
# BREAKOUT SUMMARY METRICS
# --------------------------------------------------

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Confirmed retest entries",
    len(confirmed)
)

m2.metric(
    "Retest awaiting 2 bars",
    len(retest_wait)
)

m3.metric(
    "Breakout awaiting retest",
    len(breakout_wait)
)

m4.metric(
    "Approaching resistance",
    len(approaching)
)


# --------------------------------------------------
# CONFIRMED BREAKOUT ENTRIES
# --------------------------------------------------

st.subheader("🚀 Confirmed breakout + retest entries")

st.caption(
    "These are the only rows that receive entry, stop-loss, and 2R target values. "
    "They must pass the structure, volume, retest, market, and two-bar hold checks."
)

if confirmed.empty:

    st.info(
        "No current-session stocks have passed all seven steps. This is expected when "
        "the market is closed or when no setup has completed its retest confirmation."
    )

else:

    st.dataframe(
        confirmed,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# BREAKOUT WAITING FOR RETEST
# --------------------------------------------------

st.subheader("⏳ Breakout detected — waiting for retest")

if breakout_wait.empty:

    st.info(
        "No current-session breakout is waiting for a retest."
    )

else:

    st.dataframe(
        breakout_wait,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# RETEST WAITING FOR CONFIRMATION
# --------------------------------------------------

st.subheader(
    "🔎 Retest detected — waiting for two-bar confirmation"
)

if retest_wait.empty:

    st.info(
        "No current-session retest is waiting for its two-bar confirmation."
    )

else:

    st.dataframe(
        retest_wait,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# APPROACHING RESISTANCE
# --------------------------------------------------

st.subheader("👀 Approaching resistance")

if approaching.empty:

    st.info(
        "No current-session stocks are within 1.5% below resistance "
        "and passing the trend filters."
    )

else:

    st.dataframe(
        approaching,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# HISTORICAL RESULTS
# --------------------------------------------------

if not historical.empty:

    st.divider()

    st.subheader(
        "🗂️ Previous-session results — historical only"
    )

    st.warning(
        "Historical patterns are for research only. They are not current buy or entry signals, "
        "and entry/stop/target values are intentionally blank."
    )

    h1, h2 = st.columns(2)

    h1.metric(
        "Historical confirmed retests",
        len(historical_confirmed)
    )

    h2.metric(
        "Historical breakout setups",
        len(historical_breakouts)
    )

    if not historical_confirmed.empty:

        st.markdown("**Historical confirmed retests**")

        st.dataframe(
            historical_confirmed,
            use_container_width=True,
            hide_index=True
        )

    if not historical_breakouts.empty:

        st.markdown(
            "**Historical breakouts awaiting retest**"
        )

        st.dataframe(
            historical_breakouts,
            use_container_width=True,
            hide_index=True
        )

    if show_all:

        with st.expander("All historical rows"):

            st.dataframe(
                historical,
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# ALL CURRENT SESSION RESULTS
# --------------------------------------------------

if show_all:

    st.subheader("All current-session scanned stocks")

    st.dataframe(
        current,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# ORIGINAL CSV DOWNLOAD — UNCHANGED
# --------------------------------------------------

csv = results.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download scan results (CSV)",
    data=csv,
    file_name=(
        f"us500_breakout_scan_"
        f"{datetime.now(NY).strftime('%Y%m%d_%H%M')}.csv"
    ),
    mime="text/csv"
)


# --------------------------------------------------
# ADDITIONAL EMA20 > EMA200 CSV DOWNLOAD
# --------------------------------------------------

st.divider()

st.subheader("📈 EMA20 > EMA200 Momentum Stocks")

st.caption(
    "Separate list of scanned stocks where EMA20 is above EMA200. "
    "This additional momentum filter does not change the existing "
    "seven-step breakout scanner."
)


# Check that scanner.py supplied the required EMA column.
if "EMA20 > EMA200" not in results.columns:

    st.error(
        "EMA20 > EMA200 column is missing from scanner results. "
        "Please check the EMA calculations and rows.append() "
        "inside scanner.py."
    )

else:

    # Select stocks where EMA20 is above EMA200.
    ema_bullish = results[
        results["EMA20 > EMA200"].fillna(False).astype(bool)
    ].copy()

    # Sort by existing breakout score, highest first.
    ema_bullish = ema_bullish.sort_values(
        by="Score",
        ascending=False
    )

    # Columns for the additional EMA CSV.
    ema_csv_columns = [
        "Ticker",
        "Company",
        "Price",
        "EMA20",
        "EMA200",
        "EMA20 > EMA200",
        "Daily Trend",
        "Distance to Resistance (%)",
        "Resistance",
        "RS vs SPY (20d %)",
        "5m RVOL (latest)",
        "Breakout RVOL",
        "Score",
        "Classification",
        "Data Type",
    ]

    # Keep only columns available in scanner results.
    available_columns = [
        column
        for column in ema_csv_columns
        if column in ema_bullish.columns
    ]

    st.metric(
        "Stocks with EMA20 > EMA200",
        len(ema_bullish)
    )

    # Download separate EMA20 > EMA200 CSV.
    st.download_button(
        "⬇️ Download EMA20 > EMA200 Stocks (CSV)",
        data=ema_bullish[available_columns].to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            f"ema20_above_ema200_"
            f"{datetime.now(NY).strftime('%Y%m%d_%H%M')}.csv"
        ),
        mime="text/csv"
    )

    if ema_bullish.empty:

        st.info(
            "No stocks currently meet the EMA20 > EMA200 condition."
        )

    else:

        st.dataframe(
            ema_bullish[available_columns],
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# EXPLANATION OF SEVEN-STEP SCANNER
# --------------------------------------------------

with st.expander("How the seven-step scanner works"):

    st.markdown(
        """
        1. **Structure:** The scanner uses the highest high from the previous 20 completed
           daily sessions as resistance. At least two daily highs must be within 0.5% of
           that resistance.

        2. **Breakout close:** A completed 5-minute candle must cross from at/below
           resistance to above it.

        3. **Volume:** The breakout candle's volume must be at least 1.5 times the median
           volume for that same 5-minute time slot across available prior sessions.

        4. **Retest:** A later candle must revisit the resistance area, close above
           resistance, and close higher than the preceding candle.

        5. **Environment:** The stock must have daily close > MA20 > MA50, and SPY must
           also have daily close > MA20 > MA50.

        6. **Two-bar hold:** The next two completed 5-minute candles must close above
           resistance and must not undercut it by more than the configured tolerance.

        7. **Stop/target:** Stop is placed below the lower of the breakout-candle low and
           retest-candle low, with a small ATR buffer. Target is 2 times the entry-to-stop risk.

        **Additional EMA filter:** The separate EMA momentum CSV identifies stocks where
        EMA20 > EMA200. This condition does not change the seven-step breakout rules.

        **Important limitations:** The resistance-touch test is a daily-bar approximation,
        not manual chart-pattern recognition. BRVol is not implemented because no precise
        BRVol formula or data-provider definition was supplied. Yahoo Finance through
        yfinance is not a guaranteed real-time market-data service.
        """
    )


# --------------------------------------------------
# FINAL WARNING
# --------------------------------------------------

st.warning(
    "This scanner is a screening tool, not a trading system. Yahoo Finance data may be delayed, "
    "incomplete, or rate-limited. Verify prices and volume with your broker before trading. "
    "A confirmed setup does not guarantee follow-through or prevent losses."
)

st.caption(
    "The scanner does not place orders or monitor broker positions. "
    "It cannot guarantee an exit before the market close."
)

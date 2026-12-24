
import streamlit as st
import pandas as pd
import logging

from scanner import scan, signals, backtest, summarize

logging.basicConfig(level=logging.INFO)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Early Breakout Stock Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Early Breakout Detection System")

st.caption(
    "Early breakout research scanner. "
    "Not a buy/sell recommendation. "
    "Yahoo Finance data may be delayed, incomplete, or unavailable."
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "scan_results" not in st.session_state:
    st.session_state.scan_results = pd.DataFrame()

if "signal_results" not in st.session_state:
    st.session_state.signal_results = pd.DataFrame()

if "backtest_results" not in st.session_state:
    st.session_state.backtest_results = pd.DataFrame()

if "backtest_summary" not in st.session_state:
    st.session_state.backtest_summary = pd.DataFrame()


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🔍 Stock Scanner",
    "🚀 Breakout Signals",
    "📊 Backtesting"
])


# ==================================================
# TAB 1: STOCK SCANNER
# ==================================================

with tab1:

    st.header("Market-wide Early Breakout Scanner")

    st.write(
        "Scan current S&P 500 and Nasdaq-100 constituents "
        "for stocks showing early breakout characteristics."
    )

    intraday = st.checkbox(
        "Include 5-minute intraday volume confirmation",
        value=False,
        help="Intraday scanning requires additional Yahoo Finance requests."
    )

    if st.button(
        "🔄 Run Stock Scanner",
        type="primary",
        key="run_scan"
    ):

        try:
            with st.spinner(
                "Scanning stocks. This may take several minutes..."
            ):

                results = scan(intraday=intraday)

                st.session_state.scan_results = results

        except Exception as e:
            st.error(f"Scanner failed: {e}")

    df = st.session_state.scan_results

    if not df.empty:

        st.success(f"Scan completed: {len(df)} qualifying stocks found.")

        # Summary metrics
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Qualifying Stocks",
            len(df)
        )

        c2.metric(
            "Breakout Signals",
            int(df["Breakout"].fillna(False).sum())
        )

        c3.metric(
            "Average Score",
            f"{df['Score'].mean():.1f}"
        )

        c4.metric(
            "Highest Score",
            f"{df['Score'].max():.1f}"
        )

        st.subheader("Stock Scanner Results")

        # Minimum score filter
        minimum_score = st.slider(
            "Minimum Early Breakout Score",
            min_value=0,
            max_value=100,
            value=65,
            key="minimum_score"
        )

        filtered = df[df["Score"] >= minimum_score].copy()

        # Search ticker
        ticker_search = st.text_input(
            "Search ticker",
            key="ticker_search"
        ).strip().upper()

        if ticker_search:
            filtered = filtered[
                filtered["Ticker"].str.contains(
                    ticker_search,
                    case=False,
                    na=False
                )
            ]

        # Sort results
        filtered = filtered.sort_values(
            "Score",
            ascending=False
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Close": st.column_config.NumberColumn(
                    "Close Price",
                    format="$%.2f"
                ),
                "High": st.column_config.NumberColumn(
                    "Daily High",
                    format="$%.2f"
                ),
                "Score": st.column_config.ProgressColumn(
                    "Early Breakout Score",
                    min_value=0,
                    max_value=100,
                    format="%.1f"
                ),
                "DollarVol": st.column_config.NumberColumn(
                    "Average Dollar Volume",
                    format="$%.0f"
                ),
                "RS": st.column_config.NumberColumn(
                    "Relative Strength vs SPY",
                    format="%.2f%%"
                ),
                "Resistance": st.column_config.NumberColumn(
                    "Resistance",
                    format="$%.2f"
                ),
                "ATR": st.column_config.NumberColumn(
                    "ATR",
                    format="$%.2f"
                ),
                "VsResistance": st.column_config.NumberColumn(
                    "Distance to Resistance",
                    format="%.2f%%"
                )
            }
        )

        # CSV download
        st.download_button(
            "⬇️ Download Scanner Results CSV",
            data=filtered.to_csv(index=False),
            file_name="early_breakout_candidates.csv",
            mime="text/csv"
        )

        with st.expander("Understanding the scanner score"):

            st.markdown("""
            The scanner calculates a score from 0 to 100 using:

            - Relative volume (RVOL): 15 points
            - Volume trend: 10 points
            - Buying pressure proxy: 15 points
            - Relative strength vs SPY: 20 points
            - Moving-average trend: 10 points
            - ATR contraction: 10 points
            - Proximity to resistance: 10 points
            - Avoiding recent price extension: 10 points

            **Important:** A score of 65 or higher is an initial
            screening threshold, not a confirmed breakout or a
            calibrated probability of success.
            """)

    else:

        st.info(
            "No scan results loaded. Click Run Stock Scanner to begin."
        )


# ==================================================
# TAB 2: BREAKOUT SIGNALS
# ==================================================

with tab2:

    st.header("Confirmed Daily Breakout Signals")

    st.write(
        "This section looks for stocks that have closed above "
        "their previous 20-session resistance with RVOL of at least 1.5."
    )

    st.warning(
        "These are daily closing breakout conditions, not live "
        "five-minute breakout confirmations."
    )

    if st.button(
        "🚀 Find Breakout Signals",
        type="primary",
        key="run_signals"
    ):

        try:
            with st.spinner(
                "Scanning the market for breakout signals..."
            ):

                result = signals(top=5)

                st.session_state.signal_results = result

        except Exception as e:
            st.error(f"Signal scan failed: {e}")

    signal_df = st.session_state.signal_results

    if not signal_df.empty:

        st.success(
            f"{len(signal_df)} breakout signal(s) found."
        )

        st.dataframe(
            signal_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Breakout level": st.column_config.NumberColumn(
                    format="$%.2f"
                ),
                "Close": st.column_config.NumberColumn(
                    format="$%.2f"
                ),
                "Entry": st.column_config.NumberColumn(
                    format="$%.2f"
                ),
                "Stop": st.column_config.NumberColumn(
                    format="$%.2f"
                ),
                "Target": st.column_config.NumberColumn(
                    format="$%.2f"
                ),
                "RiskPct": st.column_config.NumberColumn(
                    format="%.2f%%"
                ),
                "Score": st.column_config.NumberColumn(
                    format="%.1f"
                )
            }
        )

        st.download_button(
            "⬇️ Download Breakout Signals CSV",
            data=signal_df.to_csv(index=False),
            file_name="breakout_signals.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No breakout signals loaded. Click Find Breakout Signals."
        )


# ==================================================
# TAB 3: BACKTESTING
# ==================================================

with tab3:

    st.header("Historical Strategy Backtesting")

    st.write(
        "Evaluate historical stock behavior using the new "
        "early-breakout scoring method."
    )

    ticker_input = st.text_input(
        "Enter stock tickers separated by spaces or commas",
        value="AAPL MSFT NVDA",
        key="backtest_ticker_input"
    )

    if st.button(
        "📊 Run Historical Backtest",
        type="primary",
        key="run_backtest"
    ):

        tickers = list(dict.fromkeys(
            ticker.strip().upper()
            for ticker in ticker_input.replace(",", " ").split()
            if ticker.strip()
        ))

        if not tickers:

            st.warning("Please enter at least one stock ticker.")

        else:

            try:
                with st.spinner(
                    "Downloading historical data and running backtest..."
                ):

                    events = backtest(tickers)

                    summary = summarize(events)

                    st.session_state.backtest_results = events
                    st.session_state.backtest_summary = summary

            except Exception as e:
                st.error(f"Backtest failed: {e}")

    events = st.session_state.backtest_results
    summary_df = st.session_state.backtest_summary

    if not summary_df.empty:

        st.subheader("Backtest Summary")

        st.dataframe(
            summary_df,
            use_container_width=True
        )

        st.subheader("Historical Results")

        st.dataframe(
            events,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Backtest Results CSV",
            data=events.to_csv(index=False),
            file_name="early_breakout_backtest.csv",
            mime="text/csv"
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Data source: Yahoo Finance via yfinance. "
    "Data may be delayed, incomplete, or rate-limited. "
    "Historical backtest results do not guarantee future performance. "
    "This application is a research tool, not an execution-grade "
    "real-time trading system."
)

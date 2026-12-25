import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from scanner import NY, scan, watchlist

st.set_page_config(page_title="Breakout Scanner", page_icon="📈", layout="wide")
st.title("📈 5-Minute Breakout Scanner")
st.caption("S&P 500 and Nasdaq-100 • free Yahoo Finance data • may be delayed")


@st.cache_data(ttl=6 * 3600, show_spinner="Preparing today's watchlist...")
def get_watchlist(day):
    names = watchlist(day)
    if not names:
        raise RuntimeError("Watchlist is empty (Yahoo may be unavailable). Try again shortly.")
    return names


@st.cache_data(ttl=60, show_spinner="Checking 5-minute candles...")
def get_scan(day):
    table, newest = scan(get_watchlist(day))
    return table, newest, pd.Timestamp.now(tz=NY)


if st.sidebar.checkbox("Auto-refresh every 5 minutes", value=True):
    st_autorefresh(interval=5 * 60 * 1000, key="refresh")
st.sidebar.markdown(
    "**Rules**\n"
    "- Within 5% of the 20-day high at yesterday's close\n"
    "- First 5-minute close above that high today\n"
    "- Volume at least 1.5× usual\n"
    "- Stop no more than 8% below entry\n"
    "- Target is twice the risk"
)

if st.button("🔄 Scan now", type="primary"):
    get_scan.clear()

today = pd.Timestamp.now(tz=NY).date()
try:
    table, newest, checked = get_scan(today)
    count = len(get_watchlist(today))
except Exception as exc:
    st.error(f"Data problem: {exc}")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Stocks watched", count)
c2.metric("Last check (ET)", checked.strftime("%H:%M"))
c3.metric("Newest candle (ET)", newest.strftime("%m-%d %H:%M") if newest is not None else "—")

if newest is None:
    st.info("No live data right now. Scans run 9:35–16:05 ET on trading days.")
elif newest.date() != today:
    st.info("No candles for today yet (holiday, or Yahoo is late).")
elif table.empty:
    st.info("No new breakout.")
else:
    st.dataframe(table, hide_index=True, use_container_width=True)

st.warning("Check the price with your broker before acting. If it is already well above "
           "Entry, skip it. This is a screening tool, not trade advice.")

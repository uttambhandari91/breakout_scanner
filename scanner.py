from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from io import StringIO
import logging
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import pandas_market_calendars as mcal

LOG = logging.getLogger("yahoo_breakout")
NY = ZoneInfo("America/New_York")

# These are the 102 user-prioritized symbols, NOT the full scan universe.
# get_500_tickers() adds current S&P 500 constituents to reach 500 unique symbols.
PRIORITY_TICKERS = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "AMAT", "AMD", "AMGN",
    "AMZN", "ANSS", "APP", "ARM", "ASML", "AVGO", "AXON", "AZN", "BIIB", "BKNG",
    "BKR", "CCEP", "CDNS", "CDW", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD",
    "CSCO", "CSGP", "CSX", "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA", "EXC",
    "FANG", "FAST", "FTNT", "GEHC", "GFS", "GILD", "GOOG", "GOOGL", "HON", "IDXX",
    "INTC", "INTU", "ISRG", "KDP", "KHC", "KLAC", "LIN", "LRCX", "LULU", "MAR",
    "MCHP", "MDB", "MDLZ", "MELI", "META", "MNST", "MPWR", "MRVL", "MSFT", "MSTR",
    "MU", "NFLX", "NVDA", "NXPI", "ODFL", "ON", "ORLY", "PANW", "PAYX", "PCAR",
    "PDD", "PEP", "PLTR", "PYPL", "QCOM", "REGN", "ROP", "ROST", "SBUX", "SHOP",
    "SNPS", "TEAM", "TMUS", "TSLA", "TTD", "TXN", "VRSK", "VRTX", "WBD", "WDAY",
    "XEL", "ZS"
]

MIN_AVG_DOLLAR_VOLUME = 20_000_000
MIN_DAILY_ROWS = 55
BREAKOUT_RVOL = 1.5
APPROACHING_PERCENT = 1.5
MAX_DATA_AGE_MINUTES = 15
BAR_MINUTES = 5
FORCE_EXIT_MINUTES_BEFORE_CLOSE = 15


def get_500_tickers() -> list[str]:
    """Keep the user's supplied ticker list, then add S&P 500 names.

    The supplied list is always prioritized. Remaining slots are filled from
    the current S&P 500 constituent list, with duplicates removed.
    """
    base = list(dict.fromkeys(PRIORITY_TICKERS))
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        response = requests.get(
            url,
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BreakoutScanner/1.0)"}
        )
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text))
        sp500 = []
        for table in tables:
            if "Symbol" in table.columns:
                sp500 = (
                    table["Symbol"].astype(str).str.strip()
                    .str.replace(".", "-", regex=False).tolist()
                )
                break
        if not sp500:
            raise ValueError("S&P 500 ticker column was not found")

        combined = base + [symbol for symbol in sp500 if symbol not in set(base)]
        combined = [
            symbol for symbol in dict.fromkeys(combined)
            if symbol and symbol.lower() != "nan"
            and symbol.replace("-", "").replace(".", "").isalnum()
        ]
        if len(combined) < 500:
            raise ValueError(f"Only {len(combined)} unique symbols were found")
        return combined[:500]
    except Exception as exc:
        LOG.exception("Could not build the 500-stock universe: %s", exc)
        raise RuntimeError(
            "Could not retrieve enough S&P 500 symbols to build the 500-stock universe. "
            "Please try again later; the scanner will not silently claim to scan 500."
        ) from exc


def get_market_session(now: datetime | None = None) -> dict:
    """Return today's official NYSE session times, including early closes."""
    now = now or datetime.now(NY)
    now = now.astimezone(NY)
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(
        start_date=now.date().isoformat(),
        end_date=now.date().isoformat()
    )
    if schedule.empty:
        return {"is_session": False, "is_open": False, "market_open": None,
                "market_close": None, "force_exit": None}

    market_open = pd.Timestamp(schedule.iloc[0]["market_open"]).to_pydatetime().astimezone(NY)
    market_close = pd.Timestamp(schedule.iloc[0]["market_close"]).to_pydatetime().astimezone(NY)
    force_exit = market_close - timedelta(minutes=FORCE_EXIT_MINUTES_BEFORE_CLOSE)
    is_open = market_open <= now < market_close
    return {
        "is_session": True,
        "is_open": is_open,
        "market_open": market_open,
        "market_close": market_close,
        "force_exit": force_exit,
    }


def _download_batch(tickers: list[str], period: str, interval: str) -> pd.DataFrame:
    """Download in chunks to reduce oversized Yahoo requests and rate-limit risk."""
    if not tickers:
        return pd.DataFrame()

    frames = []
    unique_tickers = list(dict.fromkeys(tickers))
    for start in range(0, len(unique_tickers), 40):
        batch = unique_tickers[start:start + 40]
        try:
            data = yf.download(
                tickers=batch,
                period=period,
                interval=interval,
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
                prepost=False,
                timeout=35
            )
            if data is not None and not data.empty:
                frames.append(data)
        except Exception as exc:
            LOG.warning("Yahoo batch failed (%s, %s): %s", interval, batch[:3], exc)
        time.sleep(0.35)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1) if len(frames) > 1 else frames[0]


def _extract_ticker_frame(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Extract one ticker from yfinance's single- or multi-level columns."""
    if data is None or data.empty:
        return pd.DataFrame()

    frame = data
    if isinstance(data.columns, pd.MultiIndex):
        found = False
        for level in range(data.columns.nlevels):
            values = data.columns.get_level_values(level)
            if ticker in values:
                frame = data.xs(ticker, axis=1, level=level, drop_level=True)
                found = True
                break
        if not found:
            return pd.DataFrame()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [
                next((str(x) for x in col if str(x) in
                      {"Open", "High", "Low", "Close", "Volume"}), str(col[0]))
                for col in frame.columns
            ]

    wanted = ["Open", "High", "Low", "Close", "Volume"]
    available = {str(c).title(): c for c in frame.columns}
    if not all(name in available for name in wanted):
        return pd.DataFrame()

    frame = frame[[available[name] for name in wanted]].copy()
    frame.columns = wanted
    frame = frame.dropna(subset=["High", "Low", "Close", "Volume"])
    return frame.sort_index()


def _ny_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    idx = pd.DatetimeIndex(result.index)
    if idx.tz is None:
        idx = idx.tz_localize(NY)
    else:
        idx = idx.tz_convert(NY)
    result.index = idx
    return result


def _completed_daily(daily: pd.DataFrame, today) -> pd.DataFrame:
    """Exclude today's daily candle because it may still be forming."""
    daily = daily.copy()
    idx = pd.DatetimeIndex(daily.index)
    if idx.tz is not None:
        dates = idx.tz_convert(NY).date
    else:
        dates = idx.date
    return daily.loc[[d < today for d in dates]]


def _daily_metrics(daily: pd.DataFrame, spy_daily: pd.DataFrame, today) -> dict | None:
    daily = _completed_daily(daily, today)
    if len(daily) < MIN_DAILY_ROWS:
        return None

    close = daily["Close"].astype(float)
    high = daily["High"].astype(float)
    low = daily["Low"].astype(float)
    volume = daily["Volume"].astype(float)

    ma20 = close.rolling(20).mean().iloc[-1]
    ma50 = close.rolling(50).mean().iloc[-1]
    last_close = float(close.iloc[-1])
    resistance = float(high.tail(20).max())
    avg_dollar_volume = float((close * volume).tail(20).mean())

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1
    ).max(axis=1)
    atr14 = float(true_range.rolling(14).mean().iloc[-1])

    rs20 = np.nan
    spy = _completed_daily(spy_daily, today)
    if len(spy) >= 21:
        spy_close = spy["Close"].astype(float)
        stock_return = last_close / float(close.iloc[-21]) - 1
        spy_return = float(spy_close.iloc[-1]) / float(spy_close.iloc[-21]) - 1
        rs20 = (stock_return - spy_return) * 100

    if not np.isfinite([ma20, ma50, atr14, resistance, avg_dollar_volume]).all():
        return None

    return {
        "daily_close": last_close,
        "ma20": float(ma20),
        "ma50": float(ma50),
        "resistance": resistance,
        "atr14_daily": atr14,
        "avg_dollar_volume": avg_dollar_volume,
        "rs20_vs_spy_pct": float(rs20) if np.isfinite(rs20) else np.nan,
        "trend_ok": bool(last_close > ma20 and ma20 > ma50),
    }


def _intraday_metrics(intraday: pd.DataFrame, now: datetime, resistance: float) -> dict | None:
    bars = _ny_index(intraday)
    if bars.empty:
        return None

    # Keep regular-session bars only. Yahoo timestamps bars at their start.
    bars = bars.between_time("09:30", "16:00", inclusive="left")
    if bars.empty:
        return None

    now_ts = pd.Timestamp(now)
    bar_ends = bars.index + pd.Timedelta(minutes=BAR_MINUTES)
    bars = bars.loc[bar_ends <= now_ts]
    if bars.empty:
        return None

    today = now.date()
    today_bars = bars.loc[[d == today for d in bars.index.date]]
    if today_bars.empty:
        return None

    latest = today_bars.iloc[-1]
    latest_start = today_bars.index[-1]
    latest_end = latest_start + pd.Timedelta(minutes=BAR_MINUTES)
    age_minutes = max(0.0, (now_ts - latest_end).total_seconds() / 60.0)

    # Compare this 5-minute slot with the same clock-time slot on earlier sessions.
    prior_days = bars.loc[[d < today for d in bars.index.date]].copy()
    slot = latest_start.strftime("%H:%M")
    if not prior_days.empty:
        prior_days["slot"] = prior_days.index.strftime("%H:%M")
        prior_days["session_date"] = [d.isoformat() for d in prior_days.index.date]
        same_slot = prior_days.loc[prior_days["slot"] == slot]
        daily_slot_volumes = same_slot.groupby("session_date")["Volume"].sum()
        median_slot_volume = float(daily_slot_volumes.median()) if not daily_slot_volumes.empty else np.nan
    else:
        median_slot_volume = np.nan

    current_volume = float(latest["Volume"])
    rvol = (
        current_volume / median_slot_volume
        if np.isfinite(median_slot_volume) and median_slot_volume > 0
        else np.nan
    )

    close = today_bars["Close"].astype(float)
    crossed = ((close.shift(1) <= resistance) & (close > resistance)).fillna(False)
    crossed_today = bool(crossed.any())
    last_price = float(latest["Close"])

    # 5-minute ATR for an intraday-sized risk estimate.
    prev_close = today_bars["Close"].shift(1)
    tr = pd.concat(
        [
            today_bars["High"] - today_bars["Low"],
            (today_bars["High"] - prev_close).abs(),
            (today_bars["Low"] - prev_close).abs(),
        ],
        axis=1
    ).max(axis=1)
    atr5 = float(tr.tail(14).mean()) if len(tr) >= 2 else float(latest["High"] - latest["Low"])
    if not np.isfinite(atr5) or atr5 <= 0:
        atr5 = max(last_price * 0.002, 0.01)

    return {
        "last_price": last_price,
        "bar_time": latest_end.to_pydatetime(),
        "data_age_min": age_minutes,
        "rvol_5m_same_slot": float(rvol) if np.isfinite(rvol) else np.nan,
        "breakout_crossed_today": crossed_today,
        "intraday_atr5": atr5,
        "bar_high": float(latest["High"]),
        "bar_low": float(latest["Low"]),
    }


def _score(daily: dict, intraday: dict, distance_pct: float) -> float:
    score = 0.0
    if daily["trend_ok"]:
        score += 30
    rs = daily["rs20_vs_spy_pct"]
    if np.isfinite(rs):
        score += float(np.clip(10 + rs * 2, 0, 25))
    dollar_volume = daily["avg_dollar_volume"]
    score += float(np.clip((dollar_volume / 100_000_000) * 10, 0, 20))
    if np.isfinite(intraday["rvol_5m_same_slot"]):
        score += float(np.clip(intraday["rvol_5m_same_slot"] * 8, 0, 25))
    return round(min(score, 100), 1)


def scan_universe() -> tuple[pd.DataFrame, dict]:
    """
    Scan 500 symbols: the user's supplied ticker list is prioritized, followed by S&P 500 constituents.
    Returns (results_dataframe, status_dictionary).
    """
    now = datetime.now(NY)
    session = get_market_session(now)
    if not session["is_session"]:
        return pd.DataFrame(), {
            "message": "The US stock market is closed today (no regular trading session).",
            "market_open": False,
            "checked_at": now,
            "universe_count": 0,
        }

    symbols = get_500_tickers()
    download_symbols = symbols + (["SPY"] if "SPY" not in symbols else [])

    daily_raw = _download_batch(download_symbols, period="1y", interval="1d")
    intraday_raw = _download_batch(symbols, period="10d", interval="5m")

    spy_daily = _extract_ticker_frame(daily_raw, "SPY")
    if spy_daily.empty:
        # SPY is normally available in the same batch; this fallback keeps
        # stock screening running if Yahoo omitted it from the batch response.
        spy_daily = pd.DataFrame()

    rows = []
    errors = []
    for ticker in symbols:
        daily = _extract_ticker_frame(daily_raw, ticker)
        intraday = _extract_ticker_frame(intraday_raw, ticker)
        if daily.empty or intraday.empty:
            errors.append(ticker)
            continue

        dm = _daily_metrics(daily, spy_daily, now.date())
        if dm is None or dm["avg_dollar_volume"] < MIN_AVG_DOLLAR_VOLUME:
            continue

        im = _intraday_metrics(intraday, now, dm["resistance"])
        if im is None:
            continue

        distance_pct = (dm["resistance"] - im["last_price"]) / dm["resistance"] * 100
        fresh = im["data_age_min"] <= MAX_DATA_AGE_MINUTES
        rvol_ok = (
            np.isfinite(im["rvol_5m_same_slot"])
            and im["rvol_5m_same_slot"] >= BREAKOUT_RVOL
        )

        if not fresh:
            classification = "Stale data"
        elif im["last_price"] > dm["resistance"] and im["breakout_crossed_today"] and rvol_ok and dm["trend_ok"]:
            classification = "Confirmed breakout"
        elif 0 <= distance_pct <= APPROACHING_PERCENT and dm["trend_ok"]:
            classification = "Approaching resistance"
        else:
            classification = "No signal"

        entry = stop = target = np.nan
        if classification == "Confirmed breakout":
            entry = im["last_price"]
            risk = max(1.5 * im["intraday_atr5"], entry * 0.0025)
            stop = entry - risk
            target = entry + 2.0 * risk

        rows.append({
            "Ticker": ticker,
            "Company": ticker,
            "Price": round(im["last_price"], 2),
            "5m RVOL": round(im["rvol_5m_same_slot"], 2)
                if np.isfinite(im["rvol_5m_same_slot"]) else np.nan,
            "Distance to Resistance (%)": round(distance_pct, 2),
            "Resistance": round(dm["resistance"], 2),
            "Avg Dollar Volume ($M)": round(dm["avg_dollar_volume"] / 1_000_000, 1),
            "RS vs SPY (20d %)": round(dm["rs20_vs_spy_pct"], 2)
                if np.isfinite(dm["rs20_vs_spy_pct"]) else np.nan,
            "Daily Trend": "Bullish" if dm["trend_ok"] else "Not bullish",
            "Score": _score(dm, im, distance_pct),
            "Classification": classification,
            "Entry": round(entry, 2) if np.isfinite(entry) else np.nan,
            "Stop Loss": round(stop, 2) if np.isfinite(stop) else np.nan,
            "2R Target": round(target, 2) if np.isfinite(target) else np.nan,
            "Last Completed 5m Bar (ET)": im["bar_time"].strftime("%Y-%m-%d %H:%M"),
            "Data Age (min)": round(im["data_age_min"], 1),
            "Exit By (ET)": session["force_exit"].strftime("%H:%M"),
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        order = {
            "Confirmed breakout": 0,
            "Approaching resistance": 1,
            "No signal": 2,
            "Stale data": 3,
        }
        result["_order"] = result["Classification"].map(order).fillna(4)
        result = (
            result.sort_values(["_order", "Score"], ascending=[True, False])
            .drop(columns="_order")
            .reset_index(drop=True)
        )

    status = {
        "message": (
            "Market is open." if session["is_open"]
            else "Market session exists today, but regular trading is currently closed."
        ),
        "market_open": session["is_open"],
        "checked_at": now,
        "market_open_time": session["market_open"],
        "market_close_time": session["market_close"],
        "force_exit_time": session["force_exit"],
        "universe_count": len(symbols),
        "universe_tickers": symbols,
        "symbols_with_download_errors": errors,
        "rows_returned": len(result),
        "data_source": "Yahoo Finance via yfinance (not guaranteed real-time)",
    }
    return result, status

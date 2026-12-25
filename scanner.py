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

# The user's 102 priority symbols. The S&P 500 constituents are added below.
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
    """Prioritize user symbols, then add current S&P 500 constituents to 500."""
    base = list(dict.fromkeys(PRIORITY_TICKERS))
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        response = requests.get(
            url, timeout=20,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BreakoutScanner/1.0)"}
        )
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text))
        sp500 = []
        for table in tables:
            if "Symbol" in table.columns:
                sp500 = table["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False).tolist()
                break
        if not sp500:
            raise ValueError("S&P 500 ticker column was not found")
        base_set = set(base)
        combined = base + [symbol for symbol in sp500 if symbol not in base_set]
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
    now = (now or datetime.now(NY)).astimezone(NY)
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=now.date().isoformat(), end_date=now.date().isoformat())
    if schedule.empty:
        return {"is_session": False, "is_open": False, "market_open": None,
                "market_close": None, "force_exit": None}
    market_open = pd.Timestamp(schedule.iloc[0]["market_open"]).to_pydatetime().astimezone(NY)
    market_close = pd.Timestamp(schedule.iloc[0]["market_close"]).to_pydatetime().astimezone(NY)
    force_exit = market_close - timedelta(minutes=FORCE_EXIT_MINUTES_BEFORE_CLOSE)
    return {
        "is_session": True,
        "is_open": market_open <= now < market_close,
        "market_open": market_open,
        "market_close": market_close,
        "force_exit": force_exit,
    }


def _download_batch(tickers: list[str], period: str, interval: str) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    frames = []
    unique_tickers = list(dict.fromkeys(tickers))
    for start in range(0, len(unique_tickers), 40):
        batch = unique_tickers[start:start + 40]
        try:
            data = yf.download(
                tickers=batch, period=period, interval=interval, group_by="ticker",
                auto_adjust=True, threads=True, progress=False, prepost=False, timeout=35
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
    if data is None or data.empty:
        return pd.DataFrame()
    frame = data
    if isinstance(data.columns, pd.MultiIndex):
        found = False
        for level in range(data.columns.nlevels):
            if ticker in data.columns.get_level_values(level):
                frame = data.xs(ticker, axis=1, level=level, drop_level=True)
                found = True
                break
        if not found:
            return pd.DataFrame()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [
                next((str(x) for x in col if str(x) in {"Open", "High", "Low", "Close", "Volume"}), str(col[0]))
                for col in frame.columns
            ]
    wanted = ["Open", "High", "Low", "Close", "Volume"]
    available = {str(c).title(): c for c in frame.columns}
    if not all(name in available for name in wanted):
        return pd.DataFrame()
    frame = frame[[available[name] for name in wanted]].copy()
    frame.columns = wanted
    return frame.dropna(subset=["High", "Low", "Close", "Volume"]).sort_index()


def _ny_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    idx = pd.DatetimeIndex(result.index)
    idx = idx.tz_localize(NY) if idx.tz is None else idx.tz_convert(NY)
    result.index = idx
    return result


def _completed_daily(daily: pd.DataFrame, today) -> pd.DataFrame:
    daily = daily.copy()
    idx = pd.DatetimeIndex(daily.index)
    dates = idx.tz_convert(NY).date if idx.tz is not None else idx.date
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
    true_range = pd.concat([high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1).max(axis=1)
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
        "daily_close": last_close, "ma20": float(ma20), "ma50": float(ma50),
        "resistance": resistance, "atr14_daily": atr14,
        "avg_dollar_volume": avg_dollar_volume,
        "rs20_vs_spy_pct": float(rs20) if np.isfinite(rs20) else np.nan,
        "trend_ok": bool(last_close > ma20 and ma20 > ma50),
    }


def _intraday_metrics(intraday: pd.DataFrame, now: datetime, resistance: float) -> dict | None:
    """Calculate metrics from today's completed bars only; never fall back to history."""
    bars = _ny_index(intraday)
    if bars.empty:
        return None
    bars = bars.between_time("09:30", "16:00", inclusive="left")
    if bars.empty:
        return None
    now_ts = pd.Timestamp(now)
    bar_ends = bars.index + pd.Timedelta(minutes=BAR_MINUTES)
    bars = bars.loc[bar_ends <= now_ts]
    if bars.empty:
        return None

    today = now.date()
    # Only today's completed bars qualify for a live scan. Yesterday's bars must
    # never be relabeled as current-session data.
    session_bars = bars.loc[[d == today for d in bars.index.date]].copy()
    if session_bars.empty:
        return None
    session_date = today

    latest = session_bars.iloc[-1]
    latest_start = session_bars.index[-1]
    latest_end = latest_start + pd.Timedelta(minutes=BAR_MINUTES)
    age_minutes = max(0.0, (now_ts - latest_end).total_seconds() / 60.0)

    prior_days = bars.loc[[d < session_date for d in bars.index.date]].copy()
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
    rvol = current_volume / median_slot_volume if np.isfinite(median_slot_volume) and median_slot_volume > 0 else np.nan

    close = session_bars["Close"].astype(float)
    crossed = ((close.shift(1) <= resistance) & (close > resistance)).fillna(False)
    crossed_in_session = bool(crossed.any())
    last_price = float(latest["Close"])
    previous_bar_close = float(session_bars["Close"].iloc[-2]) if len(session_bars) >= 2 else np.nan
    change_5m_pct = (
        (last_price / previous_bar_close - 1.0) * 100.0
        if np.isfinite(previous_bar_close) and previous_bar_close > 0 else np.nan
    )
    bar_range = float(latest["High"] - latest["Low"])
    candle_position = (
        float(np.clip((last_price - float(latest["Low"])) / bar_range, 0.0, 1.0))
        if bar_range > 0 else 0.5
    )
    prev_close = session_bars["Close"].shift(1)
    tr = pd.concat([
        session_bars["High"] - session_bars["Low"],
        (session_bars["High"] - prev_close).abs(),
        (session_bars["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr5 = float(tr.tail(14).mean()) if len(tr) >= 2 else float(latest["High"] - latest["Low"])
    if not np.isfinite(atr5) or atr5 <= 0:
        atr5 = max(last_price * 0.002, 0.01)

    return {
        "last_price": last_price,
        "bar_time": latest_end.to_pydatetime(),
        "session_date": session_date,
        "is_today_session": session_date == today,
        "data_age_min": age_minutes,
        "rvol_5m_same_slot": float(rvol) if np.isfinite(rvol) else np.nan,
        "breakout_crossed_session": crossed_in_session,
        "intraday_atr5": atr5,
        "bar_high": float(latest["High"]),
        "bar_low": float(latest["Low"]),
        "change_5m_pct": float(change_5m_pct) if np.isfinite(change_5m_pct) else np.nan,
        "candle_position": candle_position,
    }


def _score(daily: dict, intraday: dict) -> float:
    """Score a live setup, including the direction/quality of the latest 5m bar.

    This is a screening score, not a probability of a successful breakout.
    Maximum component weights: trend 20, relative strength 15, liquidity 10,
    RVOL 20, short-term momentum/candle quality 25, resistance proximity 10.
    """
    score = 20.0 if daily["trend_ok"] else 0.0

    rs = daily["rs20_vs_spy_pct"]
    if np.isfinite(rs):
        score += float(np.clip(7.5 + rs, 0.0, 15.0))

    score += float(np.clip(daily["avg_dollar_volume"] / 100_000_000 * 10.0, 0.0, 10.0))

    rvol = intraday["rvol_5m_same_slot"]
    if np.isfinite(rvol):
        score += float(np.clip(rvol * 8.0, 0.0, 20.0))

    # A falling latest 5-minute close loses momentum points. A strong close
    # near the candle high earns more points than a close near its low.
    change_5m = intraday["change_5m_pct"]
    if np.isfinite(change_5m):
        momentum_points = float(np.clip(12.5 + change_5m * 25.0, 0.0, 25.0))
    else:
        momentum_points = 0.0
    candle_points = float(np.clip(intraday["candle_position"], 0.0, 1.0)) * 25.0
    # Momentum and candle position share a 25-point allocation.
    score += 0.7 * momentum_points + 0.3 * candle_points

    distance = intraday.get("distance_to_resistance_pct", np.nan)
    if np.isfinite(distance):
        if distance >= 0:
            score += float(np.clip(10.0 - distance * (10.0 / APPROACHING_PERCENT), 0.0, 10.0))
        else:
            score += 10.0

    return round(float(np.clip(score, 0.0, 100.0)), 1)


def scan_universe() -> tuple[pd.DataFrame, dict]:
    """Scan the universe and return only fresh/current-session signal rows."""
    now = datetime.now(NY)
    session = get_market_session(now)
    symbols = get_500_tickers()

    # Do not display yesterday's prices/signals as if they were live. When the
    # regular session is closed, return an empty live-signal table.
    if not session["is_open"]:
        status = {
            "message": "The regular US market session is closed. No live signals are displayed.",
            "market_open": False,
            "is_session": session["is_session"],
            "checked_at": now,
            "market_open_time": session["market_open"],
            "market_close_time": session["market_close"],
            "force_exit_time": session["force_exit"],
            "universe_count": len(symbols),
            "universe_tickers": symbols,
            "symbols_with_download_errors": [],
            "rows_returned": 0,
            "current_session_rows": 0,
            "historical_rows": 0,
            "data_source": "Yahoo Finance via yfinance (not guaranteed real-time)",
        }
        return pd.DataFrame(), status

    download_symbols = symbols + (["SPY"] if "SPY" not in symbols else [])

    daily_raw = _download_batch(download_symbols, period="1y", interval="1d")
    # Yahoo's 5-minute history is limited; 10d is enough for same-slot comparisons.
    intraday_raw = _download_batch(symbols, period="10d", interval="5m")
    spy_daily = _extract_ticker_frame(daily_raw, "SPY")

    rows = []
    errors = []
    historical_rows = 0
    current_rows = 0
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
        rvol_ok = np.isfinite(im["rvol_5m_same_slot"]) and im["rvol_5m_same_slot"] >= BREAKOUT_RVOL
        is_current_session = bool(session["is_open"] and im["is_today_session"])
        fresh = im["data_age_min"] <= MAX_DATA_AGE_MINUTES

        # _intraday_metrics already rejects prior-session bars. Keep this guard
        # as a second protection against historical rows entering the live table.
        if not is_current_session:
            continue
        current_rows += 1
        if not fresh:
            classification = "Stale data"
        elif (im["last_price"] > dm["resistance"] and im["breakout_crossed_session"]
              and rvol_ok and dm["trend_ok"]):
            classification = "Confirmed breakout"
        elif 0 <= distance_pct <= APPROACHING_PERCENT and dm["trend_ok"]:
            classification = "Approaching resistance"
        else:
            classification = "No signal"
        im["distance_to_resistance_pct"] = distance_pct

        # Do not publish entry/stop/target suggestions for historical rows.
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
            "5m RVOL": round(im["rvol_5m_same_slot"], 2) if np.isfinite(im["rvol_5m_same_slot"]) else np.nan,
            "Distance to Resistance (%)": round(distance_pct, 2),
            "Resistance": round(dm["resistance"], 2),
            "Avg Dollar Volume ($M)": round(dm["avg_dollar_volume"] / 1_000_000, 1),
            "RS vs SPY (20d %)": round(dm["rs20_vs_spy_pct"], 2) if np.isfinite(dm["rs20_vs_spy_pct"]) else np.nan,
            "Daily Trend": "Bullish" if dm["trend_ok"] else "Not bullish",
            # Never show a numeric score for stale observations.
            "Score": _score(dm, im) if fresh else np.nan,
            "5m Change (%)": round(im["change_5m_pct"], 3) if np.isfinite(im["change_5m_pct"]) else np.nan,
            "5m Candle Position (%)": round(im["candle_position"] * 100.0, 1),
            "Classification": classification,
            "Entry": round(entry, 2) if np.isfinite(entry) else np.nan,
            "Stop Loss": round(stop, 2) if np.isfinite(stop) else np.nan,
            "2R Target": round(target, 2) if np.isfinite(target) else np.nan,
            "Signal Session (ET)": im["session_date"].isoformat(),
            "Last Completed 5m Bar (ET)": im["bar_time"].strftime("%Y-%m-%d %H:%M"),
            "Data Age (min)": round(im["data_age_min"], 1),
            "Data Type": "Current session",
            "Exit By (ET)": session["force_exit"].strftime("%H:%M") if is_current_session and session["force_exit"] else "—",
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        order = {
            "Confirmed breakout": 0, "Approaching resistance": 1,
            "No signal": 2, "Stale data": 3,
        }
        result["_order"] = result["Classification"].map(order).fillna(7)
        result = result.sort_values(["_order", "Score"], ascending=[True, False]).drop(columns="_order").reset_index(drop=True)

    message = "Market is open. Only today's completed 5-minute bars are eligible for live signals; stale rows are labeled and not scored."

    status = {
        "message": message,
        "market_open": session["is_open"],
        "is_session": session["is_session"],
        "checked_at": now,
        "market_open_time": session["market_open"],
        "market_close_time": session["market_close"],
        "force_exit_time": session["force_exit"],
        "universe_count": len(symbols),
        "universe_tickers": symbols,
        "symbols_with_download_errors": errors,
        "rows_returned": len(result),
        "current_session_rows": current_rows,
        "historical_rows": 0,
        "data_source": "Yahoo Finance via yfinance (not guaranteed real-time)",
    }
    return result, status

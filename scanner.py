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

# Nasdaq-100 is refreshed from Wikipedia when possible. This list is a fallback.
FALLBACK_TICKERS = [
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
MAX_DATA_AGE_MINUTES = 30
BAR_MINUTES = 15
FORCE_EXIT_MINUTES_BEFORE_CLOSE = 15


def get_nasdaq100_tickers() -> list[str]:
    """Fetch the current Nasdaq-100 ticker list; use a local fallback if unavailable."""
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    try:
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BreakoutScanner/1.0)"}
        )
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text))
        for table in tables:
            columns = [str(c).strip().lower() for c in table.columns]
            ticker_col = next(
                (table.columns[i] for i, name in enumerate(columns)
                 if name in {"ticker", "ticker symbol", "symbol"}),
                None
            )
            if ticker_col is not None:
                symbols = (
                    table[ticker_col].astype(str).str.strip()
                    .str.replace(".", "-", regex=False)
                )
                symbols = [
                    s for s in symbols
                    if s and s.lower() != "nan" and s.replace("-", "").isalnum()
                ]
                symbols = list(dict.fromkeys(symbols))
                if len(symbols) >= 90:
                    # The index can contain 100 companies but more symbols because
                    # some companies have multiple share classes. Keep exactly 100.
                    return symbols[:100]
    except Exception as exc:
        LOG.warning("Could not refresh Nasdaq-100 list: %s", exc)

    return FALLBACK_TICKERS[:100]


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
    if not tickers:
        return pd.DataFrame()
    try:
        return yf.download(
            tickers=tickers,
            period=period,
            interval=interval,
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
            prepost=False,
            timeout=30
        )
    except Exception as exc:
        LOG.exception("Yahoo Finance download failed (%s): %s", interval, exc)
        return pd.DataFrame()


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

    # Compare this 15-minute slot with the same clock-time slot on earlier sessions.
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

    # 15-minute ATR for an intraday-sized risk estimate.
    prev_close = today_bars["Close"].shift(1)
    tr = pd.concat(
        [
            today_bars["High"] - today_bars["Low"],
            (today_bars["High"] - prev_close).abs(),
            (today_bars["Low"] - prev_close).abs(),
        ],
        axis=1
    ).max(axis=1)
    atr15 = float(tr.tail(14).mean()) if len(tr) >= 2 else float(latest["High"] - latest["Low"])
    if not np.isfinite(atr15) or atr15 <= 0:
        atr15 = max(last_price * 0.002, 0.01)

    return {
        "last_price": last_price,
        "bar_time": latest_end.to_pydatetime(),
        "data_age_min": age_minutes,
        "rvol_15m_same_slot": float(rvol) if np.isfinite(rvol) else np.nan,
        "breakout_crossed_today": crossed_today,
        "intraday_atr15": atr15,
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
    if np.isfinite(intraday["rvol_15m_same_slot"]):
        score += float(np.clip(intraday["rvol_15m_same_slot"] * 8, 0, 25))
    return round(min(score, 100), 1)


def scan_universe() -> tuple[pd.DataFrame, dict]:
    """
    Scan the current Nasdaq-100 universe using Yahoo Finance.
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

    tickers = get_nasdaq100_tickers()
    symbols = list(dict.fromkeys(tickers))[:100]
    download_symbols = symbols + (["SPY"] if "SPY" not in symbols else [])

    daily_raw = _download_batch(download_symbols, period="1y", interval="1d")
    intraday_raw = _download_batch(symbols, period="5d", interval="15m")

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
            np.isfinite(im["rvol_15m_same_slot"])
            and im["rvol_15m_same_slot"] >= BREAKOUT_RVOL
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
            risk = max(1.5 * im["intraday_atr15"], entry * 0.0025)
            stop = entry - risk
            target = entry + 2.0 * risk

        rows.append({
            "Ticker": ticker,
            "Company": ticker,
            "Price": round(im["last_price"], 2),
            "15m RVOL": round(im["rvol_15m_same_slot"], 2)
                if np.isfinite(im["rvol_15m_same_slot"]) else np.nan,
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
            "Last Completed 15m Bar (ET)": im["bar_time"].strftime("%Y-%m-%d %H:%M"),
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
        "symbols_with_download_errors": errors,
        "rows_returned": len(result),
        "data_source": "Yahoo Finance via yfinance (not guaranteed real-time)",
    }
    return result, status

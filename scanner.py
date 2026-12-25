from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import logging
import os
import hashlib

import numpy as np
import pandas as pd
import requests
import pandas_market_calendars as mcal

LOG = logging.getLogger("twelve_data_breakout")
NY = ZoneInfo("America/New_York")
UTC = timezone.utc
API_URL = "https://api.twelvedata.com/time_series"

# The user's original 102 priority symbols. They are retained at the front
# of the 300-symbol universe; current S&P 500 symbols fill the remaining slots.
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

UNIVERSE_SIZE = 300
MIN_AVG_DOLLAR_VOLUME = 20_000_000
MIN_DAILY_ROWS = 55
BREAKOUT_RVOL = 1.5
APPROACHING_PERCENT = 1.5
MAX_DATA_AGE_MINUTES = 15
BAR_MINUTES = 5
FORCE_EXIT_MINUTES_BEFORE_CLOSE = 15

# Twelve Data Basic plan limits. We deliberately leave 20 credits unused
# as a safety margin rather than attempting to consume the full daily quota.
MAX_CREDITS_PER_MINUTE = 8
MAX_CREDITS_PER_UTC_DAY = 780
DAILY_OUTPUTSIZE = 70
INTRADAY_OUTPUTSIZE = 500
DAILY_REQUESTS_PER_MINUTE_WHILE_OPEN = 4

STATE_FILE = Path(os.getenv(
    "SCANNER_STATE_FILE",
    str(Path(__file__).resolve().with_name(".twelve_data_scanner_state.json"))
))


class TwelveDataError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


def _empty_state() -> dict:
    return {
        "session_key": None,
        "universe": [],
        "daily_metrics": {},
        "daily_done": [],
        "daily_failed": {},
        "spy_return20": None,
        "intraday": {},
        "intraday_failed": {},
        "intraday_cursor": 0,
        "api_utc_date": datetime.now(UTC).date().isoformat(),
        "api_calls_today": 0,
        "minute_key": None,
        "minute_calls": 0,
        "last_error": "",
        "last_request_at": None,
        "api_key_fingerprint": "",
        "api_blocked": "",
    }


def _load_state() -> dict:
    try:
        if STATE_FILE.exists():
            with STATE_FILE.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            state = _empty_state()
            state.update(loaded)
            return state
    except Exception as exc:
        LOG.warning("Could not read scanner state cache: %s", exc)
    return _empty_state()


_STATE = _load_state()


def _save_state() -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary = STATE_FILE.with_suffix(STATE_FILE.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(_STATE, handle, allow_nan=True)
        temporary.replace(STATE_FILE)
    except Exception as exc:
        LOG.warning("Could not save scanner state cache: %s", exc)


def get_300_tickers() -> list[str]:
    """Prioritize the user's 102 symbols, then add S&P 500 names to 300."""
    cached = _STATE.get("universe") or []
    if len(cached) == UNIVERSE_SIZE:
        return list(cached)

    base = list(dict.fromkeys(PRIORITY_TICKERS))
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    response = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0 (compatible; IntradayBreakoutScanner/2.0)"},
    )
    response.raise_for_status()
    tables = pd.read_html(response.text)
    sp500 = []
    for table in tables:
        if "Symbol" in table.columns:
            sp500 = (
                table["Symbol"].astype(str).str.strip()
                .str.replace(".", "-", regex=False).tolist()
            )
            break
    if not sp500:
        raise RuntimeError("Could not find the S&P 500 Symbol column.")

    combined = base + [symbol for symbol in sp500 if symbol not in set(base)]
    combined = [
        symbol for symbol in dict.fromkeys(combined)
        if symbol and symbol.lower() != "nan"
        and symbol.replace("-", "").replace(".", "").isalnum()
    ]
    if len(combined) < UNIVERSE_SIZE:
        raise RuntimeError(
            f"Only {len(combined)} unique symbols were found; cannot truthfully build "
            f"the requested {UNIVERSE_SIZE}-stock universe."
        )
    universe = combined[:UNIVERSE_SIZE]
    _STATE["universe"] = universe
    _save_state()
    return universe


def get_market_session(now: datetime | None = None) -> dict:
    """NYSE session times and latest completed trading date for daily baselines."""
    now = (now or datetime.now(NY)).astimezone(NY)
    calendar = mcal.get_calendar("NYSE")
    today_schedule = calendar.schedule(
        start_date=now.date().isoformat(), end_date=now.date().isoformat()
    )
    previous_schedule = calendar.schedule(
        start_date=(now.date() - timedelta(days=14)).isoformat(),
        end_date=now.date().isoformat(),
    )
    last_completed_session = (
        previous_schedule.index[-1].date()
        if not previous_schedule.empty else now.date()
    )

    if today_schedule.empty:
        # Use an exclusive cutoff after the latest completed session so that
        # Friday's daily candle remains eligible throughout a weekend/holiday.
        return {
            "is_session": False, "is_open": False,
            "market_open": None, "market_close": None,
            "force_exit": None,
            "baseline_date": last_completed_session + timedelta(days=1),
            "session_key": last_completed_session.isoformat(),
        }

    market_open = pd.Timestamp(today_schedule.iloc[0]["market_open"]).to_pydatetime().astimezone(NY)
    market_close = pd.Timestamp(today_schedule.iloc[0]["market_close"]).to_pydatetime().astimezone(NY)
    force_exit = market_close - timedelta(minutes=FORCE_EXIT_MINUTES_BEFORE_CLOSE)
    return {
        "is_session": True,
        "is_open": market_open <= now < market_close,
        "market_open": market_open,
        "market_close": market_close,
        "force_exit": force_exit,
        # Exclude today's still-forming daily candle. The next trading day
        # will include this session's completed daily candle in its baseline.
        "baseline_date": now.date(),
        "session_key": now.date().isoformat(),
    }


def _reset_for_session(baseline_date) -> None:
    key = baseline_date.isoformat()
    if _STATE.get("session_key") != key:
        _STATE["session_key"] = key
        _STATE["daily_metrics"] = {}
        _STATE["daily_done"] = []
        _STATE["daily_failed"] = {}
        _STATE["spy_return20"] = None
        _STATE["intraday"] = {}
        _STATE["intraday_failed"] = {}
        _STATE["intraday_cursor"] = 0
        _STATE["last_error"] = ""
        _save_state()


def _reset_api_counters_if_needed(now: datetime) -> None:
    utc_date = now.astimezone(UTC).date().isoformat()
    minute_key = now.astimezone(UTC).strftime("%Y-%m-%d %H:%M")
    if _STATE.get("api_utc_date") != utc_date:
        _STATE["api_utc_date"] = utc_date
        _STATE["api_calls_today"] = 0
        _STATE["minute_key"] = minute_key
        _STATE["minute_calls"] = 0
    elif _STATE.get("minute_key") != minute_key:
        _STATE["minute_key"] = minute_key
        _STATE["minute_calls"] = 0


def _remaining_slots(now: datetime) -> int:
    _reset_api_counters_if_needed(now)
    minute_left = max(0, MAX_CREDITS_PER_MINUTE - int(_STATE.get("minute_calls", 0)))
    day_left = max(0, MAX_CREDITS_PER_UTC_DAY - int(_STATE.get("api_calls_today", 0)))
    return min(minute_left, day_left)


def _fetch_time_series(
    api_key: str, symbol: str, interval: str, outputsize: int
) -> pd.DataFrame:
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "order": "asc",
        "format": "JSON",
    }
    if interval != "1day":
        params["timezone"] = "America/New_York"

    response = requests.get(
        API_URL,
        params=params,
        headers={"Authorization": f"apikey {api_key}"},
        timeout=20,
    )
    try:
        payload = response.json()
    except Exception:
        payload = {}

    if response.status_code >= 400 or payload.get("status") == "error" or "code" in payload:
        code = payload.get("code")
        try:
            code = int(code) if code is not None else response.status_code
        except (TypeError, ValueError):
            code = response.status_code
        message = payload.get("message") or response.text[:250] or "Unknown Twelve Data error"
        raise TwelveDataError(f"{symbol} {interval}: {message}", code=code)

    values = payload.get("values")
    if not isinstance(values, list) or not values:
        raise TwelveDataError(f"{symbol} {interval}: Twelve Data returned no candles.")

    frame = pd.DataFrame(values)
    required = ["datetime", "open", "high", "low", "close", "volume"]
    if not all(column in frame.columns for column in required):
        raise TwelveDataError(f"{symbol} {interval}: response is missing OHLCV fields.")

    for column in ["open", "high", "low", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close", "volume"])
    frame = frame.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    frame = frame.dropna(subset=["datetime"]).set_index("datetime")
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].sort_index()

    if interval != "1day":
        idx = pd.DatetimeIndex(frame.index)
        idx = idx.tz_localize(NY) if idx.tz is None else idx.tz_convert(NY)
        frame.index = idx
    return frame


def _daily_return20(frame: pd.DataFrame, today) -> float | None:
    if frame.empty:
        return None
    data = frame.copy()
    dates = pd.DatetimeIndex(data.index).date
    data = data.loc[[day < today for day in dates]]
    if len(data) < 21:
        return None
    close = data["Close"].astype(float)
    return float(close.iloc[-1] / close.iloc[-21] - 1.0)


def _daily_metrics(daily: pd.DataFrame, spy_return20: float | None, today) -> dict | None:
    if daily.empty:
        return None
    data = daily.copy()
    dates = pd.DatetimeIndex(data.index).date
    data = data.loc[[day < today for day in dates]]
    if len(data) < MIN_DAILY_ROWS:
        return None

    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    volume = data["Volume"].astype(float)

    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma50 = float(close.rolling(50).mean().iloc[-1])
    last_close = float(close.iloc[-1])
    resistance = float(high.tail(20).max())
    avg_dollar_volume = float((close * volume).tail(20).mean())

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = float(true_range.rolling(14).mean().iloc[-1])

    stock_return20 = float(close.iloc[-1] / close.iloc[-21] - 1.0)
    rs20 = (
        (stock_return20 - spy_return20) * 100.0
        if spy_return20 is not None and np.isfinite(spy_return20) else np.nan
    )

    values = [ma20, ma50, last_close, resistance, avg_dollar_volume, atr14]
    if not np.isfinite(values).all():
        return None

    return {
        "daily_close": last_close,
        "ma20": ma20,
        "ma50": ma50,
        "resistance": resistance,
        "atr14_daily": atr14,
        "avg_dollar_volume": avg_dollar_volume,
        "rs20_vs_spy_pct": float(rs20) if np.isfinite(rs20) else None,
        "trend_ok": bool(last_close > ma20 and ma20 > ma50),
    }


def _intraday_metrics(intraday: pd.DataFrame, now: datetime, resistance: float) -> dict | None:
    """Calculate indicators from completed candles belonging to today's session only."""
    if intraday.empty:
        return None

    bars = intraday.copy().sort_index()
    bars = bars.between_time("09:30", "16:00", inclusive="left")
    if bars.empty:
        return None

    now_ts = pd.Timestamp(now).tz_convert(NY)
    bar_ends = bars.index + pd.Timedelta(minutes=BAR_MINUTES)
    bars = bars.loc[bar_ends <= now_ts]
    if bars.empty:
        return None

    today = now.date()
    all_dates = np.array([stamp.date() for stamp in bars.index])
    today_bars = bars.loc[all_dates == today].copy()
    if today_bars.empty:
        return None

    latest = today_bars.iloc[-1]
    latest_start = today_bars.index[-1]
    latest_end = latest_start + pd.Timedelta(minutes=BAR_MINUTES)
    age_minutes = max(0.0, (now_ts - latest_end).total_seconds() / 60.0)

    prior_days = bars.loc[np.array([stamp.date() < today for stamp in bars.index])].copy()
    slot = latest_start.strftime("%H:%M")
    median_slot_volume = np.nan
    if not prior_days.empty:
        prior_days["slot"] = prior_days.index.strftime("%H:%M")
        prior_days["session_date"] = [stamp.date().isoformat() for stamp in prior_days.index]
        same_slot = prior_days.loc[prior_days["slot"] == slot]
        per_day = same_slot.groupby("session_date")["Volume"].sum()
        if len(per_day) >= 2:
            median_slot_volume = float(per_day.median())

    current_volume = float(latest["Volume"])
    rvol = (
        current_volume / median_slot_volume
        if np.isfinite(median_slot_volume) and median_slot_volume > 0 else np.nan
    )

    close = today_bars["Close"].astype(float)
    crossed = ((close.shift(1) <= resistance) & (close > resistance)).fillna(False)
    crossed_today = bool(crossed.any())

    previous_close = today_bars["Close"].shift(1)
    true_range = pd.concat(
        [
            today_bars["High"] - today_bars["Low"],
            (today_bars["High"] - previous_close).abs(),
            (today_bars["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr5 = float(true_range.tail(14).mean()) if len(today_bars) >= 2 else float(latest["High"] - latest["Low"])
    if not np.isfinite(atr5) or atr5 <= 0:
        atr5 = max(float(latest["Close"]) * 0.002, 0.01)

    return {
        "last_price": float(latest["Close"]),
        "bar_time": latest_end.isoformat(),
        "session_date": today.isoformat(),
        "data_age_min": age_minutes,
        "rvol_5m_same_slot": float(rvol) if np.isfinite(rvol) else None,
        "breakout_crossed_session": crossed_today,
        "intraday_atr5": atr5,
        "bar_high": float(latest["High"]),
        "bar_low": float(latest["Low"]),
    }


def _score(daily: dict, intraday: dict) -> float:
    score = 30.0 if daily["trend_ok"] else 0.0
    rs = daily.get("rs20_vs_spy_pct")
    if rs is not None and np.isfinite(rs):
        score += float(np.clip(10 + rs * 2, 0, 25))
    score += float(np.clip((daily["avg_dollar_volume"] / 100_000_000) * 10, 0, 20))
    rvol = intraday.get("rvol_5m_same_slot")
    if rvol is not None and np.isfinite(rvol):
        score += float(np.clip(rvol * 8, 0, 25))
    return round(min(score, 100), 1)


def _record_api_call(now: datetime) -> None:
    _reset_api_counters_if_needed(now)
    _STATE["api_calls_today"] = int(_STATE.get("api_calls_today", 0)) + 1
    _STATE["minute_calls"] = int(_STATE.get("minute_calls", 0)) + 1
    _STATE["last_request_at"] = now.isoformat()
    _save_state()


def _add_error(message: str) -> None:
    errors = _STATE.setdefault("errors", [])
    errors.append(str(message)[:300])
    _STATE["errors"] = errors[-30:]
    _STATE["last_error"] = str(message)[:300]
    _save_state()


def _fetch_daily_for_symbol(api_key: str, ticker: str, baseline_date) -> bool:
    now = datetime.now(NY)
    _record_api_call(now)
    try:
        daily = _fetch_time_series(api_key, ticker, "1day", DAILY_OUTPUTSIZE)
        if ticker == "SPY":
            _STATE["spy_return20"] = _daily_return20(daily, baseline_date)
        else:
            metrics = _daily_metrics(daily, _STATE.get("spy_return20"), baseline_date)
            if metrics is None:
                _STATE.setdefault("daily_failed", {})[ticker] = "Insufficient daily history"
                _add_error(f"{ticker}: insufficient daily history for MA50.")
                return True
            _STATE.setdefault("daily_metrics", {})[ticker] = metrics
        _STATE.setdefault("daily_done", []).append(ticker)
        _save_state()
        return True
    except TwelveDataError as exc:
        if exc.code in (401, 403):
            _STATE["api_blocked"] = str(exc)
            _add_error(str(exc))
            _save_state()
            return False
        if exc.code == 429:
            _add_error("Twelve Data rate limit reached; will retry after the limit resets.")
            return False
        _STATE.setdefault("daily_failed", {})[ticker] = str(exc)
        _add_error(str(exc))
        _save_state()
        return True
    except Exception as exc:
        _STATE.setdefault("daily_failed", {})[ticker] = str(exc)
        _add_error(f"{ticker} daily request failed: {exc}")
        _save_state()
        return True


def _fetch_intraday_for_symbol(api_key: str, ticker: str, now: datetime) -> bool:
    _record_api_call(now)
    try:
        intraday = _fetch_time_series(api_key, ticker, "5min", INTRADAY_OUTPUTSIZE)
        metrics = _intraday_metrics(
            intraday, now, float(_STATE["daily_metrics"][ticker]["resistance"])
        )
        if metrics is None:
            # Never retain a prior-day bar as a current-session observation.
            _STATE.setdefault("intraday", {}).pop(ticker, None)
            _STATE.setdefault("intraday_failed", {})[ticker] = (
                "No completed 5-minute candle from today's regular session yet."
            )
        else:
            _STATE.setdefault("intraday", {})[ticker] = metrics
            _STATE.setdefault("intraday_failed", {}).pop(ticker, None)
        _save_state()
        return True
    except TwelveDataError as exc:
        if exc.code == 429:
            _add_error("Twelve Data rate limit reached; will retry after the limit resets.")
            return False
        if exc.code in (401, 403):
            _STATE["api_blocked"] = str(exc)
            _add_error(str(exc))
            _save_state()
            return False
        _STATE.setdefault("intraday_failed", {})[ticker] = str(exc)
        _add_error(str(exc))
        _save_state()
        return True
    except Exception as exc:
        _STATE.setdefault("intraday_failed", {})[ticker] = str(exc)
        _add_error(f"{ticker} intraday request failed: {exc}")
        _save_state()
        return True


def _next_daily_symbols(symbols: list[str]) -> list[str]:
    completed = set(_STATE.get("daily_done", []))
    failed = set(_STATE.get("daily_failed", {}).keys())
    queue = ["SPY"] + symbols
    return [ticker for ticker in queue if ticker not in completed and ticker not in failed]


def _next_intraday_symbols(symbols: list[str], count: int) -> list[str]:
    if count <= 0 or not symbols:
        return []
    eligible = [
        ticker for ticker in symbols
        if ticker in _STATE.get("daily_metrics", {})
        and _STATE["daily_metrics"][ticker]["avg_dollar_volume"] >= MIN_AVG_DOLLAR_VOLUME
    ]
    if not eligible:
        return []

    cursor = int(_STATE.get("intraday_cursor", 0)) % len(symbols)
    selected = []
    examined = 0
    while len(selected) < count and examined < len(symbols):
        ticker = symbols[cursor]
        cursor = (cursor + 1) % len(symbols)
        examined += 1
        if ticker in eligible and ticker not in selected:
            selected.append(ticker)
    _STATE["intraday_cursor"] = cursor
    _save_state()
    return selected


def _build_current_results(symbols: list[str], now: datetime, session: dict) -> pd.DataFrame:
    if not session["is_open"]:
        return pd.DataFrame()

    rows = []
    for ticker in symbols:
        daily = _STATE.get("daily_metrics", {}).get(ticker)
        intraday = _STATE.get("intraday", {}).get(ticker)
        if not daily or not intraday:
            continue
        if intraday.get("session_date") != now.date().isoformat():
            continue

        try:
            bar_time = datetime.fromisoformat(intraday["bar_time"]).astimezone(NY)
        except Exception:
            continue
        age = max(0.0, (now - bar_time).total_seconds() / 60.0)
        price = float(intraday["last_price"])
        resistance = float(daily["resistance"])
        distance_pct = (resistance - price) / resistance * 100.0 if resistance else np.nan
        rvol = intraday.get("rvol_5m_same_slot")
        rvol_ok = rvol is not None and np.isfinite(rvol) and rvol >= BREAKOUT_RVOL
        fresh = age <= MAX_DATA_AGE_MINUTES

        if not fresh:
            classification = "Stale data"
        elif (
            price > resistance
            and intraday.get("breakout_crossed_session", False)
            and rvol_ok
            and daily["trend_ok"]
        ):
            classification = "Confirmed breakout"
        elif 0 <= distance_pct <= APPROACHING_PERCENT and daily["trend_ok"]:
            classification = "Approaching resistance"
        else:
            classification = "No signal"

        entry = stop = target = np.nan
        if classification == "Confirmed breakout":
            entry = price
            risk = max(1.5 * float(intraday["intraday_atr5"]), entry * 0.0025)
            stop = entry - risk
            target = entry + 2.0 * risk

        rows.append({
            "Ticker": ticker,
            "Company": ticker,
            "Price": round(price, 2),
            "5m RVOL": round(float(rvol), 2) if rvol is not None and np.isfinite(rvol) else np.nan,
            "Distance to Resistance (%)": round(distance_pct, 2),
            "Resistance": round(resistance, 2),
            "Avg Dollar Volume ($M)": round(float(daily["avg_dollar_volume"]) / 1_000_000, 1),
            "RS vs SPY (20d %)": round(float(daily["rs20_vs_spy_pct"]), 2)
                if daily.get("rs20_vs_spy_pct") is not None else np.nan,
            "Daily Trend": "Bullish" if daily["trend_ok"] else "Not bullish",
            "Score": _score(daily, intraday),
            "Classification": classification,
            "Entry": round(entry, 2) if np.isfinite(entry) else np.nan,
            "Stop Loss": round(stop, 2) if np.isfinite(stop) else np.nan,
            "2R Target": round(target, 2) if np.isfinite(target) else np.nan,
            "Signal Session (ET)": intraday["session_date"],
            "Last Completed 5m Bar (ET)": bar_time.strftime("%Y-%m-%d %H:%M"),
            "Data Age (min)": round(age, 1),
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
            .drop(columns="_order").reset_index(drop=True)
        )
    return result


def scan_universe(api_key: str) -> tuple[pd.DataFrame, dict]:
    """
    Rotate through 300 symbols using Twelve Data Basic limits.

    Daily baselines are requested once per trading-session date. During market
    hours, up to four daily-baseline calls and four intraday calls are interleaved
    while daily metrics are incomplete. Once baselines are ready, up to eight
    5-minute requests are made per minute. Only today's completed regular-session
    bars can appear in the dashboard.
    """
    now = datetime.now(NY)
    session = get_market_session(now)
    _reset_api_counters_if_needed(now)
    _reset_for_session(session["session_key"])

    try:
        symbols = get_300_tickers()
    except Exception as exc:
        status = {
            "message": f"Could not build the 300-stock universe: {exc}",
            "market_open": session["is_open"],
            "is_session": session["is_session"],
            "checked_at": now,
            "universe_count": 0,
            "universe_tickers": [],
            "last_error": str(exc),
        }
        return pd.DataFrame(), status

    if not api_key or not str(api_key).strip():
        status = {
            "message": "Twelve Data API key is missing. Add TWELVE_DATA_API_KEY to Streamlit Secrets.",
            "market_open": session["is_open"],
            "is_session": session["is_session"],
            "checked_at": now,
            "universe_count": len(symbols),
            "universe_tickers": symbols,
            "last_error": "Missing Twelve Data API key.",
        }
        return pd.DataFrame(), status

    key_fingerprint = hashlib.sha256(str(api_key).encode("utf-8")).hexdigest()
    if _STATE.get("api_key_fingerprint") != key_fingerprint:
        _STATE["api_key_fingerprint"] = key_fingerprint
        _STATE["api_blocked"] = ""
        _STATE["last_error"] = ""
        _save_state()

    if _STATE.get("api_blocked"):
        status = {
            "message": "Twelve Data rejected the API key or plan access. Check your API key and Twelve Data permissions.",
            "market_open": session["is_open"],
            "is_session": session["is_session"],
            "checked_at": now,
            "universe_count": len(symbols),
            "universe_tickers": symbols,
            "daily_baselines_ready": len(_STATE.get("daily_metrics", {})),
            "daily_baselines_total": len(symbols),
            "api_calls_today": int(_STATE.get("api_calls_today", 0)),
            "api_daily_limit": MAX_CREDITS_PER_UTC_DAY,
            "api_credits_remaining": max(0, MAX_CREDITS_PER_UTC_DAY - int(_STATE.get("api_calls_today", 0))),
            "api_calls_this_minute": int(_STATE.get("minute_calls", 0)),
            "api_minute_limit": MAX_CREDITS_PER_MINUTE,
            "last_error": _STATE.get("api_blocked", ""),
        }
        return pd.DataFrame(), status

    # Do not spend intraday credits outside today's regular market session.
    # Daily baselines may still be prepared/cached while the market is closed.
    slots = _remaining_slots(now)
    daily_pending = _next_daily_symbols(symbols)

    if not session["is_open"]:
        daily_budget_this_run = min(slots, 8, len(daily_pending))
    elif daily_pending:
        daily_budget_this_run = min(
            slots, DAILY_REQUESTS_PER_MINUTE_WHILE_OPEN, len(daily_pending)
        )
    else:
        daily_budget_this_run = 0

    daily_processed = 0
    for ticker in daily_pending[:daily_budget_this_run]:
        if _remaining_slots(datetime.now(NY)) <= 0:
            break
        completed = _fetch_daily_for_symbol(api_key, ticker, session["baseline_date"])
        if not completed:
            break
        daily_processed += 1

    intraday_processed = 0
    if session["is_open"]:
        slots_left = _remaining_slots(datetime.now(NY))
        # If the daily baseline queue is complete, use the full 8-credit
        # per-minute allowance for rotating 5-minute data.
        intraday_budget = slots_left
        if daily_pending and daily_processed < daily_budget_this_run:
            intraday_budget = 0

        candidates = _next_intraday_symbols(symbols, intraday_budget)
        for ticker in candidates:
            if _remaining_slots(datetime.now(NY)) <= 0:
                break
            completed = _fetch_intraday_for_symbol(api_key, ticker, datetime.now(NY))
            if not completed:
                break
            intraday_processed += 1

    results = _build_current_results(symbols, datetime.now(NY), session)

    daily_ready = len(_STATE.get("daily_metrics", {}))
    intraday_ready = sum(
        1 for ticker, item in _STATE.get("intraday", {}).items()
        if item.get("session_date") == now.date().isoformat()
    )
    failed_count = len(_STATE.get("daily_failed", {})) + len(_STATE.get("intraday_failed", {}))
    calls_today = int(_STATE.get("api_calls_today", 0))
    calls_minute = int(_STATE.get("minute_calls", 0))
    remaining_day = max(0, MAX_CREDITS_PER_UTC_DAY - calls_today)
    daily_pending_count = len(_next_daily_symbols(symbols))

    if not session["is_session"]:
        message = "Market is closed today (weekend or holiday). No live intraday signals are displayed."
    elif not session["is_open"]:
        message = "Regular trading hours are over or have not started. No live intraday signals are displayed."
    elif daily_pending_count:
        message = (
            "Market is open. Preparing daily baselines and rotating through today's 5-minute data. "
            "Only current-session completed candles can generate signals."
        )
    elif remaining_day == 0:
        message = (
            "Twelve Data Basic daily credit budget has been reached. Existing same-session rows "
            "remain visible with their data age; no new data will be requested until the UTC quota resets."
        )
    else:
        message = (
            "Market is open. Current-session 5-minute data is rotating through the 300-stock universe. "
            "Rows older than 15 minutes are marked stale and cannot generate confirmed signals."
        )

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
        "daily_baselines_ready": daily_ready,
        "daily_baselines_total": len(symbols),
        "daily_baselines_pending": daily_pending_count,
        "intraday_symbols_updated_today": intraday_ready,
        "rows_returned": len(results),
        "api_calls_today": calls_today,
        "api_daily_limit": MAX_CREDITS_PER_UTC_DAY,
        "api_credits_remaining": remaining_day,
        "api_calls_this_minute": calls_minute,
        "api_minute_limit": MAX_CREDITS_PER_MINUTE,
        "requests_made_this_refresh": daily_processed + intraday_processed,
        "daily_requests_this_refresh": daily_processed,
        "intraday_requests_this_refresh": intraday_processed,
        "symbols_with_errors": failed_count,
        "symbols_with_download_errors": list(_STATE.get("daily_failed", {}).keys())
            + list(_STATE.get("intraday_failed", {}).keys()),
        "last_error": _STATE.get("last_error", ""),
        "api_blocked": _STATE.get("api_blocked", ""),
        "data_source": "Twelve Data API (Basic plan; real-time US venue sample, not consolidated tape)",
        "rotation_note": (
            "A full 300-symbol intraday pass requires about 38 minutes at 8 symbols/minute. "
            "The 800-credit daily Basic allowance also covers the 301 daily baseline requests."
        ),
    }
    _save_state()
    return results, status

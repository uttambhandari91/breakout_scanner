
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

# Keep the existing 102 priority symbols, then add S&P 500 constituents.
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

# EMA200 requires substantially more than 55 daily observations.
MIN_DAILY_ROWS = 220

BREAKOUT_RVOL = 1.5
APPROACHING_PERCENT = 1.5
MAX_DATA_AGE_MINUTES = 15
BAR_MINUTES = 5
FORCE_EXIT_MINUTES_BEFORE_CLOSE = 15

# Structure/retest settings. These are screening thresholds, not guarantees.
RESISTANCE_LOOKBACK_DAYS = 20
RESISTANCE_TOUCH_TOLERANCE = 0.005
MIN_RESISTANCE_TOUCHES = 2
RETEST_TOLERANCE = 0.003
HOLD_TOLERANCE = 0.0025
MAX_RETEST_WAIT_BARS = 12
CONFIRMATION_BARS = 2
STOP_BUFFER_ATR = 0.10


def get_500_tickers() -> list[str]:
    """Prioritize the user's symbols, then add current S&P 500 constituents to 500."""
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
                    table["Symbol"]
                    .astype(str)
                    .str.strip()
                    .str.replace(".", "-", regex=False)
                    .tolist()
                )
                break

        if not sp500:
            raise ValueError("S&P 500 ticker column was not found")

        base_set = set(base)
        combined = base + [
            symbol for symbol in sp500 if symbol not in base_set
        ]

        combined = [
            symbol for symbol in dict.fromkeys(combined)
            if symbol
            and symbol.lower() != "nan"
            and symbol.replace("-", "").replace(".", "").isalnum()
        ]

        if len(combined) < 500:
            raise ValueError(
                f"Only {len(combined)} unique symbols were found"
            )

        return combined[:500]

    except Exception as exc:
        LOG.exception("Could not build the 500-stock universe: %s", exc)
        raise RuntimeError(
            "Could not retrieve enough S&P 500 symbols to build the "
            "500-stock universe. Please try again later; the scanner "
            "will not silently claim to scan 500."
        ) from exc


def get_market_session(now: datetime | None = None) -> dict:
    """Return today's official NYSE session times, including early closes."""
    now = (now or datetime.now(NY)).astimezone(NY)
    calendar = mcal.get_calendar("NYSE")

    schedule = calendar.schedule(
        start_date=now.date().isoformat(),
        end_date=now.date().isoformat()
    )

    if schedule.empty:
        return {
            "is_session": False,
            "is_open": False,
            "market_open": None,
            "market_close": None,
            "force_exit": None
        }

    market_open = (
        pd.Timestamp(schedule.iloc[0]["market_open"])
        .to_pydatetime()
        .astimezone(NY)
    )
    market_close = (
        pd.Timestamp(schedule.iloc[0]["market_close"])
        .to_pydatetime()
        .astimezone(NY)
    )

    force_exit = market_close - timedelta(
        minutes=FORCE_EXIT_MINUTES_BEFORE_CLOSE
    )

    return {
        "is_session": True,
        "is_open": market_open <= now < market_close,
        "market_open": market_open,
        "market_close": market_close,
        "force_exit": force_exit,
    }


def _download_batch(
    tickers: list[str],
    period: str,
    interval: str
) -> pd.DataFrame:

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
            LOG.warning(
                "Yahoo batch failed (%s, %s): %s",
                interval, batch[:3], exc
            )

        time.sleep(0.35)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, axis=1) if len(frames) > 1 else frames[0]


def _extract_ticker_frame(
    data: pd.DataFrame,
    ticker: str
) -> pd.DataFrame:

    if data is None or data.empty:
        return pd.DataFrame()

    frame = data

    if isinstance(data.columns, pd.MultiIndex):
        found = False

        for level in range(data.columns.nlevels):
            if ticker in data.columns.get_level_values(level):
                frame = data.xs(
                    ticker,
                    axis=1,
                    level=level,
                    drop_level=True
                )
                found = True
                break

        if not found:
            return pd.DataFrame()

        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [
                next(
                    (
                        str(x) for x in col
                        if str(x) in {
                            "Open", "High", "Low", "Close", "Volume"
                        }
                    ),
                    str(col[0])
                )
                for col in frame.columns
            ]

    wanted = ["Open", "High", "Low", "Close", "Volume"]
    available = {str(c).title(): c for c in frame.columns}

    if not all(name in available for name in wanted):
        return pd.DataFrame()

    frame = frame[[available[name] for name in wanted]].copy()
    frame.columns = wanted

    return frame.dropna(
        subset=["Open", "High", "Low", "Close", "Volume"]
    ).sort_index()


def _ny_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame

    result = frame.copy()
    idx = pd.DatetimeIndex(result.index)

    idx = (
        idx.tz_localize(NY)
        if idx.tz is None
        else idx.tz_convert(NY)
    )

    result.index = idx
    return result


def _completed_daily(
    daily: pd.DataFrame,
    today
) -> pd.DataFrame:

    daily = daily.copy()
    idx = pd.DatetimeIndex(daily.index)

    dates = (
        idx.tz_convert(NY).date
        if idx.tz is not None
        else idx.date
    )

    return daily.loc[[d < today for d in dates]]


def _daily_metrics(
    daily: pd.DataFrame,
    spy_daily: pd.DataFrame,
    today
) -> dict | None:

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

    # EMA20 and EMA200 use completed daily candles only.
    ema20 = float(
        close.ewm(span=20, adjust=False).mean().iloc[-1]
    )
    ema200 = float(
        close.ewm(span=200, adjust=False).mean().iloc[-1]
    )

    ema_bullish = bool(ema20 > ema200)

    # Resistance is the highest high in the previous 20 completed sessions.
    resistance_window = high.tail(RESISTANCE_LOOKBACK_DAYS)
    resistance = float(resistance_window.max())

    touch_floor = resistance * (
        1.0 - RESISTANCE_TOUCH_TOLERANCE
    )

    resistance_touches = int(
        (resistance_window >= touch_floor).sum()
    )

    avg_dollar_volume = float(
        (close * volume).tail(20).mean()
    )

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr14 = float(
        true_range.rolling(14).mean().iloc[-1]
    )

    rs20 = np.nan
    spy = _completed_daily(spy_daily, today)
    spy_trend_ok = False

    if len(spy) >= 50:
        spy_close = spy["Close"].astype(float)

        spy_ma20 = float(
            spy_close.rolling(20).mean().iloc[-1]
        )
        spy_ma50 = float(
            spy_close.rolling(50).mean().iloc[-1]
        )
        spy_last = float(spy_close.iloc[-1])

        spy_trend_ok = bool(
            spy_last > spy_ma20 and spy_ma20 > spy_ma50
        )

        if len(spy_close) >= 21:
            stock_return = (
                last_close / float(close.iloc[-21]) - 1
            )
            spy_return = (
                float(spy_close.iloc[-1])
                / float(spy_close.iloc[-21]) - 1
            )

            rs20 = (stock_return - spy_return) * 100

    # Check all required calculations, including EMA200.
    if not np.isfinite([
        ma20,
        ma50,
        ema20,
        ema200,
        atr14,
        resistance,
        avg_dollar_volume
    ]).all():
        return None

    return {
        "daily_close": last_close,
        "ma20": float(ma20),
        "ma50": float(ma50),

        # EMA20 > EMA200 filter.
        "ema20": ema20,
        "ema200": ema200,
        "ema_bullish": ema_bullish,

        "resistance": resistance,
        "resistance_touches": resistance_touches,
        "structure_ok": (
            resistance_touches >= MIN_RESISTANCE_TOUCHES
        ),
        "atr14_daily": atr14,
        "avg_dollar_volume": avg_dollar_volume,
        "rs20_vs_spy_pct": (
            float(rs20) if np.isfinite(rs20) else np.nan
        ),
        "trend_ok": bool(
            last_close > ma20 and ma20 > ma50
        ),
        "spy_trend_ok": spy_trend_ok,
        "market_ok": spy_trend_ok,
    }


def _bar_rvols(
    session_bars: pd.DataFrame,
    prior_days: pd.DataFrame
) -> pd.Series:

    """Compare each bar with median volume for the same 5-minute slot."""
    result = pd.Series(
        np.nan,
        index=session_bars.index,
        dtype=float
    )

    if prior_days.empty:
        return result

    prior = prior_days.copy()
    prior["slot"] = prior.index.strftime("%H:%M")
    prior["session_date"] = [
        d.isoformat() for d in prior.index.date
    ]

    by_slot = {}

    for slot, group in prior.groupby("slot"):
        per_day = group.groupby("session_date")["Volume"].sum()

        if len(per_day):
            by_slot[slot] = float(per_day.median())

    for timestamp, row in session_bars.iterrows():
        median_volume = by_slot.get(
            timestamp.strftime("%H:%M"),
            np.nan
        )

        if np.isfinite(median_volume) and median_volume > 0:
            result.loc[timestamp] = (
                float(row["Volume"]) / median_volume
            )

    return result


def _intraday_metrics(
    intraday: pd.DataFrame,
    now: datetime,
    resistance: float
) -> dict | None:

    """Analyze completed 5-minute bars from today or the latest prior session."""
    bars = _ny_index(intraday)

    if bars.empty:
        return None

    bars = bars.between_time(
        "09:30",
        "16:00",
        inclusive="left"
    )

    if bars.empty:
        return None

    now_ts = pd.Timestamp(now)
    bar_ends = bars.index + pd.Timedelta(minutes=BAR_MINUTES)
    bars = bars.loc[bar_ends <= now_ts]

    if bars.empty:
        return None

    today = now.date()
    available_dates = sorted({
        d for d in bars.index.date if d <= today
    })

    if not available_dates:
        return None

    session_date = (
        today if today in available_dates
        else available_dates[-1]
    )

    session_bars = bars.loc[
        [d == session_date for d in bars.index.date]
    ].copy()

    if session_bars.empty:
        return None

    prior_days = bars.loc[
        [d < session_date for d in bars.index.date]
    ].copy()

    rvols = _bar_rvols(session_bars, prior_days)

    latest = session_bars.iloc[-1]
    latest_start = session_bars.index[-1]
    latest_end = latest_start + pd.Timedelta(
        minutes=BAR_MINUTES
    )

    age_minutes = max(
        0.0,
        (now_ts - latest_end).total_seconds() / 60.0
    )

    close = session_bars["Close"].astype(float)

    crossed = (
        (close.shift(1) <= resistance)
        & (close > resistance)
    ).fillna(False)

    breakout_positions = np.flatnonzero(
        crossed.to_numpy()
    )

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            session_bars["High"] - session_bars["Low"],
            (session_bars["High"] - prev_close).abs(),
            (session_bars["Low"] - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr5 = (
        float(tr.tail(14).mean())
        if len(tr) >= 2
        else float(latest["High"] - latest["Low"])
    )

    if not np.isfinite(atr5) or atr5 <= 0:
        atr5 = max(
            float(latest["Close"]) * 0.002,
            0.01
        )

    stage = "No qualifying breakout"
    breakout_idx = retest_idx = None
    breakout_low = retest_low = np.nan
    breakout_rvol = np.nan
    confirmed = False
    failed_sequence = False

    # Evaluate the most recent valid breakout sequence.
    for b in breakout_positions[::-1]:
        breakout_bar = session_bars.iloc[b]

        b_rvol = (
            float(rvols.iloc[b])
            if np.isfinite(rvols.iloc[b])
            else np.nan
        )

        volume_pass = (
            np.isfinite(b_rvol)
            and b_rvol >= BREAKOUT_RVOL
        )

        if not volume_pass:
            continue

        stage = "Breakout detected — waiting for retest"
        breakout_idx = b
        breakout_low = float(breakout_bar["Low"])
        breakout_rvol = b_rvol

        search_end = min(
            len(session_bars),
            b + 1 + MAX_RETEST_WAIT_BARS
        )

        for r in range(b + 1, search_end):
            retest_bar = session_bars.iloc[r]

            retest_close = float(retest_bar["Close"])
            retest_bar_low = float(retest_bar["Low"])

            touched_level = (
                retest_bar_low
                <= resistance * (1.0 + RETEST_TOLERANCE)
            )
            held_level = retest_close > resistance

            previous_bar_close = float(
                session_bars.iloc[r - 1]["Close"]
            )

            rebounded = retest_close > previous_bar_close

            if touched_level and held_level and rebounded:
                retest_idx = r
                retest_low = retest_bar_low

                stage = (
                    "Retest detected — waiting for 2-bar confirmation"
                )

                confirm_end = r + CONFIRMATION_BARS

                if len(session_bars) > confirm_end:
                    confirm_bars = session_bars.iloc[
                        r + 1:confirm_end + 1
                    ]

                    holds = (
                        len(confirm_bars) == CONFIRMATION_BARS
                        and bool(
                            (
                                confirm_bars["Low"]
                                >= resistance * (1.0 - HOLD_TOLERANCE)
                            ).all()
                        )
                        and bool(
                            (confirm_bars["Close"] > resistance).all()
                        )
                    )

                    if holds:
                        stage = "Confirmed retest entry"
                        confirmed = True
                    else:
                        stage = "Retest failed — no entry"
                        failed_sequence = True

                break

        break

    last_price = float(latest["Close"])

    distance_pct = (
        (resistance - last_price) / resistance * 100.0
    )

    latest_rvol = (
        float(rvols.iloc[-1])
        if len(rvols) and np.isfinite(rvols.iloc[-1])
        else np.nan
    )

    return {
        "last_price": last_price,
        "bar_time": latest_end.to_pydatetime(),
        "session_date": session_date,
        "is_today_session": session_date == today,
        "data_age_min": age_minutes,
        "rvol_5m_same_slot": latest_rvol,
        "breakout_rvol": breakout_rvol,
        "breakout_crossed_session": bool(
            len(breakout_positions)
        ),
        "breakout_detected": breakout_idx is not None,
        "retest_detected": retest_idx is not None,
        "confirmed_retest": confirmed,
        "failed_sequence": failed_sequence,
        "stage": stage,
        "breakout_low": breakout_low,
        "retest_low": retest_low,
        "intraday_atr5": atr5,
        "bar_high": float(latest["High"]),
        "bar_low": float(latest["Low"]),
    }


def _score(daily: dict, intraday: dict) -> float:
    score = 0.0

    if daily["structure_ok"]:
        score += 15.0

    if daily["trend_ok"]:
        score += 20.0

    if daily["market_ok"]:
        score += 10.0

    rs = daily["rs20_vs_spy_pct"]

    if np.isfinite(rs):
        score += float(
            np.clip(10 + rs * 1.5, 0, 20)
        )

    score += float(
        np.clip(
            (daily["avg_dollar_volume"] / 100_000_000) * 10,
            0,
            15
        )
    )

    if np.isfinite(intraday["breakout_rvol"]):
        score += float(
            np.clip(intraday["breakout_rvol"] * 5, 0, 20)
        )

    if intraday["confirmed_retest"]:
        score += 10.0

    return round(min(score, 100), 1)


def scan_universe() -> tuple[pd.DataFrame, dict]:
    """Scan 500 symbols and separate current-session signals from historical results."""

    now = datetime.now(NY)
    session = get_market_session(now)

    symbols = get_500_tickers()
    download_symbols = (
        symbols + (["SPY"] if "SPY" not in symbols else [])
    )

    daily_raw = _download_batch(
        download_symbols,
        period="1y",
        interval="1d"
    )

    intraday_raw = _download_batch(
        symbols,
        period="10d",
        interval="5m"
    )

    spy_daily = _extract_ticker_frame(
        daily_raw,
        "SPY"
    )

    spy_metrics = (
        _daily_metrics(spy_daily, spy_daily, now.date())
        if not spy_daily.empty
        else None
    )

    market_ok = bool(
        spy_metrics and spy_metrics["trend_ok"]
    )

    rows = []
    errors = []
    historical_rows = 0
    current_rows = 0

    for ticker in symbols:
        daily = _extract_ticker_frame(
            daily_raw,
            ticker
        )

        intraday = _extract_ticker_frame(
            intraday_raw,
            ticker
        )

        if daily.empty or intraday.empty:
            errors.append(ticker)
            continue

        dm = _daily_metrics(
            daily,
            spy_daily,
            now.date()
        )

        if (
            dm is None
            or dm["avg_dollar_volume"] < MIN_AVG_DOLLAR_VOLUME
        ):
            continue

        dm["market_ok"] = market_ok

        im = _intraday_metrics(
            intraday,
            now,
            dm["resistance"]
        )

        if im is None:
            continue

        distance_pct = (
            (dm["resistance"] - im["last_price"])
            / dm["resistance"] * 100.0
        )

        is_current_session = bool(
            session["is_open"] and im["is_today_session"]
        )

        fresh = (
            im["data_age_min"] <= MAX_DATA_AGE_MINUTES
        )

        structure_ok = dm["structure_ok"]
        environment_ok = dm["trend_ok"] and dm["market_ok"]

        if is_current_session:
            current_rows += 1

            if not fresh:
                classification = "Stale data"
            elif not structure_ok:
                classification = "No signal — weak resistance structure"
            elif not environment_ok:
                classification = "No signal — market/trend filter"
            elif im["confirmed_retest"]:
                classification = "Confirmed retest entry"
            elif im["failed_sequence"]:
                classification = "No signal — retest failed"
            elif im["retest_detected"]:
                classification = "Retest awaiting 2-bar confirmation"
            elif im["breakout_detected"]:
                classification = "Breakout awaiting retest"
            elif 0 <= distance_pct <= APPROACHING_PERCENT:
                classification = "Approaching resistance"
            else:
                classification = "No signal"

        else:
            historical_rows += 1

            if not structure_ok:
                classification = "Historical — weak resistance structure"
            elif not environment_ok:
                classification = "Historical — market/trend filter"
            elif im["confirmed_retest"]:
                classification = "Historical confirmed retest"
            elif im["failed_sequence"]:
                classification = "Historical — retest failed"
            elif im["retest_detected"]:
                classification = "Historical retest awaiting confirmation"
            elif im["breakout_detected"]:
                classification = "Historical breakout awaiting retest"
            elif 0 <= distance_pct <= APPROACHING_PERCENT:
                classification = "Historical approaching resistance"
            else:
                classification = "Historical no signal"

        # Entry/stop/target are only populated for a fresh,
        # current-session confirmed setup.
        entry = stop = target = np.nan

        if classification == "Confirmed retest entry":
            entry = im["last_price"]

            structure_low = min(
                im["breakout_low"],
                im["retest_low"]
            )

            stop = (
                structure_low
                - STOP_BUFFER_ATR * im["intraday_atr5"]
            )

            risk = entry - stop

            if risk > 0:
                target = entry + 2.0 * risk
            else:
                entry = stop = target = np.nan

        rows.append({
            "Ticker": ticker,
            "Company": ticker,
            "Price": round(im["last_price"], 2),

            # Additional EMA20 > EMA200 columns.
            "EMA20": round(dm["ema20"], 2),
            "EMA200": round(dm["ema200"], 2),
            "EMA20 > EMA200": dm["ema_bullish"],

            "5m RVOL (latest)": (
                round(im["rvol_5m_same_slot"], 2)
                if np.isfinite(im["rvol_5m_same_slot"])
                else np.nan
            ),

            "Breakout RVOL": (
                round(im["breakout_rvol"], 2)
                if np.isfinite(im["breakout_rvol"])
                else np.nan
            ),

            "Distance to Resistance (%)": round(distance_pct, 2),
            "Resistance": round(dm["resistance"], 2),
            "Resistance Tests": dm["resistance_touches"],
            "Structure": "Pass" if structure_ok else "Fail",
            "Daily Trend": (
                "Bullish" if dm["trend_ok"] else "Not bullish"
            ),
            "SPY Trend": (
                "Supportive" if dm["market_ok"]
                else "Not supportive"
            ),

            "RS vs SPY (20d %)": (
                round(dm["rs20_vs_spy_pct"], 2)
                if np.isfinite(dm["rs20_vs_spy_pct"])
                else np.nan
            ),

            "Avg Dollar Volume ($M)": round(
                dm["avg_dollar_volume"] / 1_000_000,
                1
            ),

            "Score": _score(dm, im),
            "Setup Stage": im["stage"],
            "Classification": classification,

            "Entry": (
                round(entry, 2)
                if np.isfinite(entry)
                else np.nan
            ),

            "Stop Loss": (
                round(stop, 2)
                if np.isfinite(stop)
                else np.nan
            ),

            "2R Target": (
                round(target, 2)
                if np.isfinite(target)
                else np.nan
            ),

            "Signal Session (ET)": im["session_date"].isoformat(),

            "Last Completed 5m Bar (ET)": (
                im["bar_time"].strftime("%Y-%m-%d %H:%M")
            ),

            "Data Age (min)": round(
                im["data_age_min"],
                1
            ),

            "Data Type": (
                "Current session"
                if is_current_session
                else "Historical only"
            ),

            "Exit By (ET)": (
                session["force_exit"].strftime("%H:%M")
                if is_current_session and session["force_exit"]
                else "—"
            ),
        })

    result = pd.DataFrame(rows)

    if not result.empty:
        order = {
            "Confirmed retest entry": 0,
            "Retest awaiting 2-bar confirmation": 1,
            "Breakout awaiting retest": 2,
            "Approaching resistance": 3,
            "Stale data": 4,
            "No signal — weak resistance structure": 5,
            "No signal — market/trend filter": 6,
            "No signal": 7,
            "No signal — retest failed": 8,
            "Historical confirmed retest": 9,
            "Historical retest awaiting confirmation": 10,
            "Historical breakout awaiting retest": 11,
            "Historical approaching resistance": 12,
            "Historical — weak resistance structure": 13,
            "Historical — market/trend filter": 14,
            "Historical no signal": 15,
            "Historical — retest failed": 16,
        }

        result["_order"] = (
            result["Classification"].map(order).fillna(99)
        )

        result = result.sort_values(
            ["_order", "Score"]
            if "Score" in result.columns
            else ["_order"],
            ascending=True
        ).drop(
            columns="_order"
        ).reset_index(drop=True)

    if session["is_open"]:
        message = (
            "Market is open. Current-session setups are separated "
            "from historical results."
        )
    elif session["is_session"]:
        message = (
            "Today's regular session has ended. Latest available "
            "setups are historical only."
        )
    else:
        message = (
            "Market is closed today (weekend or holiday). Latest "
            "available setups are historical only."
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
        "symbols_with_download_errors": errors,
        "rows_returned": len(result),
        "current_session_rows": current_rows,
        "historical_rows": historical_rows,
        "market_supportive": market_ok,
        "data_source": (
            "Yahoo Finance via yfinance (not guaranteed real-time)"
        ),
    }

    return result, status

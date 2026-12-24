"""
Early Breakout Detection System
Data source: Yahoo Finance via yfinance (unofficial, delayed/intraday availability varies).
No broker execution, no trade recommendations.
"""
from __future__ import annotations

import io
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

import numpy as np
import pandas as pd
import requests
import yfinance as yf

LOG = logging.getLogger("early_breakout")
MIN_MARKET_CAP = 5_000_000_000
BENCHMARKS = ["SPY", "QQQ"]
USER_AGENT = "Mozilla/5.0 (compatible; EarlyBreakoutScanner/1.0)"


@dataclass
class ScanConfig:
    min_market_cap: int = MIN_MARKET_CAP
    max_symbols: int = 800
    history_period: str = "9mo"
    min_avg_dollar_volume: float = 20_000_000
    request_pause: float = 0.05


def _flatten_yf_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance may return (Price, Ticker) or (Ticker, Price).
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        elif ticker in df.columns.get_level_values(0):
            df = df.xs(ticker, axis=1, level=0)
        else:
            df.columns = df.columns.get_level_values(0)
    df = df.copy()
    df.columns = [str(c).title().replace(" ", "") for c in df.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    return df[required].dropna(subset=["Close"])


def get_universe() -> pd.DataFrame:
    """Current S&P 500 + Nasdaq-100 constituents from Wikipedia.
    This is a current-membership universe, not a point-in-time historical universe.
    """
    headers = {"User-Agent": USER_AGENT}
    tables = []
    urls = [
        ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol", "Security", "S&P 500"),
        ("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker", "Company", "Nasdaq-100"),
    ]
    for url, symbol_col, name_col, index_name in urls:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            r.raise_for_status()
            found = None
            for t in pd.read_html(io.StringIO(r.text)):
                if symbol_col in t.columns:
                    found = t
                    break
            if found is None:
                raise ValueError(f"Could not find constituent table for {index_name}")
            tmp = found[[symbol_col, name_col]].copy()
            tmp.columns = ["Ticker", "Company"]
            tmp["Index"] = index_name
            tables.append(tmp)
        except Exception as exc:
            LOG.warning("Universe source failed (%s): %s", index_name, exc)
    if not tables:
        raise RuntimeError("Could not retrieve S&P 500 or Nasdaq-100 constituents. Try again later.")
    uni = pd.concat(tables, ignore_index=True)
    uni["Ticker"] = uni["Ticker"].astype(str).str.replace(".", "-", regex=False).str.strip()
    uni = uni[uni["Ticker"].str.fullmatch(r"[A-Z0-9-]+", na=False)]
    uni = uni.drop_duplicates("Ticker", keep="first").reset_index(drop=True)
    return uni


def _safe_info(ticker: str) -> dict:
    try:
        return yf.Ticker(ticker).get_info() or {}
    except Exception as exc:
        LOG.debug("Metadata unavailable for %s: %s", ticker, exc)
        return {}


def _download_daily(ticker: str, period: str = "9mo") -> pd.DataFrame:
    try:
        raw = yf.download(
            ticker, period=period, interval="1d", auto_adjust=True,
            progress=False, threads=False, timeout=20
        )
        return _flatten_yf_columns(raw, ticker)
    except Exception as exc:
        LOG.warning("Daily download failed for %s: %s", ticker, exc)
        return pd.DataFrame()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _clip_score(value: float, low: float, high: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(np.clip((value - low) / (high - low), 0, 1))


def _feature_row(ticker: str, company: str, index: str, hist: pd.DataFrame,
                 info: dict, spy: pd.DataFrame | None, qqq: pd.DataFrame | None) -> dict | None:
    if len(hist) < 60:
        return None
    h = hist.copy()
    c, v, high, low = h.Close, h.Volume, h.High, h.Low
    last = float(c.iloc[-1])
    if not np.isfinite(last) or last <= 0:
        return None
    dollar_vol = c * v
    avg_dv20 = float(dollar_vol.tail(20).mean())
    if not np.isfinite(avg_dv20) or avg_dv20 <= 0:
        return None

    # Use the latest completed daily bar. yfinance daily data can be partial during market hours.
    # Dashboard labels this as latest available daily bar, not guaranteed live.
    vol20 = float(v.tail(20).iloc[:-1].mean()) if len(v) > 20 else float(v.tail(20).mean())
    rvol = float(v.iloc[-1] / vol20) if vol20 > 0 else np.nan
    vol3 = float(v.tail(3).mean() / v.tail(8).head(5).mean()) if len(v) >= 8 and v.tail(8).head(5).mean() > 0 else np.nan
    vol5 = float(v.tail(5).mean() / v.tail(25).head(20).mean()) if len(v) >= 25 and v.tail(25).head(20).mean() > 0 else np.nan
    dv5 = float(dollar_vol.tail(5).mean() / dollar_vol.tail(25).head(20).mean()) if len(h) >= 25 and dollar_vol.tail(25).head(20).mean() > 0 else np.nan

    ret = lambda n: float(c.iloc[-1] / c.iloc[-n-1] - 1) if len(c) > n and c.iloc[-n-1] else np.nan
    high20 = float(high.tail(20).max())
    high50 = float(high.tail(50).max())
    dist20 = last / high20 - 1 if high20 else np.nan
    dist50 = last / high50 - 1 if high50 else np.nan
    ma20, ma50 = float(c.tail(20).mean()), float(c.tail(50).mean())
    rsi = float(_rsi(c).iloc[-1]) if np.isfinite(_rsi(c).iloc[-1]) else np.nan

    tr = pd.concat([(high-low), (high-c.shift()).abs(), (low-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_pct = float(atr.iloc[-1] / last) if np.isfinite(atr.iloc[-1]) else np.nan
    atr_pct_20ago = float(atr.iloc[-21] / c.iloc[-21]) if len(atr) >= 21 and np.isfinite(atr.iloc[-21]) else np.nan
    atr_contraction = (atr_pct / atr_pct_20ago - 1) if atr_pct_20ago and np.isfinite(atr_pct_20ago) else np.nan

    # Approximate close-location buying pressure; not order-flow or institutional-flow data.
    clv = ((c - low) - (high - c)) / (high - low).replace(0, np.nan)
    pressure = float((clv.tail(5) * v.tail(5)).sum() / v.tail(5).sum()) if v.tail(5).sum() else np.nan
    up = c.diff() > 0
    up_vol = float(v[up].tail(10).mean()) if up.any() else np.nan
    down_vol = float(v[~up].tail(10).mean()) if (~up).any() else np.nan
    up_down_ratio = up_vol / down_vol if down_vol and np.isfinite(down_vol) else np.nan
    price_vol_corr = float(c.pct_change().tail(20).corr(v.pct_change().tail(20)))

    def relative_strength(bench: pd.DataFrame | None, n: int = 20) -> float:
        if bench is None or len(bench) <= n:
            return np.nan
        bc = bench.Close.reindex(c.index).ffill().dropna()
        cc = c.reindex(bc.index)
        if len(cc) <= n:
            return np.nan
        return float((cc.iloc[-1] / cc.iloc[-n-1] - 1) - (bc.iloc[-1] / bc.iloc[-n-1] - 1))

    rs_spy, rs_qqq = relative_strength(spy), relative_strength(qqq)
    market_cap = info.get("marketCap")
    if market_cap is None:
        market_cap = np.nan
    prev_high = float(h.High.iloc[-2]) if len(h) >= 2 else np.nan
    resistance = max(high20, prev_high)
    distance_resistance = (resistance - last) / last if last else np.nan

    # Transparent score components, weighted to favor pre-breakout setup over extension.
    components = {
        "volume": 0.15 * _clip_score(rvol, 0.8, 2.5),
        "volume_trend": 0.10 * _clip_score(np.nanmean([vol3, vol5]), 0.8, 1.8),
        "dollar_volume": 0.08 * _clip_score(dv5, 0.8, 1.8),
        "buy_pressure": 0.12 * _clip_score(pressure, -0.2, 0.6),
        "relative_strength": 0.15 * _clip_score(np.nanmean([rs_spy, rs_qqq]), -0.03, 0.08),
        "trend": 0.10 * (0.5 * float(last > ma20) + 0.5 * float(ma20 > ma50)),
        "volatility": 0.10 * _clip_score(-atr_contraction if np.isfinite(atr_contraction) else np.nan, -0.2, 0.35),
        "proximity": 0.10 * _clip_score(-distance_resistance if np.isfinite(distance_resistance) else np.nan, -0.08, 0),
        "not_extended": 0.10 * _clip_score(0.10 - ret(5), 0, 0.12),
    }
    score = round(100 * sum(components.values()), 1)
    category = "Strong early breakout candidate" if score >= 80 else ("Watchlist" if score >= 65 else "Low priority")
    reasons = []
    if np.isfinite(rvol) and rvol >= 1.3: reasons.append(f"volume {rvol:.2f}× 20-session baseline")
    if np.isfinite(pressure) and pressure > 0.15: reasons.append("closes skewed toward daily highs")
    if np.isfinite(rs_spy) and rs_spy > 0.02: reasons.append("outperforming SPY over 20 sessions")
    if np.isfinite(atr_contraction) and atr_contraction < -0.10: reasons.append("ATR percentage contracting")
    if np.isfinite(distance_resistance) and distance_resistance <= 0.03: reasons.append("within 3% of resistance")
    if np.isfinite(ret(5)) and ret(5) > 0.08: reasons.append("recently extended; caution")
    explanation = "; ".join(reasons) if reasons else "No single standout accumulation feature; review component metrics."

    return {
        "Ticker": ticker, "Company": company, "Index": index,
        "Market Cap ($B)": float(market_cap) / 1e9 if np.isfinite(market_cap) else np.nan,
        "Price": last, "RVOL": rvol, "3D Volume Growth": vol3,
        "5D Volume Growth": vol5, "Dollar-Volume Expansion": dv5,
        "Buying Pressure": pressure, "Up/Down Volume Ratio": up_down_ratio,
        "Price-Volume Corr.": price_vol_corr, "Distance 20D High": dist20,
        "Distance 50D High": dist50, "5D Return": ret(5), "10D Return": ret(10),
        "20D Return": ret(20), "MA20": ma20, "MA50": ma50, "RSI": rsi,
        "ATR %": atr_pct, "ATR Contraction": atr_contraction,
        "RS vs SPY": rs_spy, "RS vs QQQ": rs_qqq,
        "Distance to Resistance": distance_resistance,
        "Early Breakout Score": score, "Classification": category,
        "Intraday Confirmation": "Not checked",
        "Signal Explanation": explanation,
        "_components": components,
    }


def _intraday_confirmation(ticker: str) -> tuple[str, str]:
    """5-minute confirmation using current cumulative volume vs prior sessions' same-time volume.
    Yahoo's intraday feed may be delayed, incomplete, or unavailable.
    """
    try:
        raw = yf.download(ticker, period="5d", interval="5m", auto_adjust=True,
                          progress=False, threads=False, timeout=20)
        x = _flatten_yf_columns(raw, ticker)
        if len(x) < 30:
            return "Unavailable", "Insufficient 5-minute history"
        idx = pd.DatetimeIndex(x.index)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        else:
            idx = idx.tz_convert("America/New_York")
        x.index = idx
        x = x.between_time("09:30", "16:00")
        if x.empty:
            return "Unavailable", "No regular-session bars"
        sessions = sorted(set(x.index.date))
        today = sessions[-1]
        current = x[x.index.date == today]
        prior = x[x.index.date != today]
        if len(current) < 3 or prior.empty:
            return "Unavailable", "Current session data not established"
        elapsed = len(current)
        # Compare cumulative volume through the same bar count on previous sessions.
        prior_cums = []
        for day in sorted(set(prior.index.date))[-4:]:
            d = prior[prior.index.date == day]
            if len(d) >= elapsed:
                prior_cums.append(float(d.Volume.iloc[:elapsed].sum()))
        if not prior_cums:
            return "Unavailable", "No comparable prior-session intraday volume"
        intraday_rvol = float(current.Volume.sum() / np.median(prior_cums))
        last_price = float(current.Close.iloc[-1])
        session_high = float(current.High.max())
        # Yesterday's high from intraday data where possible.
        yesterday = prior[prior.index.date == max(prior.index.date)]
        y_high = float(yesterday.High.max()) if not yesterday.empty else np.nan
        near_y_high = np.isfinite(y_high) and last_price >= y_high * 0.99
        crossed = np.isfinite(y_high) and session_high > y_high and last_price > y_high
        last_n = current.tail(3)
        sustained = len(last_n) == 3 and (last_n.Close.diff().dropna() >= 0).sum() >= 1 and last_n.Close.iloc[-1] >= last_n.Open.iloc[-1]
        false_break = np.isfinite(y_high) and session_high > y_high and last_price < y_high * 0.995
        if false_break:
            label = "Possible false breakout"
        elif crossed and intraday_rvol >= 1.5 and sustained:
            label = "Confirmed intraday push (not daily breakout)"
        elif near_y_high and intraday_rvol >= 1.2 and sustained:
            label = "Constructive: near prior-day high"
        else:
            label = "No clear confirmation"
        detail = f"5m cumulative RVOL {intraday_rvol:.2f}×; price {last_price:.2f}; prior-day high {y_high:.2f}" if np.isfinite(y_high) else f"5m cumulative RVOL {intraday_rvol:.2f}×"
        return label, detail
    except Exception as exc:
        LOG.warning("Intraday data failed for %s: %s", ticker, exc)
        return "Unavailable", "Yahoo intraday request failed or was rate-limited"


def run_scan(config: ScanConfig | None = None, include_intraday: bool = True,
             progress_callback=None) -> pd.DataFrame:
    config = config or ScanConfig()
    universe = get_universe()
    universe = universe.head(config.max_symbols).copy()
    # Benchmark data first.
    spy, qqq = _download_daily("SPY", config.history_period), _download_daily("QQQ", config.history_period)
    rows = []
    total = len(universe)
    for i, row in enumerate(universe.itertuples(index=False), 1):
        ticker, company, index = row.Ticker, row.Company, row.Index
        try:
            hist = _download_daily(ticker, config.history_period)
            if hist.empty:
                continue
            info = _safe_info(ticker)
            cap = info.get("marketCap")
            if cap is None or float(cap) < config.min_market_cap:
                continue
            result = _feature_row(ticker, company, index, hist, info, spy, qqq)
            if result is None or float(hist.Close.tail(20).mean() * hist.Volume.tail(20).mean()) < config.min_avg_dollar_volume:
                continue
            if include_intraday:
                result["Intraday Confirmation"], intraday_detail = _intraday_confirmation(ticker)
                if intraday_detail:
                    result["Signal Explanation"] += " | Intraday: " + intraday_detail
            rows.append(result)
        except Exception as exc:
            LOG.warning("Skipped %s: %s", ticker, exc)
        if progress_callback:
            progress_callback(i, total, ticker)
        time.sleep(config.request_pause)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("Early Breakout Score", ascending=False)
    return out.reset_index(drop=True)


def load_ohlcv(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted daily history; end is exclusive per yfinance."""
    raw = yf.download(ticker, start=start, end=end, interval="1d",
                      auto_adjust=True, progress=False, threads=False)
    return _flatten_yf_columns(raw, ticker)


def backtest_ticker(ticker: str, start: str = "2018-01-01",
                    breakout_pct: float = 0.05, horizon: int = 5) -> pd.DataFrame:
    """Historical single-symbol event study.

    Signal features are computed only with data available at close on signal date.
    Outcome: future high reaches +breakout_pct within next `horizon` sessions.
    This is an event study, not a portfolio simulation. It does not model costs/slippage.
    """
    h = load_ohlcv(ticker, start)
    if len(h) < 100:
        raise ValueError(f"Not enough history for {ticker}")
    c, v, hi, lo = h.Close, h.Volume, h.High, h.Low
    ma20, ma50 = c.rolling(20).mean(), c.rolling(50).mean()
    rsi = _rsi(c)
    tr = pd.concat([(hi-lo), (hi-c.shift()).abs(), (lo-c.shift()).abs()], axis=1).max(axis=1)
    atrp = tr.rolling(14).mean() / c
    rvol = v / v.shift(1).rolling(20).mean()
    dollar = c * v
    dvexp = dollar / dollar.shift(1).rolling(20).mean()
    clv = ((c-lo)-(hi-c))/(hi-lo).replace(0, np.nan)
    pressure = (clv*v).rolling(5).sum() / v.rolling(5).sum()
    ret5 = c.pct_change(5)
    prior_high = hi.shift(1).rolling(20).max()
    # Score uses only current and trailing data. Benchmark-relative strength omitted for single ticker.
    score = (
        15 * rvol.apply(lambda x: _clip_score(x, .8, 2.5)) +
        8 * dvexp.apply(lambda x: _clip_score(x, .8, 1.8)) +
        12 * pressure.apply(lambda x: _clip_score(x, -.2, .6)) +
        10 * ((c > ma20).astype(float) + (ma20 > ma50).astype(float)) / 2 +
        10 * atrp.rolling(20).mean().div(atrp).apply(lambda x: _clip_score(x, .8, 1.35)) +
        10 * (c / prior_high).apply(lambda x: _clip_score(x, .92, 1.0)) +
        10 * ret5.apply(lambda x: _clip_score(.10-x, 0, .12)) +
        25 * rsi.apply(lambda x: _clip_score(x, 40, 65))
    ).clip(0, 100)
    future_max = pd.concat([hi.shift(-i) for i in range(1, horizon+1)], axis=1).max(axis=1)
    future_min = pd.concat([lo.shift(-i) for i in range(1, horizon+1)], axis=1).min(axis=1)
    target = future_max >= c * (1 + breakout_pct)
    # Mark signals only when score threshold is reached. Final horizon rows have unknown outcomes.
    valid = future_max.notna() & future_min.notna() & score.notna()
    result = pd.DataFrame({
        "Date": h.index, "Ticker": ticker, "Close": c, "Score": score,
        "Signal": score >= 65, "Future Max Return": future_max / c - 1,
        "Future Min Return": future_min / c - 1,
        "Breakout Within Horizon": target.astype("boolean"),
    }).loc[valid].copy()
    return result


def backtest_summary(events: pd.DataFrame) -> dict:
    signals = events[events.Signal]
    if signals.empty:
        return {"signals": 0, "hit_rate": np.nan, "median_max_return": np.nan,
                "median_adverse_return": np.nan}
    return {
        "signals": int(len(signals)),
        "hit_rate": float(signals["Breakout Within Horizon"].astype(bool).mean()),
        "median_max_return": float(signals["Future Max Return"].median()),
        "median_adverse_return": float(signals["Future Min Return"].median()),
    }

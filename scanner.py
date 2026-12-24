"""Early breakout watchlist. Research tool only, not trade advice.

  python early_breakout.py live [--watch]   (15-minute breakouts, today)
  python early_breakout.py signals          (short list with price levels)
  python early_breakout.py scan [--intraday]
  python early_breakout.py tradetest AAPL MSFT NVDA
  python early_breakout.py backtest AAPL MSFT NVDA

Data: Yahoo Finance via yfinance (unofficial; may be delayed or missing).
"""
from __future__ import annotations

import argparse
import io
import logging
import time as clock
from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

LOG = logging.getLogger("early_breakout")
NY = ZoneInfo("America/New_York")
MIN_MARKET_CAP = 5_000_000_000
MIN_DOLLAR_VOLUME = 20_000_000
THRESHOLD = 65          # untested starting point
WARMUP = 60             # sessions needed before a score is trusted
COLS = ["Open", "High", "Low", "Close", "Volume"]


# ---------- data ----------
def completed_bars(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Drop today's bar until 16:15 New York time, so partial volume is never scored."""
    if df.empty:
        return df
    now = now or datetime.now(NY)
    last = df.index[-1].date()
    if last > now.date() or (last == now.date() and now.time() < time(16, 15)):
        return df.iloc[:-1]
    return df


def download(ticker: str, **kwargs) -> pd.DataFrame:
    try:
        df = yf.Ticker(ticker).history(auto_adjust=True, **kwargs)
        return df[COLS].dropna() if not df.empty else pd.DataFrame()
    except Exception as exc:
        LOG.warning("Download failed for %s: %s", ticker, exc)
        return pd.DataFrame()


def get_universe() -> list[str]:
    """Current S&P 500 + Nasdaq-100 members (not point-in-time)."""
    sources = [("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
               ("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker")]
    tickers: list[str] = []
    for url, col in sources:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 BreakoutScanner"}, timeout=20)
            r.raise_for_status()
            table = next(t for t in pd.read_html(io.StringIO(r.text)) if col in t.columns)
            tickers += [str(x).strip().replace(".", "-") for x in table[col]]
        except Exception as exc:
            LOG.warning("Universe source failed (%s): %s", url, exc)
    if not tickers:
        raise RuntimeError("Could not load any constituents.")
    return list(dict.fromkeys(tickers))


# ---------- one scoring function for BOTH scan and backtest ----------
def scale(x: pd.Series, low: float, high: float) -> pd.Series:
    return ((x - low) / (high - low)).clip(0, 1)


def features(h: pd.DataFrame, spy: pd.DataFrame) -> pd.DataFrame:
    """Every row uses only that day's and earlier data."""
    c, hi, lo, v = h.Close, h.High, h.Low, h.Volume
    f = pd.DataFrame(index=h.index)
    f["RVOL"] = v / v.shift(1).rolling(20).mean()
    f["VolTrend"] = v.rolling(5).mean() / v.shift(5).rolling(20).mean()
    f["Pressure"] = ((2 * c - hi - lo) / (hi - lo).replace(0, np.nan)).fillna(0).mul(v).rolling(5).sum() / v.rolling(5).sum()
    bench = spy.Close.reindex(h.index).ffill()
    f["RS"] = c.pct_change(20) - bench.pct_change(20)
    ma20, ma50 = c.rolling(20).mean(), c.rolling(50).mean()
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean() / c
    f["ATR"] = tr.rolling(14).mean()
    f["Contraction"] = 1 - atr / atr.shift(20)
    f["Resistance"] = hi.shift(1).rolling(20).max()   # excludes today
    f["VsResistance"] = c / f.Resistance - 1
    f["Return5"] = c.pct_change(5)
    f["DollarVol"] = (c * v).rolling(20).mean()
    f["Breakout"] = (f.VsResistance > 0) & (f.RVOL >= 1.5)

    # Best proximity is just under to just over resistance; fades if far below or far above.
    proximity = np.minimum(scale(f.VsResistance, -0.08, -0.01), 1 - scale(f.VsResistance, 0.02, 0.08))
    f["Score"] = (
        15 * scale(f.RVOL, 0.8, 2.5)
        + 10 * scale(f.VolTrend, 0.8, 1.8)
        + 15 * scale(f.Pressure, -0.2, 0.6)
        + 20 * scale(f.RS, -0.03, 0.08)
        + 10 * ((c > ma20).astype(float) + (ma20 > ma50).astype(float)) / 2
        + 10 * scale(f.Contraction, -0.2, 0.35)
        + 10 * proximity
        + 10 * scale(0.10 - f.Return5, 0, 0.12)
    )
    f.iloc[:WARMUP, f.columns.get_loc("Score")] = np.nan
    return f


# ---------- scan ----------
def intraday_rvol(ticker: str) -> float:
    """Latest session's volume so far vs the median of earlier sessions at the same clock time."""
    x = download(ticker, period="10d", interval="5m")
    if x.empty:
        return np.nan
    x = x.tz_convert(NY).between_time("09:30", "15:55")
    day = x.index.date
    current = x[day == day[-1]]
    prior = x[(day != day[-1]) & (x.index.time <= current.index[-1].time())]
    if prior.empty:
        return np.nan
    return float(current.Volume.sum() / prior.Volume.groupby(prior.index.date).sum().median())


def scan(intraday: bool = False) -> pd.DataFrame:
    spy = completed_bars(download("SPY", period="1y"))
    if spy.empty:
        raise RuntimeError("No SPY data; try again later.")
    rows = []
    tickers = get_universe()
    for i, t in enumerate(tickers, 1):
        if i % 50 == 0:
            LOG.info("%d/%d", i, len(tickers))
        try:
            h = completed_bars(download(t, period="1y"))
            if len(h) <= WARMUP or h.index[-1] != spy.index[-1]:
                continue
            row = features(h, spy).iloc[-1]
            if not (row.Score >= THRESHOLD and row.DollarVol >= MIN_DOLLAR_VOLUME):
                continue
            cap = yf.Ticker(t).fast_info["marketCap"]   # only for survivors
            if not cap or cap < MIN_MARKET_CAP:
                continue
            item = {"Ticker": t, "Date": h.index[-1].date(), "Close": h.Close.iloc[-1],
                    "High": h.High.iloc[-1], **row.to_dict()}
            if intraday:
                item["IntradayRVOL"] = intraday_rvol(t)
            rows.append(item)
        except Exception as exc:
            LOG.warning("Skipped %s: %s", t, exc)
    return pd.DataFrame(rows).sort_values("Score", ascending=False) if rows else pd.DataFrame()


# ---------- price levels ----------
def levels(high: float, resistance: float, atr: float) -> dict | None:
    """Entry just above the signal day's high, stop under the broken level, target 2x the risk."""
    entry = high * 1.001
    stop = resistance - 0.5 * atr
    risk = entry - stop
    if not (0 < risk <= 0.08 * entry):      # skip if the stop is more than 8% away
        return None
    return {"Entry": entry, "Stop": stop, "Target": entry + 2 * risk, "RiskPct": 100 * risk / entry}


def signals(top: int = 5) -> pd.DataFrame:
    found = scan()
    rows = []
    for r in found.to_dict("records"):
        if not r["Breakout"]:
            continue
        lv = levels(r["High"], r["Resistance"], r["ATR"])
        if lv:
            rows.append({"Ticker": r["Ticker"], "Date": r["Date"], "Breakout level": r["Resistance"],
                         "Close": r["Close"], **lv, "Score": r["Score"]})
        if len(rows) == top:
            break
    return pd.DataFrame(rows)


def trade_test(h: pd.DataFrame, spy: pd.DataFrame, hold=10, cost=0.001) -> list[float]:
    """Net return of each past signal using exactly these levels. Order is good for one day."""
    f = features(h, spy)
    out, free = [], 0
    for i in range(WARMUP, len(h) - hold):
        r = f.iloc[i]
        if i < free or not (r.Breakout and r.Score >= THRESHOLD):
            continue
        lv = levels(h.High.iloc[i], r.Resistance, r.ATR)
        if not lv or h.High.iloc[i + 1] < lv["Entry"]:
            continue
        fill = max(h.Open.iloc[i + 1], lv["Entry"])      # a gap up fills at the open
        for j in range(i + 1, i + hold + 1):
            bar = h.iloc[j]
            if bar.Low <= lv["Stop"]:                    # if both hit in a day, assume stop first
                exit_price = lv["Stop"] if j == i + 1 else min(bar.Open, lv["Stop"])
                break
            if bar.High >= lv["Target"]:
                exit_price = max(bar.Open, lv["Target"]) if j > i + 1 else lv["Target"]
                break
        else:
            exit_price = h.Close.iloc[j]
        out.append(exit_price / fill - 1 - cost)
        free = j + 1                                     # one open trade per stock
    return out


# ---------- live 15-minute ----------
def watchlist() -> dict:
    """Stocks within 5% of their 20-day high as of the last completed day. Slow; built once."""
    out = {}
    tickers = get_universe()
    for i, t in enumerate(tickers, 1):
        if i % 50 == 0:
            LOG.info("Preparing watchlist %d/%d", i, len(tickers))
        try:
            h = completed_bars(download(t, period="6mo"))
            if len(h) <= WARMUP:
                continue
            level = float(h.High.tail(20).max())
            if h.Close.iloc[-1] < 0.95 * level or (h.Close * h.Volume).tail(20).mean() < MIN_DOLLAR_VOLUME:
                continue
            if yf.Ticker(t).fast_info["marketCap"] < MIN_MARKET_CAP:
                continue
            tr = pd.concat([h.High - h.Low, (h.High - h.Close.shift()).abs(),
                            (h.Low - h.Close.shift()).abs()], axis=1).max(axis=1)
            out[t] = (level, float(tr.tail(14).mean()))
        except Exception as exc:
            LOG.warning("Skipped %s: %s", t, exc)
    return out


def check_15m(x: pd.DataFrame, level: float, atr: float, now: datetime) -> dict | None:
    """Breakout = the last FINISHED 15m candle is the first today to close above the level."""
    if x.empty:
        return None
    x = x.tz_convert(NY).between_time("09:30", "15:45")
    x = x[x.index + pd.Timedelta(minutes=15) <= now]
    if x.empty or x.index[-1].date() != now.date():
        return None
    age = (now - (x.index[-1] + pd.Timedelta(minutes=15))).total_seconds() / 60
    if age > 20:                                   # stale data, or market closed
        return None
    day = x.index.date
    today, prior = x[day == now.date()], x[day != now.date()]
    bar = today.iloc[-1]
    if bar.Close <= level or (today.Close.iloc[:-1] > level).any():
        return None
    prior = prior[prior.index.time <= today.index[-1].time()]
    if prior.empty:
        return None
    rvol = today.Volume.sum() / prior.Volume.groupby(prior.index.date).sum().median()
    lv = levels(bar.High, level, atr)
    if not (rvol >= 1.5 and lv):
        return None
    return {"Candle": today.index[-1].strftime("%H:%M"), "AgeMin": round(age), "Level": level,
            "Close": bar.Close, **lv, "RVOL": rvol}


def live(watch: bool = False, top: int = 5) -> None:
    built, names = None, {}
    while True:
        now = datetime.now(NY)
        if built != now.date():
            names, built = watchlist(), now.date()
        rows = []
        for t, (level, atr) in names.items():
            try:
                row = check_15m(download(t, period="1mo", interval="15m"), level, atr, datetime.now(NY))
                if row:
                    rows.append({"Ticker": t, **row})
            except Exception as exc:
                LOG.warning("Skipped %s: %s", t, exc)
        print(f"\n{datetime.now(NY):%Y-%m-%d %H:%M} New York | watching {len(names)}")
        if rows:
            table = pd.DataFrame(rows).sort_values("RVOL", ascending=False).head(top)
            print(table.round(2).to_string(index=False))
        else:
            print("No new 15-minute breakout (or market closed / data delayed).")
        if not watch:
            return
        # wake 30 seconds after the next quarter hour
        clock.sleep(900 - clock.time() % 900 + 30)


# ---------- backtest ----------
def events(h: pd.DataFrame, spy: pd.DataFrame, target=0.05, horizon=5, cost=0.001) -> pd.DataFrame:
    """Signal at close, buy next open, hold `horizon` sessions. cost = round trip."""
    f = features(h, spy)
    entry = h.Open.shift(-1)
    highs = pd.concat([h.High.shift(-i) for i in range(1, horizon + 1)], axis=1)
    f["Hit"] = highs.max(axis=1) >= entry * (1 + target)
    f["NetReturn"] = h.Close.shift(-horizon) / entry - 1 - cost
    f["Signal"] = f.Score >= THRESHOLD
    return f.iloc[WARMUP:-horizon].dropna(subset=["Score", "NetReturn"])


def summarize(e: pd.DataFrame) -> pd.DataFrame:
    groups = {"All days (baseline)": e, "Score signal": e[e.Signal], "Confirmed breakout": e[e.Breakout]}
    return pd.DataFrame({
        name: {"Count": len(g), "Hit rate": g.Hit.mean(),
               "Average net return": g.NetReturn.mean(), "Median net return": g.NetReturn.median()}
        for name, g in groups.items()}).T


def backtest(tickers: list[str], start="2018-01-01") -> pd.DataFrame:
    spy = completed_bars(download("SPY", start=start))
    if spy.empty:
        raise RuntimeError("No SPY data; try again later.")
    parts = []
    for t in tickers:
        h = completed_bars(download(t, start=start))
        if len(h) < 100:
            LOG.warning("Not enough history for %s", t)
            continue
        parts.append(events(h, spy).assign(Ticker=t))
    if not parts:
        raise RuntimeError("Nothing to backtest.")
    return pd.concat(parts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan").add_argument("--intraday", action="store_true")
    sub.add_parser("backtest").add_argument("tickers", nargs="+")
    sub.add_parser("signals")
    sub.add_parser("live").add_argument("--watch", action="store_true")
    sub.add_parser("tradetest").add_argument("tickers", nargs="+")
    a = p.parse_args()
    if a.cmd == "live":
        live(a.watch)
    elif a.cmd == "signals":
        out = signals()
        print(out.round(2).to_string(index=False) if not out.empty else "No breakout today.")
    elif a.cmd == "tradetest":
        spy = completed_bars(download("SPY", start="2018-01-01"))
        r = pd.Series([x for t in a.tickers
                       for x in trade_test(completed_bars(download(t.upper(), start="2018-01-01")), spy)
                       ] if not spy.empty else [], dtype=float)
        if r.empty:
            print("No trades (or no data).")
        else:
            print(f"Trades {len(r)} | Winners {(r > 0).mean():.0%} | Average per trade {r.mean():.2%} | Worst {r.min():.2%}")
    elif a.cmd == "scan":
        out = scan(a.intraday)
        print(out.head(30).to_string(index=False) if not out.empty else "No candidates.")
        out.to_csv("candidates.csv", index=False)
    else:
        e = backtest([t.upper() for t in a.tickers])
        print(summarize(e).round(4).to_string())
        print("\nBy year, signals only:")
        s = e[e.Signal]
        print(s.groupby(s.index.year)[["Hit", "NetReturn"]].mean().round(4))

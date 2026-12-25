"""Free 5-minute breakout rules (from breakout.py), used by app.py.
Yahoo data can be delayed. Research only, not trade advice."""
import io
import pandas as pd
import requests
import yfinance as yf

NY = "America/New_York"


def tickers():
    out = []
    for url, col in [("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
                     ("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker")]:
        html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
        table = next(t for t in pd.read_html(io.StringIO(html)) if col in t.columns)
        out += [str(x).replace(".", "-") for x in table[col]]
    return sorted(set(out))


def download(names, period, interval):
    data = yf.download(names, period=period, interval=interval, group_by="ticker",
                       auto_adjust=True, progress=False)
    for t in names:
        if t in data.columns.get_level_values(0):
            df = data[t].dropna()
            if not df.empty:
                yield t, df


def watchlist(today):
    """Stocks within 5% of their 20-day high, using days before today."""
    out = {}
    for t, d in download(tickers(), "3mo", "1d"):
        d = d[d.index.date < today]
        if len(d) < 20:
            continue
        level = d.High.tail(20).max()
        daily_range = (d.High - d.Low).tail(14).mean()
        if d.Close.iloc[-1] >= 0.95 * level and (d.Close * d.Volume).tail(20).mean() >= 20e6:
            out[t] = (level, daily_range)
    return out


def check(x, level, daily_range, now):
    """First finished 5-minute close above the level today, on 1.5x usual volume."""
    x = x.tz_convert(NY).between_time("09:30", "15:55")
    x = x[x.index + pd.Timedelta(minutes=5) <= now]
    if x.empty or now - x.index[-1] > pd.Timedelta(minutes=15):    # old data
        return None
    today = x[x.index.date == now.date()]
    before = x[(x.index.date < now.date()) & (x.index.time <= x.index[-1].time())]
    if today.empty or before.empty:
        return None
    bar = today.iloc[-1]
    if bar.Close <= level or (today.Close.iloc[:-1] > level).any():
        return None
    volume = today.Volume.sum() / before.Volume.groupby(before.index.date).sum().median()
    entry = bar.High * 1.001
    stop = level - 0.5 * daily_range
    if volume < 1.5 or not 0 < entry - stop <= 0.08 * entry:
        return None
    return {"Candle": today.index[-1].strftime("%H:%M"), "Entry": entry, "Stop": stop,
            "Target": entry + 2 * (entry - stop), "Volume x": volume}


def scan(names):
    """Check the watchlist once. Returns up to 5 new breakouts and the newest candle time."""
    now = pd.Timestamp.now(tz=NY)
    if not names or now.weekday() >= 5 or not "09:35" <= now.strftime("%H:%M") <= "16:05":
        return pd.DataFrame(), None
    rows, newest = [], None
    for t, x in download(list(names), "10d", "5m"):
        last = x.index[-1].tz_convert(NY)
        newest = last if newest is None else max(newest, last)
        hit = check(x, *names[t], pd.Timestamp.now(tz=NY))
        if hit:
            rows.append({"Stock": t, **hit})
    table = pd.DataFrame(rows)
    if rows:
        table = table.nlargest(5, "Volume x").round(2)
    return table, newest

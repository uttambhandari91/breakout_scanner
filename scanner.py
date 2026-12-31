from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import logging

import numpy as np
import pandas as pd
import yfinance as yf
import pandas_market_calendars as mcal

LOG = logging.getLogger("yahoo_breakout")
NY = ZoneInfo("America/New_York")

# Fixed ticker universe supplied by the user. Duplicates removed.
PRIORITY_TICKERS = [
    'AAPL', 'ABNB', 'ADBE', 'ADI', 'ADP', 'ADSK', 'AEP', 'AMAT',
    'AMD', 'AMGN', 'AMZN', 'ANSS', 'APP', 'ARM', 'ASML', 'AVGO',
    'AXON', 'AZN', 'BIIB', 'BKNG', 'BKR', 'CCEP', 'CDNS', 'CDW',
    'CEG', 'CHTR', 'CMCSA', 'COST', 'CPRT', 'CRWD', 'CSCO', 'CSGP',
    'CSX', 'CTAS', 'CTSH', 'DASH', 'DDOG', 'DXCM', 'EA', 'EXC',
    'FANG', 'FAST', 'FTNT', 'GEHC', 'GFS', 'GILD', 'GOOG', 'GOOGL',
    'HON', 'IDXX', 'INTC', 'INTU', 'ISRG', 'KDP', 'KHC', 'KLAC',
    'LIN', 'LRCX', 'LULU', 'MAR', 'MCHP', 'MDB', 'MDLZ', 'MELI',
    'META', 'MNST', 'MPWR', 'MRVL', 'MSFT', 'MSTR', 'MU', 'NFLX',
    'NVDA', 'NXPI', 'ODFL', 'ON', 'ORLY', 'PANW', 'PAYX', 'PCAR',
    'PDD', 'PEP', 'PLTR', 'PYPL', 'QCOM', 'REGN', 'ROP', 'ROST',
    'SBUX', 'SHOP', 'SNPS', 'TEAM', 'TMUS', 'TSLA', 'TTD', 'TXN',
    'VRSK', 'VRTX', 'WBD', 'WDAY', 'XEL', 'ZS', 'MMM', 'AOS',
    'ABT', 'ABBV', 'ACN', 'AFL', 'A', 'APD', 'AKAM', 'ALB',
    'ALGN', 'ALLE', 'LNT', 'ALL', 'MO', 'AMCR', 'AEE', 'AXP',
    'AIG', 'AMT', 'AWK', 'AMP', 'AME', 'APH', 'AON', 'APA',
    'APO', 'APTV', 'ACGL', 'ADM', 'ARES', 'ANET', 'AJG', 'AIZ',
    'T', 'ATO', 'AZO', 'AVY', 'BALL', 'BAC', 'BAX', 'BDX',
    'BRK-B', 'BBY', 'BLK', 'BX', 'XYZ', 'BE', 'BNY', 'BA',
    'BSX', 'BMY', 'BR', 'BRO', 'BF-B', 'BG', 'BXP', 'CHRW',
    'CPT', 'COF', 'CAH', 'CCL', 'CARR', 'CVNA', 'CASY', 'CAT',
    'CBOE', 'CBRE', 'COR', 'CNC', 'CNP', 'CF', 'CRL', 'SCHW',
    'LNG', 'CVX', 'CMG', 'CB', 'CHD', 'CIEN', 'CI', 'CINF',
    'C', 'CFG', 'CLX', 'CME', 'CMS', 'KO', 'COHR', 'COIN',
    'CL', 'FIX', 'COP', 'ED', 'STZ', 'COO', 'GLW', 'CPAY',
    'CRH', 'CCI', 'CMI', 'CVS', 'DHR', 'DRI', 'DVA', 'DECK',
    'DE', 'DELL', 'DAL', 'DVN', 'DLR', 'DG', 'DLTR', 'D',
    'DPZ', 'DOV', 'DOW', 'DHI', 'DTE', 'DUK', 'DD', 'ETN',
    'EBAY', 'ECHO', 'ECL', 'EIX', 'EW', 'ELV', 'EME', 'EMR',
    'ETR', 'EOG', 'EQT', 'EFX', 'EQIX', 'ERIE', 'ESS', 'EL',
    'EG', 'EVRG', 'P', 'ES', 'EXE', 'EXPE', 'EXPD', 'EXR',
    'XOM', 'FFIV', 'FDS', 'FICO', 'FRT', 'FDX', 'FDXF', 'FERG',
    'FIS', 'FITB', 'FSLR', 'FE', 'FISV', 'FLEX', 'F', 'FTV',
    'FOXA', 'FOX', 'BEN', 'FCX', 'GRMN', 'IT', 'GE', 'GEV',
    'GEN', 'GNRC', 'GD', 'GIS', 'GM', 'GPC', 'GPN', 'GL',
    'GDDY', 'GS', 'HAL', 'HIG', 'HAS', 'HCA', 'DOC', 'HSIC',
    'HSY', 'HPE', 'HLT', 'HD', 'HONA', 'HRL', 'HST', 'HWM',
    'HPQ', 'HUBB', 'HUM', 'HBAN', 'HII', 'IBM', 'IEX', 'ITW',
    'ILMN', 'INCY', 'IR', 'PODD', 'IBKR', 'ICE', 'IFF', 'IP',
    'IVZ', 'INVH', 'IQV', 'IRM', 'JBHT', 'JBL', 'JKHY', 'J',
    'JNJ', 'JCI', 'JPM', 'KEY', 'KEYS', 'KMB', 'KIM', 'KMI',
    'KKR', 'KR', 'LHX', 'LH', 'LVS', 'LDOS', 'LEN', 'LII',
    'LLY', 'LYV', 'LMT', 'L', 'LOW', 'LITE', 'LYB', 'MTB',
    'MPC', 'MRSH', 'MLM', 'MAS', 'MA', 'MKC', 'MCD', 'MCK',
    'MDT', 'MRK', 'MET', 'MTD', 'MGM', 'MAA', 'MRNA', 'MCO',
    'MS', 'MSI', 'MSCI', 'NDAQ', 'NTAP', 'NEM', 'NWSA', 'NWS',
    'NEE', 'NKE', 'NI', 'NDSN', 'NSC', 'NTRS', 'NOC', 'NCLH',
    'NRG', 'NUE', 'NVR', 'OXY', 'OKTA', 'OMC', 'OKE', 'ORCL',
    'OTIS', 'PKG', 'PH', 'PNR', 'PFE', 'PCG', 'PM', 'PSX',
    'PNW', 'PNC', 'PPG', 'PPL', 'PFG', 'PG', 'PGR', 'PLD',
    'PRU', 'PTC', 'PEG', 'PSA', 'PHM', 'Q', 'PWR', 'DGX',
    'RL', 'RJF', 'RDDT', 'O', 'REG', 'RF', 'RSG', 'RMD',
    'RVTY', 'HOOD', 'RKT', 'ROK', 'ROIV', 'ROL', 'RCL', 'RTX',
    'SPGI', 'CRM', 'SNDK', 'SBAC', 'SLB', 'STX', 'SRE', 'NOW',
    'SN', 'SHW', 'SPG', 'SKYD', 'SWKS', 'SJM', 'SW', 'SNA',
    'SOLV', 'SO', 'LUV', 'SWK', 'STT', 'STLD', 'STE', 'SYK',
    'SMCI', 'SYF', 'SYY', 'TROW', 'TTWO', 'TPR', 'TRGP', 'TGT',
    'TEL', 'TDY', 'TER', 'TPL', 'TXT', 'TMO', 'TJX', 'TKO',
    'TSCO', 'TT', 'TDG', 'TRV', 'TRMB', 'TFC', 'TWLO', 'TYL',
    'TSN', 'USB', 'UBER', 'UDR', 'ULTA', 'UNP', 'UAL', 'UPS',
    'URI', 'UNH', 'UHS', 'VLO', 'VEEV', 'VTR', 'VLTO', 'VRSN',
    'VZ', 'VRT', 'VTRS', 'VICI', 'V', 'VST', 'VMRK', 'VMC',
    'VYLR', 'WRB', 'GWW', 'WAB', 'WMT', 'DIS', 'WM', 'WAT',
    'WEC', 'WFC', 'WELL', 'WST', 'WDC', 'WY', 'WSM', 'WMB',
    'WTW', 'WYNN', 'XYL', 'YUM', 'ZBRA', 'ZBH', 'ZTS', 'AA',
    'AAL', 'AAON', 'ACI', 'ACM', 'ADC', 'AEIS', 'AFG', 'AGCO',
    'AGNC', 'AHR', 'AIT', 'ALGM', 'ALK', 'ALLY', 'ALSN', 'ALV',
    'AM', 'AMG', 'AMH', 'AMKR', 'AN', 'ANF', 'APG', 'APPF',
    'AR', 'ARMK', 'ARW', 'ARWR', 'ASB', 'ASH', 'ATI', 'ATR',
    'AVAV', 'AVNT', 'AVT', 'AVTR', 'AXTA', 'AYI', 'BAH', 'BBWI',
    'BC', 'BCO', 'BDC', 'BHF', 'BILL', 'BIO', 'BJ', 'BMRN',
    'BRKR', 'BROS', 'BRX', 'BSY', 'BTSG', 'BURL', 'BWA', 'BWXT',
    'BYD', 'CACI', 'CAR', 'CART', 'CAVA', 'CBSH', 'CBT', 'CCK',
    'CDE', 'CDP', 'CELH', 'CFR', 'CG', 'CGNX', 'CHDN', 'CHE',
    'CHH', 'CHRD', 'CHWY', 'CHYM', 'CLF', 'CLH', 'CMC', 'CNH',
    'CNM', 'CNO', 'CNX', 'COKE', 'COLB', 'COLM', 'CORT', 'CR',
    'CRBG', 'CROX', 'CRS', 'CRUS', 'CSL', 'CTRE', 'CTVA', 'CUBE',
    'CUZ', 'CVLT', 'CW', 'CXT', 'CYTK', 'DAR', 'DBX', 'DCI',
    'DINO', 'DKS', 'DLB', 'DOCN', 'DOCS', 'DOCU', 'DT', 'DTM',
    'DUOL', 'DY', 'EAT', 'EEFT', 'EGP', 'EHC', 'ELAN', 'ELF',
    'ELS', 'ENS', 'ENSG', 'ENTG', 'EPR', 'EQH', 'ESAB', 'ESNT',
    'EVR', 'EWBC', 'EXEL', 'EXLS', 'EXP', 'EXPO', 'FAF', 'FBIN',
    'FCFS', 'FCN', 'FFIN', 'FHI', 'FHN', 'FIVE', 'FLG', 'FLR',
    'FLS', 'FN', 'FNB', 'FND', 'FNF', 'FORM', 'FOUR', 'FR',
    'FTI', 'G', 'GAP', 'GATX', 'GBCI', 'GEF', 'GGG', 'GHC',
    'GKOS', 'GLPI', 'GME', 'GMED', 'GNTX', 'GPK', 'GWRE', 'GXO',
    'H', 'HAE', 'HALO', 'HGV', 'HIMS', 'HL', 'HLI', 'HLNE',
    'HOG', 'HOMB', 'HQY', 'HR', 'HRB', 'HUBS', 'HWC', 'HXL',
    'HZN', 'IBOC', 'IDA', 'IDCC', 'IESC', 'INGR', 'IPGP', 'IRT',
    'ITT', 'JAZZ', 'JEF', 'JHX', 'JLL', 'KBH', 'KD', 'KEX',
    'KNF', 'KNSL', 'KNX', 'KRC', 'KRG', 'KRYS', 'KTOS', 'LAD',
    'LAMR', 'LEA', 'LECO', 'LFUS', 'LIVN', 'LNTH', 'LOPE', 'LPX',
    'LSCC', 'LSTR', 'LTH', 'M', 'MANH', 'MAT', 'MEDP', 'MIDD',
    'MKSI', 'MLI', 'MMS', 'MOG-A', 'MOH', 'MORN', 'MP', 'MSA',
    'MSM', 'MTDR', 'MTG', 'MTN', 'MTSI', 'MTZ', 'MUR', 'MUSA',
    'MZTI', 'NBIX', 'NEU', 'NFG', 'NJR', 'NLY', 'NNN', 'NOV',
    'NOVT', 'NTNX', 'NVST', 'NVT', 'NXST', 'NXT', 'NYT', 'OC',
    'OGE', 'OGS', 'OHI', 'OLED', 'OLLI', 'ONB', 'ONTO', 'OPCH',
    'ORA', 'ORI', 'OSK', 'OVV', 'OZK', 'PAG', 'PATH', 'PAYC',
    'PB', 'PBF', 'PCTY', 'PEGA', 'PEN', 'PFGC', 'PII', 'PINS',
    'PK', 'PLNT', 'PNFP', 'POR', 'POST', 'PPC', 'PR', 'PRI',
    'PSN', 'PVH', 'QLYS', 'R', 'RBA', 'RBC', 'REXR', 'RGA',
    'RGEN', 'RGLD', 'RH', 'RIG', 'RLI', 'RMBS', 'RNR', 'RPM',
    'RRC', 'RRX', 'RS', 'RYAN', 'RYN', 'SAIA', 'SAIC', 'SANM',
    'SARO', 'SBRA', 'SCI', 'SEIC', 'SF', 'SFM', 'SGI', 'SHC',
    'SIGI', 'SIRI', 'SITM', 'SLAB', 'SLGN', 'SLM', 'SMG', 'SMTC',
    'SNX', 'SOLS', 'SON', 'SPXC', 'SR', 'SSB', 'SSD', 'SSNC',
    'ST', 'STAG', 'STRL', 'STWD', 'SUI', 'SWX', 'SYNA', 'TEX',
    'TGTX', 'THC', 'THG', 'THO', 'TKR', 'TLN', 'TNL', 'TOL',
    'TOST', 'TREX', 'TRU', 'TTC', 'TTEK', 'TTMI', 'TXCP', 'TXNM',
    'TXRH', 'UBSI', 'UFPI', 'UGI', 'ULS', 'UMBF', 'UNM', 'USFD',
    'UTHR', 'VC', 'VFC', 'VIAV', 'VICR', 'VLY', 'VMI', 'VNO',
    'VNOM', 'VNT', 'VOYA', 'VVV', 'WAL', 'WCC', 'WEX', 'WFRD',
    'WH', 'WING', 'WLK', 'WMG', 'WMS', 'WPC', 'WSO', 'WTFC',
    'WTRG', 'WTS', 'WWD', 'XPO', 'XRAY', 'YETI', 'ZION',
]

MIN_AVG_DOLLAR_VOLUME = 20_000_000
MIN_DAILY_ROWS = 220  # Enough completed daily history for a stable EMA200 calculation
BREAKOUT_RVOL = 1.5
APPROACHING_PERCENT = 1.5
MAX_DATA_AGE_MINUTES = 15
BAR_MINUTES = 5
FORCE_EXIT_MINUTES_BEFORE_CLOSE = 15

# Structure/retest settings. These are screening thresholds, not guarantees.
RESISTANCE_LOOKBACK_DAYS = 20
RESISTANCE_TOUCH_TOLERANCE = 0.005       # daily high within 0.5% of resistance
MIN_RESISTANCE_TOUCHES = 2
RETEST_TOLERANCE = 0.003                 # retest low may reach 0.3% above/below resistance
HOLD_TOLERANCE = 0.0025                  # two confirmation bars may not undercut by >0.25%
MAX_RETEST_WAIT_BARS = 12                # 60 minutes after breakout
CONFIRMATION_BARS = 2
STOP_BUFFER_ATR = 0.10


def get_500_tickers() -> list[str]:
    """Return the fixed, user-supplied ticker universe (duplicates removed)."""
    return list(PRIORITY_TICKERS)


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
    for start in range(0, len(unique_tickers), 60):
        batch = unique_tickers[start:start + 60]
        try:
            data = yf.download(
                tickers=batch, period=period, interval=interval, group_by="ticker",
                auto_adjust=True, threads=True, progress=False, prepost=False, timeout=35
            )
            if data is not None and not data.empty:
                frames.append(data)
        except Exception as exc:
            LOG.warning("Yahoo batch failed (%s, %s): %s", interval, batch[:3], exc)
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
    return frame.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).sort_index()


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

    # Separate long-term momentum filter for the dashboard's EMA CSV.
    # This does not alter the existing seven-step breakout conditions.
    ema_series = close.ewm(span=20, adjust=False).mean()
    ema20 = float(ema_series.iloc[-1])
    ema20_5d_ago = float(ema_series.iloc[-6])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])
    ema_bullish = bool(ema20 > ema200)

    # Resistance is the highest high in the previous 20 completed sessions.
    # A "touch" is a session high within the defined tolerance of that level.
    resistance_window = high.tail(RESISTANCE_LOOKBACK_DAYS)
    resistance = float(resistance_window.max())
    touch_floor = resistance * (1.0 - RESISTANCE_TOUCH_TOLERANCE)
    resistance_touches = int((resistance_window >= touch_floor).sum())

    avg_dollar_volume = float((close * volume).tail(20).mean())
    # Daily relative volume: latest completed session volume divided by the
    # average volume of the preceding 20 completed sessions (excluding today).
    prior_20d_avg_volume = float(volume.shift(1).rolling(20).mean().iloc[-1])
    daily_volume_rvol = (
        float(volume.iloc[-1] / prior_20d_avg_volume)
        if np.isfinite(prior_20d_avg_volume) and prior_20d_avg_volume > 0
        else np.nan
    )
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    atr14 = float(true_range.rolling(14).mean().iloc[-1])

    rs20 = np.nan
    spy = _completed_daily(spy_daily, today)
    spy_trend_ok = False
    if len(spy) >= 50:
        spy_close = spy["Close"].astype(float)
        spy_ma20 = float(spy_close.rolling(20).mean().iloc[-1])
        spy_ma50 = float(spy_close.rolling(50).mean().iloc[-1])
        spy_last = float(spy_close.iloc[-1])
        spy_trend_ok = bool(spy_last > spy_ma20 and spy_ma20 > spy_ma50)
        if len(spy_close) >= 21:
            stock_return = last_close / float(close.iloc[-21]) - 1
            spy_return = float(spy_close.iloc[-1]) / float(spy_close.iloc[-21]) - 1
            rs20 = (stock_return - spy_return) * 100

    if not np.isfinite([ma20, ma50, ema20, ema200, atr14, resistance, avg_dollar_volume]).all():
        return None

    return {
        "daily_close": last_close,
        "ma20": float(ma20),
        "ma50": float(ma50),
        "ema20": ema20,
        "ema20_5d_ago": ema20_5d_ago,
        "ema50": ema50,
        "ema200": ema200,
        "ema_bullish": ema_bullish,
        "resistance": resistance,
        "resistance_touches": resistance_touches,
        "structure_ok": resistance_touches >= MIN_RESISTANCE_TOUCHES,
        "atr14_daily": atr14,
        "avg_dollar_volume": avg_dollar_volume,
        "daily_volume_rvol": daily_volume_rvol,
        "rs20_vs_spy_pct": float(rs20) if np.isfinite(rs20) else np.nan,
        "trend_ok": bool(last_close > ma20 and ma20 > ma50),
        "spy_trend_ok": spy_trend_ok,
        "market_ok": spy_trend_ok,
    }


def _bar_rvols(session_bars: pd.DataFrame, prior_days: pd.DataFrame) -> pd.Series:
    """Compare each bar with the median volume for the same 5-minute slot on prior sessions."""
    result = pd.Series(np.nan, index=session_bars.index, dtype=float)
    if prior_days.empty:
        return result
    prior = prior_days.copy()
    prior["slot"] = prior.index.strftime("%H:%M")
    prior["session_date"] = [d.isoformat() for d in prior.index.date]
    by_slot = {}
    for slot, group in prior.groupby("slot"):
        per_day = group.groupby("session_date")["Volume"].sum()
        if len(per_day):
            by_slot[slot] = float(per_day.median())
    for timestamp, row in session_bars.iterrows():
        median_volume = by_slot.get(timestamp.strftime("%H:%M"), np.nan)
        if np.isfinite(median_volume) and median_volume > 0:
            result.loc[timestamp] = float(row["Volume"]) / median_volume
    return result


def _intraday_metrics(intraday: pd.DataFrame, now: datetime, resistance: float) -> dict | None:
    """Analyze completed 5-minute bars from today, or the latest prior session as historical."""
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
    available_dates = sorted({d for d in bars.index.date if d <= today})
    if not available_dates:
        return None

    session_date = today if today in available_dates else available_dates[-1]
    session_bars = bars.loc[[d == session_date for d in bars.index.date]].copy()
    if session_bars.empty:
        return None

    prior_days = bars.loc[[d < session_date for d in bars.index.date]].copy()
    rvols = _bar_rvols(session_bars, prior_days)

    latest = session_bars.iloc[-1]
    latest_start = session_bars.index[-1]
    latest_end = latest_start + pd.Timedelta(minutes=BAR_MINUTES)
    age_minutes = max(0.0, (now_ts - latest_end).total_seconds() / 60.0)

    close = session_bars["Close"].astype(float)
    crossed = ((close.shift(1) <= resistance) & (close > resistance)).fillna(False)
    breakout_positions = np.flatnonzero(crossed.to_numpy())

    prev_close = close.shift(1)
    tr = pd.concat([
        session_bars["High"] - session_bars["Low"],
        (session_bars["High"] - prev_close).abs(),
        (session_bars["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr5 = float(tr.tail(14).mean()) if len(tr) >= 2 else float(latest["High"] - latest["Low"])
    if not np.isfinite(atr5) or atr5 <= 0:
        atr5 = max(float(latest["Close"]) * 0.002, 0.01)

    # Evaluate the most recent valid breakout sequence. It must pass:
    # breakout close + volume, later retest/rebound, then two holding bars.
    stage = "No qualifying breakout"
    breakout_idx = retest_idx = None
    breakout_low = retest_low = np.nan
    breakout_rvol = np.nan
    confirmed = False
    failed_sequence = False

    for b in breakout_positions[::-1]:
        breakout_bar = session_bars.iloc[b]
        b_rvol = float(rvols.iloc[b]) if np.isfinite(rvols.iloc[b]) else np.nan
        volume_pass = np.isfinite(b_rvol) and b_rvol >= BREAKOUT_RVOL
        if not volume_pass:
            continue

        stage = "Breakout detected — waiting for retest"
        breakout_idx = b
        breakout_low = float(breakout_bar["Low"])
        breakout_rvol = b_rvol

        search_end = min(len(session_bars), b + 1 + MAX_RETEST_WAIT_BARS)
        for r in range(b + 1, search_end):
            retest_bar = session_bars.iloc[r]
            retest_close = float(retest_bar["Close"])
            retest_bar_low = float(retest_bar["Low"])
            touched_level = retest_bar_low <= resistance * (1.0 + RETEST_TOLERANCE)
            held_level = retest_close > resistance
            previous_bar_close = float(session_bars.iloc[r - 1]["Close"])
            rebounded = retest_close > previous_bar_close
            if touched_level and held_level and rebounded:
                retest_idx = r
                retest_low = retest_bar_low
                stage = "Retest detected — waiting for 2-bar confirmation"
                # Two completed bars after the retest must hold the level.
                confirm_end = r + CONFIRMATION_BARS
                if len(session_bars) > confirm_end:
                    confirm_bars = session_bars.iloc[r + 1:confirm_end + 1]
                    holds = (
                        len(confirm_bars) == CONFIRMATION_BARS
                        and bool((confirm_bars["Low"] >= resistance * (1.0 - HOLD_TOLERANCE)).all())
                        and bool((confirm_bars["Close"] > resistance).all())
                    )
                    if holds:
                        stage = "Confirmed retest entry"
                        confirmed = True
                    else:
                        stage = "Retest failed — no entry"
                        failed_sequence = True
                break

        # Prefer the newest qualifying breakout sequence.
        break

    last_price = float(latest["Close"])
    distance_pct = (resistance - last_price) / resistance * 100.0
    latest_rvol = float(rvols.iloc[-1]) if len(rvols) and np.isfinite(rvols.iloc[-1]) else np.nan

    return {
        "last_price": last_price,
        "bar_time": latest_end.to_pydatetime(),
        "session_date": session_date,
        "is_today_session": session_date == today,
        "data_age_min": age_minutes,
        "rvol_5m_same_slot": latest_rvol,
        "breakout_rvol": breakout_rvol,
        "breakout_crossed_session": bool(len(breakout_positions)),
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
        score += float(np.clip(10 + rs * 1.5, 0, 20))
    score += float(np.clip((daily["avg_dollar_volume"] / 100_000_000) * 10, 0, 15))
    if np.isfinite(intraday["breakout_rvol"]):
        score += float(np.clip(intraday["breakout_rvol"] * 5, 0, 20))
    if intraday["confirmed_retest"]:
        score += 10.0
    return round(min(score, 100), 1)


def _ema_bullish_score(daily: dict) -> tuple[float, str, dict]:
    """Rank bullish EMA-aligned stocks using completed daily data only."""
    close = daily["daily_close"]
    ema20 = daily["ema20"]
    ema50 = daily["ema50"]
    ema200 = daily["ema200"]
    rs = daily["rs20_vs_spy_pct"]

    # Weighted score: EMA alignment 30, price/EMA20 20, EMA20/EMA50 15,
    # EMA20 slope 15, and 20-day relative strength versus SPY 20.
    alignment_points = 30.0 if ema20 > ema200 else 0.0
    price_points = 20.0 if close > ema20 else 0.0
    ema_stack_points = 15.0 if ema20 > ema50 else 0.0
    slope_pct = (ema20 / daily["ema20_5d_ago"] - 1.0) * 100.0 if daily["ema20_5d_ago"] else 0.0
    slope_points = float(np.clip(7.5 + slope_pct * 5.0, 0.0, 15.0))
    rs_points = float(np.clip(10.0 + rs * 1.0, 0.0, 20.0)) if np.isfinite(rs) else 10.0

    score = round(alignment_points + price_points + ema_stack_points + slope_points + rs_points, 1)

    # Volume confirmation: 1.5x average = 15 points; 2.0x or more = 25 points.
    # Combined score keeps EMA trend at 75% and volume confirmation at 25%.
    volume_rvol = daily.get("daily_volume_rvol", np.nan)
    if np.isfinite(volume_rvol) and volume_rvol >= 2.0:
        volume_points = 25.0
        volume_signal = "Strong volume (≥2.0x)"
    elif np.isfinite(volume_rvol) and volume_rvol >= 1.5:
        volume_points = 15.0
        volume_signal = "High volume (≥1.5x)"
    elif np.isfinite(volume_rvol):
        volume_points = 0.0
        volume_signal = "Normal/low volume (<1.5x)"
    else:
        volume_points = 0.0
        volume_signal = "Volume unavailable"

    combined_score = round(score * 0.75 + volume_points, 1)
    if combined_score >= 75:
        label = "Bullish"
    elif combined_score >= 60:
        label = "Bullish watch"
    elif combined_score >= 40:
        label = "Mixed"
    else:
        label = "Weak bullish alignment"

    details = {
        "EMA20 > EMA200 points": alignment_points,
        "Price > EMA20 points": price_points,
        "EMA20 > EMA50 points": ema_stack_points,
        "EMA20 slope points": round(slope_points, 1),
        "RS vs SPY points": round(rs_points, 1),
        "EMA20 slope 5d (%)": round(slope_pct, 2),
        "EMA20 above EMA200 (%)": round((ema20 / ema200 - 1.0) * 100.0, 2),
        "Daily Volume RVOL": round(float(volume_rvol), 2) if np.isfinite(volume_rvol) else np.nan,
        "Volume ≥1.5x": bool(np.isfinite(volume_rvol) and volume_rvol >= 1.5),
        "Volume ≥2.0x": bool(np.isfinite(volume_rvol) and volume_rvol >= 2.0),
        "Volume Confirmation": volume_signal,
        "Volume Confirmation Points": volume_points,
        "Combined Bullish Score": combined_score,
    }
    return score, label, details


def scan_universe() -> tuple[pd.DataFrame, dict]:
    """Scan the supplied universe; fetch intraday bars only for daily-qualified stocks."""
    now = datetime.now(NY)
    session = get_market_session(now)
    symbols = get_500_tickers()
    download_symbols = symbols + (["SPY"] if "SPY" not in symbols else [])

    # Stage 1: daily data is much smaller than 5-minute data. Filter first.
    daily_raw = _download_batch(download_symbols, period="1y", interval="1d")
    spy_daily = _extract_ticker_frame(daily_raw, "SPY")
    spy_metrics = _daily_metrics(spy_daily, spy_daily, now.date()) if not spy_daily.empty else None
    market_ok = bool(spy_metrics and spy_metrics["trend_ok"])

    daily_metrics_by_ticker = {}
    errors = []
    for ticker in symbols:
        daily = _extract_ticker_frame(daily_raw, ticker)
        if daily.empty:
            errors.append(ticker)
            continue
        dm = _daily_metrics(daily, spy_daily, now.date())
        if dm is None or dm["avg_dollar_volume"] < MIN_AVG_DOLLAR_VOLUME:
            continue
        dm["market_ok"] = market_ok
        daily_metrics_by_ticker[ticker] = dm

    # Stage 2: request expensive 5-minute bars only for liquid, data-qualified names.
    intraday_symbols = list(daily_metrics_by_ticker)
    intraday_raw = _download_batch(intraday_symbols, period="10d", interval="5m")

    rows = []
    historical_rows = 0
    current_rows = 0
    for ticker in intraday_symbols:
        intraday = _extract_ticker_frame(intraday_raw, ticker)
        if intraday.empty:
            errors.append(ticker)
            continue
        dm = daily_metrics_by_ticker[ticker]
        im = _intraday_metrics(intraday, now, dm["resistance"])
        if im is None:
            continue

        distance_pct = (dm["resistance"] - im["last_price"]) / dm["resistance"] * 100.0
        is_current_session = bool(session["is_open"] and im["is_today_session"])
        fresh = im["data_age_min"] <= MAX_DATA_AGE_MINUTES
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

        entry = stop = target = np.nan
        if classification == "Confirmed retest entry":
            entry = im["last_price"]
            structure_low = min(im["breakout_low"], im["retest_low"])
            stop = structure_low - STOP_BUFFER_ATR * im["intraday_atr5"]
            risk = entry - stop
            if risk > 0:
                target = entry + 2.0 * risk
            else:
                entry = stop = target = np.nan

        rows.append({
            "Ticker": ticker,
            "Company": ticker,
            "Price": round(im["last_price"], 2),
            "5m RVOL (latest)": round(im["rvol_5m_same_slot"], 2)
                if np.isfinite(im["rvol_5m_same_slot"]) else np.nan,
            "Breakout RVOL": round(im["breakout_rvol"], 2)
                if np.isfinite(im["breakout_rvol"]) else np.nan,
            "Distance to Resistance (%)": round(distance_pct, 2),
            "Resistance": round(dm["resistance"], 2),
            "Resistance Tests": dm["resistance_touches"],
            "Structure": "Pass" if structure_ok else "Fail",
            "Daily Trend": "Bullish" if dm["trend_ok"] else "Not bullish",
            "EMA20": round(dm["ema20"], 2),
            "EMA200": round(dm["ema200"], 2),
            "EMA20 > EMA200": dm["ema_bullish"],
            "SPY Trend": "Supportive" if dm["market_ok"] else "Not supportive",
            "RS vs SPY (20d %)": round(dm["rs20_vs_spy_pct"], 2)
                if np.isfinite(dm["rs20_vs_spy_pct"]) else np.nan,
            "Avg Dollar Volume ($M)": round(dm["avg_dollar_volume"] / 1_000_000, 1),
            "Score": _score(dm, im),
            "Setup Stage": im["stage"],
            "Classification": classification,
            "Entry": round(entry, 2) if np.isfinite(entry) else np.nan,
            "Stop Loss": round(stop, 2) if np.isfinite(stop) else np.nan,
            "2R Target": round(target, 2) if np.isfinite(target) else np.nan,
            "Signal Session (ET)": im["session_date"].isoformat(),
            "Last Completed 5m Bar (ET)": im["bar_time"].strftime("%Y-%m-%d %H:%M"),
            "Data Age (min)": round(im["data_age_min"], 1),
            "Data Type": "Current session" if is_current_session else "Historical only",
            "Exit By (ET)": session["force_exit"].strftime("%H:%M")
                if is_current_session and session["force_exit"] else "—",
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
        result["_order"] = result["Classification"].map(order).fillna(99)
        result = result.sort_values(["_order", "Score"], ascending=True).drop(columns="_order").reset_index(drop=True)

    # EMA list is based on every stock that passed daily data/liquidity checks,
    # even if it had no usable 5-minute bars for the breakout scan.
    ema_rows = []
    for ticker, metrics in daily_metrics_by_ticker.items():
        if not metrics["ema_bullish"]:
            continue
        ema_score, ema_label, score_details = _ema_bullish_score(metrics)
        ema_rows.append({
            "Ticker": ticker,
            "Price (daily close)": round(metrics["daily_close"], 2),
            "EMA20": round(metrics["ema20"], 2),
            "EMA50": round(metrics["ema50"], 2),
            "EMA200": round(metrics["ema200"], 2),
            "EMA20 > EMA200": True,
            "EMA20 above EMA200 (%)": score_details["EMA20 above EMA200 (%)"],
            "Price > EMA20": metrics["daily_close"] > metrics["ema20"],
            "EMA20 > EMA50": metrics["ema20"] > metrics["ema50"],
            "EMA20 slope 5d (%)": score_details["EMA20 slope 5d (%)"],
            "RS vs SPY (20d %)": round(metrics["rs20_vs_spy_pct"], 2)
                if np.isfinite(metrics["rs20_vs_spy_pct"]) else np.nan,
            "EMA Bullish Score": ema_score,
            "EMA Signal": ema_label,
            **score_details,
        })
    ema_rows.sort(key=lambda row: row["Combined Bullish Score"], reverse=True)
    ema_tickers = [row["Ticker"] for row in ema_rows]
    breakout_labels = {
        "Confirmed retest entry", "Retest awaiting 2-bar confirmation", "Breakout awaiting retest"
    }
    breakout_ema_tickers = []
    if not result.empty:
        breakout_ema_tickers = result.loc[
            result["Classification"].isin(breakout_labels) & result["EMA20 > EMA200"], "Ticker"
        ].astype(str).tolist()

    if session["is_open"]:
        message = "Market is open. Current-session setups are separated from historical results."
    elif session["is_session"]:
        message = "Today's regular session has ended. Latest available setups are historical only."
    else:
        message = "Market is closed today (weekend or holiday). Latest available setups are historical only."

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
        "universe_description": "Fixed user-supplied ticker universe; duplicate symbols removed",
        "daily_qualified_count": len(intraday_symbols),
        "intraday_download_count": len(intraday_symbols),
        "symbols_with_download_errors": list(dict.fromkeys(errors)),
        "rows_returned": len(result),
        "current_session_rows": current_rows,
        "historical_rows": historical_rows,
        "market_supportive": market_ok,
        "ema20_gt_ema200_tickers": ema_tickers,
        "ema20_gt_ema200_count": len(ema_tickers),
        "ema20_gt_ema200_line": "EMA20 > EMA200: " + ", ".join(ema_tickers),
        "ema_bullish_rows": ema_rows,
        "breakout_and_ema20_gt_ema200_tickers": breakout_ema_tickers,
        "breakout_and_ema20_gt_ema200_count": len(breakout_ema_tickers),
        "data_source": "Yahoo Finance via yfinance (not guaranteed real-time)",
    }
    return result, status

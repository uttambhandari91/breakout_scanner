# Early Breakout Detection System

A Streamlit research dashboard that screens US large-cap stocks for **potential early breakout setups** 1–5 trading days ahead. It uses public Yahoo Finance data through `yfinance`; it does not place trades and does not claim that a high score predicts a breakout.

## Included

- `app.py` — Streamlit dashboard, filters, sorting, CSV export, refresh, and ticker event study.
- `scanner.py` — universe retrieval, daily indicators, transparent score, optional 5-minute confirmation, and historical event-study functions.
- `requirements.txt` — Python dependencies.
- `.github/workflows/daily_scan.yml` — optional scheduled smoke check. GitHub Actions does not keep a Streamlit app running; Streamlit Community Cloud hosts the site.

## Data and important limitations

- Universe: current S&P 500 and Nasdaq-100 constituents, deduplicated. ETFs are not constituents of these lists. Market-cap filter defaults to $5B.
- Constituents are scraped from Wikipedia tables. If Wikipedia changes its table structure or blocks requests, universe loading may fail.
- Prices, volumes, market caps, and intraday bars come from Yahoo Finance via an unofficial library. Availability, delay, completeness, and rate limits are outside this project's control. **Do not treat this as real-time execution data.**
- Daily bars may be incomplete during market hours. For clean daily signals, run after the regular session closes. Intraday 5-minute data is optional and can be delayed or unavailable.
- Estimated buying pressure is a close-location-value (CLV) weighted by volume. It is not order-book imbalance, buyer-initiated trade flow, institutional accumulation, or proof of institutional activity.
- The score is a transparent heuristic, not a probability or buy signal. A score of 80 does not mean an 80% chance of a breakout.
- The included backtest is a single-symbol event study. Signal features use only data available at the signal-date close; outcomes inspect only subsequent bars. It reports whether the future high reaches the target within the chosen horizon, plus forward max/min returns. It does not model commissions, slippage, fills, overlapping positions, portfolio constraints, delisted securities, or dividends beyond Yahoo's adjusted history.
- **Survivorship bias:** the live scanner uses today's index constituents. Running historical tests on today's tickers is not a survivorship-bias-free universe test. For a proper universe-level historical backtest, supply point-in-time constituent membership (including delisted names and effective dates) from a licensed/reliable historical source. No free, complete point-in-time S&P 500 + Nasdaq-100 constituent history is bundled here.
- The single-ticker event study does not use a current universe filter, but the chosen ticker itself can still create selection bias. Test many tickers and regimes before drawing conclusions.

## Local installation

Python 3.10+ recommended.

```bash
git clone https://github.com/YOUR_USERNAME/early-breakout-scanner.git
cd early-breakout-scanner
python -m venv .venv
```

Activate the environment:

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install and run:
```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Publish with GitHub + Streamlit Community Cloud

1. Create a GitHub account if needed.
2. Create a **new public GitHub repository** named `early-breakout-scanner` (or your preferred name).
3. Upload the project files and folders from this ZIP. Ensure `app.py`, `scanner.py`, `requirements.txt`, and `README.md` are in the repository root. Include `.github/workflows/daily_scan.yml`.
4. In Streamlit Community Cloud, sign in with GitHub and authorize access to the repository.
5. Choose **Create app** → repository `YOUR_USERNAME/early-breakout-scanner` → branch `main` → main file path `app.py`.
6. Choose **Deploy**. Streamlit installs `requirements.txt` and builds the app.
7. Open the generated `*.streamlit.app` URL. To update the website, push commits to the selected GitHub branch; Streamlit Cloud redeploys.
8. If deployment fails, open **Manage app → Logs**. Check Python version/dependency errors and confirm the four root files are in the expected location.

No API key is required for the Yahoo Finance path used here. Public/free data is not guaranteed to remain available.

## GitHub upload from your computer

Extract the ZIP, open a terminal in the extracted folder, then:

```bash
git init
git add .
git commit -m "Initial early breakout scanner"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/early-breakout-scanner.git
git push -u origin main
```

If Git is unfamiliar, GitHub's web interface also supports **Add file → Upload files**. Drag the extracted project files into the repository page. For `.github/workflows/daily_scan.yml`, preserve the folder structure.

## GitHub Actions

The included workflow runs a lightweight syntax/import check on a schedule and when code is pushed. It does **not** run the full market scan, keep the dashboard alive, or guarantee a daily scan. Streamlit Community Cloud hosts the app; click the refresh button in the dashboard when you want a new scan. Avoid automated full-universe scans on GitHub Actions because free data endpoints may throttle repeated requests.

## Reading the dashboard

- **RVOL:** latest daily volume divided by the average of the preceding 20 daily sessions (latest bar is excluded from the baseline).
- **3D/5D Volume Growth:** recent average volume divided by the preceding baseline window.
- **Dollar-volume expansion:** recent average close × volume divided by the preceding 20-session baseline.
- **Buying Pressure:** volume-weighted CLV over five sessions, ranging approximately -1 to +1.
- **Relative strength:** stock's 20-session return minus SPY/QQQ 20-session return.
- **Distance to resistance:** percentage distance from the larger of the 20-session high and previous session high.
- **ATR contraction:** change in ATR as a fraction of price compared with roughly 20 sessions earlier.
- **Intraday confirmation:** optional cumulative 5-minute volume versus comparable elapsed-session cumulative volume from recent sessions, plus proximity/crossing of prior-day high. “Confirmed intraday push” is not a confirmed daily breakout.

## Backtest interpretation

The app's event study defines a hit as the future high reaching +5% (or the user-selected target) at any point within the next 1–10 trading sessions. This does not prove that a trader could have entered/exited at those prices. The event study's score is a simplified single-ticker variant; do not compare its numeric score directly with the live multi-factor score. A robust research-grade backtest should use point-in-time constituents, delisted securities, realistic execution assumptions, walk-forward parameter selection, and out-of-sample periods.

## Disclaimer

For research and education only. Not investment advice. No scanner can reliably identify all breakouts in advance. Verify data, news, liquidity, earnings dates, and risk independently. Past performance is not indicative of future results.

# NSE Signal Desk

Scans 200+ NSE stocks (Nifty 50 / 100 / 200 / 500, Midcap 150 or Smallcap 250). It combines **technical analysis**, **fundamentals** and **live market news**, then tells you:

- **When to buy:** STRONG BUY or BUY, with an entry zone, a stop-loss, two targets and a position size
- **When to exit:** SELL signals across the market, plus exit alerts for the stocks you hold

> Educational screening tool, not investment advice. Rule-based signals are often wrong. Always do your own research.

## Run it on your PC (Windows / Mac / Linux)

1. Install Python 3.10+ from python.org. On Windows, tick "Add Python to PATH".
2. Unzip this folder.
3. **Windows:** double-click `run_windows.bat`
   **Mac/Linux:** open a terminal in the folder and run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. The app opens in your browser at http://localhost:8501. The first scan takes about 1–2 minutes because it downloads fundamentals for every stock. Those are cached for 24 hours, and prices refresh every 15 minutes.

**Open it on your phone (same Wi-Fi):** Streamlit prints a "Network URL" such as `http://192.168.1.5:8501`. Open that address on your phone.

## Put it online free (to use from anywhere on your phone)

1. Create a free GitHub account and upload these files to a new repository.
2. Go to share.streamlit.io, sign in with GitHub, click **New app**, pick the repo, and set `app.py` as the main file.
3. You get a link like `https://your-app.streamlit.app`. Add it to your phone's home screen.

Yahoo Finance sometimes rate-limits cloud servers. If the cloud version fails to load prices, run it on your PC instead, or press **Refresh** later.

## What's inside

| Tab | What it does |
|---|---|
| Signals | Top buy ideas as cards (entry, stop, targets, qty), the weakest stocks to avoid, and a full filterable screener with CSV download |
| Stock analysis | Candlestick chart with 20-EMA, 50/200-DMA, Supertrend, RSI and MACD. Shows the stop and targets on the chart, explains every score point, and lists the latest stock news |
| News | Market headlines from ET, Moneycontrol, Mint, Business Standard and NDTV Profit, with a sentiment score and the stocks each one mentions |
| My portfolio | Enter or upload your holdings and get **EXIT / BOOK PARTIAL PROFIT / REVIEW / HOLD**, a trailing stop and the reason for each |
| How it works | The full scoring method |

The sidebar holds the universe, the score weights, your capital, risk % per trade, max loss % and profit target %. Turn on **Demo mode** to try the app offline with sample data.

## Command-line scan (optional)

```
python engine.py --index "Nifty 200" --out signals.csv
```
This prints the top 15 ideas and saves every stock's signal to a CSV. You can schedule it with Windows Task Scheduler or cron, for example at 9:30 am.

## Data sources
- Index lists: NSE (niftyindices.com). If NSE is unreachable, the app uses a built-in list.
- Prices and fundamentals: Yahoo Finance via `yfinance` (free, about 15 min delayed)
- News: public RSS feeds plus Google News search

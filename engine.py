"""
Stock Signal Engine - NSE (India)
---------------------------------
Pulls prices, fundamentals and news for 200+ NSE stocks, computes technical
indicators, scores each stock (technical + fundamental + news sentiment) and
produces BUY / EXIT ideas with entry zone, stop-loss and targets.

Educational tool only. Not investment advice.
"""
from __future__ import annotations

import io
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
IST = timezone(timedelta(hours=5, minutes=30))

# ---------------------------------------------------------------------------
# 1. UNIVERSE
# ---------------------------------------------------------------------------
INDEX_CSV = {
    "Nifty 50": "ind_nifty50list.csv",
    "Nifty 100": "ind_nifty100list.csv",
    "Nifty 200": "ind_nifty200list.csv",
    "Nifty 500": "ind_nifty500list.csv",
    "Nifty Midcap 150": "ind_niftymidcap150list.csv",
    "Nifty Smallcap 250": "ind_niftysmallcap250list.csv",
}
INDEX_HOSTS = [
    "https://archives.nseindia.com/content/indices/",
    "https://www.niftyindices.com/IndexConstituent/",
]

# Fallback list (used only if the official NSE list cannot be downloaded).
# Index membership changes every 6 months, so the live list is preferred.
FALLBACK_SYMBOLS = """
ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV
BEL BHARTIARTL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK
HDFCLIFE HINDALCO HINDUNILVR ICICIBANK INDIGO INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT
M&M MARUTI MAXHEALTH NESTLEIND NTPC ONGC POWERGRID RELIANCE SBILIFE SBIN SHRIRAMFIN
SUNPHARMA TATACONSUM TMPV TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO WIPRO
ABB ADANIGREEN ADANIPOWER ADANIENSOL AMBUJACEM BAJAJHLDNG BANKBARODA BPCL BRITANNIA
BOSCHLTD CANBK CGPOWER CHOLAFIN DABUR DIVISLAB DLF DMART GAIL GODREJCP HAL HAVELLS
HINDZINC HYUNDAI ICICIGI ICICIPRULI INDHOTEL IOC IRFC JINDALSTEL LICI LODHA LTIM
NAUKRI PIDILITIND PFC PNB RECLTD SIEMENS SHREECEM SOLARINDS TATAPOWER TORNTPHARM
TVSMOTOR UNITDSPR VBL VEDL ZYDUSLIFE MOTHERSON SWIGGY BAJAJHFL ABCAPITAL ALKEM
APLAPOLLO ASHOKLEY ASTRAL AUBANK AUROPHARMA BANKINDIA BDL BHARATFORG BHEL BIOCON BSE
CDSL COFORGE COLPAL CONCOR CUMMINSIND DIXON ESCORTS EXIDEIND FEDERALBNK GLENMARK
GMRAIRPORT GODREJPROP HDFCAMC HINDPETRO HUDCO IDEA IDFCFIRSTB INDIANB INDUSTOWER
INDUSINDBK IRCTC IREDA JSWENERGY JUBLFOOD KALYANKJIL KEI KPITTECH LUPIN LTF MANKIND
MARICO MAZDOCK MFSL MPHASIS MRF MUTHOOTFIN NATIONALUM NHPC NMDC NYKAA OBEROIRLTY OFSS
OIL PAGEIND PATANJALI PAYTM PERSISTENT PETRONET PHOENIXLTD PIIND POLICYBZR POLYCAB
PREMIERENE PRESTIGE RVNL SAIL SBICARD SJVN SONACOMS SRF SUPREMEIND SUZLON TATACOMM
TATAELXSI TATATECH TIINDIA TORNTPOWER UNIONBANK UPL VOLTAS WAAREEENER YESBANK ACC
APOLLOTYRE BALKRISIND BERGEPAINT BHARTIHEXA COCHINSHIP DALBHARAT GUJGASLTD IGL
LICHSGFIN M&MFIN MOTILALOFS NAM-INDIA POONAWALLA ATGL LAURUSLABS 360ONE ANGELONE
BLUESTARCO COROMANDEL FORTIS HEROMOTOCO ITCHOTELS JSWINFRA KAYNES MCX NTPCGREEN RADICO
SCHAEFFLER TATAINVEST UNOMINDA ABBOTINDIA HINDCOPPER JKCEMENT NBCC TMCV
""".split()

# Short names people use in headlines -> NSE symbol
NEWS_ALIASES = {
    "RIL": "RELIANCE", "Reliance": "RELIANCE", "SBI": "SBIN", "State Bank": "SBIN",
    "L&T": "LT", "Larsen": "LT", "M&M": "M&M", "Mahindra & Mahindra": "M&M",
    "Infosys": "INFY", "TCS": "TCS", "HUL": "HINDUNILVR", "Hindustan Unilever": "HINDUNILVR",
    "Airtel": "BHARTIARTL", "Zomato": "ETERNAL", "Eternal": "ETERNAL", "Maruti": "MARUTI",
    "HDFC Bank": "HDFCBANK", "ICICI Bank": "ICICIBANK", "Axis Bank": "AXISBANK",
    "Kotak": "KOTAKBANK", "Bajaj Finance": "BAJFINANCE", "Wipro": "WIPRO",
    "HCLTech": "HCLTECH", "HCL Tech": "HCLTECH", "Tech Mahindra": "TECHM",
    "Sun Pharma": "SUNPHARMA", "Dr Reddy": "DRREDDY", "Tata Steel": "TATASTEEL",
    "Tata Motors": "TMPV", "Tata Power": "TATAPOWER", "Adani Enterprises": "ADANIENT",
    "Adani Ports": "ADANIPORTS", "Asian Paints": "ASIANPAINT", "Titan": "TITAN",
    "Coal India": "COALINDIA", "ONGC": "ONGC", "NTPC": "NTPC", "Power Grid": "POWERGRID",
    "IndiGo": "INDIGO", "InterGlobe": "INDIGO", "Paytm": "PAYTM", "Nykaa": "NYKAA",
    "Swiggy": "SWIGGY", "Jio Financial": "JIOFIN", "HAL": "HAL", "BEL": "BEL",
    "Vodafone Idea": "IDEA", "Vedanta": "VEDL", "Hindalco": "HINDALCO", "JSW Steel": "JSWSTEEL",
    "UltraTech": "ULTRACEMCO", "Nestle": "NESTLEIND", "ITC": "ITC", "Trent": "TRENT",
    "Cipla": "CIPLA", "Eicher": "EICHERMOT", "Hero MotoCorp": "HEROMOTOCO",
    "Bajaj Auto": "BAJAJ-AUTO", "IRCTC": "IRCTC", "IRFC": "IRFC", "RVNL": "RVNL",
    "Suzlon": "SUZLON", "Yes Bank": "YESBANK", "LIC": "LICI", "DMart": "DMART",
    "Avenue Supermarts": "DMART", "Dixon": "DIXON", "Polycab": "POLYCAB",
}

_NAME_DROP = re.compile(r"\b(limited|ltd\.?|corporation|corp\.?|company|co\.|\(india\)|india)\b", re.I)


def _http_get(url: str, timeout: int = 15) -> bytes | None:
    if requests is None:
        return None
    try:
        r = requests.get(url, headers=UA, timeout=timeout)
        if r.status_code == 200 and r.content:
            return r.content
    except Exception:
        pass
    return None


def load_universe(index_name: str = "Nifty 200") -> tuple[pd.DataFrame, str]:
    """Return (DataFrame[symbol, name, sector], source_note)."""
    fname = INDEX_CSV.get(index_name, INDEX_CSV["Nifty 200"])
    for host in INDEX_HOSTS:
        raw = _http_get(host + fname)
        if not raw:
            continue
        try:
            df = pd.read_csv(io.BytesIO(raw))
            df.columns = [c.strip() for c in df.columns]
            out = pd.DataFrame({
                "symbol": df["Symbol"].astype(str).str.strip(),
                "name": df["Company Name"].astype(str).str.strip(),
                "sector": df["Industry"].astype(str).str.strip(),
            })
            if len(out) > 10:
                return out, f"Official {index_name} list from NSE ({len(out)} stocks)"
        except Exception:
            continue
    syms = list(dict.fromkeys(FALLBACK_SYMBOLS))
    if index_name == "Nifty 50":
        syms = syms[:50]
    elif index_name == "Nifty 100":
        syms = syms[:100]
    out = pd.DataFrame({"symbol": syms, "name": syms, "sector": "Unknown"})
    return out, f"Built-in fallback list ({len(out)} stocks) - NSE list unreachable"


# ---------------------------------------------------------------------------
# 1b. OTHER MARKETS: foreign stocks, crypto, ETFs, memecoins
# ---------------------------------------------------------------------------
MARKETS = {
    "india": {"label": "🇮🇳 Indian stocks", "suffix": ".NS", "bench": "^NSEI", "bench_name": "Nifty 50",
              "vix": "^INDIAVIX", "vix_name": "India VIX", "usd": False, "fund": True, "kind": "stock",
              "fractional": False, "small": False, "hours": ("Asia/Kolkata", (9, 15), (15, 30)), "news": "india"},
    "foreign": {"label": "🌎 Foreign stocks", "suffix": "", "bench": "^GSPC", "bench_name": "S&P 500",
                "vix": "^VIX", "vix_name": "VIX", "usd": True, "fund": True, "kind": "stock",
                "fractional": False, "small": False, "hours": ("America/New_York", (9, 30), (16, 0)), "news": "us"},
    "etf": {"label": "📦 ETFs", "suffix": ".NS", "bench": "^NSEI", "bench_name": "Nifty 50",
            "vix": "^INDIAVIX", "vix_name": "India VIX", "usd": False, "fund": False, "kind": "etf",
            "fractional": False, "small": False, "hours": ("Asia/Kolkata", (9, 15), (15, 30)), "news": "india"},
    "crypto": {"label": "🪙 Crypto", "suffix": "", "bench": "BTC-USD", "bench_name": "Bitcoin",
               "vix": None, "vix_name": None, "usd": True, "fund": False, "kind": "crypto",
               "fractional": True, "small": False, "hours": None, "news": "crypto"},
    "meme": {"label": "🐸 Memecoins", "suffix": "", "bench": "BTC-USD", "bench_name": "Bitcoin",
             "vix": None, "vix_name": None, "usd": True, "fund": False, "kind": "crypto",
             "fractional": False, "small": True, "hours": None, "news": "crypto"},
}

# Large US companies (Yahoo tickers). Sector is filled in from Yahoo's company data.
US_STOCKS = [
    ("AAPL", "Apple"), ("MSFT", "Microsoft"), ("NVDA", "Nvidia"), ("AMZN", "Amazon"), ("GOOGL", "Alphabet"),
    ("META", "Meta Platforms"), ("BRK-B", "Berkshire Hathaway"), ("AVGO", "Broadcom"), ("TSLA", "Tesla"),
    ("LLY", "Eli Lilly"), ("JPM", "JPMorgan Chase"), ("V", "Visa"), ("UNH", "UnitedHealth"), ("XOM", "Exxon Mobil"),
    ("MA", "Mastercard"), ("JNJ", "Johnson & Johnson"), ("PG", "Procter & Gamble"), ("HD", "Home Depot"),
    ("COST", "Costco"), ("ABBV", "AbbVie"), ("MRK", "Merck"), ("CVX", "Chevron"), ("WMT", "Walmart"),
    ("NFLX", "Netflix"), ("KO", "Coca-Cola"), ("PEP", "PepsiCo"), ("BAC", "Bank of America"), ("ADBE", "Adobe"),
    ("CRM", "Salesforce"), ("AMD", "Advanced Micro Devices"), ("TMO", "Thermo Fisher"), ("ORCL", "Oracle"),
    ("MCD", "McDonald's"), ("CSCO", "Cisco"), ("ACN", "Accenture"), ("ABT", "Abbott"), ("LIN", "Linde"),
    ("DHR", "Danaher"), ("WFC", "Wells Fargo"), ("TXN", "Texas Instruments"), ("DIS", "Walt Disney"),
    ("INTU", "Intuit"), ("PM", "Philip Morris"), ("VZ", "Verizon"), ("CMCSA", "Comcast"), ("AMGN", "Amgen"),
    ("NEE", "NextEra Energy"), ("IBM", "IBM"), ("QCOM", "Qualcomm"), ("CAT", "Caterpillar"), ("GE", "GE Aerospace"),
    ("UNP", "Union Pacific"), ("HON", "Honeywell"), ("SPGI", "S&P Global"), ("LOW", "Lowe's"), ("RTX", "RTX"),
    ("BA", "Boeing"), ("GS", "Goldman Sachs"), ("AMAT", "Applied Materials"), ("ISRG", "Intuitive Surgical"),
    ("NOW", "ServiceNow"), ("BKNG", "Booking Holdings"), ("PLD", "Prologis"), ("SBUX", "Starbucks"),
    ("T", "AT&T"), ("DE", "Deere"), ("MS", "Morgan Stanley"), ("BLK", "BlackRock"), ("LMT", "Lockheed Martin"),
    ("MDT", "Medtronic"), ("ADP", "ADP"), ("SYK", "Stryker"), ("GILD", "Gilead"), ("TJX", "TJX"),
    ("MDLZ", "Mondelez"), ("ADI", "Analog Devices"), ("CVS", "CVS Health"), ("VRTX", "Vertex"), ("C", "Citigroup"),
    ("REGN", "Regeneron"), ("CB", "Chubb"), ("SCHW", "Charles Schwab"), ("PGR", "Progressive"), ("ZTS", "Zoetis"),
    ("CI", "Cigna"), ("MO", "Altria"), ("BX", "Blackstone"), ("SO", "Southern Company"),
    ("PANW", "Palo Alto Networks"), ("LRCX", "Lam Research"), ("MU", "Micron"), ("UBER", "Uber"),
    ("ABNB", "Airbnb"), ("PYPL", "PayPal"), ("SHOP", "Shopify"), ("PLTR", "Palantir"), ("COIN", "Coinbase"),
    ("SNOW", "Snowflake"), ("INTC", "Intel"), ("F", "Ford"), ("GM", "General Motors"), ("NKE", "Nike"),
    ("TGT", "Target"), ("TSM", "TSMC"), ("ASML", "ASML"), ("BABA", "Alibaba"), ("SONY", "Sony"),
    ("TM", "Toyota"), ("NVO", "Novo Nordisk"), ("SAP", "SAP"), ("INFY", "Infosys ADR"), ("HDB", "HDFC Bank ADR"),
    ("IBN", "ICICI Bank ADR"),
]

# ETFs listed on NSE (buyable from Indian brokers). Category goes in the sector column.
INDIA_ETFS = [
    ("NIFTYBEES", "Nippon Nifty 50 BeES", "Large cap"), ("SETFNIF50", "SBI Nifty 50 ETF", "Large cap"),
    ("JUNIORBEES", "Nippon Nifty Next 50 BeES", "Large cap"), ("MIDCAPETF", "Mirae Nifty Midcap 150 ETF", "Mid cap"),
    ("MOM100", "Motilal Midcap 100 ETF", "Mid cap"), ("HDFCSML250", "HDFC Nifty Smallcap 250 ETF", "Small cap"),
    ("BANKBEES", "Nippon Nifty Bank BeES", "Sector"), ("PSUBNKBEES", "Nippon PSU Bank BeES", "Sector"),
    ("ITBEES", "Nippon Nifty IT ETF", "Sector"), ("PHARMABEES", "Nippon Nifty Pharma ETF", "Sector"),
    ("AUTOBEES", "Nippon Nifty Auto ETF", "Sector"), ("INFRABEES", "Nippon Nifty Infra BeES", "Sector"),
    ("CONSUMBEES", "Nippon Nifty India Consumption ETF", "Sector"), ("CPSEETF", "CPSE ETF", "Thematic"),
    ("MOVALUE", "Motilal Nifty 500 Value 50 ETF", "Factor"), ("NV20IETF", "ICICI Nifty 50 Value 20 ETF", "Factor"),
    ("MON100", "Motilal Nasdaq 100 ETF", "International"), ("MAFANG", "Mirae NYSE FANG+ ETF", "International"),
    ("MASPTOP50", "Mirae S&P 500 Top 50 ETF", "International"), ("HNGSNGBEES", "Nippon Hang Seng BeES", "International"),
    ("GOLDBEES", "Nippon Gold BeES", "Gold & silver"), ("SILVERBEES", "Nippon Silver ETF", "Gold & silver"),
    ("LIQUIDBEES", "Nippon Liquid BeES", "Debt / cash"), ("ICICIB22", "Bharat 22 ETF", "Thematic"),
]

CRYPTO = [
    ("BTC-USD", "Bitcoin"), ("ETH-USD", "Ethereum"), ("BNB-USD", "BNB"), ("SOL-USD", "Solana"), ("XRP-USD", "XRP"),
    ("ADA-USD", "Cardano"), ("AVAX-USD", "Avalanche"), ("DOT-USD", "Polkadot"), ("LINK-USD", "Chainlink"),
    ("TRX-USD", "TRON"), ("TON11419-USD", "Toncoin"), ("LTC-USD", "Litecoin"), ("BCH-USD", "Bitcoin Cash"),
    ("XLM-USD", "Stellar"), ("ATOM-USD", "Cosmos"), ("NEAR-USD", "NEAR Protocol"), ("UNI7083-USD", "Uniswap"),
    ("ICP-USD", "Internet Computer"), ("FIL-USD", "Filecoin"), ("ETC-USD", "Ethereum Classic"),
    ("HBAR-USD", "Hedera"), ("VET-USD", "VeChain"), ("ALGO-USD", "Algorand"), ("AAVE-USD", "Aave"),
    ("INJ-USD", "Injective"), ("SUI20947-USD", "Sui"), ("APT21794-USD", "Aptos"), ("ARB11841-USD", "Arbitrum"),
    ("OP-USD", "Optimism"), ("XMR-USD", "Monero"), ("RENDER-USD", "Render"), ("TAO22974-USD", "Bittensor"),
]

MEMECOINS = [
    ("DOGE-USD", "Dogecoin"), ("SHIB-USD", "Shiba Inu"), ("PEPE24478-USD", "Pepe"), ("BONK-USD", "Bonk"),
    ("WIF-USD", "dogwifhat"), ("FLOKI-USD", "Floki"), ("TRUMP35336-USD", "Official Trump"),
    ("BRETT29743-USD", "Brett"), ("POPCAT28782-USD", "Popcat"), ("MOG27659-USD", "Mog Coin"),
    ("NEIRO32521-USD", "Neiro"), ("PNUT33788-USD", "Peanut the Squirrel"), ("BOME29870-USD", "Book of Meme"),
    ("TURBO24911-USD", "Turbo"), ("MEW30126-USD", "cat in a dogs world"), ("DOGS32698-USD", "DOGS"),
]


def load_market_universe(market: str, index_name: str = "Nifty 200") -> tuple[pd.DataFrame, str]:
    if market == "india":
        return load_universe(index_name)
    if market == "foreign":
        df = pd.DataFrame([(s, n, "Unknown") for s, n in US_STOCKS], columns=["symbol", "name", "sector"])
        return df, f"{len(df)} large US-listed companies (prices converted to ₹)"
    if market == "etf":
        df = pd.DataFrame(INDIA_ETFS, columns=["symbol", "name", "sector"])
        return df, f"{len(df)} ETFs listed on NSE"
    lst = CRYPTO if market == "crypto" else MEMECOINS
    df = pd.DataFrame([(s, n, "Memecoin" if market == "meme" else "Crypto") for s, n in lst],
                      columns=["symbol", "name", "sector"])
    what = "memecoins" if market == "meme" else "major cryptocurrencies"
    return df, f"{len(df)} {what} (prices converted to ₹, trades 24/7)"


def fetch_usdinr() -> float | None:
    """Latest US dollar → rupee rate."""
    for t in ("USDINR=X", "INR=X"):
        df = fetch_index(t, period="1mo")
        if df is not None and len(df):
            v = float(df["Close"].iloc[-1])
            if 40 < v < 200:
                return v
    return None


def to_inr(prices: dict, fx: float) -> dict:
    """Convert dollar OHLC prices to rupees at one rate (indicators are unchanged by a constant factor)."""
    out = {}
    for s, df in prices.items():
        d = df.copy()
        d[["Open", "High", "Low", "Close"]] = d[["Open", "High", "Low", "Close"]] * fx
        out[s] = d
    return out


def px(v) -> str:
    """Price with sensible decimals: 1,358.62 · 83.90 · 0.001234 (memecoins)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if abs(v) >= 1 or v == 0:
        return f"{v:,.2f}"
    return f"{v:.4g}"


def yahoo_symbol(nse_symbol: str) -> str:
    return nse_symbol + ".NS"


# ---------------------------------------------------------------------------
# 2. DATA FETCH (prices, fundamentals, news)
# ---------------------------------------------------------------------------
def fetch_prices(symbols: list[str], period: str = "2y", batch: int = 50,
                 progress=None, suffix: str = ".NS") -> dict[str, pd.DataFrame]:
    """Daily OHLCV via Yahoo Finance. symbols + suffix = Yahoo ticker (".NS" for NSE, "" for US/crypto).
    Returns {symbol: df}."""
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    tickers = [s + suffix for s in symbols]
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        try:
            data = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                               auto_adjust=True, threads=True, progress=False)
        except Exception:
            data = None
        if data is not None and not data.empty:
            for t in chunk:
                try:
                    if isinstance(data.columns, pd.MultiIndex):
                        if t not in data.columns.get_level_values(0):
                            continue
                        df = data[t].copy()
                    else:
                        df = data.copy()
                    df = df.dropna(subset=["Close"])
                    if len(df) >= 60:
                        out[t[:len(t) - len(suffix)] if suffix else t] = df[["Open", "High", "Low", "Close", "Volume"]]
                except Exception:
                    continue
        if progress:
            progress(min(1.0, (i + batch) / len(tickers)))
    return out


def fetch_index(ticker: str, period: str = "2y") -> pd.DataFrame | None:
    import yfinance as yf
    try:
        df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df.dropna(subset=["Close"]) if not df.empty else None
    except Exception:
        return None


FUND_KEYS = ["shortName", "longName", "sector", "industry", "marketCap", "trailingPE",
             "forwardPE", "priceToBook", "returnOnEquity", "debtToEquity", "revenueGrowth",
             "earningsGrowth", "profitMargins", "dividendYield", "targetMeanPrice",
             "recommendationKey", "trailingEps", "bookValue", "currentPrice"]


def _one_fundamental(sym: str, suffix: str = ".NS") -> tuple[str, dict]:
    import yfinance as yf
    for attempt in range(2):
        try:
            info = yf.Ticker(sym + suffix).info or {}
            return sym, {k: info.get(k) for k in FUND_KEYS}
        except Exception:
            time.sleep(1 + attempt)
    return sym, {}


def fetch_fundamentals(symbols: list[str], workers: int = 8, progress=None, suffix: str = ".NS") -> dict[str, dict]:
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one_fundamental, s, suffix) for s in symbols]
        for n, f in enumerate(as_completed(futs), 1):
            s, d = f.result()
            out[s] = d
            if progress:
                progress(n / len(symbols))
    return out


MARKET_FEEDS = {
    "Economic Times Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "ET Stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Moneycontrol Markets": "https://www.moneycontrol.com/rss/marketreports.xml",
    "Moneycontrol Business": "https://www.moneycontrol.com/rss/business.xml",
    "Livemint Markets": "https://www.livemint.com/rss/markets",
    "Business Standard Markets": "https://www.business-standard.com/rss/markets-106.rss",
    "NDTV Profit": "https://feeds.feedburner.com/ndtvprofit-latest",
}


def _parse_feed(source: str, url: str) -> list[dict]:
    import feedparser
    raw = _http_get(url)
    if not raw:
        return []
    feed = feedparser.parse(raw)
    items = []
    for e in feed.entries[:60]:
        ts = None
        for k in ("published_parsed", "updated_parsed"):
            if getattr(e, k, None):
                ts = datetime(*getattr(e, k)[:6], tzinfo=timezone.utc)
                break
        title = re.sub(r"\s+", " ", getattr(e, "title", "")).strip()
        summary = re.sub(r"<[^>]+>", " ", getattr(e, "summary", "") or "")
        summary = re.sub(r"\s+", " ", summary).strip()[:400]
        if title:
            items.append({"source": source, "title": title, "summary": summary,
                          "link": getattr(e, "link", ""), "time": ts})
    return items


FEEDS_BY_MARKET = {
    "india": MARKET_FEEDS,
    "us": {
        "CNBC Markets": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
        "CNBC Investing": "https://www.cnbc.com/id/15839069/device/rss/rss.html",
        "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
        "Yahoo Finance": "https://finance.yahoo.com/news/rssindex",
        "Investing.com": "https://www.investing.com/rss/news_25.rss",
    },
    "crypto": {
        "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
        "Cointelegraph": "https://cointelegraph.com/rss",
        "Decrypt": "https://decrypt.co/feed",
        "The Block": "https://www.theblock.co/rss.xml",
        "Bitcoin Magazine": "https://bitcoinmagazine.com/.rss/full/",
    },
}


def fetch_market_news(feeds: dict | None = None) -> list[dict]:
    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(lambda kv: _parse_feed(*kv), (feeds or MARKET_FEEDS).items()):
            items.extend(res)
    seen, uniq = set(), []
    for it in sorted(items, key=lambda x: x["time"] or datetime(1970, 1, 1, tzinfo=timezone.utc),
                     reverse=True):
        key = it["title"].lower()[:80]
        if key not in seen:
            seen.add(key)
            uniq.append(it)
    for it in uniq:
        it["sentiment"] = sentiment(it["title"] + ". " + it["summary"])
    return uniq


def fetch_stock_news(symbol: str, name: str, kind: str = "stock") -> list[dict]:
    """Google News RSS search for one stock / ETF / coin (last ~7 days)."""
    from urllib.parse import quote_plus
    words = {"stock": "share OR stock", "etf": "ETF", "crypto": "crypto OR coin OR token"}.get(kind, "share OR stock")
    q = quote_plus(f'"{clean_name(name) or symbol}" {words} when:7d')
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    items = _parse_feed("Google News", url)
    for it in items:
        it["sentiment"] = sentiment(it["title"])
    return items


# ---------------------------------------------------------------------------
# 3. NEWS SENTIMENT
# ---------------------------------------------------------------------------
FIN_LEXICON = {
    "upgrade": 2.2, "upgrades": 2.2, "upgraded": 2.2, "downgrade": -2.4, "downgrades": -2.4,
    "downgraded": -2.4, "outperform": 1.8, "underperform": -1.8, "overweight": 1.4,
    "underweight": -1.4, "beat": 1.6, "beats": 1.6, "miss": -1.8, "misses": -1.8,
    "surge": 2.2, "surges": 2.2, "soar": 2.4, "soars": 2.4, "jump": 1.8, "jumps": 1.8,
    "rally": 2.0, "rallies": 2.0, "gain": 1.3, "gains": 1.3, "rise": 1.1, "rises": 1.1,
    "climb": 1.3, "climbs": 1.3, "record": 1.2, "high": 0.6, "highs": 0.8,
    "plunge": -2.6, "plunges": -2.6, "crash": -3.0, "crashes": -3.0, "slump": -2.2,
    "slumps": -2.2, "tumble": -2.2, "tumbles": -2.2, "fall": -1.3, "falls": -1.3,
    "drop": -1.3, "drops": -1.3, "decline": -1.4, "declines": -1.4, "slide": -1.4,
    "slides": -1.4, "sink": -1.8, "sinks": -1.8, "low": -0.6, "lows": -0.8,
    "profit": 1.0, "profits": 1.0, "loss": -1.6, "losses": -1.6, "dividend": 1.0,
    "buyback": 1.8, "bonus": 1.4, "order": 0.8, "orders": 0.8, "bags": 1.6, "wins": 1.5,
    "contract": 0.8, "approval": 1.4, "approves": 1.2, "expansion": 1.2, "acquire": 0.6,
    "fraud": -3.6, "scam": -3.6, "probe": -2.2, "raid": -2.6, "raids": -2.6, "penalty": -2.0,
    "fine": -1.0, "fined": -2.0, "default": -3.0, "defaults": -3.0, "resigns": -1.8,
    "resignation": -1.8, "ban": -2.2, "bans": -2.2, "warning": -1.8, "lawsuit": -2.0,
    "sebi": -0.4, "pledge": -1.4, "pledged": -1.4, "selloff": -2.2, "sell-off": -2.2,
    "bullish": 2.2, "bearish": -2.2, "buy": 1.2, "sell": -1.2, "target": 0.4,
    "weak": -1.6, "strong": 1.4, "robust": 1.6, "muted": -1.0, "disappoint": -2.0,
    "disappoints": -2.0, "slowdown": -1.8, "margin": 0.2, "outflow": -1.4, "outflows": -1.4,
    "inflow": 1.2, "inflows": 1.2, "recovers": 1.4, "rebound": 1.6, "rebounds": 1.6,
}
_PHRASES = {
    "profit rises": 2.0, "profit jumps": 2.4, "profit falls": -2.2, "profit drops": -2.2,
    "net loss": -2.2, "loss widens": -2.6, "loss narrows": 1.4, "record high": 2.2,
    "52-week high": 1.8, "52-week low": -1.8, "all-time high": 2.2, "order win": 2.0,
    "target price raised": 2.2, "target cut": -2.0, "fii selling": -1.6, "fii buying": 1.6,
    "block deal": 0.3, "rate cut": 1.2, "rate hike": -1.2, "upper circuit": 2.4,
    "lower circuit": -2.6, "income tax": -0.8, "ed raid": -3.0,
}

_vader = None


def _get_vader():
    global _vader
    if _vader is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader = SentimentIntensityAnalyzer()
            _vader.lexicon.update(FIN_LEXICON)
        except Exception:
            _vader = False
    return _vader


def sentiment(text: str) -> float:
    """Return sentiment in [-1, 1] tuned for market headlines."""
    if not text:
        return 0.0
    low = text.lower()
    phrase = sum(v for k, v in _PHRASES.items() if k in low)
    v = _get_vader()
    if v:
        base = v.polarity_scores(text)["compound"]
    else:
        words = re.findall(r"[a-z\-]+", low)
        s = sum(FIN_LEXICON.get(w, 0) for w in words)
        base = s / math.sqrt(s * s + 15) if s else 0.0
    score = base + 0.25 * np.tanh(phrase / 2)
    return float(max(-1.0, min(1.0, score)))


def clean_name(name: str) -> str:
    n = _NAME_DROP.sub("", name or "")
    return re.sub(r"\s+", " ", n).strip(" .,&-")


def build_alias_map(universe: pd.DataFrame) -> list[tuple[re.Pattern, str]]:
    pairs: dict[str, str] = {}
    for _, r in universe.iterrows():
        sym, nm = r["symbol"], clean_name(r["name"])
        if nm and nm.upper() != sym and len(nm) >= 4:
            pairs[nm] = sym
        if re.fullmatch(r"[A-Z]{3,}", sym):
            pairs[sym] = sym
        base = re.sub(r"\d+$", "", sym.split("-")[0])          # BTC-USD → BTC, PEPE24478-USD → PEPE
        if base != sym and re.fullmatch(r"[A-Z]{3,}", base):
            pairs[base] = sym
    syms = set(universe["symbol"])
    for k, v in NEWS_ALIASES.items():
        if v in syms:
            pairs[k] = v
    out = []
    for alias, sym in sorted(pairs.items(), key=lambda kv: -len(kv[0])):
        flags = 0 if alias.isupper() else re.I
        out.append((re.compile(r"(?<![A-Za-z])" + re.escape(alias) + r"(?![A-Za-z])", flags), sym))
    return out


def tag_news(news: list[dict], alias_map) -> list[dict]:
    for it in news:
        text = it["title"] + " " + it.get("summary", "")
        found = []
        for pat, sym in alias_map:
            if sym not in found and pat.search(text):
                found.append(sym)
        it["symbols"] = found[:6]
    return news


def news_score_for(symbol: str, news: list[dict], now: datetime | None = None) -> tuple[float, int, list[dict]]:
    """Recency-weighted average sentiment over the last 7 days."""
    now = now or datetime.now(timezone.utc)
    rel = [n for n in news if symbol in n.get("symbols", []) or n.get("_for") == symbol]
    if not rel:
        return 0.0, 0, []
    num = den = 0.0
    for n in rel:
        age_h = (now - n["time"]).total_seconds() / 3600 if n.get("time") else 72
        if age_h > 24 * 7:
            continue
        w = math.exp(-age_h / 72)
        num += w * n["sentiment"]
        den += w
    return (num / den if den else 0.0), len(rel), rel


# ---------------------------------------------------------------------------
# 4. TECHNICAL INDICATORS
# ---------------------------------------------------------------------------
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> tuple[pd.Series, pd.Series]:
    """Returns (line, direction) where direction = 1 up / -1 down."""
    a = atr(df, n).values
    hl2 = ((df["High"] + df["Low"]) / 2).values
    close = df["Close"].values
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fub, flb = ub.copy(), lb.copy()
    direction = np.ones(len(df))
    line = np.full(len(df), np.nan)
    for i in range(1, len(df)):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or close[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or close[i - 1] < flb[i - 1]) else flb[i - 1]
        if direction[i - 1] == 1 and close[i] < flb[i]:
            direction[i] = -1
        elif direction[i - 1] == -1 and close[i] > fub[i]:
            direction[i] = 1
        else:
            direction[i] = direction[i - 1]
        line[i] = flb[i] if direction[i] == 1 else fub[i]
    return pd.Series(line, index=df.index), pd.Series(direction, index=df.index)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["SMA50"] = c.rolling(50, min_periods=30).mean()
    df["SMA200"] = c.rolling(200, min_periods=120).mean()
    df["RSI"] = rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACDsig"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACDhist"] = df["MACD"] - df["MACDsig"]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    df["BBup"], df["BBlo"] = mid + 2 * sd, mid - 2 * sd
    df["ATR"] = atr(df)
    df["ADX"] = adx(df)
    df["ST"], df["STdir"] = supertrend(df)
    df["VolAvg20"] = df["Volume"].rolling(20).mean()
    df["High20"] = df["High"].rolling(20).max().shift()
    df["High52"] = df["High"].rolling(250, min_periods=120).max()
    df["Low52"] = df["Low"].rolling(250, min_periods=120).min()
    df["Chandelier"] = df["High"].rolling(22).max() - 3 * df["ATR"]
    return df


# ---------------------------------------------------------------------------
# 5. SCORING
# ---------------------------------------------------------------------------
@dataclass
class Result:
    symbol: str
    name: str
    sector: str
    price: float
    chg1d: float
    chg1m: float
    tech: float
    fund: float
    news: float
    news_n: int
    score: float
    signal: str
    entry: str
    entry_low: float
    entry_high: float
    stop: float
    target1: float
    target2: float
    rr: float
    reasons_tech: list = field(default_factory=list)
    reasons_fund: list = field(default_factory=list)
    reasons_news: list = field(default_factory=list)
    rsi: float = 50
    trend: str = ""
    since: object = None      # date the current signal group (bullish / neutral / bearish) started
    sessions: int = 0         # trading sessions the signal has lasted (1 = started on the latest day)
    fresh: bool = False       # signal started on the latest trading day
    asof: object = None       # date of the latest price candle


def _f(x):
    try:
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else x
    except (TypeError, ValueError):
        return None


def score_technical(df: pd.DataFrame, bench: pd.Series | None, bench_name: str = "Nifty") -> tuple[float, list[str]]:
    r = df.iloc[-1]
    s, why = 50.0, []

    def add(pts, msg):
        nonlocal s
        s += pts
        why.append(f"{'+' if pts >= 0 else ''}{pts:g}  {msg}")

    c = r["Close"]
    if pd.notna(r["SMA200"]):
        add(10 if c > r["SMA200"] else -10, f"Price {'above' if c > r['SMA200'] else 'below'} 200-day average (long-term trend)")
    if pd.notna(r["SMA50"]) and pd.notna(r["SMA200"]):
        add(5 if r["SMA50"] > r["SMA200"] else -5, "50-DMA " + ("above 200-DMA (golden-cross zone)" if r["SMA50"] > r["SMA200"] else "below 200-DMA (death-cross zone)"))
    add(5 if c > r["EMA20"] else -5, f"Price {'above' if c > r['EMA20'] else 'below'} 20-day EMA (short-term trend)")

    add(8 if r["STdir"] == 1 else -8, f"Supertrend {'bullish' if r['STdir'] == 1 else 'bearish'} (line ₹{px(r['ST'])})")
    if df["STdir"].iloc[-5:].nunique() > 1:
        add(4 if r["STdir"] == 1 else -4, "Supertrend flipped in the last 5 sessions")

    add(5 if r["MACDhist"] > 0 else -5, f"MACD momentum {'positive' if r['MACDhist'] > 0 else 'negative'}")
    h = df["MACDhist"].iloc[-4:]
    if (h.iloc[0] <= 0 < h.iloc[-1]):
        add(5, "Fresh MACD bullish crossover")
    elif (h.iloc[0] >= 0 > h.iloc[-1]):
        add(-5, "Fresh MACD bearish crossover")

    rv = r["RSI"]
    uptrend = pd.notna(r["SMA200"]) and c > r["SMA200"]
    if rv > 75:
        add(-7, f"RSI {rv:.0f}: overbought, risk of pullback")
    elif 50 <= rv <= 65:
        add(5, f"RSI {rv:.0f}: healthy bullish momentum")
    elif 30 <= rv < 42 and uptrend:
        add(7, f"RSI {rv:.0f}: pullback inside an uptrend (buy-the-dip zone)")
    elif rv < 30:
        add(3 if uptrend else -3, f"RSI {rv:.0f}: oversold" + ("" if uptrend else " in a downtrend (falling knife)"))

    if r["ADX"] > 25:
        add(4 if r["STdir"] == 1 else -4, f"ADX {r['ADX']:.0f}: strong trend")

    if pd.notna(r["VolAvg20"]) and r["VolAvg20"] > 0 and r["Volume"] > 1.5 * r["VolAvg20"]:
        upday = c >= df["Close"].iloc[-2]
        add(5 if upday else -5, f"Volume {r['Volume'] / r['VolAvg20']:.1f}x average on a {'rising' if upday else 'falling'} day")

    if pd.notna(r["High20"]) and c > r["High20"]:
        add(4, "Breakout above 20-day high")
    if pd.notna(r["High52"]) and c >= 0.95 * r["High52"] and uptrend:
        add(4, "Within 5% of 52-week high (leadership)")
    if pd.notna(r["Low52"]) and c <= 1.05 * r["Low52"]:
        add(-4, "Near 52-week low (weakness)")

    if bench is not None and len(df) > 63:
        try:
            b = bench.reindex(df.index).ffill()
            rs_stock = c / df["Close"].iloc[-63] - 1
            rs_bench = b.iloc[-1] / b.iloc[-63] - 1
            diff = (rs_stock - rs_bench) * 100
            if diff > 5:
                add(5, f"Outperformed {bench_name} by {diff:.0f}% over 3 months")
            elif diff < -5:
                add(-5, f"Underperformed {bench_name} by {-diff:.0f}% over 3 months")
        except Exception:
            pass
    return max(0.0, min(100.0, s)), why


def score_fundamental(f: dict, sector_pe: dict) -> tuple[float, list[str]]:
    if not f:
        return 50.0, ["Fundamental data not available (neutral 50)"]
    s, why = 50.0, []

    def add(pts, msg):
        nonlocal s
        s += pts
        why.append(f"{'+' if pts >= 0 else ''}{pts:g}  {msg}")

    fin = (f.get("sector") or "") == "Financial Services"
    roe, de = _f(f.get("returnOnEquity")), _f(f.get("debtToEquity"))
    rg, eg, pm = _f(f.get("revenueGrowth")), _f(f.get("earningsGrowth")), _f(f.get("profitMargins"))
    pe, eps = _f(f.get("trailingPE")), _f(f.get("trailingEps"))
    tgt, px = _f(f.get("targetMeanPrice")), _f(f.get("currentPrice"))

    if roe is not None:
        if roe > 0.20: add(10, f"ROE {roe:.0%}: excellent")
        elif roe > 0.15: add(5, f"ROE {roe:.0%}: good")
        elif roe < 0.08: add(-8, f"ROE {roe:.0%}: weak")
    if de is not None and not fin:
        if de < 50: add(6, f"Debt/Equity {de / 100:.2f}: low debt")
        elif de > 150: add(-8, f"Debt/Equity {de / 100:.2f}: high debt")
    if rg is not None:
        if rg > 0.15: add(8, f"Revenue growth {rg:.0%}")
        elif rg > 0.08: add(4, f"Revenue growth {rg:.0%}")
        elif rg < 0: add(-8, f"Revenue shrinking {rg:.0%}")
    if eg is not None:
        if eg > 0.20: add(8, f"Earnings growth {eg:.0%}")
        elif eg > 0.10: add(4, f"Earnings growth {eg:.0%}")
        elif eg < 0: add(-8, f"Earnings falling {eg:.0%}")
    if pm is not None and not fin:
        if pm > 0.15: add(4, f"Profit margin {pm:.0%}")
        elif pm < 0.03: add(-4, f"Thin profit margin {pm:.0%}")
    if eps is not None and eps < 0:
        add(-8, "Loss-making (negative EPS)")
    elif pe is not None and pe > 0:
        med = sector_pe.get(f.get("sector"))
        if med:
            ratio = pe / med
            if ratio < 0.8: add(6, f"P/E {pe:.0f} cheaper than sector median {med:.0f}")
            elif ratio > 1.5: add(-6, f"P/E {pe:.0f} expensive vs sector median {med:.0f}")
        if eg and eg > 0:
            peg = pe / (eg * 100)
            if peg < 1: add(5, f"PEG {peg:.2f}: growth at a reasonable price")
            elif peg > 3: add(-4, f"PEG {peg:.1f}: growth looks expensive")
    if tgt and px:
        up = tgt / px - 1
        if up > 0.15: add(4, f"Analyst mean target ₹{tgt:.0f} ({up:+.0%})")
        elif up < 0: add(-4, f"Price above analyst mean target ₹{tgt:.0f} ({up:+.0%})")
    if not why:
        why.append("Limited fundamental data (neutral)")
    return max(0.0, min(100.0, s)), why


def trade_plan(df: pd.DataFrame) -> dict:
    r = df.iloc[-1]
    c, a, ema = float(r["Close"]), float(r["ATR"]), float(r["EMA20"])
    if c > ema + 1.0 * a:
        lo, hi = ema, ema + 0.5 * a
        note = f"Extended - wait for pullback to ₹{px(lo)}-{px(hi)} (20-EMA zone)"
        entry = (lo + hi) / 2
    else:
        lo, hi = c - 0.5 * a, c
        note = f"Buy zone ₹{px(lo)}-{px(hi)}"
        entry = c
    stop = entry - 2.0 * a
    if r["STdir"] == 1 and pd.notna(r["ST"]) and entry - 3 * a < r["ST"] < entry - a:
        stop = float(r["ST"])  # supertrend line is a natural stop
    risk = max(entry - stop, 0.01)
    return {"entry": note, "entry_low": lo, "entry_high": hi, "stop": stop,
            "target1": entry + 2 * risk, "target2": entry + 3 * risk, "rr": 2.0,
            "entry_price": entry}


def decide(score, tech, df) -> str:
    r = df.iloc[-1]
    up = r["STdir"] == 1
    above200 = pd.notna(r["SMA200"]) and r["Close"] > r["SMA200"]
    if score >= 70 and tech >= 65 and up and above200:
        return "STRONG BUY"
    if score >= 60 and tech >= 55 and up:
        return "BUY"
    if score < 40 or (not up and pd.notna(r["SMA50"]) and r["Close"] < r["SMA50"] and tech < 45):
        return "SELL / EXIT"
    return "HOLD / WATCH"


def market_regime(nifty: pd.DataFrame | None, vix: pd.DataFrame | None,
                  bench_name: str = "Nifty", vix_name: str = "India VIX") -> dict:
    reg = {"label": "Unknown", "penalty": 0.0, "notes": []}
    if nifty is not None and len(nifty) > 200:
        c = nifty["Close"]
        s200, s50 = c.rolling(200).mean().iloc[-1], c.rolling(50).mean().iloc[-1]
        last = c.iloc[-1]
        reg["nifty"] = float(last)
        reg["nifty_chg"] = float(last / c.iloc[-2] - 1)
        if last > s200 and s50 > s200:
            reg["label"] = "Bullish"
        elif last < s200 and s50 < s200:
            reg["label"], reg["penalty"] = "Bearish", 6.0
            reg["notes"].append(f"{bench_name} below its 200-DMA: be selective, smaller positions")
        else:
            reg["label"], reg["penalty"] = "Sideways", 2.0
    if vix is not None and len(vix):
        v = float(vix["Close"].iloc[-1])
        reg["vix"] = v
        if v > 20:
            reg["penalty"] += 3
            reg["notes"].append(f"{vix_name} {v:.1f}: high volatility, use wider stops / smaller size")
    return reg


def decide_series(score: pd.Series, tech: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Vectorised decide(): the signal for every day."""
    up = df["STdir"] == 1
    above200 = df["SMA200"].notna() & (df["Close"] > df["SMA200"])
    below50 = df["SMA50"].notna() & (df["Close"] < df["SMA50"])
    strong = (score >= 70) & (tech >= 65) & up & above200
    buy = (score >= 60) & (tech >= 55) & up
    sell = (score < 40) | (~up & below50 & (tech < 45))
    return pd.Series(np.select([strong, buy, sell], ["STRONG BUY", "BUY", "SELL / EXIT"], "HOLD / WATCH"), index=df.index)


def signal_start(sig: pd.Series) -> tuple[object, int]:
    """When did the current bullish / neutral / bearish run begin, and how many sessions ago."""
    grp = sig.map({"STRONG BUY": 1, "BUY": 1, "SELL / EXIT": -1}).fillna(0).to_numpy()
    last, n = grp[-1], 1
    while n < len(grp) and grp[-1 - n] == last:
        n += 1
    return sig.index[-n].date(), n


def analyse(universe: pd.DataFrame, prices: dict, funds: dict, news: list[dict],
            nifty: pd.DataFrame | None = None, regime: dict | None = None,
            weights=(0.5, 0.3, 0.2), use_fund: bool = True, bench_name: str = "Nifty") -> tuple[list[Result], dict]:
    regime = regime or {"penalty": 0.0}
    bench = nifty["Close"] if nifty is not None else None
    meta = universe.set_index("symbol").to_dict("index")
    # sector P/E medians
    pe_by_sector: dict[str, list] = {}
    for s, f in funds.items():
        pe = _f(f.get("trailingPE"))
        if pe and 0 < pe < 300 and f.get("sector"):
            pe_by_sector.setdefault(f["sector"], []).append(pe)
    sector_pe = {k: float(np.median(v)) for k, v in pe_by_sector.items() if len(v) >= 3}

    wt, wf, wn = weights
    if not use_fund:
        wf = 0.0  # ETFs and crypto have no company fundamentals
    results, ind = [], {}
    for sym, raw in prices.items():
        try:
            df = add_indicators(raw)
            ind[sym] = df
            f = funds.get(sym, {})
            t_s, t_why = score_technical(df, bench, bench_name)
            if use_fund:
                f_s, f_why = score_fundamental(f, sector_pe)
            else:
                f_s, f_why = 50.0, ["Not used for this market (no company fundamentals)"]
            n_raw, n_cnt, n_items = news_score_for(sym, news)
            n_s = 50 + 50 * n_raw
            n_why = [f"{n_cnt} headline(s), avg sentiment {n_raw:+.2f}"] if n_cnt else ["No recent stock-specific news (neutral)"]
            w_n = wn if n_cnt else wn * 0.3
            score = (wt * t_s + wf * f_s + w_n * n_s) / max(wt + wf + w_n, 1e-9) - regime.get("penalty", 0)
            if n_raw < -0.35 and n_cnt >= 2:
                score -= 5
                n_why.append("-5  Strongly negative news flow")
            plan = trade_plan(df)
            sig = decide(score, t_s, df)
            # signal history (price-based parts change daily; fundamentals/news held at today's values)
            t_ser = tech_score_series(df.iloc[-300:], bench)
            s_ser = (wt * t_ser + wf * f_s + w_n * n_s) / max(wt + wf + w_n, 1e-9) - regime.get("penalty", 0)
            if n_raw < -0.35 and n_cnt >= 2:
                s_ser = s_ser - 5
            sig_ser = decide_series(s_ser, t_ser, df.iloc[-300:])
            sig_ser.iloc[-1] = sig
            since, sessions = signal_start(sig_ser)
            c = df["Close"]
            m = meta.get(sym, {})
            name = m.get("name") if m.get("name") and m.get("name") != sym else (f.get("shortName") or sym)
            sector = m.get("sector") if m.get("sector") not in (None, "Unknown") else (f.get("sector") or "Unknown")
            results.append(Result(
                symbol=sym, name=name, sector=sector, price=float(c.iloc[-1]),
                chg1d=float(c.iloc[-1] / c.iloc[-2] - 1), chg1m=float(c.iloc[-1] / c.iloc[-22] - 1) if len(c) > 22 else 0.0,
                tech=round(t_s, 1), fund=round(f_s, 1), news=round(n_s, 1), news_n=n_cnt,
                score=round(score, 1), signal=sig, entry=plan["entry"], entry_low=plan["entry_low"],
                entry_high=plan["entry_high"], stop=plan["stop"], target1=plan["target1"],
                target2=plan["target2"], rr=plan["rr"], reasons_tech=t_why, reasons_fund=f_why,
                reasons_news=n_why, rsi=float(df["RSI"].iloc[-1]),
                trend="Up" if df["STdir"].iloc[-1] == 1 else "Down",
                since=since, sessions=sessions, fresh=sessions == 1, asof=df.index[-1].date()))
        except Exception:
            continue
    results.sort(key=lambda r: r.score, reverse=True)
    return results, ind


def results_frame(results: list[Result]) -> pd.DataFrame:
    rows = [{
        "Symbol": r.symbol, "Company": r.name, "Sector": r.sector, "Signal": r.signal,
        "Score": r.score, "Tech": r.tech, "Fund": r.fund, "News": r.news, "Price": r.price,
        "1D %": r.chg1d * 100, "1M %": r.chg1m * 100, "RSI": r.rsi, "Trend": r.trend,
        "New today": "🆕" if r.fresh else "", "Since": r.since, "Days": r.sessions,
        "Entry": r.entry, "Stop": r.stop, "Target 1": r.target1, "Target 2": r.target2,
    } for r in results]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5b. BROKER CONNECTION (read-only: available funds)
# ---------------------------------------------------------------------------
class BrokerError(Exception):
    pass


UPSTOX_API = "https://api.upstox.com/v2"


def broker_funds(broker: str, token: str) -> tuple[float, dict]:
    """Money available to buy shares, read from the broker. Returns (amount, raw details).
    Read-only: this only asks for the balance and never places orders."""
    if broker == "Angel One":
        # token is the logged-in SmartConnect session from angel_login()
        if token is None or isinstance(token, str):
            raise BrokerError("Log in to Angel One first.")
        try:
            r = token.rmsLimit() or {}
        except Exception as e:
            raise BrokerError(f"Could not reach Angel One ({type(e).__name__}).")
        if not r.get("status"):
            msg = r.get("message") or "request failed"
            if "token" in str(msg).lower() or "session" in str(msg).lower():
                msg = "Session expired - Angel One logins last until midnight, log in again."
            raise BrokerError(f"Angel One: {msg}")
        data = r.get("data") or {}
        bal = data.get("availablecash")
        if bal in (None, ""):
            bal = data.get("net")
        try:
            return float(bal), data
        except (TypeError, ValueError):
            raise BrokerError("Angel One did not return an available balance.")
    token = (token or "").strip()
    if not token:
        raise BrokerError("Paste your access token first.")
    if broker == "Upstox":
        if requests is None:
            raise BrokerError("The requests package is missing.")
        try:
            r = requests.get(f"{UPSTOX_API}/user/get-funds-and-margin", timeout=15,
                             headers={"Accept": "application/json", "Authorization": f"Bearer {token}"})
            j = r.json()
        except Exception as e:
            raise BrokerError(f"Could not reach Upstox ({type(e).__name__}).")
        if r.status_code != 200 or j.get("status") != "success":
            err = (j.get("errors") or [{}])[0]
            msg = err.get("message") or f"HTTP {r.status_code}"
            if r.status_code == 401:
                msg = "Token rejected or expired - Upstox tokens last one day, log in again."
            raise BrokerError(f"Upstox: {msg} (funds are unavailable 12:00-5:30 AM)")
        eq = (j.get("data") or {}).get("equity") or {}
        if eq.get("available_margin") is None:
            raise BrokerError("Upstox did not return an available balance.")
        return float(eq["available_margin"]), eq
    if broker == "Groww":
        try:
            from growwapi import GrowwAPI
        except Exception:
            raise BrokerError("The growwapi package is not installed.")
        try:
            d = GrowwAPI(token).get_available_margin_details() or {}
        except Exception as e:
            text = str(e)[:160]
            if "401" in text or "auth" in text.lower() or "token" in text.lower():
                text = "Token rejected or expired - Groww tokens expire daily at 6 AM, generate a new one."
            raise BrokerError(f"Groww: {text}")
        eqd = d.get("equity_margin_details") or {}
        bal = eqd.get("cnc_balance_available")
        if bal is None:
            bal = d.get("clear_cash")
        if bal is None:
            raise BrokerError("Groww did not return an available balance.")
        return float(bal), d
    raise BrokerError("Choose Groww, Upstox or Angel One.")


def angel_login(api_key: str, client_id: str, mpin: str, totp: str):
    """Log in to Angel One SmartAPI (MPIN + 6-digit authenticator code). Returns the session object.
    Nothing is stored here; the session lasts until midnight."""
    api_key, client_id, mpin, totp = (str(x or "").strip() for x in (api_key, client_id, mpin, totp))
    if not all((api_key, client_id, mpin, totp)):
        raise BrokerError("Fill in API key, client ID, MPIN and the 6-digit code.")
    if not (totp.isdigit() and len(totp) == 6):
        raise BrokerError("The authenticator code must be the current 6-digit number.")
    try:
        from SmartApi import SmartConnect
    except Exception:
        raise BrokerError("The smartapi-python package is not installed.")
    try:
        obj = SmartConnect(api_key=api_key)
        d = obj.generateSession(client_id, mpin, totp) or {}
    except Exception as e:
        raise BrokerError(f"Could not reach Angel One ({type(e).__name__}).")
    if not d.get("status"):
        raise BrokerError("Angel One login failed: " + str(d.get("message") or "check your details and try a fresh code"))
    return obj


def upstox_login_url(api_key: str, redirect_uri: str, state: str = "nse") -> str:
    from urllib.parse import urlencode
    return f"{UPSTOX_API}/login/authorization/dialog?" + urlencode(
        {"response_type": "code", "client_id": api_key, "redirect_uri": redirect_uri, "state": state})


def upstox_exchange_code(code: str, api_key: str, api_secret: str, redirect_uri: str) -> str:
    """Swap the one-time login code for a day's access token."""
    try:
        r = requests.post(f"{UPSTOX_API}/login/authorization/token", timeout=15,
                          headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
                          data={"code": code, "client_id": api_key, "client_secret": api_secret,
                                "redirect_uri": redirect_uri, "grant_type": "authorization_code"})
        j = r.json()
    except Exception as e:
        raise BrokerError(f"Could not reach Upstox ({type(e).__name__}).")
    if r.status_code != 200 or not j.get("access_token"):
        err = (j.get("errors") or [{}])[0]
        raise BrokerError("Upstox login failed: " + (err.get("message") or f"HTTP {r.status_code}"))
    return j["access_token"]


# ---------------------------------------------------------------------------
# 6. EXIT MONITOR FOR HOLDINGS
# ---------------------------------------------------------------------------
def exit_check(sym: str, buy: float, qty: float, df: pd.DataFrame, res: Result | None,
               max_loss: float = 0.08, target_gain: float = 0.20) -> dict:
    r = df.iloc[-1]
    c = float(r["Close"])
    pnl = c / buy - 1
    alerts, action = [], "HOLD"
    trail = max(float(r["Chandelier"]), float(r["ST"]) if r["STdir"] == 1 else 0)

    def flag(level, msg):
        nonlocal action
        alerts.append(msg)
        order = {"HOLD": 0, "REVIEW": 1, "BOOK PARTIAL PROFIT": 2, "EXIT": 3}
        if order[level] > order[action]:
            action = level

    if pnl <= -max_loss:
        flag("EXIT", f"Loss {pnl:.1%} hit your max-loss limit of {max_loss:.0%}")
    if c < r["Chandelier"]:
        flag("EXIT", f"Closed below trailing stop ₹{px(r['Chandelier'])} (22-day high - 3xATR)")
    if r["STdir"] == -1 and df["STdir"].iloc[-3:].min() == -1 and df["STdir"].iloc[-6] == 1:
        flag("EXIT", "Supertrend turned bearish recently")
    elif r["STdir"] == -1:
        flag("REVIEW", "Supertrend is bearish")
    if pd.notna(r["SMA50"]) and c < r["SMA50"] and r["MACDhist"] < 0:
        flag("REVIEW", "Below 50-DMA with negative MACD: momentum fading")
    if r["RSI"] > 78 and pnl > 0.10:
        flag("BOOK PARTIAL PROFIT", f"RSI {r['RSI']:.0f} overbought with {pnl:.0%} gain")
    if pnl >= target_gain:
        flag("BOOK PARTIAL PROFIT", f"Gain {pnl:.0%} reached your {target_gain:.0%} target")
    if res is not None and res.news_n >= 2 and res.news < 32:
        flag("REVIEW", "Negative news flow on this stock")
    if res is not None and res.signal == "SELL / EXIT":
        flag("EXIT" if pnl < 0 else "REVIEW", f"Model signal is SELL (score {res.score:.0f})")
    if not alerts:
        alerts.append(f"Trend intact. Trail stop at ₹{px(trail)}")
    return {"Symbol": sym, "Buy": buy, "Qty": qty, "LTP": c, "P&L %": pnl * 100,
            "P&L ₹": (c - buy) * qty, "Trail stop": trail, "Action": action,
            "Why": " · ".join(alerts)}


# ---------------------------------------------------------------------------
# 7. BACKTEST (technical signals replayed on past prices)
# ---------------------------------------------------------------------------
def tech_score_series(df: pd.DataFrame, bench: pd.Series | None = None) -> pd.Series:
    """Vectorised version of score_technical(): the technical score for every day."""
    c = df["Close"]
    s = pd.Series(50.0, index=df.index)
    has200 = df["SMA200"].notna()
    s += np.where(has200, np.where(c > df["SMA200"], 10, -10), 0)
    both = has200 & df["SMA50"].notna()
    s += np.where(both, np.where(df["SMA50"] > df["SMA200"], 5, -5), 0)
    s += np.where(c > df["EMA20"], 5, -5)
    d = df["STdir"]
    s += np.where(d == 1, 8, -8)
    flipped = (d != d.shift()).astype(int).rolling(4).sum().fillna(0) > 0
    s += np.where(flipped, np.where(d == 1, 4, -4), 0)
    h = df["MACDhist"]
    s += np.where(h > 0, 5, -5)
    h3 = h.shift(3)
    s += np.where((h3 <= 0) & (h > 0), 5, np.where((h3 >= 0) & (h < 0), -5, 0))
    rv = df["RSI"]
    up = has200 & (c > df["SMA200"])
    rsi_pts = np.select(
        [rv > 75, (rv >= 50) & (rv <= 65), (rv >= 30) & (rv < 42) & up, rv < 30],
        [-7, 5, 7, np.where(up, 3, -3)], 0)
    s += rsi_pts
    s += np.where(df["ADX"] > 25, np.where(d == 1, 4, -4), 0)
    spike = (df["VolAvg20"] > 0) & (df["Volume"] > 1.5 * df["VolAvg20"])
    s += np.where(spike, np.where(c >= c.shift(), 5, -5), 0)
    s += np.where(df["High20"].notna() & (c > df["High20"]), 4, 0)
    s += np.where(df["High52"].notna() & (c >= 0.95 * df["High52"]) & up, 4, 0)
    s += np.where(df["Low52"].notna() & (c <= 1.05 * df["Low52"]), -4, 0)
    if bench is not None:
        b = bench.reindex(df.index).ffill()
        diff = ((c / c.shift(62) - 1) - (b / b.shift(62) - 1)) * 100
        s += np.where(diff > 5, 5, np.where(diff < -5, -5, 0))
    return s.clip(0, 100)


def run_backtest(prices: dict, nifty: pd.DataFrame | None, years: float = 2.0,
                 capital: float = 500_000, risk_pct: float = 1.0, max_pos: int = 10,
                 buy_thr: float = 65, cost_pct: float = 0.15, use_regime: bool = True,
                 use_target: bool = True, small_cap_full: bool = True, bench_name: str = "Nifty 50",
                 fractional: bool = False) -> dict:
    """
    Simulates the app's technical rules day by day:
      * signal at a day's close  -> order at next day's open
      * BUY  : technical score >= buy_thr, Supertrend up, price above 200-DMA
               (and Nifty above its 200-DMA if use_regime)
      * EXIT : stop-loss (2xATR or Supertrend), optional 3R target, trailing stop
               on the Supertrend once the trade is 1R in profit, or a SELL signal
      * size : risk_pct of equity per trade, max 20% of equity per stock
               (100% when capital < ₹50,000 so small accounts can buy a share)
      * costs: cost_pct per side (brokerage + STT + charges + slippage)
    """
    bench = nifty["Close"] if nifty is not None and len(nifty) else None
    syms, frames = [], {}
    for s, raw in prices.items():
        if raw is None or len(raw) < 260:
            continue
        df = add_indicators(raw)
        df["TS"] = tech_score_series(df, bench)
        frames[s] = df
        syms.append(s)
    if not syms:
        return {"error": "Not enough price history to backtest."}

    dates = bench.index if bench is not None else sorted(set().union(*[f.index for f in frames.values()]))
    dates = pd.DatetimeIndex(dates)
    start = dates[-1] - pd.Timedelta(days=int(365 * years))
    first = max(250, int(np.searchsorted(dates, start)))
    if first >= len(dates) - 20:
        return {"error": "Not enough history for that test period - choose a shorter one."}

    def panel(col):
        return np.column_stack([frames[s][col].reindex(dates).to_numpy(dtype=float) for s in syms])

    O, H, L, C = panel("Open"), panel("High"), panel("Low"), panel("Close")
    A, ST, D, TS = panel("ATR"), panel("ST"), panel("STdir"), panel("TS")
    S50, S200 = panel("SMA50"), panel("SMA200")
    with np.errstate(invalid="ignore"):
        buy = (TS >= buy_thr) & (D == 1) & (C > S200)
        sell = (TS < 40) | ((D == -1) & (C < S50) & (TS < 45))
    if bench is not None and use_regime:
        b = bench.reindex(dates).ffill()
        reg_ok = (b > b.rolling(200, min_periods=150).mean()).to_numpy()
    else:
        reg_ok = np.ones(len(dates), dtype=bool)

    cost = cost_pct / 100
    cap_frac = 1.0 if (small_cap_full and capital < 50_000) else 0.20
    cash, pos, trades, curve = float(capital), {}, [], []
    pend_buy, pend_sell = [], set()
    last_px = np.full(len(syms), np.nan)
    skipped_afford = 0

    def close_pos(j, px, t, why):
        nonlocal cash
        p = pos.pop(j)
        proceeds = p["qty"] * px * (1 - cost)
        cash += proceeds
        pnl = proceeds - p["cost_in"]
        trades.append({"Symbol": syms[j], "Entry date": dates[p["t"]].date(), "Exit date": dates[t].date(),
                       "Days": int((dates[t] - dates[p["t"]]).days), "Entry": p["entry"], "Exit": px,
                       "Qty": p["qty"], "P&L ₹": pnl, "Return %": pnl / p["cost_in"] * 100,
                       "R multiple": (px - p["entry"]) / p["R"], "Exit reason": why})

    for t in range(first, len(dates)):
        o, hi, lo, cl = O[t], H[t], L[t], C[t]
        last_px = np.where(np.isnan(cl), last_px, cl)
        equity_prev = curve[-1][1] if curve else capital
        # 1) exits decided yesterday, at today's open
        for j in list(pend_sell):
            if j in pos and not np.isnan(o[j]):
                close_pos(j, o[j], t, "Sell signal")
        pend_sell.clear()
        # 2) entries decided yesterday, at today's open
        for j in pend_buy:
            if j in pos or np.isnan(o[j]) or len(pos) >= max_pos:
                continue
            entry, atr_y = o[j], A[t - 1, j]
            if np.isnan(atr_y) or atr_y <= 0:
                continue
            stop = entry - 2 * atr_y
            st_y = ST[t - 1, j]
            if D[t - 1, j] == 1 and not np.isnan(st_y) and entry - 3 * atr_y < st_y < entry - atr_y:
                stop = st_y
            R = entry - stop
            if R <= 0:
                continue
            qty = equity_prev * risk_pct / 100 / R
            qty = min(qty, min(equity_prev * cap_frac, cash) / (entry * (1 + cost)))
            qty = math.floor(qty * 1e4) / 1e4 if fractional else int(qty)
            if qty <= 0 or (not fractional and qty < 1):
                skipped_afford += 1
                continue
            cin = qty * entry * (1 + cost)
            cash -= cin
            pos[j] = {"t": t, "entry": entry, "stop": stop, "R": R, "qty": qty, "cost_in": cin,
                      "target": entry + 3 * R, "init_stop": stop}
        pend_buy = []
        # 3) intraday stop / target
        for j in list(pos):
            p = pos[j]
            if np.isnan(lo[j]):
                continue
            if lo[j] <= p["stop"]:
                px = min(o[j], p["stop"]) if not np.isnan(o[j]) else p["stop"]
                close_pos(j, px, t, "Trailing stop" if p["stop"] > p["init_stop"] else "Stop-loss")
            elif use_target and hi[j] >= p["target"]:
                px = max(o[j], p["target"]) if not np.isnan(o[j]) else p["target"]
                close_pos(j, px, t, "Target (3R)")
        # 4) end of day: trail stops, read signals
        for j, p in pos.items():
            if not np.isnan(cl[j]) and cl[j] >= p["entry"] + p["R"] and D[t, j] == 1 and not np.isnan(ST[t, j]):
                p["stop"] = max(p["stop"], ST[t, j])
            if sell[t, j]:
                pend_sell.add(j)
        if t < len(dates) - 1 and reg_ok[t]:
            slots = max_pos - (len(pos) - len(pend_sell))
            if slots > 0:
                cand = [j for j in np.where(buy[t])[0] if j not in pos]
                cand.sort(key=lambda j: -TS[t, j])
                pend_buy = cand[:slots]
        mv = sum(p["qty"] * (last_px[j] if not np.isnan(last_px[j]) else p["entry"]) for j, p in pos.items())
        curve.append((dates[t], cash + mv, len(pos)))

    for j in list(pos):
        close_pos(j, last_px[j], len(dates) - 1, "Still open at end")

    eq = pd.DataFrame(curve, columns=["Date", "Strategy", "Positions"]).set_index("Date")
    if bench is not None:
        b = bench.reindex(eq.index).ffill()
        eq[bench_name] = capital * b / b.iloc[0]
    tr = pd.DataFrame(trades)
    return {"equity": eq, "trades": tr, "metrics": backtest_metrics(eq, tr, capital, bench_name),
            "skipped_afford": skipped_afford, "universe": len(syms),
            "affordable": int(len(syms) if fractional else np.nansum(C[first] <= capital * cap_frac))}


def _stats(series: pd.Series, capital: float) -> dict:
    yrs = max((series.index[-1] - series.index[0]).days / 365.25, 1e-9)
    total = series.iloc[-1] / capital - 1
    cagr = (series.iloc[-1] / capital) ** (1 / yrs) - 1 if series.iloc[-1] > 0 else -1
    dd = (series / series.cummax() - 1).min()
    rets = series.pct_change().dropna()
    sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0.0
    return {"total": total, "cagr": cagr, "maxdd": dd, "sharpe": sharpe}


def backtest_metrics(eq: pd.DataFrame, tr: pd.DataFrame, capital: float, bench_name: str = "Nifty 50") -> dict:
    m = {"strategy": _stats(eq["Strategy"], capital)}
    if bench_name in eq:
        m["nifty"] = _stats(eq[bench_name], capital)
    if len(tr):
        wins, losses = tr[tr["P&L ₹"] > 0], tr[tr["P&L ₹"] <= 0]
        gp, gl = wins["P&L ₹"].sum(), -losses["P&L ₹"].sum()
        m.update({"trades": len(tr), "win_rate": len(wins) / len(tr),
                  "avg_win": wins["Return %"].mean() if len(wins) else 0.0,
                  "avg_loss": losses["Return %"].mean() if len(losses) else 0.0,
                  "profit_factor": gp / gl if gl > 0 else float("inf"),
                  "avg_days": tr["Days"].mean(), "avg_R": tr["R multiple"].mean(),
                  "exposure": (eq["Positions"] > 0).mean()})
    else:
        m.update({"trades": 0})
    return m


# ---------------------------------------------------------------------------
# 8. DEMO DATA (offline testing)
# ---------------------------------------------------------------------------
def make_demo(n: int = 200, days: int = 500, seed: int = 7, market: str = "india"):
    rng = np.random.default_rng(seed)
    syms = list(dict.fromkeys(FALLBACK_SYMBOLS))[:n]
    if market != "india":
        syms = load_market_universe(market)[0]["symbol"].tolist()
    sectors = ["Financial Services", "Information Technology", "Healthcare", "Capital Goods",
               "Automobile and Auto Components", "Fast Moving Consumer Goods", "Metals & Mining",
               "Oil Gas & Consumable Fuels", "Power", "Construction Materials"]
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    prices, funds = {}, {}
    mkt = np.cumsum(rng.normal(0.0004, 0.009, days))
    for i, s in enumerate(syms):
        drift = rng.normal(0.0004, 0.0009)
        beta = rng.uniform(0.6, 1.4)
        ret = beta * np.diff(np.r_[0, mkt]) + rng.normal(drift, 0.015, days)
        lo_hi = {"india": (80, 4000), "foreign": (1500, 40000), "etf": (20, 600),
                 "crypto": (5, 8_000_000), "meme": (0.00005, 50)}.get(market, (80, 4000))
        start = float(np.exp(rng.uniform(np.log(lo_hi[0]), np.log(lo_hi[1]))))
        vol_d = 0.035 if market in ("crypto", "meme") else 0.015
        ret = beta * np.diff(np.r_[0, mkt]) + rng.normal(drift, vol_d, days)
        close = start * np.exp(np.cumsum(ret))
        hi = close * (1 + np.abs(rng.normal(0, 0.008, days)))
        lo = close * (1 - np.abs(rng.normal(0, 0.008, days)))
        op = (hi + lo) / 2
        vol = rng.lognormal(13, 0.5, days)
        prices[s] = pd.DataFrame({"Open": op, "High": hi, "Low": lo, "Close": close, "Volume": vol}, index=idx)
        sec = sectors[i % len(sectors)]
        funds[s] = {"shortName": s.title(), "sector": sec, "trailingPE": float(rng.uniform(8, 70)),
                    "returnOnEquity": float(rng.normal(0.15, 0.08)), "debtToEquity": float(rng.uniform(0, 200)),
                    "revenueGrowth": float(rng.normal(0.10, 0.12)), "earningsGrowth": float(rng.normal(0.12, 0.2)),
                    "profitMargins": float(rng.uniform(0.01, 0.3)), "trailingEps": 10.0,
                    "currentPrice": float(close[-1]), "targetMeanPrice": float(close[-1] * rng.uniform(0.85, 1.3))}
    uni = pd.DataFrame({"symbol": syms, "name": [s.title() for s in syms],
                        "sector": [sectors[i % len(sectors)] for i in range(len(syms))]})
    if market != "india":
        uni = load_market_universe(market)[0]
        if market == "foreign":
            uni["sector"] = [sectors[i % len(sectors)] for i in range(len(uni))]
    nifty = pd.DataFrame({"Close": 24000 * np.exp(mkt)}, index=idx)
    now = datetime.now(timezone.utc)
    heads = [("{s} bags large order, shares surge", 1), ("{s} Q2 profit jumps 30%, beats estimates", 1),
             ("{s} shares plunge after weak guidance", -1), ("Brokerage downgrades {s}, cuts target", -1),
             ("{s} announces buyback at premium", 1), ("SEBI probe into {s} disclosures", -1)]
    news = []
    for k in range(60):
        s = syms[int(rng.integers(0, len(syms)))]
        h, _ = heads[int(rng.integers(0, len(heads)))]
        t = h.format(s=s.title())
        news.append({"source": "Demo feed", "title": t, "summary": "", "link": "",
                     "time": now - timedelta(hours=float(rng.uniform(1, 150))), "sentiment": sentiment(t),
                     "symbols": [s]})
    return uni, prices, funds, news, nifty


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="NSE stock signal scan")
    ap.add_argument("--index", default="Nifty 200", choices=list(INDEX_CSV))
    ap.add_argument("--demo", action="store_true", help="offline synthetic data")
    ap.add_argument("--out", default="signals.csv")
    a = ap.parse_args()
    t0 = time.time()
    if a.demo:
        uni, prices, funds, news, nifty = make_demo()
        reg = market_regime(None, None)
    else:
        uni, note = load_universe(a.index)
        print(note)
        prices = fetch_prices(uni["symbol"].tolist())
        print(f"Prices: {len(prices)} stocks")
        funds = fetch_fundamentals(list(prices))
        news = tag_news(fetch_market_news(), build_alias_map(uni))
        print(f"News: {len(news)} headlines")
        nifty, vix = fetch_index("^NSEI"), fetch_index("^INDIAVIX")
        reg = market_regime(nifty, vix)
    res, _ = analyse(uni, prices, funds, news, nifty, reg)
    df = results_frame(res)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(f"Market regime: {reg['label']}  ({time.time() - t0:.0f}s)")
    print(df[["Symbol", "Signal", "Score", "Tech", "Fund", "News", "Price", "Stop", "Target 1"]].head(15).round(1).to_string(index=False))
    print("\nSignals:", df["Signal"].value_counts().to_dict())

"""
Signal Desk extras: brokers for every market, encrypted cloud save, results-day dates,
intraday prices, Indian tax estimate and Telegram messages.

Every broker call here is READ-ONLY: it asks for the available balance and never places orders.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from urllib.parse import urlencode

import pandas as pd

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

import engine as E

# ---------------------------------------------------------------------------
# 1. BROKERS BY MARKET (read-only balance)
# ---------------------------------------------------------------------------
# Indian stocks and ETFs share one Indian broker account; crypto and memecoins share one exchange.
BROKER_GROUP = {"india": "in", "etf": "in", "foreign": "us", "crypto": "cx", "meme": "cx"}
GROUP_LABEL = {"in": "Indian broker", "us": "US broker", "cx": "crypto exchange"}

# fields each broker needs: (key, label, secret?, help)
BROKERS = {
    "in": {
        "Groww": [("token", "Access token", True, "Groww → Trading APIs → generate an access token (expires 6 AM daily).")],
        "Upstox": [("token", "Access token", True, "Upstox developer app → generate an access token (valid for one day).")],
        "Angel One": "angel",   # special login (API key + client ID + MPIN + 6-digit code)
        "Zerodha": [("api_key", "Kite Connect API key", True, "From your app at developers.kite.trade."),
                    ("token", "Access token", True, "Generated after logging in to your Kite Connect app; expires 6 AM daily.")],
        "Dhan": [("token", "Access token", True, "web.dhan.co → My profile → DhanHQ Trading APIs → generate an access token.")],
    },
    "us": {
        "Alpaca": [("key", "API key ID", True, "alpaca.markets dashboard → API keys."),
                   ("secret", "Secret key", True, "Shown once when you create the key.")],
    },
    "cx": {
        "CoinDCX": [("key", "API key", True, "coindcx.com → Settings → API dashboard. Give it read-only permission."),
                    ("secret", "API secret", True, "Shown once when you create the key.")],
        "WazirX": [("key", "API key", True, "wazirx.com → Account → API key management. Read-only is enough."),
                   ("secret", "API secret", True, "Shown once when you create the key.")],
        "Binance": [("key", "API key", True, "binance.com → API management. Tick only 'Enable reading'."),
                    ("secret", "Secret key", True, "Shown once when you create the key.")],
    },
}
BROKER_NOTES = {
    "us": "Indian apps for US stocks (INDmoney, Vested, Groww US) have no public API, so only Alpaca can be read. "
          "Your dollar cash is converted to ₹.",
    "cx": "Your ₹ balance plus any USDT / USDC (converted to ₹) is used as capital. Make the key **read-only** - "
          "never give it trade or withdraw permission.",
}


def _get(url, **kw):
    if requests is None:
        raise E.BrokerError("The requests package is missing.")
    try:
        return requests.get(url, timeout=15, **kw)
    except Exception as e:
        raise E.BrokerError(f"Could not reach the broker ({type(e).__name__}).")


def _json(r):
    try:
        return r.json()
    except Exception:
        return {}


def _stable(balances: dict, fx: float | None) -> float:
    """₹ + dollar stablecoins converted to ₹."""
    inr = float(balances.get("INR", 0) or 0)
    usd = sum(float(balances.get(c, 0) or 0) for c in ("USDT", "USDC", "FDUSD", "USD"))
    if usd and not fx:
        raise E.BrokerError("Could not get the US$ → ₹ rate to convert your USDT balance.")
    return inr + usd * (fx or 0)


def zerodha_funds(api_key, token):
    r = _get("https://api.kite.trade/user/margins",
             headers={"X-Kite-Version": "3", "Authorization": f"token {api_key}:{token}"})
    j = _json(r)
    if r.status_code != 200 or j.get("status") != "success":
        msg = j.get("message") or f"HTTP {r.status_code}"
        if r.status_code == 403:
            msg = "Token rejected or expired - Kite tokens expire at 6 AM daily, log in again."
        raise E.BrokerError(f"Zerodha: {msg}")
    eq = (j.get("data") or {}).get("equity") or {}
    bal = eq.get("net")
    if bal is None:
        bal = (eq.get("available") or {}).get("cash")
    if bal is None:
        raise E.BrokerError("Zerodha did not return an available balance.")
    return float(bal), eq


def dhan_funds(token):
    r = _get("https://api.dhan.co/v2/fundlimit",
             headers={"access-token": token, "Accept": "application/json", "Content-Type": "application/json"})
    j = _json(r)
    if r.status_code != 200:
        msg = j.get("errorMessage") or j.get("message") or f"HTTP {r.status_code}"
        if r.status_code in (401, 403):
            msg = "Token rejected or expired - generate a new access token in Dhan."
        raise E.BrokerError(f"Dhan: {msg}")
    for k in ("availabelBalance", "availableBalance", "withdrawableBalance"):   # Dhan spells it 'availabel'
        if j.get(k) is not None:
            return float(j[k]), j
    raise E.BrokerError("Dhan did not return an available balance.")


def alpaca_funds(key, secret, paper, fx):
    base = "https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets"
    r = _get(base + "/v2/account", headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
    j = _json(r)
    if r.status_code != 200:
        msg = j.get("message") or f"HTTP {r.status_code}"
        if r.status_code in (401, 403):
            msg = ("Keys rejected - check them, and whether they are paper or live keys "
                   "(the 'Paper trading account' switch).")
        raise E.BrokerError(f"Alpaca: {msg}")
    if not fx:
        raise E.BrokerError("Could not get the US$ → ₹ rate.")
    usd = float(j.get("cash") or 0)
    return usd * fx, {"cash_usd": usd, "buying_power_usd": j.get("buying_power"), "paper": paper}


def coindcx_funds(key, secret, fx):
    body = json.dumps({"timestamp": int(time.time() * 1000)}, separators=(",", ":"))
    sig = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    if requests is None:
        raise E.BrokerError("The requests package is missing.")
    try:
        r = requests.post("https://api.coindcx.com/exchange/v1/users/balances", data=body, timeout=15,
                          headers={"Content-Type": "application/json", "X-AUTH-APIKEY": key, "X-AUTH-SIGNATURE": sig})
    except Exception as e:
        raise E.BrokerError(f"Could not reach CoinDCX ({type(e).__name__}).")
    j = _json(r)
    if r.status_code != 200 or not isinstance(j, list):
        msg = (j.get("message") if isinstance(j, dict) else None) or f"HTTP {r.status_code}"
        raise E.BrokerError(f"CoinDCX: {msg}")
    bal = {str(x.get("currency", "")).upper(): x.get("balance") for x in j}
    return _stable(bal, fx), bal


def wazirx_funds(key, secret, fx):
    q = urlencode({"recvWindow": 20000, "timestamp": int(time.time() * 1000)})
    sig = hmac.new(secret.encode(), q.encode(), hashlib.sha256).hexdigest()
    r = _get(f"https://api.wazirx.com/sapi/v1/funds?{q}&signature={sig}", headers={"X-Api-Key": key})
    j = _json(r)
    if r.status_code != 200 or not isinstance(j, list):
        msg = (j.get("message") if isinstance(j, dict) else None) or f"HTTP {r.status_code}"
        raise E.BrokerError(f"WazirX: {msg}")
    bal = {str(x.get("asset", "")).upper(): x.get("free") for x in j}
    return _stable(bal, fx), bal


def binance_funds(key, secret, fx):
    q = urlencode({"omitZeroBalances": "true", "recvWindow": 10000, "timestamp": int(time.time() * 1000)})
    sig = hmac.new(secret.encode(), q.encode(), hashlib.sha256).hexdigest()
    r = _get(f"https://api.binance.com/api/v3/account?{q}&signature={sig}", headers={"X-MBX-APIKEY": key})
    j = _json(r)
    if r.status_code != 200:
        msg = j.get("msg") or f"HTTP {r.status_code}"
        if r.status_code == 451:
            msg = "Binance blocks requests from this server's location."
        raise E.BrokerError(f"Binance: {msg}")
    bal = {str(x.get("asset", "")).upper(): x.get("free") for x in j.get("balances", [])}
    return _stable(bal, fx), bal


def funds(broker: str, creds: dict, fx: float | None = None) -> tuple[float, dict]:
    """Available balance in ₹ for any supported broker. creds holds the fields listed in BROKERS
    (Angel One: {'session': SmartConnect}). Read-only."""
    c = {k: (v.strip() if isinstance(v, str) else v) for k, v in (creds or {}).items()}
    if broker in ("Groww", "Upstox"):
        return E.broker_funds(broker, c.get("token", ""))
    if broker == "Angel One":
        return E.broker_funds("Angel One", c.get("session"))
    spec = next((g[broker] for g in BROKERS.values() if broker in g), None)
    if not isinstance(spec, list):
        raise E.BrokerError("Choose a broker.")
    missing = [lbl for k, lbl, *_ in spec if not c.get(k)]
    if missing:
        raise E.BrokerError("Fill in: " + ", ".join(missing))
    if broker == "Zerodha":
        return zerodha_funds(c["api_key"], c["token"])
    if broker == "Dhan":
        return dhan_funds(c["token"])
    if broker == "Alpaca":
        return alpaca_funds(c["key"], c["secret"], bool(c.get("paper", True)), fx)
    if broker == "CoinDCX":
        return coindcx_funds(c["key"], c["secret"], fx)
    if broker == "WazirX":
        return wazirx_funds(c["key"], c["secret"], fx)
    if broker == "Binance":
        return binance_funds(c["key"], c["secret"], fx)
    raise E.BrokerError("Choose a broker.")


# ---------------------------------------------------------------------------
# 2. ENCRYPTED CLOUD SAVE (Supabase)
# ---------------------------------------------------------------------------
# The publishable key is meant to be public. The database only lets a request read or write the one row
# whose id matches the x-desk-id header, and the row's contents are encrypted with your sync code before
# they leave the app - so nobody (including the database owner) can read your portfolio without the code.
SUPABASE_URL = "https://edfwmklofxwxbkkycscz.supabase.co"
SUPABASE_KEY = "sb_publishable_gpwGPaqWHoLPzPGwyjeMvA_Gj46OdtC"
_SALT = b"signal-desk-v1"


class SyncError(Exception):
    pass


def sync_id(code: str) -> str:
    return hashlib.sha256(b"signaldesk:" + code.strip().encode()).hexdigest()


def _fernet(code: str):
    from cryptography.fernet import Fernet
    k = hashlib.pbkdf2_hmac("sha256", code.strip().encode(), _SALT, 200_000)
    return Fernet(base64.urlsafe_b64encode(k))


def check_code(code: str) -> str | None:
    code = (code or "").strip()
    if len(code) < 10:
        return "Use at least 10 characters - e.g. three random words. It is the only key to your data."
    return None


def cloud_save(code: str, payload: dict, url=SUPABASE_URL, key=SUPABASE_KEY):
    if requests is None:
        raise SyncError("The requests package is missing.")
    rid = sync_id(code)
    blob = _fernet(code).encrypt(json.dumps(payload, default=str).encode()).decode()
    try:
        r = requests.post(f"{url}/rest/v1/desk_store", timeout=15,
                          headers={"apikey": key, "x-desk-id": rid, "Content-Type": "application/json",
                                   "Prefer": "resolution=merge-duplicates,return=minimal"},
                          data=json.dumps({"id": rid, "data": blob, "updated_at": datetime.now(timezone.utc).isoformat()}))
    except Exception as e:
        raise SyncError(f"Could not reach the save server ({type(e).__name__}).")
    if r.status_code not in (200, 201, 204):
        raise SyncError(f"Save failed (HTTP {r.status_code}).")


def cloud_load(code: str, url=SUPABASE_URL, key=SUPABASE_KEY) -> dict | None:
    """Returns the saved data, or None when nothing is saved under this code yet."""
    if requests is None:
        raise SyncError("The requests package is missing.")
    rid = sync_id(code)
    try:
        r = requests.get(f"{url}/rest/v1/desk_store?id=eq.{rid}&select=data,updated_at", timeout=15,
                         headers={"apikey": key, "x-desk-id": rid})
    except Exception as e:
        raise SyncError(f"Could not reach the save server ({type(e).__name__}).")
    if r.status_code != 200:
        raise SyncError(f"Load failed (HTTP {r.status_code}).")
    rows = _json(r)
    if not rows:
        return None
    from cryptography.fernet import InvalidToken
    try:
        data = json.loads(_fernet(code).decrypt(rows[0]["data"].encode()))
    except InvalidToken:
        raise SyncError("Could not unlock the saved data with this code.")
    data["_saved_at"] = rows[0].get("updated_at")
    return data


def book_to_json(hold: pd.DataFrame, closed: list) -> dict:
    h = hold.dropna(how="all").copy()
    for c in h.columns:
        if pd.api.types.is_datetime64_any_dtype(h[c]):
            h[c] = h[c].dt.strftime("%Y-%m-%d")
    h = h.astype(object).where(pd.notna(h), None)
    return {"hold": h.to_dict("records"), "closed": closed}


def book_from_json(b: dict) -> tuple[pd.DataFrame, list]:
    return pd.DataFrame(b.get("hold") or []), list(b.get("closed") or [])


# ---------------------------------------------------------------------------
# 3. RESULTS DAY (earnings date)
# ---------------------------------------------------------------------------
def _one_earnings(ticker: str):
    import yfinance as yf
    try:
        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates is None and isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            dates = list(cal.loc["Earnings Date"])
        today = date.today()
        future = sorted(pd.Timestamp(d).date() for d in (dates or []) if pd.notna(d) and pd.Timestamp(d).date() >= today)
        return future[0] if future else None
    except Exception:
        return None


def fetch_earnings(symbols: list[str], suffix: str = ".NS", workers: int = 8) -> dict:
    """Next results date per symbol (only future dates; missing when Yahoo has none)."""
    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for s, d in zip(symbols, ex.map(lambda s: _one_earnings(s + suffix), symbols)):
            if d:
                out[s] = d
    return out


def earnings_note(d, today=None) -> str | None:
    if not d:
        return None
    today = today or date.today()
    n = (d - today).days
    if n < 0 or n > 14:
        return None
    when = "today" if n == 0 else ("tomorrow" if n == 1 else f"in {n} days ({d.strftime('%d %b')})")
    return f"📅 Results {when} - prices can jump or fall sharply on results day"


# ---------------------------------------------------------------------------
# 4. INTRADAY PRICES
# ---------------------------------------------------------------------------
def fetch_intraday(ticker: str, interval: str = "5m") -> pd.DataFrame | None:
    """5-minute (last 5 days) or 15-minute (last month) candles in the exchange's local time."""
    import yfinance as yf
    period = {"5m": "5d", "15m": "1mo"}.get(interval, "5d")
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)        # keep exchange-local clock time
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    day = df.index.normalize()
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    vol = df["Volume"].astype(float).where(df["Volume"] > 0)       # crypto / index volume can be 0
    df["VWAP"] = (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()
    return df


# ---------------------------------------------------------------------------
# 5. TAX ESTIMATE (India, tax year 2026-27 rules)
# ---------------------------------------------------------------------------
LTCG_EXEMPT = 125_000
NON_EQUITY_ETF = {"Gold & silver", "International", "Debt / cash"}


def tax_type(market: str, category: str, days_held: int | None, same_day: bool) -> tuple[str, float | None]:
    """(tax type, rate or None for 'your slab rate')."""
    if market in ("crypto", "meme"):
        return "Crypto (VDA) - flat 30%", 0.30
    if same_day and market in ("india", "etf"):
        return "Intraday (speculative income) - slab rate", None
    non_equity = market == "foreign" or (market == "etf" and category in NON_EQUITY_ETF)
    if days_held is None:
        return "No buy date - counted as short-term", (None if non_equity else 0.20)
    if non_equity:
        return ("Long-term (>24 months) - 12.5%", 0.125) if days_held > 730 else ("Short-term (≤24 months) - slab rate", None)
    return ("Long-term (>12 months) - 12.5%", 0.125) if days_held > 365 else ("Short-term (≤12 months) - 20%", 0.20)


def _d(v):
    try:
        t = pd.to_datetime(v, dayfirst=True)
        return None if pd.isna(t) else t.date()
    except Exception:
        return None


def tax_report(closed: list[dict], market: str, categories: dict | None = None, slab: float = 0.30) -> tuple[pd.DataFrame, dict]:
    """Classify every closed trade and estimate tax. Returns (rows, summary)."""
    rows = []
    for t in closed:
        bd, sd = _d(t.get("Buy date")), _d(t.get("Exit date"))
        days = (sd - bd).days if (bd and sd) else None
        kind, rate = tax_type(market, (categories or {}).get(t.get("Symbol"), ""), days, bool(bd and sd and bd == sd))
        rows.append({"Symbol": t.get("Symbol"), "Buy date": bd, "Sell date": sd, "Days held": days,
                     "Gain ₹": float(t.get("P&L ₹") or 0), "Tax type": kind, "_rate": rate})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, {"tax": 0.0, "groups": pd.DataFrame()}
    tax = 0.0
    groups = []
    for kind, g in df.groupby("Tax type", sort=False):
        gain = g["Gain ₹"].sum()
        rate = g["_rate"].iloc[0]
        rate = None if rate is None or pd.isna(rate) else float(rate)
        if kind.startswith("Crypto"):
            taxable = g.loc[g["Gain ₹"] > 0, "Gain ₹"].sum()          # crypto losses can't be set off
        elif kind.startswith("Long-term (>12"):
            taxable = max(0.0, gain - LTCG_EXEMPT)
        else:
            taxable = max(0.0, gain)
        r = slab if rate is None else rate
        t = taxable * r * 1.04                                       # + 4% health & education cess
        tax += t
        groups.append({"Tax type": kind, "Trades": len(g), "Net gain ₹": gain, "Taxable ₹": taxable,
                       "Rate": f"{r:.1%}" + (" (your slab)" if rate is None else ""), "Est. tax ₹": t})
    return df.drop(columns="_rate"), {"tax": tax, "groups": pd.DataFrame(groups)}


# ---------------------------------------------------------------------------
# 6. TELEGRAM
# ---------------------------------------------------------------------------
def telegram_send(token: str, chat_id: str, text: str) -> bool:
    if requests is None or not token or not chat_id:
        return False
    for i in range(0, len(text), 3900):                     # Telegram limit is 4096 chars
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=15,
                              data={"chat_id": chat_id, "text": text[i:i + 3900], "parse_mode": "HTML",
                                    "disable_web_page_preview": "true"})
            if r.status_code != 200:
                return False
        except Exception:
            return False
    return True

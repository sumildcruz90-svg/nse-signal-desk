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
import re
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from urllib.parse import quote, urlencode

import numpy as np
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
def fetch_intraday(ticker: str, interval: str = "5m", period: str | None = None) -> pd.DataFrame | None:
    """5-minute (last 5 days) or 15-minute (last month) candles in the exchange's local time.
    `period` overrides the length (Yahoo keeps 5-minute candles for about 60 days)."""
    import yfinance as yf
    period = period or {"5m": "5d", "15m": "1mo"}.get(interval, "5d")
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


# ---------------------------------------------------------------------------
# 7. LOGIN (Supabase Auth: email link or GitHub, PKCE flow) + PER-USER PORTFOLIO
# ---------------------------------------------------------------------------
APP_URL = "https://nse-signal-desk.streamlit.app/"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    pass


def _auth_post(path, body, token=None, url=SUPABASE_URL, key=SUPABASE_KEY):
    if requests is None:
        raise AuthError("The requests package is missing.")
    h = {"apikey": key, "Content-Type": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    try:
        r = requests.post(f"{url}/auth/v1/{path}", json=body, headers=h, timeout=15)
    except Exception as e:
        raise AuthError(f"Could not reach the login server ({type(e).__name__}).")
    j = _json(r)
    if r.status_code >= 300:
        msg = (j.get("msg") or j.get("error_description") or j.get("message") or j.get("error")
               if isinstance(j, dict) else None) or f"HTTP {r.status_code}"
        if r.status_code == 429:
            msg = "Too many login emails were sent recently - wait a few minutes, or log in with GitHub."
        raise AuthError(str(msg))
    return j


def pkce_pair() -> tuple[str, str]:
    """(code_verifier, code_challenge) for the PKCE login flow."""
    v = secrets.token_urlsafe(48)
    c = base64.urlsafe_b64encode(hashlib.sha256(v.encode()).digest()).rstrip(b"=").decode()
    return v, c


def github_login_url(challenge: str, redirect: str, url=SUPABASE_URL) -> str:
    return f"{url}/auth/v1/authorize?" + urlencode({"provider": "github", "redirect_to": redirect,
                                                    "code_challenge": challenge, "code_challenge_method": "s256"})


def email_login(email: str, challenge: str, redirect: str):
    """Send a one-click login link to this email (creates the account on first use)."""
    email = (email or "").strip().lower()
    if not EMAIL_RE.match(email):
        raise AuthError("Enter a valid email address.")
    _auth_post(f"otp?redirect_to={quote(redirect, safe='')}",
               {"email": email, "create_user": True, "code_challenge": challenge, "code_challenge_method": "s256"})


def _session(j) -> dict:
    if not isinstance(j, dict) or not j.get("access_token"):
        raise AuthError("Login failed - try again.")
    u = j.get("user") or {}
    meta = u.get("user_metadata") or {}
    return {"access_token": j["access_token"], "refresh_token": j.get("refresh_token"),
            "expires_at": time.time() + float(j.get("expires_in") or 3600),
            "user_id": u.get("id"), "email": u.get("email") or meta.get("email") or "",
            "name": meta.get("user_name") or meta.get("full_name") or meta.get("name") or ""}


def exchange_code(code: str, verifier: str) -> dict:
    return _session(_auth_post("token?grant_type=pkce", {"auth_code": code, "code_verifier": verifier}))


def refresh_session(refresh_token: str) -> dict:
    return _session(_auth_post("token?grant_type=refresh_token", {"refresh_token": refresh_token}))


def sign_out(access_token: str):
    try:
        _auth_post("logout", {}, token=access_token)
    except AuthError:
        pass


def _rest_headers(sess, key=SUPABASE_KEY):
    return {"apikey": key, "Authorization": f"Bearer {sess['access_token']}", "Content-Type": "application/json"}


def load_portfolio(sess, url=SUPABASE_URL) -> dict | None:
    """This user's saved data (only their own row is readable), or None for a new account."""
    try:
        r = requests.get(f"{url}/rest/v1/portfolios?select=data,updated_at&user_id=eq.{sess['user_id']}",
                         headers=_rest_headers(sess), timeout=15)
    except Exception as e:
        raise SyncError(f"Could not reach the save server ({type(e).__name__}).")
    if r.status_code != 200:
        raise SyncError(f"Could not load your portfolio (HTTP {r.status_code}).")
    rows = _json(r)
    return rows[0]["data"] if rows else None


def save_portfolio(sess, data: dict, url=SUPABASE_URL):
    try:
        r = requests.post(f"{url}/rest/v1/portfolios", timeout=15,
                          headers={**_rest_headers(sess), "Prefer": "resolution=merge-duplicates,return=minimal"},
                          data=json.dumps({"user_id": sess["user_id"], "data": data,
                                           "updated_at": datetime.now(timezone.utc).isoformat()}, default=str))
    except Exception as e:
        raise SyncError(f"Could not reach the save server ({type(e).__name__}).")
    if r.status_code not in (200, 201, 204):
        raise SyncError(f"Save failed (HTTP {r.status_code}).")


# ---------------------------------------------------------------------------
# 8. EXCHANGE HOLIDAYS (weekday closures)
# ---------------------------------------------------------------------------
# NSE 2026: exchange circular NSE/FAOP/71777 + the 15 Jan election holiday. NSE 2027: TENTATIVE (the exchange
# had not published it in Dec 2026) - replace with the official circular when it is out.
# NYSE 2026-2027: NYSE holiday calendar.
HOLIDAYS = {
    "india": {date(2026, 1, 15), date(2026, 1, 26), date(2026, 3, 3), date(2026, 3, 26), date(2026, 3, 31),
              date(2026, 4, 3), date(2026, 4, 14), date(2026, 5, 1), date(2026, 5, 28), date(2026, 6, 26),
              date(2026, 9, 14), date(2026, 10, 2), date(2026, 10, 20), date(2026, 11, 10), date(2026, 11, 24),
              date(2026, 12, 25),
              date(2027, 1, 26), date(2027, 3, 10), date(2027, 3, 22), date(2027, 3, 26), date(2027, 4, 15),
              date(2027, 4, 19), date(2027, 5, 17), date(2027, 6, 16), date(2027, 10, 29)},
    "us": {date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
           date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
           date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31),
           date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24)},
}
HOLIDAY_REGION = {"india": "india", "etf": "india", "foreign": "us"}


def is_holiday(market: str, d) -> bool:
    reg = HOLIDAY_REGION.get(market)
    return bool(reg) and d in HOLIDAYS[reg]


# ---------------------------------------------------------------------------
# 9. LIVE TRACK RECORD (signals recorded when they happen, scored afterwards)
# ---------------------------------------------------------------------------
TRACK_DAYS = 20          # a recorded signal is closed after 20 trading days if neither stop nor target was hit


def track_add(track: list, mkt: str, r) -> bool:
    key = f"{mkt}|{r.symbol}|{r.asof}"
    if any(t.get("key") == key for t in track):
        return False
    track.append({"key": key, "market": mkt, "symbol": r.symbol, "signal": r.signal, "score": round(r.score),
                  "date": str(r.asof), "entry": float(r.price), "stop": float(r.stop), "target": float(r.target1),
                  "status": "open", "exit_date": None, "exit": None, "ret": 0.0, "days": 0})
    return True


def track_update(track: list, mkt: str, ind: dict):
    """Score open signals of this market on the daily bars after the signal day.
    Stop is checked before target inside a day (the cautious assumption)."""
    for t in track:
        if t["market"] != mkt or t["status"] != "open" or t["symbol"] not in ind:
            continue
        df = ind[t["symbol"]]
        after = df[df.index.date > date.fromisoformat(t["date"])].iloc[:TRACK_DAYS]
        t["days"] = len(after)
        for ts, b in after.iterrows():
            if b["Low"] <= t["stop"]:
                px = min(t["stop"], float(b["Open"]))
                t.update(status="stop", exit=px, exit_date=str(ts.date()))
                break
            if b["High"] >= t["target"]:
                px = max(t["target"], float(b["Open"]))
                t.update(status="target", exit=px, exit_date=str(ts.date()))
                break
        else:
            last = after.iloc[-1] if len(after) else None
            if last is not None and len(after) >= TRACK_DAYS:
                t.update(status="timeout", exit=float(last["Close"]), exit_date=str(last.name.date()))
            elif last is not None:
                t["exit"] = float(df["Close"].iloc[-1])
        if t.get("exit"):
            t["ret"] = round((t["exit"] / t["entry"] - 1) * 100, 2)


def track_summary(track: list, market: str | None = None) -> dict:
    rows = [t for t in track if market is None or t["market"] == market]
    closed = [t for t in rows if t["status"] != "open"]
    wins = [t for t in closed if t["ret"] > 0]
    return {"signals": len(rows), "closed": len(closed), "open": len(rows) - len(closed),
            "win_rate": len(wins) / len(closed) if closed else None,
            "avg_ret": sum(t["ret"] for t in closed) / len(closed) if closed else None,
            "target": sum(t["status"] == "target" for t in closed), "stop": sum(t["status"] == "stop" for t in closed)}


# ---------------------------------------------------------------------------
# 10. TELEGRAM ALERTS FOR EVERY ACCOUNT (one bot; each person links their own chat)
# ---------------------------------------------------------------------------
BOT_USERNAME = "signaldesk_sumil_alerts_bot"


def _rest(method, path, sess=None, service_key=None, body=None, prefer=None, url=SUPABASE_URL):
    """Database call as the logged-in user (sess) or as the alert robot (service_key, server side only)."""
    if requests is None:
        raise SyncError("The requests package is missing.")
    if service_key:
        h = {"apikey": service_key, "Content-Type": "application/json"}
        if not service_key.startswith("sb_secret_"):
            h["Authorization"] = f"Bearer {service_key}"
    else:
        h = _rest_headers(sess)
    if prefer:
        h["Prefer"] = prefer
    try:
        r = requests.request(method, f"{url}/rest/v1/{path}", headers=h, timeout=20,
                             data=None if body is None else json.dumps(body, default=str))
    except Exception as e:
        raise SyncError(f"Could not reach the database ({type(e).__name__}).")
    if r.status_code >= 300:
        raise SyncError(f"Database error (HTTP {r.status_code}).")
    return _json(r) if r.text else None


def get_alert_link(sess) -> dict | None:
    rows = _rest("GET", f"alert_links?select=link_code,chat_id,markets,linked_at&user_id=eq.{sess['user_id']}", sess)
    return rows[0] if rows else None


def save_alert_link(sess, **fields) -> dict | None:
    fields = {**fields, "user_id": sess["user_id"], "updated_at": datetime.now(timezone.utc).isoformat()}
    rows = _rest("POST", "alert_links", sess, body=fields, prefer="resolution=merge-duplicates,return=representation")
    return rows[0] if rows else None


def new_link_code() -> str:
    return secrets.token_urlsafe(18)


def get_track(sess) -> tuple[list, str | None]:
    """The live track record, shared by every account."""
    rows = _rest("GET", "app_state?select=data,updated_at&key=eq.track", sess)
    if not rows:
        return [], None
    d = rows[0]["data"] or {}
    return d.get("track", []), d.get("updated")


def tg_updates(token: str, offset: int | None = None) -> list:
    if requests is None or not token:
        return []
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=20,
                         params={"timeout": 0, "allowed_updates": json.dumps(["message"]),
                                 **({"offset": offset} if offset else {})})
        return (_json(r) or {}).get("result", []) if r.status_code == 200 else []
    except Exception:
        return []


def tg_start_codes(updates: list) -> list[tuple[int, str, int]]:
    """(chat_id, command, update_id) for /start <code> and /stop messages sent to the bot."""
    out = []
    for u in updates:
        m = u.get("message") or {}
        text = (m.get("text") or "").strip()
        chat = (m.get("chat") or {}).get("id")
        if chat and text.startswith("/start "):
            code = text.split(maxsplit=1)[1].strip()
            if re.fullmatch(r"[A-Za-z0-9_-]{16,64}", code):      # only codes in the format the website makes
                out.append((chat, code, u["update_id"]))
        elif chat and text.split("@")[0] in ("/stop", "/unlink"):
            out.append((chat, "/stop", u["update_id"]))
    return out


def tg_find_start(token: str, code: str) -> int | None:
    """Chat id of whoever tapped Start on this person's link (not yet confirmed to Telegram)."""
    for chat, cmd, _ in tg_start_codes(tg_updates(token)):
        if cmd == code:
            return chat
    return None


# ---------------------------------------------------------------------------------------------------------------
# 11. Trade simulator - 10,000 replays of the next 20 trading days before a buy is suggested
#     (the "Time Machine" method from github.com/Jakeschincariol/day-trader-skill, MIT, adapted from 5-minute
#     bars to daily candles). Each replay starts at the entry and builds each following day from a randomly drawn
#     real day of this stock's own history (open/high/low/close as ratios to the previous close). Day by day it
#     checks the stop first, then the target; a day that touches both counts as the stop. A gap through either
#     level exits at that day's open. Built from past prices: odds, not a prediction.
# ---------------------------------------------------------------------------------------------------------------
SIM_RUNS = 10_000
SIM_DAYS = TRACK_DAYS
SIM_MIN_HISTORY = 120


def sim_ratios(df, lookback=500):
    """(n, 4) array of open/high/low/close divided by the previous close, from the last `lookback` daily candles."""
    d = df[["Open", "High", "Low", "Close"]].astype(float).dropna().tail(lookback + 1)
    prev = d["Close"].shift(1)
    r = d[["Open", "High", "Low", "Close"]].div(prev, axis=0).iloc[1:]
    r = r[(r > 0).all(axis=1) & np.isfinite(r).all(axis=1)]
    # a bad print should not become a replayed day: keep each day's own high >= open/close >= low
    r = r[(r["High"] >= r[["Open", "Close"]].max(axis=1) - 1e-9) & (r["Low"] <= r[["Open", "Close"]].min(axis=1) + 1e-9)]
    return r.to_numpy()


def simulate_trade(ratios, entry, stop, target, runs=SIM_RUNS, days=SIM_DAYS, seed=19):
    """Replays the trade `runs` times. Returns a dict with the odds, R per run and the paths for charts,
    or None when there is too little history or the plan makes no sense (stop not below entry < target)."""
    ratios = np.asarray(ratios, dtype=float)
    if len(ratios) < SIM_MIN_HISTORY or not (stop < entry < target):
        return None
    rng = np.random.default_rng(seed)
    pick = ratios[rng.integers(0, len(ratios), size=(runs, days))]          # (runs, days, 4)
    return _replay(pick, entry, stop, target, seed, int(len(ratios)))


def _replay(pick, entry, stop, target, seed, history):
    """Shared core: walks every run step by step (stop checked before target) and summarises the outcomes."""
    runs, days = pick.shape[0], pick.shape[1]
    close = entry * np.cumprod(pick[:, :, 3], axis=1)
    prev = np.concatenate([np.full((runs, 1), entry), close[:, :-1]], axis=1)
    o, h, l = prev * pick[:, :, 0], prev * pick[:, :, 1], prev * pick[:, :, 2]
    gap_s, gap_t = o <= stop, o >= target
    hit_s, hit_t = l <= stop, h >= target
    any_ = gap_s | gap_t | hit_s | hit_t
    done = any_.any(axis=1)
    day = np.where(done, any_.argmax(axis=1), days - 1)
    rows = np.arange(runs)
    o_d, gs, gt, hs = o[rows, day], gap_s[rows, day], gap_t[rows, day], hit_s[rows, day]
    exit_px = np.where(~done, close[rows, day],
               np.where(gs, o_d, np.where(gt, o_d, np.where(hs, stop, target))))
    outcome = np.where(~done, "open", np.where(gs | (~gt & hs), "stop", "target"))
    risk = entry - stop
    r_mult = (exit_px - entry) / risk
    tgt_r = (target - entry) / risk
    pt, ps = float((outcome == "target").mean()), float((outcome == "stop").mean())
    po = 1.0 - pt - ps
    green = float(((outcome == "target") | ((outcome == "open") & (exit_px > entry))).mean())
    decided = pt + ps
    need = 1.0 / (1.0 + tgt_r)                                   # break-even share of decided runs at this target R
    got = pt / decided if decided else 0.0
    gap = (got - need) * 100
    side = "target" if gap > 0 else "stop"
    if decided == 0:
        verdict = "No replay reached the stop or the target in time"
    elif abs(gap) < 5:
        verdict = "Close to a coin flip" if abs(tgt_r - 1) < 0.05 else "Close to break-even"
    elif abs(gap) < 15:
        verdict = f"Leans toward the {side}"
    else:
        verdict = f"Strongly toward the {side}"
    pct = np.percentile(close, [5, 25, 50, 75, 95], axis=0)
    return {"runs": runs, "days": days, "seed": seed, "history_days": history,
            "entry": entry, "stop": stop, "target": target, "target_r": tgt_r,
            "p_target": pt, "p_stop": ps, "p_open": po, "p_green": green, "avg_r": float(r_mult.mean()),
            "need": need, "got": got, "verdict": verdict, "favourable": decided > 0 and gap >= 5,
            "exit_px": exit_px, "exit_day": day + 1, "outcome": outcome, "r": r_mult,
            "final_pct": np.percentile(exit_px, [5, 50, 95]), "fan": pct, "sample": close[:200]}


# ---- intraday version: 5-minute bars, the rest of one session ---------------------------------------------------
SIM_MIN_DAYS_INTRADAY = 10


def intraday_pools(df):
    """5-minute bars as ratios to the previous bar's close (the first bar of a day: to the previous day's last close),
    grouped by clock time ('09:15', '09:20' ...). Returns (pools, number of days of history)."""
    d = df[["Open", "High", "Low", "Close"]].astype(float).dropna()
    prev = d["Close"].shift(1)
    r = d.div(prev, axis=0).iloc[1:]
    ok = (r > 0).all(axis=1) & np.isfinite(r).all(axis=1) & \
         (r["High"] >= r[["Open", "Close"]].max(axis=1) - 1e-9) & (r["Low"] <= r[["Open", "Close"]].min(axis=1) + 1e-9)
    r = r[ok]
    slots = r.index.strftime("%H:%M")
    pools = {k: g.to_numpy() for k, g in r.groupby(slots)}
    return pools, int(pd.Index(d.index.normalize()).nunique())


def simulate_intraday(pools, times, entry, stop, target, history_days, runs=SIM_RUNS, seed=19):
    """Replays the rest of a session from a buy at the open of the first bar in `times`: for each clock time, every run
    draws a real 5-minute bar from that same time of day on a random past day. Exits at the stop or target (stop checked first, a gap through either exits
    at the bar's open), otherwise sells at the close of the last bar. None if the history or plan is not usable."""
    if history_days < SIM_MIN_DAYS_INTRADAY or not times or not (stop < entry < target):
        return None
    allbars = np.concatenate(list(pools.values())) if pools else np.empty((0, 4))
    if len(allbars) < 200:
        return None
    rng = np.random.default_rng(seed)
    pick = np.empty((runs, len(times), 4))
    for j, tm in enumerate(times):
        pool = pools.get(tm)
        if pool is None or len(pool) < 10:            # a thin time slot borrows from all bars
            pool = allbars
        pick[:, j, :] = pool[rng.integers(0, len(pool), size=runs)]
    # you buy at the open of the first bar, so its jump from the previous close (the overnight gap at 9:15)
    # has already happened: measure that bar from its own open
    pick[:, 0, :] = pick[:, 0, :] / pick[:, 0, 0:1]
    out = _replay(pick, entry, stop, target, seed, history_days)
    out["times"] = list(times)
    return out

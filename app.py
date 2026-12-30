"""
NSE Stock Signal App - Streamlit UI
Run:  streamlit run app.py
"""
import os
import hashlib
import html
import json
import math
import re
import secrets
import time
from zoneinfo import ZoneInfo
from datetime import date, datetime, time as dtime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import engine as E
import extras as X
import ui as UI
import options as OP
import mf as MF

st.set_page_config(page_title="Candlewick", page_icon=":material/candlestick_chart:", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap');
.block-container{padding-top:4rem;max-width:1440px}
/* columns wrap instead of squeezing on medium screens */
[data-testid="stMain"] [data-testid="stHorizontalBlock"]{flex-wrap:wrap}
[data-testid="stMain"] [data-testid="stColumn"]{min-width:min(140px,100%)}
[data-testid="stMain"] [data-testid="stColumn"]:has(.c-top){min-width:min(240px,100%)}
.mono{font-family:"IBM Plex Mono",ui-monospace,monospace;font-variant-numeric:tabular-nums}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
.small{font-size:13px;color:#a1a1a6}
.muted{color:#85858b}
/* primary buttons: off-white with dark text, never an alarm colour */
[data-testid="stBaseButton-primary"],[data-testid="stBaseLinkButton-primary"]{background:#ededed;color:#141415;
  border:1px solid #ededed;box-shadow:inset 0 1px 0 rgba(255,255,255,.4)}
[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseLinkButton-primary"]:hover{background:#ffffff;
  color:#141415;border-color:#ffffff}
[data-testid="stBaseButton-primary"]:active{transform:scale(.98)}
[data-testid="stBaseButton-primary"] p,[data-testid="stBaseLinkButton-primary"] p{color:#141415;font-weight:500}
button{transition:background-color .15s cubic-bezier(.22,1,.36,1),border-color .15s cubic-bezier(.22,1,.36,1)}
/* signal tags */
.sig{display:inline-block;padding:0 8px;border-radius:6px;font-size:12px;line-height:20px;font-weight:500;white-space:nowrap}
.SB{background:rgba(76,195,138,.18);color:#4cc38a}.B{background:rgba(76,195,138,.08);color:#4cc38a}
.H{background:rgba(237,237,237,.06);color:#a1a1a6}.S{background:rgba(229,72,77,.12);color:#e5484d}
/* signal card */
.c-top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.c-sym{font-weight:500;font-size:15px;letter-spacing:.01em}
.c-name{font-size:13px;color:#85858b;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c-score{display:flex;flex-wrap:wrap;align-items:baseline;column-gap:8px;margin-top:12px}
.c-big{font-size:28px;line-height:1;font-weight:500}
.c-lab{font-size:13px;color:#a1a1a6}
.c-parts{font-size:12px;color:#85858b;margin-left:auto;white-space:nowrap}
.c-since{font-size:13px;color:#a1a1a6;margin-top:8px}
.c-since.new{color:#ededed}
.dot{display:inline-block;width:6px;height:6px;border-radius:3px;margin-right:8px;vertical-align:2px;background:#85858b}
.c-since.new .dot{background:#d9a441}
.dot.pos{background:#4cc38a}.dot.neg{background:#e5484d}.dot.amb{background:#d9a441}
/* the price ladder: entry, stop, targets on one hairline rule */
.ladder{margin:12px 0 0;display:flex;flex-direction:column;gap:2px}
.ladder div{display:flex;justify-content:space-between;align-items:baseline;gap:12px;padding:4px 0 4px 10px;
  border-left:2px solid rgba(237,237,237,.12);font-size:13px}
.ladder span{color:#85858b;white-space:nowrap}
.ladder b{font-weight:400;font-variant-numeric:tabular-nums;color:#ededed;text-align:right;white-space:nowrap}
.ladder .st{border-left-color:#e5484d}.ladder .st b{color:#e5484d}
.ladder .tg{border-left-color:#4cc38a}.ladder .tg b{color:#4cc38a}
.c-foot{font-size:12px;color:#85858b;margin:12px 0 4px}
.c-warn{font-size:12px;color:#d9a441;margin-top:4px}
.c-sim{font-size:13px;color:#ededed;margin-top:12px;line-height:1.5}
.c-sim-n{display:block;font-size:12px;color:#85858b;margin-left:14px}
[class*="st-key-hidden_"]{display:none}
</style>""", unsafe_allow_html=True)
UI.apply()          # the terminal-style skin (display only) goes on top of the base styles above


def _flag(name, default):
    """On/off setting from Streamlit secrets (true/false, 1/0, on/off); `default` when it isn't set."""
    try:
        v = st.secrets.get(name, default)
    except Exception:
        v = default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


# Guest mode: people can use the app without signing in. Guests get a private, temporary session: nothing is
# read from or written to the database, and nothing survives closing the tab. Sign-in still works for saved
# accounts. To require sign-in again, set GUEST_MODE = "false" in Streamlit secrets (no code change needed).
GUEST_MODE = _flag("GUEST_MODE", True)

# Plotly: scroll wheel zooms, drag pans, double-click resets
CHART_CONFIG = {"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
ZOOM_HINT = "Scroll to zoom in/out · drag to move · double-click to reset"

SIG_CLASS = {"STRONG BUY": "SB", "BUY": "B", "HOLD / WATCH": "H", "SELL / EXIT": "S"}


SIG_WORD = {"STRONG BUY": "Strong buy", "BUY": "Buy", "HOLD / WATCH": "Hold", "SELL / EXIT": "Exit"}


def badge(sig):
    return f"<span class='sig {SIG_CLASS.get(sig, 'H')}'>{SIG_WORD.get(sig, sig)}</span>"


def plain(s):
    """Drop a leading emoji (and the space after it) from labels that come from other modules."""
    return re.sub(r"^[^\w₹(]+\s*", "", s or "")


def _esc(s):
    """Outside text (news titles, sources) shown inside HTML: no tags, no markdown link tricks."""
    return html.escape(str(s or "")).replace("[", "&#91;").replace("]", "&#93;")


def mood_dot(s):
    return f"<span class='dot {'pos' if s > 0.15 else ('neg' if s < -0.15 else '')}'></span>"


# ---------------------------------------------------------------- login (everyone signs in; each account has its own data)
@st.cache_resource
def _pending_logins():
    """Login id -> (PKCE code verifier, time). Kept on the server so an email link opened on another device works."""
    return {}


def _start_login():
    v, c = X.pkce_pair()
    lid = secrets.token_urlsafe(12)
    pend, now = _pending_logins(), time.time()
    for k in [k for k, (_, t) in list(pend.items()) if now - t > 3600]:
        pend.pop(k, None)
    pend[lid] = (v, now)
    return {"challenge": c, "redirect": X.APP_URL + "?lg=" + lid}


def logout():
    a = st.session_state.get("auth")
    if a:
        X.sign_out(a["access_token"])
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.session_state.forget_login = True       # also wipe the saved login on this device


# Remembers the login on this device (browser storage), so people stay logged in until they press Log out.
# Only the login's renewal token is kept; it is swapped for a fresh one every time it is used.
KEEP_JS = """
export default function ({ data, setTriggerValue }) {
  const K = "signal_desk_login";
  let s = null;
  try { s = window.localStorage; } catch (e) { s = null; }
  if (!data) return;
  if (typeof data.save === "string" && s) {
    try { if (data.save) { s.setItem(K, data.save); } else { s.removeItem(K); } } catch (e) {}
  }
  if (data.read) {
    let v = "";
    try { v = (s && s.getItem(K)) || ""; } catch (e) { v = ""; }
    setTriggerValue("token", v);
  }
}
"""
_v2 = getattr(st.components, "v2", None)
_keeper = _v2.component("signal_desk_keeper", js=KEEP_JS) if _v2 else None


def keep_login(save=None, read=False, key="keeper"):
    if _keeper is None:
        return None
    return _keeper(key=key, data={"save": save, "read": read}, height=0,
                   on_token_change=(lambda: None) if read else None)


_qp = st.query_params
if "lg" in _qp:                                   # back from GitHub or from the email link
    _ent = _pending_logins().pop(_qp.get("lg"), None)
    if _qp.get("code") and _ent:
        try:
            st.session_state.auth = X.exchange_code(_qp.get("code"), _ent[0])
        except X.AuthError as e:
            st.session_state.auth_err = f"Login failed: {e}"
    elif _qp.get("error_description") or _qp.get("error"):
        st.session_state.auth_err = "Login failed: " + str(_qp.get("error_description") or _qp.get("error")).replace("+", " ")
    else:
        st.session_state.auth_err = "That login link has expired or was already used - please log in again."
    st.query_params.clear()


def ensure_fresh():
    """Renew the login a little before it expires (logins last an hour; renewal is automatic)."""
    a = st.session_state.get("auth")
    if a and a["expires_at"] - time.time() < 120:
        try:
            st.session_state.auth = X.refresh_session(a["refresh_token"])
        except X.AuthError:
            st.session_state.auth = None
    return st.session_state.get("auth")


ensure_fresh()

if not st.session_state.get("auth"):
    if st.session_state.pop("forget_login", False):
        keep_login(save="", key="keeper_clear")
        st.session_state.restore_done = True
    elif not st.session_state.get("restore_done"):
        _res = keep_login(read=True, key="keeper_read")
        _tok = getattr(_res, "token", None) if _res is not None else ""
        if _tok is not None:                             # the browser has answered (or can't store logins)
            st.session_state.restore_done = True
            if _tok:
                try:
                    st.session_state.auth = X.refresh_session(_tok)
                    st.rerun()
                except X.AuthError:
                    st.session_state.forget_login = True     # expired or revoked - forget it
                    st.rerun()
if not st.session_state.get("auth") and not (GUEST_MODE and not st.session_state.get("want_login")):
    UI.hero("Market signals · risk-sized trades · backtests", None, "Sign in to start")
    _lp_left, _lp_right = st.container(key="lp_wrap").columns([3, 2], gap="large")
    with _lp_left:
        _feats = UI.landing_top()
    _lp_box = _lp_right.container(border=True)
    _lp_box.markdown("#### Sign in to Candlewick")
    _lp_box.caption("Log in to see today's signals and keep your own portfolio, watchlist and trade history.")
    if "login_link" not in st.session_state:
        st.session_state.login_link = _start_login()
    _ll = st.session_state.login_link
    if st.session_state.get("auth_err"):
        _lp_box.error(st.session_state.auth_err)
    l1, l2 = _lp_box, _lp_box
    with l1:
        st.markdown("##### With GitHub")
        st.link_button("Continue with GitHub", X.github_login_url(_ll["challenge"], _ll["redirect"]),
                       type="primary", width="stretch")
        st.caption("Opens GitHub in a new tab and brings you back here, logged in.")
    with l2:
        st.markdown("##### With email")
        with st.form("email_login", border=False):
            _em = st.text_input("Email address", placeholder="you@example.com")
            if st.form_submit_button("Email me a login link", width="stretch"):
                try:
                    X.email_login(_em, _ll["challenge"], _ll["redirect"])
                    st.success(f"Login link sent to **{_em.strip()}**. Open it on this or any device - "
                               "it logs you in there. Check spam if it doesn't arrive in a minute.")
                except X.AuthError as e:
                    st.error(str(e))
    _lp_box.caption("You stay logged in on this device until you press Log out. Educational tool, not investment advice.")
    if GUEST_MODE:
        _lp_box.button("Continue as guest", width="stretch", on_click=lambda: st.session_state.update(want_login=False))
    UI.landing_features(_feats)
    UI.footer()
    st.stop()

GUEST = not st.session_state.get("auth")          # only possible when GUEST_MODE is on
if GUEST:
    # a random id for this browser session only - never a real account, never sent to the database
    st.session_state.setdefault("guest_id", "guest-" + secrets.token_hex(8))
    AUTH = {"user_id": st.session_state.guest_id, "guest": True, "name": "Guest"}
else:
    AUTH = st.session_state.auth
    keep_login(save=AUTH["refresh_token"], key="keeper_save")   # renewal tokens rotate, so store the latest one

# ---------------------------------------------------------------- market switcher (each market is its own section)
def _hero_status():
    """Open / closed light for the brand bar (display only; the app's own market_open() still decides refreshes)."""
    k = st.session_state.get("market") or "india"
    m_ = E.MARKETS.get(k, E.MARKETS["india"])
    now = datetime.now(E.IST)
    if m_["hours"] is None:
        return True, "CRYPTO · LIVE 24/7", now
    tz, a, b = m_["hours"]
    t = now.astimezone(ZoneInfo(tz))
    k2 = k if k in E.MARKETS else "india"
    is_open = t.weekday() < 5 and not X.is_holiday(k2, t.date()) and dtime(*a) <= t.time() <= dtime(*b)
    name = "NYSE / NASDAQ" if k == "foreign" else "NSE"
    return is_open, f"{name} · {'MARKET OPEN' if is_open else 'MARKET CLOSED'}", now


UI.hero("Market signals · risk-sized trades · 10,000-run simulations", *_hero_status())
mkt = st.segmented_control("Market", list(E.MARKETS) + ["options", "funds"],
                           format_func=lambda k: {"options": "Options", "funds": "Mutual funds"}.get(k) or plain(E.MARKETS[k]["label"]),
                           key="market", default="india", label_visibility="collapsed") or "india"
OPTIONS = mkt == "options"              # Nifty 50 / Sensex options: their own page, sharing the Indian sidebar
FUNDS = mkt == "funds"                  # mutual funds: their own page too
M = E.MARKETS["india"] if (OPTIONS or FUNDS) else E.MARKETS[mkt]
FRAC, SMALL = M["fractional"], M["small"]          # crypto can be bought in fractions; memecoins cost fractions of ₹1
BENCH_NAME, VIX_NAME = M["bench_name"], M["vix_name"]
BENCH_THE = BENCH_NAME if M["kind"] == "crypto" else "the " + BENCH_NAME   # "holding Bitcoin" / "holding the Nifty 50"
UNIT = {"stock": "stocks", "etf": "ETFs", "crypto": "coins"}[M["kind"]]
PXF = "₹%.6g" if SMALL else "₹%.2f"                # table price format


def PXS(v):                                          # styler price format
    return "—" if pd.isna(v) else "₹" + E.px(v)


def qround(x):
    """Whole shares/ETF units/memecoins; crypto down to 0.0001 of a coin."""
    return math.floor(x * 1e4) / 1e4 if FRAC else int(x)


def fq(q):
    return (f"{q:,.4f}".rstrip("0").rstrip(".") if FRAC else f"{int(q):,}")


# ---------------------------------------------------------------- sidebar
# ---------------------------------------------------------------- broker connection (read-only balance)
def _secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


UPSTOX_CFG = {"key": _secret("UPSTOX_API_KEY"), "secret": _secret("UPSTOX_API_SECRET"),
              "redirect": _secret("UPSTOX_REDIRECT_URI", "https://nse-signal-desk.streamlit.app")}
GRP = X.BROKER_GROUP.get(mkt, "in")
# Most leverage each broker usually gives: intraday (MIS) for Indian brokers, futures for crypto exchanges.
# Indian intraday leverage is capped near 5x by SEBI's peak-margin rules; crypto is capped at 10x on this site.
BROKER_LEV = {"Zerodha (Kite)": 5, "Angel One": 5, "Dhan": 5, "Upstox": 4, "Groww": 4,
              "CoinDCX": 10, "WazirX": 10, "Binance": 10, "Alpaca": 1}
BROKER_ALIAS = {"Zerodha": "Zerodha (Kite)"}     # connection name → name in the broker lists
BROKERS_FOR = {"in": ["Zerodha (Kite)", "Groww", "Upstox", "Angel One", "Dhan"], "us": ["Alpaca"],
               "cx": ["CoinDCX", "WazirX", "Binance"]}                 # Indian stocks + ETFs share a broker; crypto + memecoins share an exchange
st.session_state.setdefault("conns", {})  # one read-only connection per broker group, kept in this session only
st.session_state.setdefault("broker_errs", {})
if st.session_state.get("_conn_owner") != AUTH["user_id"]:   # someone else in this tab (guest <-> account, or
    st.session_state.conns = {}                              # another account): drop broker logins made before,
    st.session_state.broker_errs = {}                        # so they never carry over to a different person
    st.session_state._conn_owner = AUTH["user_id"]
st.session_state.setdefault("capital_input", 500_000)


@st.cache_data(ttl=270, show_spinner=False)
def c_fx():
    return E.fetch_usdinr()


def broker_connect(grp, broker, creds):
    try:
        amt, _ = X.funds(broker, creds, c_fx() if grp != "in" else None)
        st.session_state.conns[grp] = {"broker": broker, "creds": creds, "amt": amt, "ts": time.time()}
        st.session_state.broker_errs[grp] = None
        return True
    except E.BrokerError as e:
        st.session_state.broker_errs[grp] = str(e)
        return False


def form_connect(grp, broker):
    """Connect button: read the typed fields, connect, then blank the secret fields (the login stays in memory)."""
    spec = X.BROKERS[grp][broker]
    if spec == "angel":
        try:
            sess = E.angel_login(st.session_state.get("angel_key"), st.session_state.get("angel_client"),
                                 st.session_state.get("angel_mpin"), st.session_state.get("angel_totp"))
            broker_connect(grp, broker, {"session": sess})
        except E.BrokerError as e:
            st.session_state.broker_errs[grp] = str(e)
        st.session_state.angel_mpin = ""      # never keep the MPIN or the one-time code
        st.session_state.angel_totp = ""
        return
    creds = {k: st.session_state.get(f"bk_{grp}_{broker}_{k}", "") for k, *_ in spec}
    if broker == "Alpaca":
        creds["paper"] = st.session_state.get("bk_us_paper", True)
    if broker_connect(grp, broker, creds):
        for k, _l, secret, _h in spec:
            if secret:
                st.session_state[f"bk_{grp}_{broker}_{k}"] = ""


def broker_disconnect(grp):
    st.session_state.conns.pop(grp, None)
    st.session_state.broker_errs[grp] = None
    for k in [k for k in st.session_state if str(k).startswith(f"bk_{grp}_")] + ["angel_mpin", "angel_totp"]:
        if isinstance(st.session_state.get(k), str):
            st.session_state[k] = ""


# Upstox sends you back here with ?code=... after you log in
if "code" in st.query_params and "lg" not in st.query_params and UPSTOX_CFG["key"] and UPSTOX_CFG["secret"]:
    try:
        tok = E.upstox_exchange_code(st.query_params["code"], UPSTOX_CFG["key"], UPSTOX_CFG["secret"], UPSTOX_CFG["redirect"])
        st.session_state.broker_name_in = "Upstox"
        broker_connect("in", "Upstox", {"token": tok})
    except E.BrokerError as e:
        st.session_state.broker_errs["in"] = str(e)
    st.query_params.clear()

# re-read the balance every 5 minutes while connected
_bc = st.session_state.conns.get(GRP)
if _bc and time.time() - _bc["ts"] > 300:
    try:
        _bc["amt"], _ = X.funds(_bc["broker"], _bc["creds"], c_fx() if GRP != "in" else None)
        st.session_state.broker_errs[GRP] = None
    except E.BrokerError as e:
        st.session_state.broker_errs[GRP] = f"Balance not refreshed: {e}"
    _bc["ts"] = time.time()

# ---------------------------------------------------------------- your account's saved data + watchlist state
st.session_state.setdefault("watch", {})      # market -> [symbols]
st.session_state.setdefault("searched", {})   # market -> [symbols looked up with search]
st.session_state.setdefault("alerts_code", None)        # older single-owner alerts (kept for compatibility)
st.session_state.setdefault("sync_msg", None)


def apply_saved(data):
    st.session_state.books = {}
    for m, b in (data.get("books") or {}).items():
        h, c = X.book_from_json(b)
        st.session_state.books[m] = {"hold": h, "closed": c, "last_exit": None}
    st.session_state.watch = {m: list(v) for m, v in (data.get("watch") or {}).items()}
    ob = data.get("options") or {}
    st.session_state.opt_book = {"pos": list(ob.get("pos") or []), "closed": list(ob.get("closed") or [])}
    mb = data.get("mf") or {}
    st.session_state.mf_book = {"hold": list(mb.get("hold") or []), "closed": list(mb.get("closed") or [])}
    st.session_state.book_mkt = None   # reload this market's book from what was saved


if GUEST and st.session_state.get("_loaded_user") != AUTH["user_id"]:   # guest: start empty, load nothing
    apply_saved({})
    st.session_state.alerts_code = None
    st.session_state.kite_api_key = None
    st.session_state._loaded_user = AUTH["user_id"]
if st.session_state.get("_loaded_user") != AUTH["user_id"]:     # first run after logging in: load this account's data
    try:
        _saved = X.load_portfolio(AUTH) or {}
        apply_saved(_saved)
        st.session_state.alerts_code = _saved.get("alerts_code")
        st.session_state.kite_api_key = _saved.get("kite_api_key")
        st.session_state._loaded_user = AUTH["user_id"]
    except X.SyncError as e:
        st.error(f"{e} Your changes won't be saved until this works - try Refresh.")


def cloud_payload():
    books = dict(st.session_state.get("books", {}))
    if st.session_state.get("book_mkt") and "hold" in st.session_state:
        books[st.session_state.book_mkt] = {"hold": st.session_state.hold, "closed": st.session_state.get("closed", [])}
    return {"v": 1, "books": {m: X.book_to_json(b["hold"], b.get("closed", [])) for m, b in books.items()},
            "watch": st.session_state.watch, "options": st.session_state.get("opt_book", {"pos": [], "closed": []}),
            "mf": st.session_state.get("mf_book", {"hold": [], "closed": []})}


def persist():
    """Save everything to this account (and to the encrypted copy the Telegram alerts read, if linked)."""
    if GUEST:                        # guests: kept in this browser tab only, never written anywhere
        st.session_state.sync_msg = ("ok", "Guest session - kept in this tab only, not saved")
        return
    if st.session_state.get("_loaded_user") != AUTH["user_id"]:
        return                       # never overwrite saved data we failed to load
    a = ensure_fresh()
    if not a:
        st.session_state.sync_msg = ("err", "Your login expired - log in again to save.")
        return
    try:
        payload = cloud_payload()
        X.save_portfolio(a, {**payload, "alerts_code": st.session_state.alerts_code,
                             "kite_api_key": st.session_state.get("kite_api_key")})
        if st.session_state.alerts_code:
            X.cloud_save(st.session_state.alerts_code, payload)
        st.session_state.sync_msg = ("ok", f"Saved {datetime.now(E.IST).strftime('%I:%M %p')}")
    except Exception as e:
        st.session_state.sync_msg = ("err", f"Save failed: {e}")


TG_TOKEN = _secret("TELEGRAM_BOT_TOKEN")
TG_BOT = _secret("TELEGRAM_BOT_USERNAME", X.BOT_USERNAME)
if GUEST:
    st.session_state.tg_link = None
elif st.session_state.get("_tg_loaded") != AUTH["user_id"]:
    try:
        st.session_state.tg_link = X.get_alert_link(AUTH)
        st.session_state._tg_loaded = AUTH["user_id"]
    except X.SyncError:
        st.session_state.tg_link = None


def tg_start():
    """Create this account's private link code (shown only to them)."""
    try:
        st.session_state.tg_link = X.save_alert_link(ensure_fresh(), link_code=X.new_link_code(), chat_id=None)
        st.session_state.tg_msg = None
    except X.SyncError as e:
        st.session_state.tg_msg = ("err", str(e))


def tg_check():
    a = ensure_fresh()
    try:
        row = X.get_alert_link(a)                      # the alert robot may already have linked it
        if not (row and row.get("chat_id")):
            chat = X.tg_find_start(TG_TOKEN, row["link_code"]) if row else None
            if not chat:
                st.session_state.tg_msg = ("err", "Haven't seen your Start yet. Open the bot with the button above, tap "
                                                  "Start in Telegram, then press this again.")
                return
            row = X.save_alert_link(a, link_code=row["link_code"], chat_id=chat,
                                    linked_at=datetime.now(E.IST).isoformat())
            X.telegram_send(TG_TOKEN, chat, "✅ Linked to your Signal Desk account. Alerts for your holdings, watchlist "
                                            "and new signals will arrive here. Send /stop to turn them off.")
        st.session_state.tg_link = row
        st.session_state.tg_msg = ("ok", "Linked! Check Telegram for a confirmation message.")
    except X.SyncError as e:
        st.session_state.tg_msg = ("err", str(e))


def mkt_keys(vals):
    """Market codes ('india', 'crypto'...) from codes or from on-screen names, with or without emoji."""
    out = []
    for v in vals or []:
        k = v if v in E.MARKETS else next((k for k, m in E.MARKETS.items()
                                           if v in (m["label"], plain(m["label"]))), None)
        if k and k not in out:
            out.append(k)
    return out


def save_tg_markets():
    try:
        tl = st.session_state.tg_link
        st.session_state.tg_link = X.save_alert_link(ensure_fresh(), link_code=tl["link_code"],
                                                     markets=mkt_keys(st.session_state.tg_markets))
    except X.SyncError as e:
        st.session_state.tg_msg = ("err", str(e))


def tg_test():
    ok = X.telegram_send(TG_TOKEN, st.session_state.tg_link["chat_id"],
                         "👋 Test message from Signal Desk - your alerts are set up.")
    st.session_state.tg_msg = ("ok", "Test sent - check Telegram.") if ok else \
        ("err", "Couldn't send. If you blocked the bot, unblock it or turn alerts off and on again.")


def tg_unlink():
    try:
        tl = st.session_state.tg_link
        st.session_state.tg_link = X.save_alert_link(ensure_fresh(), link_code=X.new_link_code(), chat_id=None,
                                                     markets=tl.get("markets") or ["india"])
        st.session_state.tg_msg = ("ok", "Telegram alerts are off for your account.")
    except X.SyncError as e:
        st.session_state.tg_msg = ("err", str(e))


def watch_toggle(sym):
    w = st.session_state.watch.setdefault(mkt, [])
    if sym in w:
        w.remove(sym)
    else:
        w.append(sym)
    persist()


def norm_symbol(q):
    """What a person types → the symbol this market uses."""
    s = str(q or "").strip().upper().replace(" ", "")
    if not s:
        return ""
    if mkt in ("india", "etf"):
        s = s.removesuffix(".NS").removesuffix(".BO")
    elif M["kind"] == "crypto" and not s.endswith("-USD"):
        s = s.removesuffix("USDT").removesuffix("INR") + "-USD"
    return s


def do_search():
    s = norm_symbol(st.session_state.get(f"search_{mkt}"))
    if not s:
        return
    lst = st.session_state.searched.setdefault(mkt, [])
    if s not in lst:
        lst.append(s)
    st.session_state[f"pick_{mkt}"] = s
    st.session_state[f"search_{mkt}"] = ""

_ua = (st.context.headers.get("User-Agent") or "") if hasattr(st, "context") else ""
IS_PHONE = any(k in _ua for k in ("iPhone", "Android", "Mobile", "iPod")) and "iPad" not in _ua

with st.sidebar:
    _who = AUTH.get("name") or AUTH.get("email") or "your account"
    a1, a2 = st.columns([3, 2])
    a1.markdown(f"**{_who}**")
    if GUEST:
        a2.button("Sign in", on_click=lambda: st.session_state.update(want_login=True), width="stretch")
        st.caption("Guest mode: your holdings, trades and watchlist stay in this browser tab only and are lost when "
                   "you close or reload it. Sign in to save them. Telegram alerts and the live track record need "
                   "an account.")
    else:
        a2.button("Log out", on_click=logout, width="stretch")
        st.caption("Holdings, closed trades and watchlists save to your account automatically.")
    if st.session_state.sync_msg:
        _k, _t = st.session_state.sync_msg
        (st.caption if _k == "ok" else st.error)(_t)
    st.subheader("Your money")
    conn = st.session_state.conns.get(GRP)
    names = list(X.BROKERS[GRP])
    with st.expander(f"Connect your {X.GROUP_LABEL[GRP]}" + (f" · {conn['broker']} connected" if conn else ""), expanded=False,
                     icon=":material/account_balance:"):
        st.caption(" / ".join(names) + (" - used for Indian stocks and ETFs" if GRP == "in" else
                                        " - used for crypto and memecoins" if GRP == "cx" else " - used for foreign stocks"))
        broker = st.selectbox("Broker", names, key=f"broker_name_{GRP}")
        spec = X.BROKERS[GRP][broker]
        if broker == "Upstox" and UPSTOX_CFG["key"] and UPSTOX_CFG["secret"]:
            st.link_button("Log in with Upstox", E.upstox_login_url(UPSTOX_CFG["key"], UPSTOX_CFG["redirect"]), width="stretch")
            st.caption("…or paste a token below.")
        if spec == "angel":
            st.text_input("SmartAPI key", type="password", key="angel_key",
                          help="Create a free app at smartapi.angelone.in to get an API key.")
            st.text_input("Client ID", key="angel_client", help="Your Angel One client code, e.g. A123456")
            st.text_input("MPIN", type="password", key="angel_mpin", help="Your 4-digit Angel One MPIN. Cleared right after login.")
            st.text_input("6-digit authenticator code", key="angel_totp", max_chars=6,
                          help="The current code from your authenticator app (set up once at smartapi.angelone.in/enable-totp).")
        else:
            for k, label, secret, hlp in spec:
                st.text_input(label, type="password" if secret else "default", key=f"bk_{GRP}_{broker}_{k}", help=hlp)
            if broker == "Alpaca":
                st.toggle("Paper trading account", value=True, key="bk_us_paper",
                          help="Paper keys and live keys are different - switch this off for live keys.")
        if GRP in X.BROKER_NOTES:
            st.caption(X.BROKER_NOTES[GRP])
        k1, k2 = st.columns(2)
        k1.button("Connect", width="stretch", type="primary", on_click=form_connect, args=(GRP, broker))
        if conn:
            k2.button("Disconnect", width="stretch", on_click=broker_disconnect, args=(GRP,))
            st.success(f"{conn['broker']}: ₹{E.px(conn['amt'])} available to trade "
                       f"(checked {datetime.fromtimestamp(conn['ts'], E.IST).strftime('%I:%M %p')})")
        if conn and conn["broker"] == "Angel One":
            st.caption("Angel One's 'available cash' can include margin, so it may be a little more than your own cash.")
        if st.session_state.broker_errs.get(GRP):
            st.error(st.session_state.broker_errs[GRP])
        st.caption("Read-only: the app only reads your balance and never places orders. Keys stay in this browser "
                   "session's memory - they aren't saved or sent anywhere except your broker, and the boxes are "
                   "cleared after connecting. Never paste keys into a chat or into GitHub.")
        use_bal = st.toggle("Use broker balance as trading capital", value=True, disabled=not conn)
    if conn and use_bal:
        st.session_state.capital_input = int(min(100_000_000, max(500, conn["amt"])))
    capital = st.number_input("Trading capital (₹)", 500, 100_000_000, step=500, key="capital_input",
                              disabled=bool(conn and use_bal),
                              help="Set from your broker balance while connected. Minimum ₹500. "
                                   "Below ₹50,000 one stock may use your whole capital.")
    if conn and use_bal and conn["amt"] < 500:
        st.caption(f"Your balance ₹{E.px(conn['amt'])} is below the ₹500 minimum, so ₹500 is used.")
    LEV_FUT, LEV_MIS = 1, 1
    lev_grp = "cx" if M["kind"] == "crypto" else (
        "in" if M["hours"] is not None and M["hours"][0] == "Asia/Kolkata" and not (OPTIONS or FUNDS) else None)
    if lev_grp:
        # pick a broker / exchange → its maximum leverage is set automatically (you can still lower it)
        names = BROKERS_FOR[lev_grp]
        bkey, skey = f"lev_broker_{lev_grp}", ("lev_fut" if lev_grp == "cx" else "lev_mis")
        tkey = f"ticket_broker_{lev_grp}"                           # the trade ticket follows the same broker

        def _pick_broker():
            if st.session_state.get(bkey) is None:
                return
            st.session_state[skey] = BROKER_LEV[st.session_state[bkey]]
            st.session_state[tkey] = st.session_state[bkey]
        if conn and st.session_state.get(f"_lev_auto_{lev_grp}") != conn["broker"]:
            linked = BROKER_ALIAS.get(conn["broker"], conn["broker"])      # a connected broker is picked for you
            if linked in names:
                st.session_state[bkey] = linked
                _pick_broker()
            st.session_state[f"_lev_auto_{lev_grp}"] = conn["broker"]
        st.selectbox("Your exchange" if lev_grp == "cx" else "Your broker", names, key=bkey, index=None,
                     placeholder="Choose to set leverage automatically",
                     on_change=_pick_broker,
                     format_func=lambda b: f"{b} · up to {BROKER_LEV[b]}×" if BROKER_LEV[b] > 1 else f"{b} · no leverage",
                     help="Choosing your broker sets the leverage below to the most it usually allows. Many stocks "
                          "or coins allow less - check your broker's margin list, and lower it below if you want.")
    if M["kind"] == "crypto":
        LEV_FUT = st.select_slider(
            "Futures leverage", options=[1, 2, 3, 5, 10], key="lev_fut",
            format_func=lambda x: "Off (spot)" if x == 1 else f"{x}×",
            help="Trade coins as futures: you put up only 1/leverage of the position as margin, so the same cash buys "
                 "a bigger position. The loss at the stop-loss stays at your risk per trade - leverage changes the "
                 "size, not the rupees at risk. Each trade's leverage is lowered if needed so its stop-loss is hit "
                 "well before the liquidation price. Futures also charge funding fees. Not investment advice.")
    elif M["hours"] is not None and M["hours"][0] == "Asia/Kolkata" and not (OPTIONS or FUNDS):
        LEV_MIS = st.select_slider(
            "Intraday leverage (MIS)", options=[1, 2, 3, 4, 5], key="lev_mis",
            format_func=lambda x: "Off" if x == 1 else f"{x}×",
            help="Sizes the intraday practice runs in Stock analysis. MIS lets you buy up to 5× your money for the day "
                 "(many stocks allow less - check your broker's margin list). The loss at the stop-loss stays at your "
                 "risk per trade. MIS trades are squared off around 3:20 PM. Swing (delivery) trades never use it.")
    if st.button("Refresh all data", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    with st.expander("Risk rules", icon=":material/shield:"):
        if "_risk_set" in st.session_state:      # a Buy button raised the risk settings for a trade
            st.session_state.risk_pct_in, st.session_state.risk_cap_in = st.session_state.pop("_risk_set")
        st.session_state.setdefault("risk_pct_in", 1.0)
        st.session_state.setdefault("risk_cap_in", 6)
        AUTO_RISK = st.toggle(
            "Auto: best risk from past results", key="auto_risk",
            help="Replays this market's signals over the last 2 years and sets the risk per trade that grew the "
                 "money fastest in that test, then halves it (\"half-Kelly\") so one bad run can't wipe you out. "
                 "Capped at 3% per trade and 20% in total. Updates every 12 hours. Past results don't promise "
                 "future ones - not investment advice.")
        _ai = st.session_state.get("auto_risk_info", {}).get(mkt) if AUTO_RISK else None
        if _ai:
            st.caption(_ai["text"])
        elif AUTO_RISK:
            st.caption("Working out your best risk from past results… (first time takes about a minute)")
        risk_pct = st.slider("Risk per trade (% of capital)", 0.25, 3.0, step=0.25, key="risk_pct_in",
                             disabled=AUTO_RISK)
        max_loss = st.slider("Max loss before exit (%)", 3, 20, 8) / 100
        risk_cap = st.slider("Max total risk (% of capital)", 2, 20, key="risk_cap_in", disabled=AUTO_RISK,
                             help="Buy buttons won't let the loss-if-every-stop-is-hit go above this share of your capital.") / 100
        sector_cap = st.slider("Max in one sector (% of capital)", 10, 100, 40,
                               help="Buy buttons won't put more than this share of your capital into one sector "
                                    "(stocks only).") / 100
        target_gain = st.slider("Profit-booking target (%)", 5, 60, 20) / 100
    with st.expander("Stock list and scoring", icon=":material/tune:"):
        if mkt == "india":
            index_name = st.selectbox("Stock universe", list(E.INDEX_CSV), index=2,
                                      help="Official NSE index lists, downloaded live")
        else:
            index_name = mkt
            st.caption(f"Market: **{M['label']}**" + (" · prices shown in ₹ (converted from US$)" if M["usd"] else ""))
        demo = st.toggle("Demo mode (offline sample data)", value=os.environ.get("DEMO") == "1")
        st.caption("Score weights")
        wt = st.slider("Technical", 0.0, 1.0, 0.5, 0.05)
        wf = st.slider("Fundamental", 0.0, 1.0, 0.3, 0.05, disabled=not M["fund"],
                       help=None if M["fund"] else "ETFs and coins have no company fundamentals, so this is not used here.")
        wn = st.slider("News", 0.0, 1.0, 0.2, 0.05)

    _tl = st.session_state.get("tg_link")
    with st.expander("Phone alerts (Telegram)" + (" · on" if _tl and _tl.get("chat_id") else ""),
                     icon=":material/notifications:"):
        st.caption("Messages when a stock **turns bullish**, when one of your holdings hits its **stop-loss / target / "
                   "exit signal**, and a **daily summary** at 4:10 PM - even with this page closed. Checked every "
                   "30 min in market hours (crypto every 2 h); exchange holidays are skipped.")
        if GUEST:
            st.info("Sign in to turn on Telegram alerts - they need a saved account.")
        elif not TG_TOKEN:
            st.info("Telegram alerts aren't switched on for this website yet (the owner needs to add the bot).")
        elif _tl and _tl.get("chat_id"):
            st.success("Alerts go to your Telegram")
            st.multiselect("New-signal alerts for", list(E.MARKETS), default=mkt_keys(_tl.get("markets")) or ["india"],
                           format_func=lambda m: plain(E.MARKETS[m]["label"]), key="tg_markets", on_change=save_tg_markets,
                           help="Holdings and watchlist alerts come for every market you hold or watch anyway.")
            b1, b2 = st.columns(2)
            b1.button("Send test", on_click=tg_test, width="stretch")
            b2.button("Turn off", on_click=tg_unlink, width="stretch")
        else:
            if not _tl:
                st.button("Turn on Telegram alerts", on_click=tg_start, type="primary", width="stretch")
            else:
                st.link_button("1 · Open the bot in Telegram ↗", f"https://t.me/{TG_BOT}?start={_tl['link_code']}",
                               width="stretch")
                st.caption("Tap **Start** in Telegram, then come back here.")
                st.button("2 · I've tapped Start", on_click=tg_check, type="primary", width="stretch")
        if st.session_state.get("tg_msg"):
            _k, _t = st.session_state.tg_msg
            (st.success if _k == "ok" else st.warning)(_t)
    with st.expander("Display and data", icon=":material/settings:"):
        compact = st.toggle("Phone layout (fewer tabs)", value=IS_PHONE, key="compact_layout",
                            help="Signals, Analysis and Portfolio up front; News, Track record, Backtest and "
                                 "How it works move under More. Switched on automatically on phones.")
        auto = st.toggle("Auto-refresh every 5 min while market is open", value=True,
                         help={"india": "Mon-Fri, 9:15 AM - 3:30 PM IST.", "etf": "Mon-Fri, 9:15 AM - 3:30 PM IST.",
                               "foreign": "Mon-Fri, 9:30 AM - 4 PM New York time (about 8 PM - 2:30 AM IST)."}.get(
                             mkt, "Crypto trades 24/7, so it refreshes all the time.") + " Exchange holidays are skipped.")
        st.caption("Prices: Yahoo Finance (≈15 min delay for stocks), re-checked every 5 min during market hours. News: "
                   + ", ".join(E.FEEDS_BY_MARKET[M["news"]]) + ", Google News.")


# ---------------------------------------------------------------- data (cached)
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def c_universe(market, name):
    return E.load_market_universe(market, name)


REFRESH_SEC = 300  # auto-refresh interval during market hours
LIVE_TTL = 270     # price/news cache just under the refresh interval, so each refresh gets new data


def market_open(now=None):
    """Is this market trading right now? Crypto never closes."""
    if M["hours"] is None:
        return True
    tz, start, end = M["hours"]
    now = (now or datetime.now(E.IST)).astimezone(ZoneInfo(tz))
    return now.weekday() < 5 and not X.is_holiday(mkt, now.date()) and dtime(*start) <= now.time() <= dtime(*end)


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def c_prices(symbols, suffix=".NS", usd=False, period="2y"):
    """Daily prices; dollar markets are converted to rupees. Returns (prices, usd_inr_rate or None)."""
    p = E.fetch_prices(list(symbols), period=period, suffix=suffix)
    if not usd:
        return p, None
    fx = c_fx()
    return (E.to_inr(p, fx), fx) if fx else ({}, None)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def c_funds(symbols, suffix=".NS"):
    return E.fetch_fundamentals(list(symbols), suffix=suffix)


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def c_news(symbols, names, feeds="india"):
    uni = pd.DataFrame({"symbol": symbols, "name": names, "sector": ""})
    return E.tag_news(E.fetch_market_news(E.FEEDS_BY_MARKET[feeds]), E.build_alias_map(uni))


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def c_index(bench, vix):
    return E.fetch_index(bench), (E.fetch_index(vix) if vix else None)


@st.cache_data(ttl=1800, show_spinner=False)
def c_stock_news(sym, name, kind="stock"):
    return E.fetch_stock_news(sym, name, kind)


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def c_extra_prices(symbols, suffix=".NS", usd=False):
    """Prices for searched / watchlist symbols (same 2-year daily data as the main list)."""
    p = E.fetch_prices(list(symbols), suffix=suffix)
    if not usd:
        return p
    fx_ = c_fx()
    return E.to_inr(p, fx_) if fx_ else {}


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def c_earnings(symbols, suffix=".NS"):
    return X.fetch_earnings(list(symbols), suffix)


@st.cache_data(ttl=120, show_spinner=False)
def c_intraday(ticker, interval, usd=False):
    d = X.fetch_intraday(ticker, interval)
    if d is not None and usd:
        fx_ = c_fx()
        if not fx_:
            return None
        d = d.copy()
        d[["Open", "High", "Low", "Close", "EMA20", "VWAP"]] = d[["Open", "High", "Low", "Close", "EMA20", "VWAP"]] * fx_
    return d


@st.cache_data(ttl=3600, show_spinner=False)
def c_demo(market="india"):
    return E.make_demo(market=market)


def load_all():
    if demo:
        uni, prices, funds, news, nifty = c_demo(mkt)
        return (uni, "Demo data - synthetic prices and headlines, not real", prices, funds if M["fund"] else {},
                news, nifty, None, None)
    with st.status("Loading market data…", expanded=True) as stt:
        uni, note = c_universe(mkt, index_name)
        st.write(note)
        syms = tuple(uni["symbol"])
        st.write(f"Downloading 2 years of daily prices for {len(syms)} {UNIT}…")
        prices, fx = c_prices(syms, M["suffix"], M["usd"])
        if M["usd"] and not fx:
            stt.update(label="Could not get the US$ → ₹ exchange rate", state="error")
            return None
        if len(prices) < min(10, max(3, len(syms) // 3)):
            stt.update(label="Could not download prices", state="error")
            return None
        funds = {}
        if M["fund"]:
            st.write(f"Fundamentals for {len(prices)} {UNIT} (cached 24h; first run takes ~1-2 min)…")
            funds = c_funds(tuple(sorted(prices)), M["suffix"])
        st.write("Reading market news feeds…")
        news = c_news(syms, tuple(uni["name"]), M["news"])
        nifty, vix = c_index(M["bench"], M["vix"])
        stt.update(label=f"Loaded {len(prices)} {UNIT} · {len(news)} headlines", state="complete", expanded=False)
    return uni, note, prices, funds, news, nifty, vix, fx


st.session_state["_last_full_run"] = time.time()


@st.fragment(run_every=30)
def _auto_refresh():
    """Checks every 30 s; reruns the whole app once 5 minutes have passed during market hours."""
    if auto and not demo and market_open() and time.time() - st.session_state.get("_last_full_run", 0) >= REFRESH_SEC:
        st.rerun(scope="app")


_auto_refresh()


# ---------------------------------------------------------------- mutual funds
st.session_state.setdefault("mf_book", {"hold": [], "closed": []})
_pc = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.1%}"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def c_amfi(demo_):
    return MF.make_demo()[0] if demo_ else MF.fetch_amfi()


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=400)
def c_mf_hist(code, demo_):
    return MF.make_demo()[1].get(int(code)) if demo_ else MF.fetch_history(int(code))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def c_long_index(ticker):
    return E.fetch_index(ticker, period="max")


def mf_bench():
    """Nifty 50 closes (full history), to compare funds with."""
    nf = c_demo("india")[4] if demo else c_long_index("^NSEI")
    return nf["Close"] if nf is not None else None


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=60)
def c_mf_table(cat, codes, names, houses, demo_):
    """Returns, risk and a 0-100 score for every fund in a category (histories fetched in parallel)."""
    fetch = (lambda c: MF.make_demo()[1].get(int(c))) if demo_ else MF.fetch_history
    hist = MF.fetch_many(list(codes), fetch=fetch)
    rows = []
    for c, n, h in zip(codes, names, houses):
        st_ = MF.stats(hist.get(c))
        if st_:
            rows.append({"code": c, "Fund": n, "AMC": h, **{k: st_.get(k) for k in ("1Y", "3Y", "5Y", "vol", "maxdd", "sharpe")}})
    return MF.rank(pd.DataFrame(rows)) if rows else pd.DataFrame()


def _mf_add(code, name, group, amount, when, nav):
    b = st.session_state.mf_book
    units = amount / nav
    b["hold"].append({"id": os.urandom(4).hex(), "code": int(code), "name": name, "group": group, "amount": float(amount),
                      "units": float(units), "nav": float(nav), "date": when.isoformat()})
    persist()
    st.toast(f"Added ₹{amount:,.0f} of {name} ({units:,.3f} units @ ₹{nav:,.4f}). Buy it on your app (Groww, Kite Coin, "
             "Kuvera, the AMC's site) too.")


def _mf_redeem(rows, only=None):
    picked = [x for x in rows if (x["id"] == only if only else st.session_state.get(x["key"]))]
    if not picked:
        st.toast("Tick the funds you want to redeem first, then press Redeem ticked.")
        return
    b, ids = st.session_state.mf_book, {x["id"] for x in picked}
    for x in picked:
        b["closed"].append({"Fund": x["name"], "Units": round(x["units"], 3), "Invested ₹": round(x["amount"], 2),
                            "Redeemed ₹": round(x["value"], 2), "P&L ₹": round(x["value"] - x["amount"], 2),
                            "XIRR": f"{x['xirr']:.1%}" if x["xirr"] is not None else "—", "Bought": x["date"],
                            "Redeemed": datetime.now(E.IST).strftime("%d %b %Y")})
    b["hold"] = [h for h in b["hold"] if h["id"] not in ids]
    persist()
    st.toast(f"Redeemed {', '.join(x['name'] for x in picked)} - redeem on your fund app too.")


def funds_page():
    if demo:
        st.warning("Demo mode: the funds, NAVs and returns below are synthetic sample data, not real funds.")
    st.caption("Mutual funds · every open-ended Indian fund, with NAVs from AMFI and full NAV history from mfapi.in · "
               "past returns don't promise future returns · Educational tool, not investment advice.")
    try:
        lst = c_amfi(demo)
    except Exception as e:
        st.error(f"Couldn't download the fund list from AMFI ({e}). Try again in a minute.")
        return
    if lst is None or lst.empty:
        st.error("The AMFI fund list came back empty. Try again in a minute.")
        return
    t_find, t_fund, t_mine = st.tabs(["Find funds", "Fund analysis", "My funds"])

    # ---- find: rank every fund in a category
    with t_find:
        cats = sorted(lst["category"].unique(), key=lambda c: (not c.startswith("Equity"), not c.startswith("Index"),
                                                               not c.startswith("Hybrid"), c))
        f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
        cat = f1.selectbox("Category", cats, index=cats.index("Equity - Flexi Cap Fund") if "Equity - Flexi Cap Fund" in cats else 0,
                           key="mf_cat")
        direct = f2.toggle("Direct plans", value=True, key="mf_direct",
                           help="Direct plans skip the distributor commission, so the same fund returns more each year. "
                                "Turn off to see Regular plans.")
        sub = lst[(lst["category"] == cat) & lst["growth"] & (lst["direct"] == direct)].drop_duplicates("code").head(60)
        if sub.empty:
            st.info("No growth-option funds in this category.")
        else:
            with st.spinner(f"Checking {len(sub)} funds…"):
                tbl = c_mf_table(cat, tuple(int(c) for c in sub["code"]), tuple(sub["name"]), tuple(sub["house"]), demo)
            if tbl.empty:
                st.warning("Couldn't download NAV histories for this category. Try again in a minute.")
            else:
                show = tbl[["Verdict", "Score", "Fund", "1Y", "3Y", "5Y", "maxdd", "vol", "sharpe", "AMC"]].rename(
                    columns={"maxdd": "Worst fall (3Y)", "vol": "Swings / yr", "sharpe": "Return per risk"})
                for c in ("1Y", "3Y", "5Y", "Worst fall (3Y)", "Swings / yr"):
                    show[c] = show[c] * 100
                ev = st.dataframe(
                    show, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                    key=f"mf_tbl_{cat}_{direct}",
                    column_config={c: st.column_config.NumberColumn(c, format="%.1f%%") for c in
                                   ("1Y", "3Y", "5Y", "Worst fall (3Y)", "Swings / yr")} |
                                  {"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
                                   "Return per risk": st.column_config.NumberColumn(format="%.2f")})
                sel = ev.selection.rows if ev and ev.selection else []
                if sel:
                    st.session_state.mf_pick = int(tbl.iloc[sel[0]]["code"])
                    st.success(f"Opened **{tbl.iloc[sel[0]]['Fund']}** in *Fund analysis*.")
                elif st.session_state.get("mf_pick_cat") != (cat, direct):    # new category: open its top fund
                    st.session_state.mf_pick = int(tbl.iloc[0]["code"])
                st.session_state.mf_pick_cat = (cat, direct)
                st.caption("1Y is the last year's return; 3Y and 5Y are yearly averages (CAGR). **Score** ranks funds "
                           "within this category: 3-year return 35%, 5-year 15%, 1-year 10%, return per unit of risk "
                           "(Sharpe) 25%, smaller worst fall 15%. Funds younger than 3 years get 20% knocked off. "
                           "Tap a row to open it in Fund analysis.")

    # ---- one fund in detail
    with t_fund:
        pool = lst[lst["growth"]].drop_duplicates("code")
        opts = list(pool["code"])
        names = dict(zip(pool["code"], pool["name"]))
        pick = st.session_state.get("mf_pick", opts[0] if opts else None)
        code = st.selectbox("Fund", opts, index=opts.index(pick) if pick in opts else 0, key=f"mf_fund_{pick}",
                            format_func=lambda c: names.get(c, str(c)))
        row = pool[pool["code"] == code].iloc[0]
        s = c_mf_hist(int(code), demo)
        if s is None or len(s) < 30:
            st.warning("Couldn't download this fund's NAV history. Try again in a minute.")
        else:
            b = mf_bench()
            stt = MF.stats(s, b)
            st.markdown(f"**{row['name']}** · {row['category']} · {row['house']}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("NAV", f"₹{stt['nav']:,.4f}", help=f"As of {stt['asof']:%d %b %Y}")
            m2.metric("1 year", _pc(stt["1Y"]), f"Nifty 50 {_pc(stt.get('b1Y'))}", delta_color="off")
            m3.metric("3 years (yearly)", _pc(stt["3Y"]), f"Nifty 50 {_pc(stt.get('b3Y'))}", delta_color="off")
            m4.metric("5 years (yearly)", _pc(stt["5Y"]), f"Nifty 50 {_pc(stt.get('b5Y'))}", delta_color="off")
            n1, n2, n3, n4 = st.columns(4)
            n1.metric("Worst fall (3 years)", _pc(stt["maxdd"]), help="Biggest drop from a peak to a low in the last 3 years.")
            n2.metric("Swings per year", f"{stt['vol']:.1%}" if stt.get("vol") else "—",
                      help="How much the NAV typically moves in a year (volatility). Lower = smoother.")
            n3.metric("Return per risk", f"{stt['sharpe']:.2f}" if stt.get("sharpe") is not None else "—",
                      help="Sharpe ratio: return above a 6.5% safe rate, per unit of swing. Above 1 is good.")
            n4.metric("Below 1-year high", _pc(stt["dd_now"]))
            lab, why = MF.timing(s)
            st.markdown(f"<span class='dot {({'Good time to add': 'pos', 'Stretched': 'neg'}).get(lab, 'amb')}'></span>"
                        f"**Lump-sum timing: {lab}** - {why} SIPs work at any time.", unsafe_allow_html=True)
            if stt.get("roll3"):
                lo, med, hi, neg = stt["roll3"]
                st.caption(f"Every 3-year stretch since {stt['since']:%b %Y}: worst {lo:+.1%} a year, typical {med:+.1%}, "
                           f"best {hi:+.1%}; {neg:.0%} of them lost money.")
            per = st.segmented_control("Period", ["1Y", "3Y", "5Y", "All"], default="3Y", key="mf_per") or "3Y"
            yrs = {"1Y": 1, "3Y": 3, "5Y": 5}.get(per)
            w = s[s.index >= s.index[-1] - pd.DateOffset(years=yrs)] if yrs else s
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=w.index, y=w / w.iloc[0] * 100, name="This fund", line=dict(color="#d9a441", width=1.8)))
            if b is not None:
                bw = b[(b.index >= w.index[0]) & (b.index <= w.index[-1])]
                if len(bw):
                    fig.add_trace(go.Scatter(x=bw.index, y=bw / bw.iloc[0] * 100, name="Nifty 50",
                                             line=dict(color="#85858b", width=1.2)))
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="₹100 invested grows to",
                              legend=dict(orientation="h", y=1.02, x=0), hovermode="x unified")
            st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

            st.markdown("#### SIP calculator")
            q1, q2 = st.columns(2)
            amt = q1.number_input("Monthly SIP (₹)", min_value=100, max_value=10_00_000, value=5000, step=500, key="mf_sip_amt")
            yrs_s = q2.selectbox("Started", [1, 3, 5, 10], index=2, format_func=lambda y: f"{y} year{'s' if y > 1 else ''} ago",
                                 key="mf_sip_yrs")
            r = MF.sip(s, amt, yrs_s)
            if r:
                st.markdown(f"₹{amt:,.0f} a month for {r['months']} months = **₹{r['invested']:,.0f}** put in → worth "
                            f"**₹{r['value']:,.0f}** today ({'+' if r['gain'] >= 0 else '-'}₹{abs(r['gain']):,.0f}"
                            + (f", **{r['xirr']:.1%} a year** XIRR" if r["xirr"] is not None else "") + ").")
            else:
                st.caption("This fund doesn't have that much history yet.")

            st.markdown("#### Add to My funds")
            with st.form(f"mf_add_{code}", border=True):
                a1, a2 = st.columns(2)
                amount = a1.number_input("Amount invested (₹)", min_value=100.0, value=10000.0, step=500.0)
                when = a2.date_input("Date", value=s.index[-1].date(), min_value=s.index[0].date(), max_value=s.index[-1].date())
                navs = s[s.index <= pd.Timestamp(when)]
                nav_at = float(navs.iloc[-1]) if len(navs) else float(s.iloc[0])
                st.caption(f"Units are worked out from the NAV on or before that date (₹{nav_at:,.4f} for the date shown "
                           "when the form opened). Add each SIP instalment or lump sum separately.")
                if st.form_submit_button("Add to My funds", type="primary", width="stretch"):
                    navs = s[s.index <= pd.Timestamp(when)]
                    _mf_add(code, row["name"], row["group"], amount, when, float(navs.iloc[-1]) if len(navs) else float(s.iloc[0]))
                    st.rerun()

    # ---- my funds
    with t_mine:
        book = st.session_state.mf_book
        if not book["hold"]:
            st.caption("No funds yet. Open a fund in *Fund analysis* and use **Add to My funds**.")
        else:
            latest = dict(zip(lst["code"], lst["nav"]))
            today = datetime.now(E.IST).date()
            rows = []
            for h in book["hold"]:
                nav = latest.get(h["code"])
                if nav is None:
                    sh = c_mf_hist(h["code"], demo)
                    nav = float(sh.iloc[-1]) if sh is not None and len(sh) else h["nav"]
                value = h["units"] * nav
                bought = date.fromisoformat(h["date"])
                rows.append({"id": h["id"], "key": f"mfsel_{h['id']}", "name": h["name"], "units": h["units"],
                             "amount": h["amount"], "value": value, "date": h["date"], "nav": nav,
                             "xirr": MF.xirr([(bought, -h["amount"]), (today, value)]) if (today - bought).days >= 30 else None,
                             "tax": MF.tax_note(h.get("group", "Equity"), bought, value - h["amount"], today)})
            inv, val = sum(x["amount"] for x in rows), sum(x["value"] for x in rows)
            k1, k2, k3 = st.columns(3)
            k1.metric("Invested", f"₹{inv:,.0f}")
            k2.metric("Current value", f"₹{val:,.0f}")
            k3.metric("Gain", f"₹{val - inv:,.0f}", f"{(val / inv - 1) if inv else 0:+.1%}")
            with st.form("mf_redeem_form", border=False):
                for x in rows:
                    c1_, c2_ = st.columns([4, 1], vertical_alignment="center")
                    c1_.checkbox(f"**{x['name']}** · {x['units']:,.3f} units · ₹{x['amount']:,.0f} → **₹{x['value']:,.0f}** "
                                 f"({x['value'] / x['amount'] - 1:+.1%}"
                                 + (f", {x['xirr']:.1%} a year" if x["xirr"] is not None else "")
                                 + f") · since {date.fromisoformat(x['date']):%d %b %Y} · Tax if sold now: {x['tax']}",
                                 key=x["key"])
                    c2_.form_submit_button("Redeem", key=f"mfred_{x['id']}", on_click=_mf_redeem, args=(rows, x["id"]),
                                           width="stretch")
                if len(rows) > 1:
                    st.form_submit_button("Redeem ticked funds", icon=":material/done_all:", key="mfred_many",
                                          on_click=_mf_redeem, args=(rows,), width="stretch")
            st.caption("Redeeming here only updates this list - redeem on your fund app too. Many equity funds charge "
                       "a 1% exit load if sold within a year; ELSS funds are locked in for 3 years.")
        if book["closed"]:
            with st.expander(f"Redeemed funds ({len(book['closed'])}) · realised gain "
                             f"₹{sum(c.get('P&L ₹', 0) for c in book['closed']):,.0f}"):
                st.dataframe(pd.DataFrame(book["closed"]), hide_index=True, width="stretch")


if FUNDS:
    funds_page()
    UI.footer()
    st.stop()


# ---------------------------------------------------------------- options: Nifty 50 and Sensex (buy call / buy put)
st.session_state.setdefault("opt_book", {"pos": [], "closed": []})


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def c_angel_contracts():
    return OP.angel_contracts()


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def c_opt_signal(idx, key, _df, _vix, w):
    """The index's own technical signal, from the same analysis the stocks use (no fundamentals or news)."""
    name = OP.INDICES[idx]["name"]
    uni_ = pd.DataFrame([{"symbol": idx, "name": name, "sector": "Index"}])
    reg = E.market_regime(_df, _vix, name, "India VIX")
    res, ind_ = E.analyse(uni_, {idx: _df}, {}, [], None, reg, w, use_fund=False, bench_name=name)
    return (res[0] if res else None), ind_.get(idx), reg


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def c_opt_track(idx, demo_):
    """The tested rule replayed on up to 10 years of the index (Yahoo Finance) with India VIX."""
    if demo_:
        df_, _ = opt_index_data(idx)
        vx = None
    else:
        df_ = E.fetch_index(OP.INDICES[idx]["ticker"], period="10y")
        v_ = E.fetch_index("^INDIAVIX", period="10y")
        vx = v_["Close"] if v_ is not None else None
    if df_ is None or len(df_) < 300:
        return None
    return OP.backtest(idx, df_, vx)


@st.cache_data(ttl=LIVE_TTL, show_spinner=False, max_entries=200)
def c_opt_sim(key, _df, S, p, days):
    return OP.simulate(_df, S, p, days)


def opt_index_data(idx):
    """(daily index prices, India VIX prices). Demo mode uses the synthetic Nifty."""
    if demo:
        c = c_demo("india")[4]["Close"] * (1 if idx == "NIFTY" else 3.28)
        o = c.shift().fillna(c)
        return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.003, "Low": np.minimum(o, c) * 0.997,
                             "Close": c, "Volume": 0.0}), None
    return c_index(OP.INDICES[idx]["ticker"], "^INDIAVIX")


def _opt_buy(p, lots):
    b = st.session_state.opt_book
    b["pos"].append({"id": os.urandom(4).hex(), "idx": p["idx"], "expiry": p["expiry"].isoformat(),
                     "strike": p["strike"], "kind": p["kind"], "lots": int(lots), "lot": int(p["lot"]),
                     "buy": float(p["premium"]), "stop": float(p["stop"]), "target": float(p["target"]),
                     "time": datetime.now(E.IST).strftime("%d %b %Y %H:%M"),
                     "source": "Angel One" if p["live"] else "estimate"})
    persist()
    st.toast(f"Added {lots} lot{'s' if lots > 1 else ''} of {OP.contract_name(p['idx'], p['expiry'], p['strike'], p['kind'])} "
             f"@ ₹{p['premium']:,.2f}. Buy it at your broker too and place the stop-loss there.")


def _opt_sell(rows, only=None):
    picked = [x for x in rows if (x["id"] == only if only else st.session_state.get(x["key"]))]
    if not picked:
        st.toast("Tick the option trades you want to sell first, then press Sell ticked.")
        return
    b, ids, total = st.session_state.opt_book, {x["id"] for x in picked}, 0.0
    for x in picked:
        pnl = (x["ltp"] - x["buy"]) * x["qty"]
        total += pnl
        b["closed"].append({"Contract": x["name"], "Lots": x["lots"], "Qty": x["qty"], "Buy": x["buy"], "Sell": x["ltp"],
                            "P&L ₹": float(pnl), "Return %": (x["ltp"] / x["buy"] - 1) * 100 if x["buy"] else 0.0,
                            "Bought": x["time"], "Sold": datetime.now(E.IST).strftime("%d %b %Y %H:%M"),
                            "Reason": x["why"]})
    b["pos"] = [p for p in b["pos"] if p["id"] not in ids]
    persist()
    st.toast(f"Sold {', '.join(x['name'] for x in picked)} (P&L ₹{total:,.0f}) - sell at your broker too.")


def options_page():
    now = datetime.now(E.IST)
    if demo:
        st.warning("Demo mode: the index levels, VIX and option prices below are synthetic sample data.")
    book = st.session_state.opt_book
    st.caption("Index options · Nifty 50 (NSE, weekly on Tuesday) and Sensex (BSE, weekly on Thursday) · buying calls "
               "and puts only, so the most a trade can lose is the premium paid · Educational tool, not investment advice.")
    c1, c2 = st.columns([1, 2])
    idx = c1.segmented_control("Index", list(OP.INDICES), format_func=lambda k: OP.INDICES[k]["name"],
                               default="NIFTY", key="opt_idx") or "NIFTY"
    exps = OP.expiries(idx, now, n=5)
    dflt = next((e for e in exps if OP.trading_days_left(e, now) >= OP.TESTED["min_days"]), exps[-1])
    exp = c2.selectbox("Expiry", exps, index=exps.index(dflt), key=f"opt_exp_{idx}",
                       format_func=lambda e: f"{e:%a %d %b} · {OP.trading_days_left(e, now)} trading day"
                                             f"{'s' if OP.trading_days_left(e, now) > 1 else ''} left · lot {OP.lot_size(idx, e)}")
    df, vix_df = opt_index_data(idx)
    if df is None or len(df) < 200:
        st.error(f"Couldn't download {OP.INDICES[idx]['name']} prices from Yahoo Finance. Try **Refresh all data**.")
        return
    S = float(df["Close"].iloc[-1])
    vol = float(vix_df["Close"].iloc[-1]) / 100 if vix_df is not None and len(vix_df) else 0.13
    res, dfi, _reg = c_opt_signal(idx, f"{len(df)}|{df.index[-1]}|{S}", df, vix_df, (wt, wf, wn))
    strikes = OP.strikes_around(S, idx, 8)

    # ---- live prices from Angel One, if connected
    conn = st.session_state.conns.get("in")
    angel = bool(conn and conn.get("broker") == "Angel One" and not demo)
    live, live_err, contracts = {}, None, {}
    if angel:
        try:
            with st.spinner("Getting live option prices from Angel One…"):
                contracts = c_angel_contracts()
                live = OP.angel_quotes(conn["creds"]["session"], contracts, idx, exp, strikes)
            if live.get("spot"):
                S = float(live["spot"])
        except Exception as e:
            live_err = str(e) or type(e).__name__
            live = {}
    atm_k = OP.atm(S, idx)
    if live:
        st.success(f"Live prices from your Angel One login · {OP.INDICES[idx]['name']} {S:,.2f}", icon=":material/bolt:")
    elif angel:
        st.warning(f"Angel One prices unavailable ({live_err}) - showing estimates from India VIX instead.")
    else:
        st.info(f"Option prices are **estimates** from India VIX ({vol:.1%}) - usually within a few rupees of the real "
                "price, but check your broker before trading. Log in to **Angel One** under *Connect your Indian "
                "broker* in the sidebar for live prices.", icon=":material/info:")

    want, want_why = OP.tested_entry(res)
    lean = OP.direction(res.signal) if res else None          # which way the index leans, even when it's "wait"
    m1, m2, m3, m4 = st.columns(4)
    chg = (S / float(df["Close"].iloc[-2]) - 1) if len(df) > 1 else 0.0
    m1.metric(OP.INDICES[idx]["name"], f"{S:,.0f}", f"{chg:+.2%}")
    m2.metric("India VIX", f"{vol * 100:.2f}" if vix_df is not None else "—",
              help="Expected yearly swing of the Nifty, in %. Higher = options cost more.")
    m3.metric("Tested rule says", {"CE": "Buy Call", "PE": "Buy Put"}.get(want, "Wait"),
              help="The index signal (trend, momentum, Supertrend, RSI, MACD - the same analysis as stocks) filtered by "
                   "the rule that held up in the 10-year test: enter only on the first day of a new signal, and buy "
                   "calls only on a Strong buy.")
    m4.metric("Expected move by expiry", f"±{S * vol * math.sqrt(OP.years_to(exp, now)):,.0f}",
              help="About two times in three, the index ends inside this range (from India VIX).")
    if want:
        st.success(f"**{'Buy Call' if want == 'CE' else 'Buy Put'}** - {want_why}", icon=":material/check_circle:")
    else:
        st.info(f"**Wait.** {want_why} You can still look at the plan below.", icon=":material/hourglass_empty:")
    if res is not None:
        with st.expander(f"Index signal details: {plain(res.signal).capitalize()} for {res.sessions} session"
                         f"{'s' if res.sessions != 1 else ''}"):
            st.markdown("\n".join(f"- {plain(x)}" for x in res.reasons_tech) or "No strong signals.")
            st.caption("Signals are confirmed at the day's close (3:30 PM); during the day they can still change.")

    # ---- the trade
    st.markdown("#### Trade plan")
    t1, t2 = st.columns(2)
    kind = t1.segmented_control("Option", ["CE", "PE"], default=want or lean or "CE", key=f"opt_kind_{idx}",
                                format_func=lambda k: "Call (CE) - gains if the index rises" if k == "CE"
                                else "Put (PE) - gains if the index falls") or (want or lean or "CE")
    k_test = OP.tested_strike(S, idx, kind)
    strike = t2.selectbox("Strike", strikes, index=strikes.index(k_test) if k_test in strikes else 8,
                          key=f"opt_k_{idx}_{kind}",
                          format_func=lambda k: f"{k:,.0f}" + (" · tested choice (2 strikes in the money)" if k == k_test else
                                                                " · at the money" if k == atm_k else
                                                                (" · cheaper, needs a bigger move" if (k > atm_k) == (kind == "CE")
                                                                 else " · costlier, moves more like the index")))
    lv = live.get((float(strike), kind), {}) if live else {}
    p = OP.plan(idx, S, res, vol, exp, kind, strike, live_premium=lv.get("ltp") or None, now=now)
    if live.get("lot"):
        p["lot"] = int(live["lot"])
    risk_amt_o = capital * risk_pct / 100
    used = sum(x["buy"] * x["lots"] * x["lot"] for x in book["pos"])
    cash_o = max(0.0, capital - used)
    lots, why = OP.size(p, risk_amt_o, cash_o)
    days = max(1, OP.trading_days_left(exp, now) - OP.TESTED["exit_before"])    # the rule sells 2 days before expiry
    s = c_opt_sim(f"{idx}|{exp}|{kind}|{strike}|{p['premium']}|{p['stop']}|{p['target']}|{df.index[-1]}", df, S, p, days)
    name = OP.contract_name(idx, exp, strike, kind)
    lot = p["lot"]
    with st.container(border=True):
        st.markdown(f"**{'Buy Call' if kind == 'CE' else 'Buy Put'} · {name}** @ **₹{p['premium']:,.2f}** "
                    f"({'live' if p['live'] else 'estimate'})")
        st.markdown(
            f"- **Stop-loss:** ₹{p['stop']:,.2f} ({p['stop'] / p['premium'] - 1:+.0%}, the tested rule) - roughly where the option is if the "
            f"index goes {'below' if kind == 'CE' else 'above'} {p['u_stop']:,.0f}\n"
            f"- **Target:** ₹{p['target']:,.2f} ({p['target'] / p['premium'] - 1:+.0%}) - roughly where it is if the index "
            f"reaches {p['u_target']:,.0f}\n"
            f"- **Time exit:** sell by {OP.TESTED['exit_before']} trading days before expiry if neither is hit\n"
            f"- **One lot** = {lot} units: costs ₹{p['premium'] * lot:,.0f} · loses ₹{(p['premium'] - p['stop']) * lot:,.0f} "
            f"at the stop · gains ₹{(p['target'] - p['premium']) * lot:,.0f} at the target\n"
            f"- **How it moves:** about ₹{abs(p['greeks']['delta']):.2f} for every 1-point index move; loses about "
            f"₹{abs(p['greeks']['theta']):.2f} a day to time decay (per unit)")
        if s:
            s = dict(s, cost=p["premium"] * lot)
            lab, cls, why_v = OP.verdict(s)
            st.markdown(f"<span class='dot {cls}'></span> **{lab}** · {s['runs']:,} practice runs to expiry · out of 100: "
                        f"**{s['p_target'] * 100:.0f}** hit the target, **{s['p_stop'] * 100:.0f}** hit the stop, "
                        f"{(s['p_exp_win'] + s['p_exp_loss']) * 100:.0f} were held to expiry "
                        f"({s['p_exp_win'] * 100:.0f} with a profit) · average ₹{s['avg_lot']:+,.0f} per lot",
                        unsafe_allow_html=True)
            st.caption(why_v)
        if want and kind != want:
            st.warning(f"This goes against the tested rule ({'Buy Call' if want == 'CE' else 'Buy Put'}).")
        elif not want:
            st.caption("The tested rule says **wait** today - this plan is for reference.")
        if OP.trading_days_left(exp, now) < OP.TESTED["min_days"]:
            st.caption(f"The tested rule uses an expiry at least {OP.TESTED['min_days']} trading days away - nearer "
                       "expiries lost money in the test (time decay).")
        if exp == now.date():
            st.warning("This option expires **today** - it can lose most of its value within hours.")
        if lots > 0:
            st.button(f"Buy {lots} lot{'s' if lots > 1 else ''} ({lots * lot} qty) @ ₹{p['premium']:,.2f}", type="primary",
                      width="stretch", on_click=_opt_buy, args=(p, lots), key=f"opt_buy_{idx}_{len(book['pos'])}",
                      help=f"Sized so the loss at the stop is within your {risk_pct:g}% risk per trade "
                           f"(₹{risk_amt_o:,.0f}) and the cost within your free cash (₹{cash_o:,.0f}). Adds it to "
                           "My option trades below - it does not place an order at your broker.")
        else:
            st.button(why, disabled=True, width="stretch", key=f"opt_nobuy_{idx}",
                      help="Try a strike further from the money (cheaper), raise Risk per trade, or add capital.")
        if s:
            with st.expander("See the practice runs"):
                figp = go.Figure()
                xs = list(range(s["days"] + 1))
                for row in s["paths"]:
                    figp.add_trace(go.Scatter(x=xs, y=row, mode="lines", line=dict(width=0.6, color="rgba(217,164,65,0.18)"),
                                              hoverinfo="skip", showlegend=False))
                for y, nm, col in ((p["target"], "Target", "#4cc38a"), (p["stop"], "Stop-loss", "#e5484d"),
                                   (p["premium"], "Buy price", "#ededed")):
                    figp.add_hline(y=y, line=dict(color=col, width=1, dash="dash"), annotation_text=f"{nm} ₹{y:,.2f}")
                figp.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Trading days from now",
                                   yaxis_title="Option price (₹)")
                st.plotly_chart(figp, width="stretch", config=CHART_CONFIG)
                st.caption(f"Each faint line is one practice run (200 of {s['runs']:,} drawn). Every run strings together real "
                           f"daily moves of the {OP.INDICES[idx]['name']} from the last 500 days, values the option each day "
                           "(prices checked once a day), and sells at the stop-loss (checked first) or target, or holds to "
                           "expiry, where it settles at the difference between the index and the strike.")

    # ---- track record of the tested rule
    st.markdown("#### Track record of this rule")
    with st.spinner("Replaying the rule on past years…"):
        tr = c_opt_track(idx, demo)
    if tr is None or tr.empty:
        st.caption("Couldn't download enough history to run the track record right now.")
    else:
        ts = OP.track_summary(tr)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Trades", f"{ts['trades']}", help=f"{ts['first']:%b %Y} to {ts['last']:%b %Y}, one lot each")
        k2.metric("Won", f"{ts['win']:.0%}")
        k3.metric("Average per lot", f"₹{ts['avg']:+,.0f}", help="After ₹0.50 slippage each way and all charges.")
        k4.metric("Worst losing run", f"₹{ts['maxdd']:,.0f}", help="Biggest drop in total profit from a peak, per lot.")
        st.markdown(f"Total **₹{ts['total']:+,.0f} per lot** · profit factor {ts['pf']:.2f} (wins ÷ losses) · "
                    f"profitable in **{ts['profit_years']} of {ts['n_years']} years**.")
        with st.expander("Year by year, and the last 15 trades"):
            yt = ts["years"].copy()
            yt["Win rate"] = (yt["Win rate"] * 100).round(0).astype(int).astype(str) + "%"
            st.dataframe(yt, width="stretch")
            st.dataframe(tr.tail(15).iloc[::-1], hide_index=True, width="stretch")
        st.caption("How the test works: every day the index signal is worked out from that day's close. On the first "
                   "day of a new signal (calls only on a Strong buy) it buys the option 2 strikes in the money with an "
                   "expiry at least 8 trading days away, priced from that day's India VIX. It then checks the index's "
                   "daily low/high against the -35% stop-loss (checked first) and +70% target, and sells 2 trading days "
                   "before expiry otherwise. Includes ₹0.50 slippage each way, brokerage, STT, fees and GST. Prices are "
                   "estimates (real option prices weren't available), and it uses today's lot size and expiry days for "
                   "the whole history. The rule was chosen on 2017-2022 data and confirmed on 2023-2026. A good past "
                   "record does not promise future profits.")

    # ---- option chain
    st.markdown("#### Option chain")
    rows = []
    T = OP.years_to(exp, now)
    for k in strikes:
        row = {"Strike": f"{k:,.0f}" + ("  ◀ ATM" if k == atm_k else "")}
        for kd, lab in (("CE", "Call"), ("PE", "Put")):
            q = live.get((float(k), kd), {}) if live else {}
            px_ = q.get("ltp") or OP.price(S, k, T, vol, kd)
            iv_k = OP.implied_vol(px_, S, k, T, kd) if q.get("ltp") else vol
            row[f"{lab} ₹"] = round(float(px_), 2)
            row[f"{lab} Δ"] = round(OP.greeks(S, k, T, iv_k or vol, kd)["delta"], 2)
            if live:
                row[f"{lab} OI"] = q.get("oi")
        rows.append(row)
    cols = (["Call OI"] if live else []) + ["Call Δ", "Call ₹", "Strike", "Put ₹", "Put Δ"] + (["Put OI"] if live else [])
    st.dataframe(pd.DataFrame(rows)[cols], hide_index=True, width="stretch")
    st.caption(("Live last-traded prices and open interest from Angel One." if live else
                "Estimated prices from India VIX (same volatility for every strike; real prices of far strikes are "
                "often a little higher).") + " Δ (delta) = how many rupees the option moves for a 1-point index move.")

    # ---- index chart with the plan's levels
    d = (dfi if dfi is not None else df).iloc[-120:]
    figi = go.Figure()
    if {"Open", "High", "Low"} <= set(d.columns):
        figi.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name=idx))
    else:
        figi.add_trace(go.Scatter(x=d.index, y=d["Close"], name=idx, line=dict(color="#ededed", width=1.4)))
    if "EMA20" in d:
        figi.add_trace(go.Scatter(x=d.index, y=d["EMA20"], name="EMA20", line=dict(width=1.2, color="#d9a441")))
    for y, nm, col in ((p["u_target"], "Index target", "#4cc38a"), (p["u_stop"], "Index stop", "#e5484d")):
        figi.add_hline(y=y, line=dict(color=col, width=1, dash="dash"), annotation_text=f"{nm} {y:,.0f}")
    figi.update_layout(height=380, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10),
                       legend=dict(orientation="h", y=1.02, x=0), dragmode="pan", uirevision=idx)
    figi.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(figi, width="stretch", config=CHART_CONFIG)

    # ---- my option trades
    st.markdown("#### My option trades")
    open_rows, settle = [], []
    live_pos = {}
    if angel and contracts and book["pos"]:
        try:
            live_pos = OP.angel_ltp(conn["creds"]["session"], contracts, book["pos"])
        except Exception:
            live_pos = {}
    spot, vols = {}, {}
    for pos in book["pos"]:
        i_ = pos["idx"]
        if i_ not in spot:
            dfx, vx = opt_index_data(i_)
            spot[i_] = (S if i_ == idx else float(dfx["Close"].iloc[-1])) if dfx is not None else None
            vols[i_] = float(vx["Close"].iloc[-1]) / 100 if vx is not None and len(vx) else vol
        e_ = date.fromisoformat(pos["expiry"])
        if spot[i_] is None:
            continue
        if e_ < now.date() or (e_ == now.date() and now.time() >= OP.CLOSE):
            settle.append(pos)
            continue
        ltp = live_pos.get(pos["id"]) or round(float(OP.price(spot[i_], pos["strike"], OP.years_to(e_, now), vols[i_], pos["kind"])), 2)
        act, why_a = OP.position_action(pos, ltp, now, res.signal if (res and i_ == idx) else None)
        qty = pos["lots"] * pos["lot"]
        open_rows.append({"id": pos["id"], "key": f"osel_{pos['id']}", "name": OP.contract_name(i_, e_, pos["strike"], pos["kind"]),
                          "lots": pos["lots"], "qty": qty, "buy": pos["buy"], "ltp": float(ltp), "time": pos["time"],
                          "act": act, "why": why_a, "live": pos["id"] in live_pos})
    if settle:          # expired: cash-settled at the intrinsic value (index close vs strike)
        for pos in settle:
            dfx, _ = opt_index_data(pos["idx"])
            e_ = date.fromisoformat(pos["expiry"])
            closes = dfx["Close"][dfx.index.date <= e_] if dfx is not None else pd.Series(dtype=float)
            ix = float(closes.iloc[-1]) if len(closes) else spot.get(pos["idx"]) or 0.0
            val = max(ix - pos["strike"], 0.0) if pos["kind"] == "CE" else max(pos["strike"] - ix, 0.0)
            qty = pos["lots"] * pos["lot"]
            book["closed"].append({"Contract": OP.contract_name(pos["idx"], e_, pos["strike"], pos["kind"]), "Lots": pos["lots"],
                                   "Qty": qty, "Buy": pos["buy"], "Sell": round(val, 2), "P&L ₹": (val - pos["buy"]) * qty,
                                   "Return %": (val / pos["buy"] - 1) * 100 if pos["buy"] else 0.0, "Bought": pos["time"],
                                   "Sold": e_.strftime("%d %b %Y") + " (expiry)", "Reason": f"Expired - settled at index {ix:,.0f}"})
        ids = {p_["id"] for p_ in settle}
        book["pos"] = [p_ for p_ in book["pos"] if p_["id"] not in ids]
        persist()
        st.info(f"{len(settle)} option trade(s) expired and were settled at the index close - see Closed option trades.")
    if not open_rows:
        st.caption("No open option trades. Use the Buy button above to add one.")
    else:
        inv = sum(x["buy"] * x["qty"] for x in open_rows)
        cur = sum(x["ltp"] * x["qty"] for x in open_rows)
        a1, a2, a3 = st.columns(3)
        a1.metric("Invested", f"₹{inv:,.0f}")
        a2.metric("Current value", f"₹{cur:,.0f}")
        a3.metric("P&L", f"₹{cur - inv:,.0f}", f"{(cur / inv - 1) if inv else 0:+.1%}")
        icon_c = {"EXIT": "red", "BOOK PROFIT": "green", "REVIEW": "orange", "HOLD": "gray"}
        with st.form("opt_exit_form", border=False):
            for x in open_rows:
                c1_, c2_ = st.columns([4, 1], vertical_alignment="center")
                c1_.checkbox(f":{icon_c[x['act']]}[●] **{x['name']}** · {x['lots']} lot ({x['qty']}) @ ₹{x['buy']:,.2f} → "
                             f"₹{x['ltp']:,.2f}{'' if x['live'] else ' est.'} · P&L **₹{(x['ltp'] - x['buy']) * x['qty']:,.0f}** · "
                             f"{x['act'].capitalize()} - {x['why']}", key=x["key"])
                c2_.form_submit_button("Exit now" if x["act"] == "EXIT" else "Sell", key=f"osell_{x['id']}",
                                       on_click=_opt_sell, args=(open_rows, x["id"]), width="stretch",
                                       type="primary" if x["act"] in ("EXIT", "BOOK PROFIT") else "secondary")
            if len(open_rows) > 1:
                st.form_submit_button("Sell ticked option trades", icon=":material/done_all:", key="osell_many",
                                      on_click=_opt_sell, args=(open_rows,), width="stretch")
        st.caption("Selling here only updates this list - sell at your broker too. Prices marked *est.* are estimates.")
    if book["closed"]:
        with st.expander(f"Closed option trades ({len(book['closed'])}) · realised P&L "
                         f"₹{sum(c.get('P&L ₹', 0) for c in book['closed']):,.0f}"):
            st.dataframe(pd.DataFrame(book["closed"]), hide_index=True, width="stretch")
    st.caption("SEBI's studies found about 9 in 10 individual F&O traders lost money. Options lose value every day "
               "(time decay), so a trade can lose even when the index moves your way slowly. Charges: brokerage, STT, "
               "exchange fees and GST apply at your broker. Not investment advice.")


if OPTIONS:
    options_page()
    UI.footer()
    st.stop()


loaded = load_all()
if loaded is None:
    st.error("Price download failed (internet / Yahoo Finance blocked?). Switch on **Demo mode** in the sidebar to try the app.")
    UI.footer()
    st.stop()
uni, note, prices, funds, news, nifty, vix, fx = loaded
regime = E.market_regime(nifty, vix, BENCH_NAME, VIX_NAME or "VIX")


def _fingerprint(*parts, frames=None):
    """Cheap fingerprint of the scoring inputs: settings, funds, news, and each price series' length + last bar."""
    h = hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode())
    for k in sorted(frames or {}):
        d = frames[k]
        if d is None or not len(d):
            h.update(f"{k}|0".encode())
            continue
        h.update(f"{k}|{len(d)}|{d.index[0]}|{d.index[-1]}|{d.iloc[-1].to_numpy().tolist()}".encode())
    return h.hexdigest()


@st.cache_data(ttl=3600, max_entries=24, show_spinner=False)
def c_analyse(key, _uni, _prices, _funds, _news, _nifty, _regime, w, use_fund, bench_name):
    """Score every stock once per data refresh. Buy / Sell clicks rerun the page; this keeps them fast."""
    return E.analyse(_uni, _prices, _funds, _news, _nifty, _regime, w, use_fund=use_fund, bench_name=bench_name)


def analyse_cached(u, p, f, n, nf, rg, w):
    key = _fingerprint(mkt, list(u["symbol"]), list(u.get("sector", [])), f, n, rg, w, M["fund"], BENCH_NAME,
                       str(datetime.now(E.IST).date()), frames={**p, "__bench__": nf})
    return c_analyse(key, u, p, f, n, nf, rg, w, M["fund"], BENCH_NAME)


results, ind = analyse_cached(uni, prices, funds, news, nifty, regime, (wt, wf, wn))
by_sym = {r.symbol: r for r in results}
df = E.results_frame(results)

# ---- watchlist + searched symbols that aren't in this market's list: download and score them too
UNI_SYMS = set(uni["symbol"])
extra_syms = [s for s in dict.fromkeys(st.session_state.watch.get(mkt, []) + st.session_state.searched.get(mkt, []))
              if s not in by_sym]
not_found = []
if extra_syms and not demo:
    xp = c_extra_prices(tuple(extra_syms), M["suffix"], M["usd"])
    xf = c_funds(tuple(sorted(xp)), M["suffix"]) if (M["fund"] and xp) else {}
    xu = pd.DataFrame([{"symbol": s, "name": (xf.get(s, {}).get("shortName") or s), "sector": "Unknown"} for s in xp],
                      columns=["symbol", "name", "sector"])
    if xp:
        xres, xind = analyse_cached(xu, xp, {**funds, **xf}, news, nifty, regime, (wt, wf, wn))
        for r in xres:
            by_sym[r.symbol] = r
        ind.update(xind)
        funds = {**funds, **xf}
    not_found = [s for s in extra_syms if s not in by_sym]
for s in not_found:                        # searched symbols that don't exist: forget them
    if s in st.session_state.searched.get(mkt, []):
        st.session_state.searched[mkt].remove(s)

# ---- results-day dates for stocks you might buy or already own
earn = {}
if M["kind"] == "stock" and not demo:
    _cand = [r.symbol for r in results if r.signal in ("STRONG BUY", "BUY")][:30]
    _cand += [str(x).strip().upper() for x in st.session_state.get("hold", pd.DataFrame(columns=["Symbol"]))["Symbol"].dropna()]
    _cand += st.session_state.watch.get(mkt, []) + st.session_state.searched.get(mkt, [])
    earn = c_earnings(tuple(sorted(set(s for s in _cand if s in by_sym))), M["suffix"])
risk_amt = capital * risk_pct / 100


CAP_FRAC = 1.0 if capital < 50_000 else 0.20  # small accounts may put all capital in one stock


def lev_for(r):
    """Futures leverage for this coin: your setting, lowered so the stop-loss sits well above the liquidation price
    (roughly 1/leverage below the entry). Always 1 for stocks, ETFs and spot crypto."""
    if LEV_FUT <= 1 or r.price <= 0:
        return 1
    dist = (r.price - r.stop) / r.price
    return LEV_FUT if dist <= 0 else max(1, min(LEV_FUT, int(0.8 / dist)))


def qty_for(r):
    entry = (r.entry_low + r.entry_high) / 2
    per = max(entry - r.stop, 0.01)
    q = qround(risk_amt / per)
    return max(0, min(q, qround(capital * CAP_FRAC * lev_for(r) / entry)))


def since_text(r):
    if r.fresh:
        return "New today · started on the latest trading day"
    word = {"STRONG BUY": "Bullish", "BUY": "Bullish", "SELL / EXIT": "Bearish"}.get(r.signal, "Neutral")
    return f"{word} since {r.since.strftime('%d %b')} ({r.sessions} sessions)"


@st.cache_data(ttl=3600, show_spinner=False, max_entries=500)
def c_sim(sym, last_day, entry, stop, target, _df):
    """10,000 replays of the next 20 trading days for one buy plan (cached per stock, day and plan)."""
    if _df is None or len(_df) < X.SIM_MIN_HISTORY:
        return None
    return X.simulate_trade(X.sim_ratios(_df), entry, stop, target)


def sim_for(r):
    df = prices.get(r.symbol)
    if df is None or r.signal not in ("STRONG BUY", "BUY"):
        return None
    try:
        px_, st_ = float(r.price), float(r.stop)
        tgt = float(r.target1) if r.target1 > px_ * 1.005 else px_ + 2 * (px_ - st_)   # the same take-profit Buy uses
        return c_sim(r.symbol, str(df.index[-1])[:10], px_, st_, tgt, df)
    except Exception:
        return None


def plain_verdict(s):
    """(short label, dot class, one-sentence meaning) in everyday words."""
    if s["p_target"] + s["p_stop"] == 0:
        return "Too slow to tell", "amb", "In almost every practice run the price never reached the target or the stop."
    if s["favourable"]:
        return "Odds look good", "pos", "In practice runs this trade made money more often than it needed to."
    if "stop" in s["verdict"] and "break-even" not in s["verdict"] and "coin" not in s["verdict"]:
        return "Odds look poor", "neg", "In practice runs the stop-loss was hit too often for the target to make up for it."
    return "About even", "amb", "In practice runs the wins and losses roughly cancelled out."


def per100(p):
    return f"{round(p * 100):.0f}"


def sim_line(r):
    s = sim_for(r)
    if not s:
        return ""
    lab, cls, _ = plain_verdict(s)
    return (f"<div class='c-sim'><span class='dot {cls}'></span>{lab} <span class='muted'>· "
            f"{s['runs']:,} practice runs</span>"
            f"<span class='c-sim-n'>Out of 100: {per100(s['p_target'])} hit the target, {per100(s['p_stop'])} hit the "
            f"stop, {per100(s['p_open'])} still waiting after {s['days']} days</span></div>")


@st.dialog("Trade simulation", width="large")
def sim_dialog(sym):
    r = next((x for x in results if x.symbol == sym), None)
    s = sim_for(r) if r is not None else None
    if not s:
        st.info("Not enough price history to simulate this trade.")
        return
    yrs = max(1, round(s["history_days"] / 250))
    render_sim(s, sym, {
        "replay": (f"We replayed this exact trade {s['runs']:,} times, using {sym}'s real day-to-day price moves from the "
                   f"last {s['history_days']} trading days (about {yrs} year{'s' if yrs > 1 else ''}), shuffled into new "
                   f"orders. Each replay follows the next **{s['days']} trading days (about a month)**:"),
        "open": f"still waiting after {s['days']} days", "Open": f"Still waiting at day {s['days']}",
        "open_end": f"If neither happens in {s['days']} days, the trade is still waiting.",
        "open_note": "Many runs \"still waiting\" means the target may be too far to reach in a month.",
        "x": list(range(0, s["days"] + 1)), "x_title": "Trading days after you buy",
        "gloss_open": "- **Still waiting:** after a month the price was between the stop-loss and the target.",
        "lines": "Each faint line is one practice run (200 are drawn)."})


def render_sim(s, sym, tx):
    """The plain-language results window shared by the swing (daily) and intraday (5-minute) simulations."""
    lab, cls, meaning = plain_verdict(s)
    risk_ps = s["entry"] - s["stop"]                       # rupees lost per share if the stop is hit
    gain_ps = s["target"] - s["entry"]                     # rupees made per share at the target
    stake = risk_amt                                       # the "Risk per trade" amount from the sidebar
    money = s["r"] * stake                                 # each run's profit/loss in rupees at that stake
    avg_rs = float(money.mean())
    st.markdown(f"### {sym}: what happened in {s['runs']:,} practice runs")
    _nt, _ns = per100(s["p_target"]), per100(s["p_stop"])
    _size = ("bigger than" if gain_ps > risk_ps * 1.1 else "smaller than" if gain_ps < risk_ps * 0.9 else "about the same as")
    _end = {"pos": "so overall the wins came out ahead", "neg": "so overall the losses outweighed the wins",
            "amb": "so overall the wins and losses roughly cancelled out"}[cls]
    (st.success if cls == "pos" else st.error if cls == "neg" else st.warning)(
        f"**{lab}.** {_nt} in 100 runs reached the target and {_ns} hit the stop-loss. Each win "
        f"(+₹{E.px(gain_ps)} a share) is {_size} each loss (−₹{E.px(risk_ps)} a share), {_end}: about "
        f"{'+' if avg_rs >= 0 else '−'}₹{abs(avg_rs):,.0f} per trade on average when risking ₹{stake:,.0f}."
        if s["p_target"] + s["p_stop"] > 0 else f"**{lab}.** {meaning}")
    st.markdown(
        tx["replay"] + "\n\n"
        f"- You buy at **₹{E.px(s['entry'])}**.\n"
        f"- If the price rises to **₹{E.px(s['target'])}** (the target, **+₹{E.px(gain_ps)}** a share), you take the profit.\n"
        f"- If it falls to **₹{E.px(s['stop'])}** (the stop-loss, **−₹{E.px(risk_ps)}** a share), you sell to limit the loss.\n"
        f"- {tx['open_end']}")
    # 100 trades at a glance
    nt, ns = round(s["p_target"] * 100), round(s["p_stop"] * 100)
    no = 100 - nt - ns
    st.markdown("**Out of every 100 practice runs**")
    fig0 = go.Figure()
    for n_, c_, lab_ in ((nt, "#4cc38a", "reached the target"), (ns, "#e5484d", "hit the stop-loss"),
                         (no, "#85858b", tx["open"])):
        if n_ > 0:
            fig0.add_trace(go.Bar(x=[n_], y=[""], orientation="h", marker_color=c_, name=f"{n_} {lab_}",
                                  text=[f"{n_}"], textposition="inside", insidetextanchor="middle",
                                  hovertemplate=f"{n_} out of 100 {lab_}<extra></extra>"))
    fig0.update_layout(barmode="stack", height=110, margin=dict(l=0, r=0, t=0, b=0), showlegend=True,
                       legend=dict(orientation="h", y=-0.6, traceorder="normal"), xaxis=dict(visible=False, range=[0, 100]),
                       yaxis=dict(visible=False), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig0, width="stretch", config={"displayModeBar": False})
    m1, m2, m3 = st.columns(3)
    m1.metric("Reached the target", f"{nt} in 100")
    m2.metric("Hit the stop-loss", f"{ns} in 100")
    m3.metric("Average profit per trade", f"{'+' if avg_rs >= 0 else '−'}₹{abs(avg_rs):,.0f}",
              help=f"If you took this trade many times, risking ₹{stake:,.0f} each time (your Risk per trade setting), "
                   "this is what one trade made or lost on average across all the practice runs.")
    with st.expander("Is that good? How to judge these numbers"):
        st.markdown(
            f"A win here makes **₹{E.px(gain_ps)}** a share and a loss costs **₹{E.px(risk_ps)}** a share, so one win "
            f"pays for about **{s['target_r']:.1f}** losses. That means the trade breaks even if the target comes first "
            f"in about **{per100(s['need'])} out of 100** trades that finish. In these practice runs it came first in "
            f"**{per100(s['got'])} out of 100** that finished.\n\n"
            "- More than that → the odds lean your way.\n- Fewer → the stop-loss gets hit too often.\n\n"
            + tx["open_note"])
    # the simulation graph: every possible price path, with the middle 50 % and 90 % shaded
    st.markdown("**Where the price went in the practice runs**")
    st.caption(tx["lines"] + " The gold line is the middle outcome; the darker "
               "band holds half of all runs and the lighter band 9 in 10. Green dotted line = target, red = stop-loss.")
    d = tx["x"]
    pct = np.column_stack([np.full(5, s["entry"]), s["fan"]])
    fig = go.Figure()
    for path in s["sample"]:
        fig.add_trace(go.Scatter(x=d, y=np.r_[s["entry"], path], mode="lines", line=dict(width=1, color="rgba(237,237,237,.07)"),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d, y=pct[4], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d, y=pct[0], fill="tonexty", fillcolor="rgba(217,164,65,.12)", line=dict(width=0),
                             name="9 in 10 runs"))
    fig.add_trace(go.Scatter(x=d, y=pct[3], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d, y=pct[1], fill="tonexty", fillcolor="rgba(217,164,65,.22)", line=dict(width=0),
                             name="Half of runs"))
    fig.add_trace(go.Scatter(x=d, y=pct[2], line=dict(color="#d9a441", width=2), name="Middle outcome"))
    for y, c, n in ((s["target"], "#4cc38a", "Target"), (s["entry"], "#a1a1a6", "You buy"), (s["stop"], "#e5484d", "Stop-loss")):
        fig.add_hline(y=y, line=dict(color=c, width=1, dash="dot"), annotation_text=f"{n} ₹{E.px(y)}",
                      annotation_position="top left", annotation_font_color=c)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title=tx["x_title"], yaxis_title="Price (₹)", legend=dict(orientation="h", y=-0.25),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    # every outcome, in rupees, stacked by how the run ended
    st.markdown(f"**How much each of the {s['runs']:,} runs made or lost**")
    st.caption(f"Risking ₹{stake:,.0f} a trade. Bars on the right of 0 made money, bars on the left lost money; the taller "
               "the bar, the more runs ended there. Red bars past the stop show losses made bigger by the price "
               "opening below the stop-loss.")
    lo_e, hi_e = max(-2.0, float(s["r"].min())), min(4.0, float(s["r"].max())) + 1e-9
    edges = np.linspace(lo_e, hi_e, 41)
    fig2 = go.Figure()
    for oc, c, n in (("stop", "#e5484d", "Hit the stop-loss"), ("open", "#85858b", tx["Open"]),
                     ("target", "#4cc38a", "Reached the target")):
        v = np.clip(s["r"][s["outcome"] == oc], edges[0], edges[-1])
        cnt, _ = np.histogram(v, edges)
        fig2.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2 * stake, y=cnt, width=np.diff(edges) * stake,
                              marker_color=c, name=n, hovertemplate="%{y} runs around ₹%{x:,.0f}<extra></extra>"))
    fig2.add_vline(x=0, line=dict(color="#a1a1a6", width=1))
    fig2.update_layout(barmode="stack", height=280, margin=dict(l=10, r=10, t=10, b=10), bargap=0.05,
                       xaxis_title="Profit or loss per trade (₹)", yaxis_title="Number of runs", xaxis_tickprefix="₹",
                       xaxis_tickformat=",.0f", legend=dict(orientation="h", y=-0.3, traceorder="normal"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
    lo, mid, hi = s["final_pct"]
    st.caption(f"Where the price was when each run ended: usually around ₹{E.px(mid)}; 9 runs in 10 ended between "
               f"₹{E.px(lo)} and ₹{E.px(hi)}.")
    runs = pd.DataFrame({"Run": np.arange(1, s["runs"] + 1),
                         "What happened": pd.Series(s["outcome"]).map({"target": "Reached the target",
                                                                       "stop": "Hit the stop-loss",
                                                                       "open": tx["Open"]}),
                         tx.get("end_col", "Day it ended"): (np.asarray(tx["ends"])[s["exit_day"] - 1] if tx.get("ends")
                                                             else s["exit_day"]),
                         "Price it ended at (₹)": np.round(s["exit_px"], 2),
                         "Profit or loss (₹)": np.round(money, 0)})
    st.markdown(f"**All {s['runs']:,} practice runs**")
    st.dataframe(runs, hide_index=True, height=300, width="stretch",
                 column_config={"Profit or loss (₹)": st.column_config.NumberColumn(format="₹%,.0f")})
    st.download_button("Download all runs (CSV)", runs.to_csv(index=False).encode(), f"{sym}_simulations.csv", "text/csv")
    with st.expander("What do these words mean?"):
        st.markdown(
            "- **Practice run (simulation):** a made-up version of the next month, built from real days this stock "
            "has already had, picked at random.\n"
            "- **Target:** the price where you plan to sell for a profit.\n"
            "- **Stop-loss:** the price where you sell to stop a loss growing.\n"
            f"- **Risk per trade:** the most you planned to lose on one trade - ₹{stake:,.0f} with your settings.\n"
            + tx["gloss_open"])
    st.caption("These are odds from past prices, not a promise: results, news and sudden market moves can do things "
               "this stock's past days never did, and they shuffle away trends. Use them to check whether the stop and "
               "target make sense, not to decide whether the stock will rise. Method from the open-source "
               f"day-trader-skill (MIT), {tx.get('method', 'adapted to daily prices')}. Educational tool, not investment advice.")


@st.cache_data(ttl=600, show_spinner=False)
def c_intraday_hist(ticker, usd=False):
    """About 60 days of 5-minute candles for the intraday simulator."""
    d = X.fetch_intraday(ticker, "5m", period="60d")
    if d is not None and usd:
        fx_ = c_fx()
        if not fx_:
            return None
        d = d.copy()
        d[["Open", "High", "Low", "Close"]] = d[["Open", "High", "Low", "Close"]] * fx_
    return d


def _hm(t):
    return f"{int(t[:2]) % 12 or 12}:{t[3:]} {'AM' if int(t[:2]) < 12 else 'PM'}"


def _end5(t):
    """'15:15' (a bar's start) -> '15:20' (when that 5-minute bar ends)."""
    m = (int(t[:2]) * 60 + int(t[3:]) + 5) % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


@st.dialog("Intraday practice runs", width="large")
def intraday_dialog(sym, ticker):
    di = c_intraday_hist(ticker, M["usd"])
    if di is None or len(di) < 200:
        st.info("Yahoo Finance has no recent 5-minute candles for this symbol, so an intraday trade can't be simulated.")
        return
    pools, ndays = X.intraday_pools(di)
    slots = sorted(pools)
    if M["hours"] is not None:                         # stock market: one session, square-off before the close
        tz, (h0, m0), (h1, m1) = M["hours"]
        close_min = h1 * 60 + m1
        sq_min = close_min - (10 if tz == "Asia/Kolkata" else 0)   # Indian brokers square off around 3:20 PM
        session = [t for t in slots if h0 * 60 + m0 <= int(t[:2]) * 60 + int(t[3:]) < sq_min]
        now = datetime.now(ZoneInfo(tz))
        end_label = f"{sq_min // 60 % 12 or 12}:{sq_min % 60:02d} PM"
    else:                                              # crypto never closes: the next 6 hours
        session = slots
        now = datetime.now(ZoneInfo("UTC"))
        end_label = None
    if not session:
        st.info("Not enough 5-minute history for this symbol.")
        return
    nowm = now.hour * 60 + now.minute
    later = [t for t in session if int(t[:2]) * 60 + int(t[3:]) >= nowm]
    if M["hours"] is None:
        start_opts = session
        default = later[0] if later else session[0]
    else:
        start_opts = session[:-1] or session
        default = later[0] if later and later[0] in start_opts else start_opts[0]
    last = float(di["Close"].iloc[-1])
    tr = pd.concat([di["High"] - di["Low"], (di["High"] - di["Close"].shift()).abs(),
                    (di["Low"] - di["Close"].shift()).abs()], axis=1).max(axis=1)
    atr5 = float(tr.tail(14 * 5).mean())                # average 5-minute range lately
    st.caption(f"Pick when you'd buy and your levels. Suggested levels: stop-loss 3× the usual 5-minute move below the "
               f"price, target twice as far above. Last 5-minute price ₹{E.px(last)} at "
               f"{di.index[-1].strftime('%d %b %H:%M')} (stocks are ~15 min delayed).")
    c0, c1, c2, c3 = st.columns(4)
    clock = {"Asia/Kolkata": "IST", "America/New_York": "New York time"}.get(M["hours"][0] if M["hours"] else "", "UTC")
    start = c0.selectbox(f"Buy at ({clock})", start_opts, index=start_opts.index(default), format_func=_hm,
                         key=f"isim_start_{sym}")
    entry = c1.number_input("Buy price (₹)", value=float(tick(last)), min_value=0.0, format="%.2f", key=f"isim_e_{sym}")
    stop = c2.number_input("Stop-loss (₹)", value=float(tick(last - 3 * atr5)), min_value=0.0, format="%.2f",
                           key=f"isim_s_{sym}")
    target = c3.number_input("Target (₹)", value=float(tick(last + 6 * atr5)), min_value=0.0, format="%.2f",
                             key=f"isim_t_{sym}")
    if not (stop < entry < target):
        st.warning("The stop-loss must be below the buy price and the target above it.")
        return
    lev = LEV_MIS if M["hours"] is not None else LEV_FUT
    if M["hours"] is None and lev > 1:       # keep the stop well above the futures liquidation price
        lev = max(1, min(lev, int(0.8 * entry / (entry - stop))))
    cash, per = cash_left()[0], entry - stop
    q1 = qround(max(0.0, min(risk_amt / per, cash / entry)))
    ql = qround(max(0.0, min(risk_amt / per, cash * lev / entry)))
    if ql > 0:
        st.markdown(f"**Trade size{f' with {lev}× leverage' if lev > 1 else ''}:** {fq(ql)} @ ₹{E.px(entry)} = "
                    f"₹{ql * entry:,.0f} position · ₹{ql * entry / lev:,.0f} of your money"
                    f"{' as margin' if lev > 1 else ''} · loss if the stop-loss hits **₹{ql * per:,.0f}** · "
                    f"gain at target **₹{ql * (target - entry):,.0f}**"
                    + (f" · without leverage you could buy {fq(q1)}" if lev > 1 and q1 != ql else ""))
    else:
        st.caption(f"Your free cash (₹{cash:,.0f}){f' with {lev}× leverage' if lev > 1 else ''} can't buy even one "
                   f"at this price with your {risk_pct:g}% risk per trade.")
    if M["hours"] is None:
        i0 = session.index(start)
        times = [session[(i0 + k) % len(session)] for k in range(72)]      # 6 hours of 5-minute bars
        end_label = _hm(_end5(times[-1])) + " UTC (6 hours later)"
    else:
        times = [t for t in session if t >= start]
    s = X.simulate_intraday(pools, tuple(times), entry, stop, target, ndays)
    if not s:
        st.info(f"Only {ndays} days of 5-minute history - at least {X.SIM_MIN_DAYS_INTRADAY} are needed.")
        return
    ends = [_hm(_end5(t)) for t in times]
    render_sim(s, sym, {
        "replay": (f"We replayed this trade {s['runs']:,} times. Each replay rebuilds the rest of the day from {sym}'s "
                   f"real 5-minute price moves over the last {ndays} trading days: for every 5 minutes from "
                   f"**{_hm(start)} to {end_label}**, it picks how the price moved at that same time of day on a random "
                   "past day:"),
        "open": f"sold at {end_label}", "Open": f"Sold at {end_label}",
        "open_end": (f"If neither happens by {end_label}, you sell at that price - intraday trades close the same day."
                     if M["hours"] is not None else f"If neither happens by {end_label}, you sell at that price."),
        "open_note": f"Many runs \"sold at {end_label}\" means the target is too far to reach in the time left today.",
        "x": ["Buy"] + ends, "x_title": f"Time of day ({clock})",
        "gloss_open": ("- **Sold at end of day:** intraday trades must close the same day; Indian brokers square them "
                       "off around 3:20 PM." if M["hours"] is not None else
                       "- **Sold after 6 hours:** the practice run stops and sells at the price then."),
        "lines": "Each faint line is one practice run (200 are drawn), 5 minutes at a time.",
        "end_col": "Time it ended", "ends": ends, "method": "on 5-minute bars as originally designed"})


def sim_menu(r, where):
    if sim_for(r) and st.button("", icon=":material/more_vert:", key=f"{where}_sim_{r.symbol}", type="tertiary",
                                help="See the 10,000 practice runs, explained"):
        sim_dialog(r.symbol)


def card_head(r):
    return (f"<div class='c-top'><span class='c-sym'>{r.symbol}</span>{badge(r.signal)}</div>"
            f"<div class='c-name'>{html.escape(str(r.name))}</div>")


def card(r):
    ext = str(r.entry).startswith("Extended")
    return f"""<div class='c-score'><span class='mono c-big'>{r.score:.0f}</span><span class='c-lab'>score</span>
<span class='mono c-parts' title='Technical · Fundamental · News'>T {r.tech:.0f} · F {r.fund:.0f} · N {r.news:.0f}</span></div>
<div class='c-since{" new" if r.fresh else ""}'><span class='dot'></span>{since_text(r)}</div>
<div class='ladder'>
<div><span>Last</span><b>₹{E.px(r.price)}</b></div>
<div><span>{"Pullback to" if ext else "Entry"}</span><b>₹{E.px(r.entry_low)}–{E.px(r.entry_high)}</b></div>
<div class='st'><span>Stop</span><b>₹{E.px(r.stop)}</b></div>
<div class='tg'><span>Targets</span><b>₹{E.px(r.target1)} · {E.px(r.target2)}</b></div>
</div>
{sim_line(r)}<div class='c-foot'>{qty_text(r)} · RSI {r.rsi:.0f}</div>{earn_html(r.symbol)}"""


def card_box(r, where):
    """Header (symbol, signal, ⋮ simulation menu) and the card body."""
    with st.container(horizontal=True, vertical_alignment="top", gap="small"):
        st.markdown(card_head(r), unsafe_allow_html=True, width="stretch")
        sim_menu(r, where)
    st.markdown(card(r), unsafe_allow_html=True)


def show_card(r, where):
    """A signal card with its Buy button inside the same box."""
    with st.container(border=True):
        card_box(r, where)
        if r.signal in ("STRONG BUY", "BUY"):
            buy_button(r, where)


def earn_html(sym):
    n = X.earnings_note(earn.get(sym))
    return f"<div class='c-warn'>{html.escape(plain(n))}</div>" if n else ""


def qty_text(r):
    q = qty_for(r)
    if q > 0:
        L = lev_for(r)
        return (f"Suggested qty {fq(q)} · risk ₹{risk_amt:,.0f}"
                + (f" · {L}× futures, margin ₹{q * r.price / L:,.0f}" if L > 1 else ""))
    c = capital_needed(r)
    if c is None:
        return "Stop-loss is above the price - no buy"
    if (r.price - r.stop) * 100 / risk_pct >= r.price:          # the stop distance, not the price, sets the bar
        rp = raise_pct(r)
        return (f"1 share risks ₹{r.price - r.stop:,.0f} to its stop · at {risk_pct:g}% risk per trade that needs "
                f"₹{c:,.0f} capital (you have ₹{capital:,.0f})" + (f" - or {rp:g}% risk per trade" if rp else ""))
    return f"1 share costs ₹{E.px(r.price)} · needs ₹{c:,.0f} capital (you have ₹{capital:,.0f})"


# ---------------------------------------------------------------- header
asof = max((r.asof for r in results if r.asof), default=None)
st.caption(f"{note} · prices up to **{asof.strftime('%a %d %b %Y') if asof else '—'}** · "
           f"refreshed {datetime.now(E.IST).strftime('%d %b, %I:%M %p IST')} · Educational tool, not investment advice.")
_now = datetime.now(E.IST)
if asof and not demo and mkt in ("india", "etf") and _now.weekday() < 5 and _now.hour >= 16 and asof < _now.date():
    st.info(f"Today's closing prices aren't in yet (latest is {asof.strftime('%d %b')}). "
            "Yahoo Finance usually updates within an hour of the 3:30 PM close - press **Refresh all data** later.")
if demo:
    st.warning("Demo mode: all prices, fundamentals and headlines are synthetic sample data.")
elif market_open():
    nxt = datetime.fromtimestamp(st.session_state["_last_full_run"] + REFRESH_SEC, E.IST).strftime("%I:%M %p")
    if M["hours"] is None:
        st.info("**Crypto trades 24/7.** Each daily candle closes at 5:30 AM IST (midnight UTC), so signals can change "
                "at any time of day and are most settled just after 5:30 AM. Coins can move 10-20% in a day. "
                + (f"Next auto-refresh around {nxt}." if auto else "Auto-refresh is off."))
    else:
        close_txt = "the 4 PM New York close (about 2:30 AM IST)" if mkt == "foreign" else "the 3:30 PM close"
        st.warning(f"**Market is open - signals are provisional.** Today's candle is still forming, so a BUY or SELL "
                   f"can change before {close_txt}. "
                   + (f"Next auto-refresh around {nxt} (prices are ~15 min delayed)." if auto else "Auto-refresh is off."))

above200 = np.mean([d["Close"].iloc[-1] > d["SMA200"].iloc[-1] for d in ind.values() if pd.notna(d["SMA200"].iloc[-1])]) if ind else 0
counts = df["Signal"].value_counts()
mood = np.mean([n["sentiment"] for n in news[:80]]) if news else 0
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric(BENCH_NAME + (" (US$)" if M["kind"] == "crypto" else ""),
          f"{regime.get('nifty', 0):,.0f}" if "nifty" in regime else "—",
          f"{regime.get('nifty_chg', 0):+.2%}" if "nifty_chg" in regime else None)
if VIX_NAME:
    c2.metric(VIX_NAME, f"{regime['vix']:.2f}" if "vix" in regime else "—")
else:
    c2.metric("US$ → ₹", f"₹{E.px(fx)}" if fx else "—")
c3.metric("Market regime", regime["label"])
c4.metric("Above 200-DMA", f"{above200:.0%}", help="Share of stocks trading above their 200-day moving average")
c5.metric("News mood", f"{mood:+.2f}", "positive" if mood > 0.05 else ("negative" if mood < -0.05 else "neutral"),
          delta_color="normal" if mood > 0.05 else ("inverse" if mood < -0.05 else "off"))
c6.metric("Buy / exit ideas", f"{counts.get('STRONG BUY', 0) + counts.get('BUY', 0)} / {counts.get('SELL / EXIT', 0)}")
_tape = []
if "nifty" in regime:
    _tape.append((BENCH_NAME, f"{regime['nifty']:,.0f}", regime["nifty_chg"] * 100 if "nifty_chg" in regime else None))
if VIX_NAME and "vix" in regime:
    _tape.append((VIX_NAME, f"{regime['vix']:.2f}", None))
if len(df):
    for _, _r in df.sort_values("Score", ascending=False).head(18).iterrows():
        _tape.append((str(_r["Symbol"]), "₹" + E.px(_r["Price"]), float(_r["1D %"]) if pd.notna(_r["1D %"]) else None))
UI.ticker(_tape)
for n_ in regime.get("notes", []):
    st.info(n_)

# ---------------------------------------------------------------- portfolio state (shared by Signals and My portfolio)
HCOLS = ["Symbol", "Buy price", "Qty", "Stop loss", "Take profit", "Buy date"]


def norm_hold(dfh):
    """Make sure holdings have every column (older CSVs have no stop-loss / take-profit / buy date)."""
    dfh = dfh.copy()
    for c in HCOLS:
        if c not in dfh.columns:
            dfh[c] = np.nan
    for c in HCOLS[1:5]:
        dfh[c] = pd.to_numeric(dfh[c], errors="coerce")
    dfh["Buy date"] = pd.to_datetime(dfh["Buy date"], errors="coerce").dt.normalize()
    dfh["Symbol"] = dfh["Symbol"].astype(object)
    return dfh[HCOLS]


st.session_state.setdefault("books", {})       # each market keeps its own holdings and closed trades
st.session_state.setdefault("hold_ver", 0)
if st.session_state.get("book_mkt") != mkt:
    prev = st.session_state.get("book_mkt")
    if prev is not None and "hold" in st.session_state:
        st.session_state.books[prev] = {"hold": st.session_state.hold, "closed": st.session_state.get("closed", []),
                                        "last_exit": st.session_state.get("last_exit")}
    book = st.session_state.books.get(mkt)
    if book:
        st.session_state.hold, st.session_state.closed = book["hold"], book["closed"]
        st.session_state.last_exit = book["last_exit"]
    else:
        st.session_state.hold = pd.DataFrame(columns=HCOLS)          # new account: start empty
        st.session_state.closed, st.session_state.last_exit = [], None
    st.session_state.hold_ver += 1
    st.session_state.book_mkt = mkt
st.session_state.hold = norm_hold(st.session_state.hold)
st.session_state.setdefault("closed", [])
st.session_state.setdefault("last_exit", None)


def set_holdings(dfh):
    """Replace holdings and reset the editor so its old edits don't re-apply."""
    st.session_state.hold = norm_hold(dfh).reset_index(drop=True)
    st.session_state.hold_ver += 1
    persist()


def today_ts():
    return pd.Timestamp(datetime.now(E.IST).date())


def cash_left(dfh=None):
    dfh = st.session_state.hold if dfh is None else dfh
    try:
        cost = pd.to_numeric(dfh["Buy price"], errors="coerce") * pd.to_numeric(dfh["Qty"], errors="coerce")
        if LEV_FUT > 1:          # futures: each position ties up only its margin
            cost = cost / dfh["Symbol"].map(lambda x: lev_for(by_sym[x]) if x in by_sym else LEV_FUT).astype(float)
        invested = float(cost.sum())
    except Exception:
        invested = 0.0
    return max(0.0, capital - invested), invested


def exposure(dfh=None):
    """(loss if every stop is hit, holdings value by sector) for the current holdings."""
    dfh = st.session_state.hold if dfh is None else dfh
    risk, sec = 0.0, {}
    for _, h in dfh.dropna(subset=["Symbol"]).iterrows():
        s = str(h["Symbol"]).strip().upper()
        try:
            bp, qn = float(h["Buy price"]), float(h["Qty"])
        except (TypeError, ValueError):
            continue
        if not (bp > 0 and qn > 0):
            continue
        last = float(ind[s]["Close"].iloc[-1]) if s in ind else bp
        sl = pd.to_numeric(h.get("Stop loss"), errors="coerce")
        sl = float(sl) if pd.notna(sl) and sl > 0 else bp * (1 - max_loss)
        risk += max(0.0, last - sl) * qn
        sector = by_sym[s].sector if s in by_sym else "Unknown"
        sec[sector] = sec.get(sector, 0.0) + last * qn
    return risk, sec


def capital_needed(r):
    """Smallest trading capital (rounded up to ₹500) at which the sizing rules allow buying the smallest amount
    (1 share, or 0.0001 of a coin): enough cash after your holdings, risk per trade, the 20% per-stock cap,
    and the total-risk and sector limits. None if no amount of capital would help (stop above the price)."""
    unit = 0.0001 if FRAC else 1
    cost, risk = r.price * unit / lev_for(r), (r.price - r.stop) * unit     # with futures, cost = the margin
    if risk <= 0:
        return None
    _, invested = cash_left()
    open_risk, sec = exposure()
    s_used = sec.get(r.sector, 0.0) if (M["kind"] == "stock" and r.sector != "Unknown") else None

    def ok(c):
        return (c - invested >= cost and c * risk_pct / 100 >= risk and c * (1.0 if c < 50_000 else 0.20) >= cost
                and c * risk_cap - open_risk >= risk and (s_used is None or c * sector_cap - s_used >= cost))

    c = max(cost + invested, risk * 100 / risk_pct, (risk + open_risk) / max(risk_cap, 1e-9),
            (cost + s_used) / max(sector_cap, 1e-9) if s_used is not None else 0.0)
    if c >= 50_000:
        c = max(c, 5 * cost)
    c = math.ceil(c / 500) * 500
    for _ in range(400):
        if ok(c):
            return c
        c += 500 if c < 50_000 else math.ceil(c * 0.01 / 500) * 500
    return None


def need_text(r):
    c = capital_needed(r)
    return f"Needs ₹{c:,.0f} capital" if c else "Can't afford with your capital"


def raise_pct(r):
    """Risk per trade (0.25% steps) at which 1 share / 0.0001 coin fits, if the 3% slider maximum allows it."""
    per = r.price - r.stop
    if per <= 0 or capital <= 0 or capital * CAP_FRAC * lev_for(r) < r.price * (0.0001 if FRAC else 1):
        return None
    p = math.ceil(per * (0.0001 if FRAC else 1) / capital * 100 / 0.25 - 1e-9) * 0.25
    return p if p <= 3.0 else None


def risk_fix(r, cash):
    """When only the risk settings stop a buy: the smallest Risk per trade (0.25% steps, up to 3%) and Max total
    risk (whole %, up to 20%) that allow it, and the quantity you'd get then. None if cash, the per-stock cap or
    the sector cap also block it, or the sliders can't go high enough."""
    px, per = r.price, r.price - r.stop
    if per <= 0 or capital <= 0:
        return None
    unit = 0.0001 if FRAC else 1
    open_risk, sec = exposure()
    room_sec = (capital * sector_cap - sec.get(r.sector, 0.0)) if (M["kind"] == "stock" and r.sector != "Unknown") else float("inf")
    L = lev_for(r)
    if qround(max(0.0, min(capital * CAP_FRAC * L / px, cash * L / px, room_sec / px))) <= 0:
        return None
    cur_p, cur_t = float(risk_pct), round(risk_cap * 100)
    p = max(cur_p, math.ceil(per * unit / capital * 100 / 0.25 - 1e-9) * 0.25)
    t = max(cur_t, math.ceil((open_risk + per * unit) / capital * 100 - 1e-9))
    if p > 3.0 or t > 20:
        return None
    q = qround(max(0.0, min(capital * p / 100 / per + 1e-9, capital * CAP_FRAC * L / px, cash * L / px, room_sec / px,
                            (capital * t / 100 - open_risk) / per + 1e-9)))
    if q <= 0 or (p == cur_p and t == cur_t):
        return None
    return {"pct": p, "cap": t, "q": q, "per_up": p > cur_p, "cap_up": t > cur_t}


def fix_label(f):
    return " + ".join(([f"{f['pct']:g}% risk per trade"] if f["per_up"] else [])
                      + ([f"{f['cap']}% total risk"] if f["cap_up"] else []))


def buy_plan(r, cash):
    """(quantity, take-profit, why-not) for buying now at the latest price. Respects your per-trade risk,
    cash, the 20% per-stock cap, and the total-risk and sector caps in the sidebar."""
    px, per = r.price, r.price - r.stop
    if per <= 0:
        return 0, None, "Stop-loss is above the price"
    open_risk, sec = exposure()
    room_risk = capital * risk_cap - open_risk
    room_sec = (capital * sector_cap - sec.get(r.sector, 0.0)) if (M["kind"] == "stock" and r.sector != "Unknown") else float("inf")
    L = lev_for(r)                       # futures: cash and the per-coin cap buy L× as much
    limits = {"cash": cash * L / px, "risk": room_risk / per, "sector": room_sec / px}
    q = qround(max(0.0, min(risk_amt / per, capital * CAP_FRAC * L / px, *limits.values())))
    tp = r.target1 if r.target1 > px * 1.005 else px + 2 * per
    why = None
    if q <= 0:
        # A limit is only "reached" when your current holdings use it up; otherwise the fix is more capital.
        fix = risk_fix(r, cash)
        # Only the risk settings in the way: say which setting it needs; if no slider value would do, the capital.
        why = (f"Needs {fix_label(fix)}" if fix else
               f"{r.sector} sector limit reached" if sec.get(r.sector, 0.0) > 0 and limits["sector"] < 1
               and limits["sector"] <= min(limits.values()) + 1e-9 else
               need_text(r))
    return max(q, 0), tp, why


def _hold_row(r, q, tp):
    return pd.DataFrame({"Symbol": [r.symbol], "Buy price": [float(r.price) if SMALL else round(float(r.price), 2)], "Qty": [q],
                         "Stop loss": [float(r.stop) if SMALL else round(float(r.stop), 2)],
                         "Take profit": [float(tp) if SMALL else round(float(tp), 2)], "Buy date": [today_ts()]})


def _buy_many_cb(cands, base, only=None):
    """Buy the ticked suggestions (or just `only`) in one go: each is re-sized after the ones before it, so
    together they still respect your cash and risk limits. One save at the end."""
    picked = [c for c in cands if (c["r"].symbol == only if only else st.session_state.get(c["key"]))]
    if not picked:
        st.toast("Tick the trades you want first, then press Buy ticked trades.")
        return
    st.session_state.hold = norm_hold(base)
    added, skipped = [], []
    for c in picked:
        r = c["r"]
        q, tp, why = buy_plan(r, cash_left()[0])
        if q <= 0:
            skipped.append(f"{r.symbol} ({why})")
            continue
        st.session_state.hold = norm_hold(pd.concat([st.session_state.hold.dropna(how="all"), _hold_row(r, q, tp)],
                                                    ignore_index=True))
        added.append(f"{fq(q)} {r.symbol}")
    set_holdings(st.session_state.hold)
    if added:
        st.toast("Added " + ", ".join(added) + ". Buy them at your broker too, with the same stop-loss / target (GTT).")
    if skipped:
        st.toast("Not added - no room left: " + "; ".join(skipped))


def _sell_many_cb(rows, base, only=None):
    """Sell the ticked positions (or just row `only`) in one go and move them to Closed trades. One save; Undo works."""
    picked = [x for x in rows if (x["idx"] == only if only is not None else st.session_state.get(x["key"]))]
    if not picked:
        st.toast("Tick the positions you want to sell first, then press Sell ticked.")
        return
    st.session_state.last_exit = {"hold": base.copy(), "n_closed": len(st.session_state.closed),
                                  "text": ", ".join(f"{fq(x['qty'])} {x['sym']} @ ₹{E.px(x['px'])}" for x in picked)}
    newh, total = base.copy(), 0.0
    for x in picked:
        pnl = (x["px"] - x["buy"]) * x["qty"]
        total += pnl
        st.session_state.closed.append({
            "Symbol": x["sym"], "Buy date": x["bdate"], "Qty": x["qty"], "Buy": x["buy"], "Sell": x["px"],
            "P&L ₹": float(pnl), "Return %": (x["px"] / x["buy"] - 1) * 100,
            "Exit date": datetime.now(E.IST).strftime("%d %b %Y %H:%M"), "Reason": x["why"]})
        if x["full"] - x["qty"] > 0:
            newh.loc[x["idx"], "Qty"] = x["full"] - x["qty"]
        else:
            newh = newh.drop(index=x["idx"])
    set_holdings(newh)
    st.toast(f"Sold {st.session_state.last_exit['text']} (P&L ₹{total:,.0f}) - sell at your broker too.")


def _undo_exit():
    le = st.session_state.get("last_exit")
    if le:
        st.session_state.closed = st.session_state.closed[:le["n_closed"]]
        st.session_state.last_exit = None
        set_holdings(le["hold"])


def _buy_cb(r, q, tp, risk_set=None):
    """Runs before the page reruns, so a click costs one page run, not two."""
    if risk_set:
        st.session_state._risk_set = risk_set
        st.session_state.auto_risk = False          # you chose a risk for this trade, so auto stops changing it
    buy_now(r, q, tp)
    if risk_set:
        st.toast(f"Risk rules changed: {risk_set[0]:g}% risk per trade, {risk_set[1]}% max total risk.")


def buy_now(r, q, tp, base=None):
    base = st.session_state.hold if base is None else base
    set_holdings(pd.concat([base.dropna(how="all"), _hold_row(r, q, tp)], ignore_index=True))
    st.toast(f"Added {fq(q)} {r.symbol} @ ₹{E.px(r.price)} · stop ₹{E.px(r.stop)} · take-profit ₹{E.px(tp)}. "
             "Buy it at your broker too, and set the same stop-loss / target there (GTT).")


def buy_button(r, where):
    """Buy button under a signal card: adds the stock to My portfolio in one click."""
    held = {str(x).strip().upper() for x in st.session_state.hold["Symbol"].dropna()}
    if r.symbol in held:
        st.button("In your portfolio", icon=":material/check:", key=f"{where}_held_{r.symbol}", disabled=True, width="stretch")
        return
    q, tp, why = buy_plan(r, cash_left()[0])
    fix = risk_fix(r, cash_left()[0]) if q <= 0 else None
    if fix:
        per = r.price - r.stop
        st.button(f"Buy {fq(fix['q'])} · needs {fix_label(fix)}", key=f"{where}_fix_{r.symbol}_{st.session_state.hold_ver}",
                     width="stretch", on_click=_buy_cb, args=(r, fix["q"], tp, (fix["pct"], fix["cap"])),
                     help=f"{'1 share' if not FRAC else '0.0001 coin'} risks ₹{per * (0.0001 if FRAC else 1):,.2f} to its stop. "
                          f"Your settings now are {risk_pct:g}% risk per trade and {risk_cap:.0%} total risk. Tapping sets "
                          f"Risk per trade to {fix['pct']:g}% and Max total risk to {fix['cap']}% under Risk rules (for "
                          f"every trade until you change them or reload), and adds {fq(fix['q'])} to My portfolio with "
                          f"stop-loss ₹{E.px(r.stop)} and take-profit ₹{E.px(tp)}. It does not place an order at your broker.")
        return
    if q <= 0:
        st.button(why, key=f"{where}_na_{r.symbol}", disabled=True, width="stretch",
                  help="Change the limits under Risk rules in the sidebar." if "limit" in why else
                  (f"Your trading capital is ₹{capital:,.0f}. With ₹{capital_needed(r):,.0f} the sizing rules (cash after "
                   f"your holdings, {risk_pct:g}% risk per trade, the per-stock cap and your risk limits) would allow "
                   f"buying {'0.0001' if FRAC else '1'}. Change it under Trading capital in the sidebar."
                   if why.startswith("Needs ₹") else None))
        return
    st.button(f"Buy {fq(q)} @ ₹{E.px(r.price)}", key=f"{where}_buy_{r.symbol}_{st.session_state.hold_ver}",
                 type="primary", width="stretch", on_click=_buy_cb, args=(r, q, tp),
                 help=f"Adds {fq(q)} to My portfolio with stop-loss ₹{E.px(r.stop)} and take-profit ₹{E.px(tp)}. "
                      "It does not place an order at your broker." + (" " + X.earnings_note(earn.get(r.symbol))
                                                                       if X.earnings_note(earn.get(r.symbol)) else ""))


MORE = ["News", "Track record", "Backtest", "How it works"]
if compact:          # phone layout: the three everyday tabs, the rest under More
    tab1, tab2, tab4, _more = st.tabs(["Signals", "Analysis", "Portfolio", "More"])
    with _more:
        _pick = st.segmented_control("Section", MORE, default="News", key="more_pick",
                                     label_visibility="collapsed") or "News"
        _shown = st.container()
    _slot = {n: (_shown if n == _pick else st.container(key="hidden_" + n.replace(" ", "_"))) for n in MORE}
    tab3, tab7, tab6, tab5 = (_slot[n] for n in MORE)
else:
    tab1, tab2, tab3, tab4, tab7, tab6, tab5 = st.tabs(["Signals", "Stock analysis", "News", "My portfolio",
                                                       "Track record", "Backtest", "How it works"])

# ---------------------------------------------------------------- tab 1: signals
with tab1:
    afford_only = st.checkbox(f"Only show stocks I can afford with ₹{capital:,.0f}", value=capital < 50_000)
    ok = lambda r: not afford_only or qty_for(r) >= 1 or raise_pct(r) is not None
    day = asof.strftime('%d %b') if asof else "today"
    fresh_buys = [r for r in results if r.signal in ("STRONG BUY", "BUY") and r.fresh and ok(r)]
    fresh_exits = [r for r in results if r.signal == "SELL / EXIT" and r.fresh]

    wl = st.session_state.watch.get(mkt, [])
    if wl:
        st.subheader(f"Your watchlist · {len(wl)}")
        cols = st.columns(3)
        for i, s in enumerate(wl):
            with cols[i % 3]:
                r = by_sym.get(s)
                with st.container(border=True):
                    if r is None:
                        st.markdown(f"<div class='c-top'><span class='c-sym'>{s}</span></div><div class='c-since'>"
                                    f"No price data right now{' - demo mode only has sample symbols' if demo else ''}</div>",
                                    unsafe_allow_html=True)
                    else:
                        card_box(r, "watch")
                        if r.signal in ("STRONG BUY", "BUY"):
                            buy_button(r, "watch")
                    st.button("Remove from watchlist", key=f"unwatch_{s}", on_click=watch_toggle, args=(s,), width="stretch")
        st.divider()

    st.subheader(f"Turned bullish today · {day}")
    if fresh_buys:
        cols = st.columns(3)
        for i, r in enumerate(fresh_buys[:9]):
            with cols[i % 3]:
                show_card(r, "new")
        if len(fresh_buys) > 9:
            st.caption(f"+{len(fresh_buys) - 9} more - tick 'Only new today' in the screener below to see all.")
    else:
        st.write(f"No stock turned bullish on {day}. The ideas below have been bullish for a few days already.")
    if fresh_exits:
        st.caption("Turned bearish today: " + ", ".join(r.symbol for r in fresh_exits[:20]) +
                   (" …" if len(fresh_exits) > 20 else "") + " - check these if you hold them.")

    buys = [r for r in results if r.signal in ("STRONG BUY", "BUY") and not r.fresh and ok(r)][:6]
    st.subheader("Strongest ongoing buy ideas")
    st.caption("Highest scores among stocks that turned bullish earlier. The later you join a move, "
               "the more it may already have run, so the entry zone matters more.")
    if not buys and not fresh_buys:
        st.write("No stock passes the buy rules right now. Staying in cash is also a position.")
    cols = st.columns(3)
    for i, r in enumerate(buys):
        with cols[i % 3]:
            show_card(r, "top")

    sells = [r for r in results if r.signal == "SELL / EXIT"]
    with st.expander(f"Weakest stocks - avoid / exit ({len(sells)})"):
        st.dataframe(df[df["Signal"] == "SELL / EXIT"].sort_values("Score")[["Symbol", "Company", "Score", "Tech", "Fund", "News", "Price", "RSI", "Trend"]].head(25),
                     hide_index=True, width="stretch")

    st.subheader("Full screener")
    f1, f2, f3, f4 = st.columns([2, 2, 1, 1])
    sig_f = f1.multiselect("Signal", ["STRONG BUY", "BUY", "HOLD / WATCH", "SELL / EXIT"], default=["STRONG BUY", "BUY"])
    sec_f = f2.multiselect("Sector", sorted(df["Sector"].dropna().unique()))
    min_s = f3.number_input("Min score", 0, 100, 0)
    only_new = f4.checkbox("Only new today", help="Signals that started on the latest trading day")
    view = df[df["Signal"].isin(sig_f or df["Signal"].unique()) & (df["Score"] >= min_s)]
    if only_new:
        view = view[view["New today"] == "🆕"]
    if sec_f:
        view = view[view["Sector"].isin(sec_f)]
    st.dataframe(view, hide_index=True, width="stretch", height=520, column_config={
        "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
        "Tech": st.column_config.NumberColumn(format="%.0f"), "Fund": st.column_config.NumberColumn(format="%.0f"),
        "News": st.column_config.NumberColumn(format="%.0f"), "Price": st.column_config.NumberColumn(format=PXF),
        "1D %": st.column_config.NumberColumn(format="%+.2f"), "1M %": st.column_config.NumberColumn(format="%+.1f"),
        "RSI": st.column_config.NumberColumn(format="%.0f"), "Stop": st.column_config.NumberColumn(format=PXF),
        "Target 1": st.column_config.NumberColumn(format=PXF), "Target 2": st.column_config.NumberColumn(format=PXF),
        "Since": st.column_config.DateColumn(format="DD MMM"), "Days": st.column_config.NumberColumn(help="Trading sessions the signal has lasted"),
    })
    st.download_button("Download signals (CSV)", view.to_csv(index=False).encode(), "nse_signals.csv", "text/csv")

# ---------------------------------------------------------------- tab 2: stock
BROKER_WEB = {"Zerodha (Kite)": "https://kite.zerodha.com/", "Groww": "https://groww.in/stocks/user/explore",
              "Upstox": "https://pro.upstox.com/", "Angel One": "https://www.angelone.in/trade/",
              "Dhan": "https://web.dhan.co/", "Alpaca": "https://app.alpaca.markets/", "CoinDCX": "https://coindcx.com/trade",
              "WazirX": "https://wazirx.com/exchange", "Binance": "https://www.binance.com/en/trade"}
GTT_HOWTO = {
    "Zerodha (Kite)": "Search the stock → **Buy** → product **CNC**, type **Limit**, enter qty and price → tap **GTT** "
                      "and switch on **Stoploss** and **Target** → enter the two prices → **Buy**. Kite then keeps a "
                      "GTT OCO: whichever price comes first sells, the other is cancelled.",
    "Groww": "Buy with a **Limit** order (Delivery). Once it fills: open the stock → **Sell** → **Stop loss & target** "
             "(GTT/OCO) → enter both prices → place.",
    "Upstox": "Buy with a **Limit** order (Delivery). Once it fills: **Sell** → **GTT** → choose **OCO** → enter the "
              "stop-loss and target → place.",
    "Angel One": "Buy with a **Limit** order (Delivery). Once it fills: **Sell** → **GTT** → OCO with stop-loss and "
                 "target → place.",
    "Dhan": "Buy with a **Limit** order (Delivery) - Dhan's order window also has **Stop Loss & Target**: switch it on "
            "and enter both prices before placing.",
    "Alpaca": "Buy with a **Limit** order, then add a **Stop** sell and a **Limit** sell at the target "
              "(or an OCO order) for the same quantity.",
    "CoinDCX": "Buy with a **Limit** order. Once it fills, place a **Stop-limit** sell at the stop-loss and a "
               "**Limit** sell at the target (or OCO if offered).",
    "WazirX": "Buy with a **Limit** order. Once it fills, place a **Stop-limit** sell at the stop-loss and a **Limit** "
              "sell at the target.",
    "Binance": "Buy with a **Limit** order. Once it fills, use **OCO** sell: target as the limit price, stop-loss as "
               "the stop price.",
}


def num(x):
    """Plain number for copying (no scientific notation)."""
    return f"{x:.6g}" if (SMALL or x < 1) else f"{x:.2f}".rstrip("0").rstrip(".")


def tick(x):
    """Round to the exchange price step (₹0.05 on NSE; finer for coins and small prices)."""
    if SMALL or x < 1:
        return float(f"{x:.6g}")
    if M["usd"]:
        return round(x, 2)
    return round(round(x / 0.05) * 0.05, 2)


def kite_basket_button(sym, qty, price, api_key):
    """Zerodha's own 'offsite order' form: opens Kite with this buy order filled in; you review and place it there."""
    order = [{"variety": "regular", "exchange": "NSE", "tradingsymbol": sym, "transaction_type": "BUY",
              "order_type": "LIMIT", "product": "CNC", "price": price, "quantity": int(qty), "readonly": False,
              "tag": "signaldesk"}]
    data = html.escape(json.dumps(order), quote=True)
    st.iframe(f"""
<form method="post" action="https://kite.zerodha.com/connect/basket" target="_blank" style="margin:0">
  <input type="hidden" name="api_key" value="{html.escape(api_key, quote=True)}">
  <input type="hidden" name="data" value="{data}">
  <button type="submit" style="width:100%;padding:.55rem;border-radius:.5rem;border:0;background:#387ed1;color:#fff;
    font:600 15px sans-serif;cursor:pointer">Buy {int(qty)} {html.escape(sym)} in Kite ↗</button>
</form>""", height=48)


def save_kite_key():
    st.session_state.kite_api_key = (st.session_state.get("kite_key_in") or "").strip() or None
    persist()


def order_ticket(r):
    """Everything needed to place the trade in your broker app, with copy buttons, plus the Kite button."""
    st.markdown("#### Place this trade in your broker app")
    q, tp, why = buy_plan(r, cash_left()[0])
    if r.signal not in ("STRONG BUY", "BUY"):
        st.caption(f"The model says **{r.signal}** for {r.symbol} right now, so there's no buy ticket. "
                   "It will appear here when the signal turns BUY.")
        return
    if q <= 0:
        st.warning(f"No buy right now: {why}" + (f" - you have ₹{capital:,.0f}. Raise Trading capital in the sidebar "
                   "to see the order." if why.startswith("Needs ₹") else
                   " - raise it under Risk rules in the sidebar, or tap the Buy button on its signal card, which sets "
                   "it for you." if " risk" in why else "."))
        return
    _s = sim_for(r)
    if _s:
        st.markdown(sim_line(r), unsafe_allow_html=True)
        if st.button(f"See all {_s['runs']:,} practice runs", icon=":material/more_vert:", key=f"ticket_sim_{r.symbol}"):
            sim_dialog(r.symbol)
    price, stop, target = tick(r.price), tick(r.stop), tick(tp)
    sym = r.symbol
    c = st.columns(4)
    for col, (lab, val) in zip(c, [("Symbol", sym), ("Quantity", fq(q).split()[0] if not FRAC else f"{q:g}"),
                                   (f"Limit buy price {UNIT}", num(price)), (f"Stop-loss {UNIT}", num(stop))]):
        col.caption(lab)
        col.code(val, language=None)
    c2 = st.columns(4)
    c2[0].caption(f"Target / take-profit {UNIT}")
    c2[0].code(num(target), language=None)
    c2[1].caption("Order type")
    c2[1].code("LIMIT · Delivery (CNC)" if M["kind"] == "stock" and not M["usd"] else "LIMIT", language=None)
    c2[2].caption("Risk if stopped out")
    c2[2].code(f"₹{(price - stop) * q:,.0f}", language=None)
    c2[3].caption("Reward at target")
    c2[3].code(f"₹{(target - price) * q:,.0f}", language=None)
    if M["usd"] and fx:
        st.caption(f"Prices are in ₹ (converted at US$1 = ₹{fx:,.2f}). Your {('exchange' if M['kind'] == 'crypto' else 'broker')} "
                   f"may quote in US$/USDT: divide by {fx:,.2f}.")
    note = X.earnings_note(earn.get(sym))
    if note:
        st.warning(note + ". A stop-loss can't protect you from a gap on results day.")

    grp = X.BROKER_GROUP[mkt]
    names = BROKERS_FOR[grp]
    k1, k2 = st.columns([2, 3])
    with k1:
        bk = st.selectbox("Your broker", names, key=f"ticket_broker_{grp}")
        st.link_button(f"Open {bk} ↗", BROKER_WEB[bk], width="stretch")
        if grp == "in" and bk == "Zerodha (Kite)":
            key = st.session_state.get("kite_api_key") or _secret("KITE_API_KEY")
            if key and not FRAC:
                kite_basket_button(sym, q, price, key)
                st.caption("Opens Kite with this buy order filled in - you check it and place it there. "
                           "Kite's button can't attach the stop-loss/target, so add the GTT as shown →")
            else:
                with st.popover("Set up the 'Buy in Kite' button", width="stretch"):
                    st.markdown("Needs your **Kite Connect API key** (from your app at developers.kite.trade). "
                                "The key alone can't trade - every order still needs you to log in to Kite and confirm. "
                                "Never share your API **secret**.")
                    st.text_input("Kite Connect API key", key="kite_key_in")
                    st.button("Save key", on_click=save_kite_key)
    with k2:
        st.markdown(f"**How to add the stop-loss and target in {bk}**")
        st.markdown(GTT_HOWTO[bk])
        st.caption("Tap the copy icon on any box above to copy the number. Prices move - re-check the limit price "
                   "before you place it.")
    if st.button(f"I placed it - add {fq(q)} {sym} to My portfolio", icon=":material/check:", key=f"ticket_add_{sym}", width="stretch"):
        buy_now(r, q, tp)
        st.rerun()


with tab2:
    hint = {"india": "any NSE symbol, e.g. IRCTC, ZOMATO", "etf": "any NSE ETF symbol, e.g. GOLDBEES",
            "foreign": "any US ticker, e.g. AAPL, RIVN", "crypto": "any coin, e.g. BTC, SOL, or a Yahoo ticker",
            "meme": "any coin, e.g. DOGE, or a Yahoo ticker like PEPE24478-USD"}[mkt]
    s1, s2 = st.columns([4, 1])
    s1.text_input("Search any symbol", key=f"search_{mkt}", placeholder=hint, label_visibility="collapsed",
                  on_change=do_search)
    s2.button("Analyse", on_click=do_search, width="stretch")
    if not_found:
        st.error(f"No price data for {', '.join(not_found)} on Yahoo Finance. Check the symbol "
                 f"(it needs about 3 months of trading history).")
    if demo and st.session_state.searched.get(mkt):
        st.info("Search needs live data - switch off Demo mode.")
    xtra = [s for s in dict.fromkeys(st.session_state.watch.get(mkt, []) + st.session_state.searched.get(mkt, []))
            if s in by_sym and s not in UNI_SYMS]
    opts = xtra + [r.symbol for r in results]
    want = st.session_state.get(f"pick_{mkt}")
    wset = set(st.session_state.watch.get(mkt, []))
    pick = st.selectbox("Choose a stock", opts, index=opts.index(want) if want in opts else 0,
                        format_func=lambda s: f"{'★ ' if s in wset else ''}"
                                              f"{s} - {by_sym[s].name} ({by_sym[s].signal})")
    r, d = by_sym[pick], ind[pick].iloc[-250:]
    h1, h2 = st.columns([5, 1])
    h1.markdown(f"### {r.symbol} · {r.name} &nbsp; {badge(r.signal)}", unsafe_allow_html=True)
    inw = pick in st.session_state.watch.get(mkt, [])
    h2.button("On your watchlist" if inw else "Add to watchlist", icon=":material/star:" if inw else ":material/star_border:", on_click=watch_toggle, args=(pick,), width="stretch",
              help="Remove from watchlist" if inw else "Shows this at the top of Signals"
                   + " and saves it to your account")
    st.markdown(f"<span class='small'>{since_text(r)} · prices up to {r.asof.strftime('%d %b %Y')}"
                + (" · not in this market's list (added by search)" if pick not in UNI_SYMS else "")
                + "</span>", unsafe_allow_html=True)
    if X.earnings_note(earn.get(pick)):
        st.warning(plain(X.earnings_note(earn.get(pick))) + ". A stop-loss can't protect you from a gap on results day.")
    m = st.columns(6)
    m[0].metric("Price", f"₹{E.px(r.price)}", f"{r.chg1d:+.2%}")
    m[1].metric("Overall score", f"{r.score:.0f}/100")
    m[2].metric("Technical", f"{r.tech:.0f}")
    m[3].metric("Fundamental", f"{r.fund:.0f}")
    m[4].metric("News", f"{r.news:.0f}", f"{r.news_n} headlines", delta_color="off")
    m[5].metric("Trend", r.trend)

    tf = st.segmented_control("Chart", ["Daily", "15 min", "5 min"], default="Daily", key="chart_tf",
                              help="15 min = last month, 5 min = last 5 days. Intraday prices are ~15 min delayed for stocks.") or "Daily"
    if st.button("Simulate an intraday trade", icon=":material/more_vert:", key=f"intra_sim_{pick}", disabled=demo,
                 help="Intraday needs live data - switch off Demo mode." if demo else
                 "10,000 practice runs of buying and selling today, built from the last 60 days of 5-minute moves"):
        intraday_dialog(pick, pick + M["suffix"])
    if tf != "Daily":
        iv = {"15 min": "15m", "5 min": "5m"}[tf]
        di = None if demo else c_intraday(pick + M["suffix"], iv, M["usd"])
        if di is None or di.empty:
            st.info("Intraday candles need live data - switch off Demo mode." if demo else
                    "Yahoo Finance has no intraday candles for this symbol right now.")
        else:
            figi = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
            figi.add_trace(go.Candlestick(x=di.index, open=di["Open"], high=di["High"], low=di["Low"], close=di["Close"],
                                          name="Price"), 1, 1)
            figi.add_trace(go.Scatter(x=di.index, y=di["EMA20"], name="EMA20", line=dict(width=1.2, color="#f39c12")), 1, 1)
            if di["VWAP"].notna().any():
                figi.add_trace(go.Scatter(x=di.index, y=di["VWAP"], name="VWAP (resets daily)",
                                          line=dict(width=1.2, color="#8e44ad", dash="dot")), 1, 1)
            figi.add_hline(y=r.stop, line=dict(color="#c0392b", width=1, dash="dash"),
                           annotation_text=f"Stop ₹{E.px(r.stop)}", row=1, col=1)
            figi.add_trace(go.Bar(x=di.index, y=di["Volume"], name="Volume", marker_color="#95a5a6"), 2, 1)
            figi.update_layout(height=560, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10),
                               legend=dict(orientation="h", y=1.02, x=0), dragmode="pan", uirevision=f"{pick}{tf}")
            if M["hours"] is not None:          # hide nights and weekends (crypto never closes)
                _, (h0, m0), (h1_, m1) = M["hours"]
                figi.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]),
                                               dict(bounds=[h1_ + m1 / 60, h0 + m0 / 60], pattern="hour")])
            last = di.iloc[-1]
            st.caption(f"Last {tf} candle {di.index[-1].strftime('%d %b %H:%M')} (exchange time) · ₹{E.px(last['Close'])} · "
                       f"{'above' if last['Close'] > last['VWAP'] else 'below'} VWAP · " + ZOOM_HINT
                       if pd.notna(last["VWAP"]) else ZOOM_HINT)
            st.plotly_chart(figi, width="stretch", config=CHART_CONFIG)
            st.caption("The BUY / SELL signal and trade plan use daily candles. Use intraday charts only to time your entry.")

    has_vol = "Volume" in d and float(d["Volume"].fillna(0).sum()) > 0
    nrows = 4 if has_vol else 3
    fig = make_subplots(rows=nrows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.52, 0.16, 0.16, 0.16] if has_vol else [0.6, 0.2, 0.2])
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price"), 1, 1)
    for col, colr in (("EMA20", "#f39c12"), ("SMA50", "#2980b9"), ("SMA200", "#8e44ad")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=1.3, color=colr)), 1, 1)
    st_up = d["ST"].where(d["STdir"] == 1)
    st_dn = d["ST"].where(d["STdir"] == -1)
    fig.add_trace(go.Scatter(x=d.index, y=st_up, name="Supertrend ↑", line=dict(color="#27ae60", width=1.5, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=st_dn, name="Supertrend ↓", line=dict(color="#c0392b", width=1.5, dash="dot")), 1, 1)
    for y, nm, colr in ((r.stop, "Stop", "#c0392b"), (r.target1, "T1", "#27ae60"), (r.target2, "T2", "#1e8449")):
        fig.add_hline(y=y, line=dict(color=colr, width=1, dash="dash"), annotation_text=f"{nm} ₹{E.px(y)}", row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI", line=dict(color="#7f8c8d")), 2, 1)
    fig.add_hline(y=70, line=dict(color="red", width=0.8, dash="dot"), row=2, col=1)
    fig.add_hline(y=30, line=dict(color="green", width=0.8, dash="dot"), row=2, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["MACDhist"], name="MACD hist",
                         marker_color=np.where(d["MACDhist"] >= 0, "#27ae60", "#c0392b")), 3, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD", line=dict(color="#2c3e50", width=1)), 3, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACDsig"], name="Signal", line=dict(color="#e67e22", width=1)), 3, 1)
    vol_note = ""
    if has_vol:
        up = (d["Close"] >= d["Open"]).to_numpy()
        avg = d["VolAvg20"] if "VolAvg20" in d else d["Volume"].rolling(20).mean()
        spike = (d["Volume"] > 1.5 * avg).to_numpy()
        colors = np.where(up, np.where(spike, "#4cc38a", "rgba(76,195,138,0.45)"),
                          np.where(spike, "#e5484d", "rgba(229,72,77,0.45)"))
        fig.add_trace(go.Bar(x=d.index, y=d["Volume"], name="Volume", marker_color=colors,
                             hovertemplate="%{x|%d %b %Y}<br>Volume %{y:,.0f}<extra></extra>"), 4, 1)
        fig.add_trace(go.Scatter(x=d.index, y=avg, name="Volume 20-day avg", line=dict(color="#d9a441", width=1.3),
                                 hovertemplate="20-day average %{y:,.0f}<extra></extra>"), 4, 1)
        fig.update_yaxes(title_text="Volume", title_font_size=11, row=4, col=1)
        lv, la = float(d["Volume"].iloc[-1]), float(avg.iloc[-1]) if pd.notna(avg.iloc[-1]) else 0.0
        if la > 0:
            x = lv / la
            vol_note = (f"Volume on the latest day: {lv:,.0f} - {x:.1f}× its 20-day average "
                        + ("(heavy - a big move on heavy volume is more convincing)" if x >= 1.5 else
                           "(light - moves on thin volume are less reliable)" if x < 0.7 else "(normal)")
                        + ". Bright bars = more than 1.5× average; green = closed up, red = closed down. · ")
    fig.update_layout(height=820 if has_vol else 680, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.02, x=0), dragmode="pan",
                      uirevision=pick)  # keeps your zoom when the page auto-refreshes
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    if tf == "Daily":
        st.caption(vol_note + ZOOM_HINT)
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

    p1, p2 = st.columns([1, 2])
    with p1:
        q = qty_for(r)
        st.markdown("#### Trade plan")
        st.markdown(f"""
- **Entry:** {r.entry}
- **Stop-loss:** ₹{E.px(r.stop)} ({(r.stop / r.price - 1):+.1%})
- **Target 1 (2R):** ₹{E.px(r.target1)} ({(r.target1 / r.price - 1):+.1%})
- **Target 2 (3R):** ₹{E.px(r.target2)} ({(r.target2 / r.price - 1):+.1%})
- **Position size:** {qty_text(r) if q <= 0 else f'{fq(q)} units ≈ ₹{q * r.price:,.0f} (risking ₹{risk_amt:,.0f})'}
- **Exit rule:** book half at T1, move stop to entry, trail the rest with Supertrend.
""")
        if r.signal == "SELL / EXIT":
            st.error("Model says avoid / exit: trend and score are weak. The plan above is for reference only.")
    with p2:
        a, b, c = st.columns(3)
        a.markdown("**Technical**\n\n" + "\n".join(f"- {x}" for x in r.reasons_tech))
        b.markdown("**Fundamental**\n\n" + "\n".join(f"- {x}" for x in r.reasons_fund))
        c.markdown("**News**\n\n" + "\n".join(f"- {x}" for x in r.reasons_news))
        f = funds.get(pick, {})
        if f:
            st.caption(" · ".join(x for x in [
                f"Mkt cap ₹{f['marketCap'] / 1e7:,.0f} Cr" if f.get("marketCap") else "",
                f"P/E {f['trailingPE']:.1f}" if f.get("trailingPE") else "",
                f"P/B {f['priceToBook']:.1f}" if f.get("priceToBook") else "",
                f"ROE {f['returnOnEquity']:.0%}" if f.get("returnOnEquity") is not None else "",
                f"Div yield {f['dividendYield']:.2f}%" if f.get("dividendYield") else "",
                f"Analysts: {f['recommendationKey']}" if f.get("recommendationKey") else ""] if x))

    order_ticket(r)

    st.markdown("#### Latest news on this stock")
    sn = [] if demo else c_stock_news(pick, r.name, M["kind"])
    mn = [n for n in news if pick in n.get("symbols", [])]
    allnews = sorted(mn + sn, key=lambda x: x["time"] or datetime(1970, 1, 1, tzinfo=E.timezone.utc), reverse=True)[:15]
    if not allnews:
        st.write("No recent headlines found.")
    for n in allnews:
        s = n["sentiment"]
        dot = mood_dot(s)
        t = n["time"].astimezone(E.IST).strftime("%d %b %H:%M") if n["time"] else ""
        link = f"[{_esc(n['title'])}]({n['link']})" if str(n.get("link", "")).startswith("http") else _esc(n["title"])
        st.markdown(f"{dot} {link}  \n<span class='small'>{_esc(n['source'])} · {t} · sentiment {s:+.2f}</span>", unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 3: news
with tab3:
    st.subheader("Market news with sentiment")
    q = st.text_input("Filter headlines", placeholder="e.g. RBI, IT, Reliance, FII")
    only_tagged = st.checkbox("Only headlines that mention a stock in the universe")
    shown = 0
    for n in news:
        if q and q.lower() not in (n["title"] + n.get("summary", "")).lower():
            continue
        if only_tagged and not n.get("symbols"):
            continue
        s = n["sentiment"]
        dot = mood_dot(s)
        t = n["time"].astimezone(E.IST).strftime("%d %b %H:%M") if n["time"] else ""
        tags = " ".join(f"`{x}`" for x in n.get("symbols", []))
        link = f"[{_esc(n['title'])}]({n['link']})" if str(n.get("link", "")).startswith("http") else _esc(n["title"])
        st.markdown(f"{dot} {link} {tags}  \n<span class='small'>{_esc(n['source'])} · {t} · sentiment {s:+.2f}</span>", unsafe_allow_html=True)
        shown += 1
        if shown >= 120:
            break
    if not shown:
        st.write("No headlines match.")

# ---------------------------------------------------------------- tab 4: portfolio
with tab4:
    st.subheader("Your holdings - when to exit")
    st.caption("Enter what you own. The app checks stop-loss, trailing stop, trend change, overbought levels, "
               "your profit target and negative news every time data refreshes.")
    up = st.file_uploader("…or upload holdings CSV (columns: Symbol, Buy price, Qty; optional Stop loss, Take profit)", type="csv")
    if up is not None and st.session_state.get("_last_upload") != up.file_id:
        try:
            set_holdings(pd.read_csv(up))
            st.session_state["_last_upload"] = up.file_id
        except Exception:
            st.error("CSV needs columns: Symbol, Buy price, Qty")
    edited = st.data_editor(st.session_state.hold, num_rows="dynamic", width="stretch",
                            key=f"hold_editor_{st.session_state.hold_ver}",
                            column_config={"Symbol": st.column_config.TextColumn(help="NSE symbol, e.g. TCS"),
                                           "Buy price": st.column_config.NumberColumn(format=PXF, min_value=0.0),
                                           "Qty": st.column_config.NumberColumn(min_value=0, step=0.0001 if FRAC else 1),
                                           "Stop loss": st.column_config.NumberColumn(format=PXF, min_value=0.0,
                                                                                       help="Sell if the price falls to this level"),
                                           "Take profit": st.column_config.NumberColumn(format=PXF, min_value=0.0,
                                                                                         help="Sell (or book profit) when the price reaches this level"),
                                           "Buy date": st.column_config.DateColumn(format="DD MMM YYYY",
                                                                                   help="Needed for the tax report (short vs long term)")})
    b1, b2 = st.columns(2)
    if b1.button("Save holdings"):
        set_holdings(edited)
        st.success("Updated for this browser tab only (guest mode - sign in to save)." if GUEST else
                   "Saved to your account." if st.session_state.sync_msg and st.session_state.sync_msg[0] == "ok"
                   else "Could not save - see the message at the top of the sidebar.")
    b2.download_button("Download holdings CSV", edited.to_csv(index=False).encode(), "holdings.csv", "text/csv")

    rows, missing = [], []
    extra = [str(s).strip().upper() for s in edited["Symbol"].dropna() if str(s).strip().upper() not in ind]
    if extra and not demo:
        got = E.fetch_prices(extra, suffix=M["suffix"])
        if M["usd"] and fx:
            got = E.to_inr(got, fx)
        for s, raw in got.items():
            ind[s] = E.add_indicators(raw)
    for idx, h in edited.dropna(subset=["Symbol"]).iterrows():
        s = str(h["Symbol"]).strip().upper()
        try:
            buy, qn = float(h["Buy price"]), float(h["Qty"])
        except (TypeError, ValueError):
            continue
        if s not in ind or buy <= 0 or qn <= 0:
            missing.append(s)
            continue
        res = {**E.exit_check(s, buy, qn, ind[s], by_sym.get(s), max_loss, target_gain), "_idx": idx, "_px": np.nan}
        sl, tp = h.get("Stop loss"), h.get("Take profit")
        sl = float(sl) if pd.notna(sl) and float(sl) > 0 else None
        tp = float(tp) if pd.notna(tp) and float(tp) > 0 else None
        last = ind[s].iloc[-1]
        lo, hi = float(last["Low"]), float(last["High"])
        if sl and lo <= sl:
            res.update(Action="EXIT", _px=min(sl, float(last["Open"])) if pd.notna(last["Open"]) else sl,
                       Why=f"Your stop-loss ₹{E.px(sl)} was hit (day low ₹{E.px(lo)})" + " · " + res["Why"])
        elif tp and hi >= tp:
            res.update(Action="EXIT", _px=max(tp, float(last["Open"])) if pd.notna(last["Open"]) else tp,
                       Why=f"Your take-profit ₹{E.px(tp)} was reached (day high ₹{E.px(hi)})" + " · " + res["Why"])
        res["Stop loss"], res["Take profit"] = sl, tp
        rows.append(res)
    if missing:
        st.warning("No data for: " + ", ".join(missing))
    if rows:
        out = pd.DataFrame(rows)
        tot_inv = (out["Buy"] * out["Qty"]).sum()
        k1, k2, k3 = st.columns(3)
        k1.metric("Invested", f"₹{tot_inv:,.0f}")
        k2.metric("Current P&L", f"₹{out['P&L ₹'].sum():,.0f}", f"{out['P&L ₹'].sum() / tot_inv:+.2%}" if tot_inv else None)
        k3.metric("Exit alerts", int((out["Action"] == "EXIT").sum()))

        def color(v):
            return {"EXIT": "background-color:#c0392b;color:white", "BOOK PARTIAL PROFIT": "background-color:#f39c12;color:black",
                    "REVIEW": "background-color:#f7dc6f;color:black", "HOLD": "background-color:#27ae60;color:white"}.get(v, "")
        show = out.drop(columns=["_idx", "_px"])
        show = show[[c for c in ["Symbol", "Buy", "Qty", "LTP", "P&L %", "P&L ₹", "Stop loss", "Take profit", "Trail stop", "Action", "Why"] if c in show]]
        st.dataframe(show.style.map(color, subset=["Action"]).format(
            {"Buy": PXS, "LTP": PXS, "P&L %": "{:+.2f}%", "P&L ₹": "₹{:,.0f}", "Trail stop": PXS, "Qty": fq,
             "Stop loss": PXS, "Take profit": PXS}, na_rep="—"),
            hide_index=True, width="stretch")

        soon = [f"{s} ({plain(X.earnings_note(earn.get(s))).split(' - ')[0].replace('Results ', '')})"
                for s in out["Symbol"] if X.earnings_note(earn.get(s))]
        if soon:
            st.warning("Results coming up: " + ", ".join(soon) + ". Prices can gap past your stop-loss on results day - "
                       "consider booking some profit or reducing size before.")

        # ---- risk overview
        with st.expander("Risk overview", expanded=False):
            rk = out.copy()
            rk["Value"] = rk["LTP"] * rk["Qty"]
            stop_used = pd.to_numeric(rk["Stop loss"], errors="coerce")
            stop_used = stop_used.where(stop_used.notna(), pd.to_numeric(rk["Trail stop"], errors="coerce"))
            rk["Stop used"] = stop_used
            rk["Risk to stop ₹"] = ((rk["LTP"] - stop_used).clip(lower=0) * rk["Qty"]).fillna(rk["Value"])
            sec_map = {r_.symbol: r_.sector for r_ in by_sym.values()}
            rk["Sector"] = rk["Symbol"].map(sec_map).fillna("Unknown")
            tot_val = float(rk["Value"].sum())
            open_risk = float(rk["Risk to stop ₹"].sum())
            cash_now = max(0.0, capital - tot_inv)
            big = rk.loc[rk["Value"].idxmax()] if len(rk) else None
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Holdings value", f"₹{tot_val:,.0f}")
            q2.metric("Cash (capital − invested)", f"₹{cash_now:,.0f}")
            q3.metric("Loss if every stop is hit", f"₹{open_risk:,.0f}", f"{open_risk / capital:.1%} of capital",
                      delta_color="off", help="Sum of (price − stop-loss) × qty. Positions without a stop count in full. "
                                              "Gaps (e.g. on results day) can make the real loss bigger.")
            q4.metric("Biggest position", f"{big['Symbol']}" if big is not None else "—",
                      f"{big['Value'] / tot_val:.0%} of holdings" if big is not None and tot_val else None, delta_color="off")
            warn = []
            if capital and open_risk / capital > 0.06:
                warn.append(f"total risk to your stops is {open_risk / capital:.1%} of capital - many traders keep it under 6%")
            if big is not None and tot_val and big["Value"] / tot_val > 0.25 and len(rk) > 1:
                warn.append(f"{big['Symbol']} is {big['Value'] / tot_val:.0%} of your holdings")
            sec = rk.groupby("Sector")["Value"].sum().sort_values(ascending=False)
            if len(sec) > 1 and tot_val and sec.iloc[0] / tot_val > 0.4 and sec.index[0] != "Unknown":
                warn.append(f"{sec.index[0]} is {sec.iloc[0] / tot_val:.0%} of your holdings - one bad sector day hits everything")
            nostop = rk.loc[rk["Stop loss"].isna(), "Symbol"].tolist()
            if nostop:
                warn.append("no stop-loss set for " + ", ".join(nostop) + " (the trailing stop is used here)")
            for w_ in warn:
                st.warning(w_[0].upper() + w_[1:] + ".")
            if not warn:
                st.success("No concentration or risk warnings.")
            if len(sec) and tot_val:
                fs = go.Figure(go.Bar(x=sec.values / tot_val * 100, y=sec.index, orientation="h", marker_color="#2980b9",
                                      text=[f"{v / tot_val:.0%}" for v in sec.values], textposition="auto"))
                fs.update_layout(height=60 + 32 * len(sec), margin=dict(l=10, r=10, t=30, b=10),
                                 title="Holdings by sector (% of value)", xaxis_title=None, yaxis=dict(autorange="reversed"))
                st.plotly_chart(fs, width="stretch", config={"displayModeBar": False})
            st.dataframe(rk[["Symbol", "Sector", "Value", "Stop used", "Risk to stop ₹"]].sort_values("Value", ascending=False),
                         hide_index=True, width="stretch", column_config={
                             "Value": st.column_config.NumberColumn(format="₹%.0f"),
                             "Stop used": st.column_config.NumberColumn(format=PXF),
                             "Risk to stop ₹": st.column_config.NumberColumn(format="₹%.0f")})
            others = {m: b for m, b in st.session_state.get("books", {}).items() if m != mkt and len(b["hold"].dropna(how="all"))}
            if others:
                st.caption("Other markets you hold (at buy price): " + " · ".join(
                    f"{E.MARKETS[m]['label']} ₹{float((pd.to_numeric(b['hold']['Buy price'], errors='coerce') * pd.to_numeric(b['hold']['Qty'], errors='coerce')).sum()):,.0f}"
                    for m, b in others.items()))

        # ---- exit buttons (one click, no confirmation; Undo below)
        st.markdown("#### Exit a position")
        st.caption("One click sells the whole position (Book profit sells half) at your stop-loss / take-profit level if it "
                   "was hit, otherwise at the latest price, and moves it to Closed trades. **It does not sell at your broker** - "
                   "place the sell order in Groww / Upstox too.")
        icon = {"EXIT": "red", "BOOK PARTIAL PROFIT": "orange", "REVIEW": "orange", "HOLD": "green"}
        ver = st.session_state.hold_ver
        xrows = []
        for i, r in out.iterrows():
            full = float(r["Qty"]) if FRAC else int(r["Qty"])
            half = r["Action"] == "BOOK PARTIAL PROFIT" and full > (0.0002 if FRAC else 1)
            qty = (qround(full / 2) or full) if half else full
            _bd = edited.loc[r["_idx"], "Buy date"] if "Buy date" in edited.columns else None
            xrows.append({"idx": r["_idx"], "key": f"xsel_{r['_idx']}_{ver}", "sym": r["Symbol"], "qty": qty, "full": full,
                          "half": half, "action": r["Action"], "buy": float(r["Buy"]),
                          "px": float(r["_px"]) if pd.notna(r["_px"]) else float(r["LTP"]),
                          "bdate": pd.Timestamp(_bd).strftime("%d %b %Y") if pd.notna(_bd) else "",
                          "why": str(r["Why"]).split(" · ")[0],
                          "text": f":{icon.get(r['Action'], 'gray')}[●] **{r['Symbol']}** · {fq(r['Qty'])} @ ₹{E.px(r['Buy'])} → "
                                  f"LTP ₹{E.px(r['LTP'])} · P&L **₹{r['P&L ₹']:,.0f}** ({r['P&L %']:+.1f}%) · "
                                  f"{r['Action'].capitalize()}"})
        with st.form(f"exit_form_{ver}", border=False):
            for x in xrows:
                c1, c2 = st.columns([4, 1], vertical_alignment="center")
                c1.checkbox(x["text"], key=x["key"])
                label = f"Book profit ({fq(x['qty'])})" if x["half"] else ("Exit now" if x["action"] == "EXIT" else "Sell")
                c2.form_submit_button(label, key=f"exit_{x['idx']}_{ver}", on_click=_sell_many_cb,
                                      args=(xrows, edited, x["idx"]), width="stretch",
                                      type="primary" if x["action"] in ("EXIT", "BOOK PARTIAL PROFIT") else "secondary")
            if len(xrows) > 1:
                st.form_submit_button("Sell ticked positions", icon=":material/done_all:", key=f"exit_many_{ver}",
                                      on_click=_sell_many_cb, args=(xrows, edited), width="stretch")
                st.caption("Tick several, then press **Sell ticked positions** to sell them all at once.")

    le = st.session_state.get("last_exit")
    if le:
        u1, u2 = st.columns([4, 1])
        u1.caption(f"Last sale: {le['text']}. Pressed by mistake? Undo puts it back.")
        u2.button("Undo", icon=":material/undo:", width="stretch", key=f"undo_{st.session_state.hold_ver}",
                  on_click=_undo_exit)

    # ---- closed trades
    if st.session_state.closed:
        st.markdown("#### Closed trades")
        cl = pd.DataFrame(st.session_state.closed)
        wins = (cl["P&L ₹"] > 0).mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Realised P&L", f"₹{cl['P&L ₹'].sum():,.0f}")
        m2.metric("Closed trades", len(cl))
        m3.metric("Win rate", f"{wins:.0%}")
        st.dataframe(cl.iloc[::-1], hide_index=True, width="stretch", column_config={
            "Buy": st.column_config.NumberColumn(format=PXF), "Sell": st.column_config.NumberColumn(format=PXF),
            "P&L ₹": st.column_config.NumberColumn(format="₹%.0f"), "Return %": st.column_config.NumberColumn(format="%+.1f")})
        d1, d2 = st.columns(2)
        d1.download_button("Download closed trades CSV", cl.to_csv(index=False).encode(), "closed_trades.csv", "text/csv")
        if d2.button("Clear closed trades"):
            st.session_state.closed = []
            persist()
            st.rerun()
        st.caption("Closed trades are saved to your account. Download the CSV if you want your own copy.")

        # ---- tax report
        with st.expander("Tax report (estimate, India)"):
            cl_dates = pd.to_datetime(cl["Exit date"], errors="coerce", dayfirst=True)
            fys = sorted({(d.year if d.month >= 4 else d.year - 1) for d in cl_dates.dropna()}, reverse=True)
            t1, t2 = st.columns(2)
            fy = t1.selectbox("Tax year (April-March)", fys, format_func=lambda y: f"{y}-{str(y + 1)[-2:]}") if fys else None
            slab = t2.selectbox("Your income-tax slab rate", [0, 5, 10, 15, 20, 25, 30], index=6,
                                format_func=lambda v: f"{v}%", help="Used for short-term foreign-stock gains and intraday trades.") / 100
            in_fy = [t for t, d in zip(st.session_state.closed, cl_dates)
                     if fy is not None and pd.notna(d) and (d.year if d.month >= 4 else d.year - 1) == fy]
            cats = dict(zip(uni["symbol"], uni["sector"])) if mkt == "etf" else {}
            rows_t, summ = X.tax_report(in_fy, mkt, cats, slab)
            if rows_t.empty:
                st.write("No closed trades in this tax year.")
            else:
                st.metric(f"Estimated tax on {M['label']} trades", f"₹{summ['tax']:,.0f}",
                          help="Includes 4% cess. Surcharge (high incomes) not included.")
                st.dataframe(summ["groups"], hide_index=True, width="stretch", column_config={
                    "Net gain ₹": st.column_config.NumberColumn(format="₹%.0f"),
                    "Taxable ₹": st.column_config.NumberColumn(format="₹%.0f"),
                    "Est. tax ₹": st.column_config.NumberColumn(format="₹%.0f")})
                st.dataframe(rows_t, hide_index=True, width="stretch",
                             column_config={"Gain ₹": st.column_config.NumberColumn(format="₹%.0f")})
                st.download_button("Download tax report (CSV)", rows_t.to_csv(index=False).encode(),
                                   f"tax_{mkt}_{fy}.csv", "text/csv")
                if (rows_t["Days held"].isna()).any():
                    st.warning("Some trades have no buy date - add the **Buy date** in your holdings before selling "
                               "so the app can tell short-term from long-term.")
            st.caption({
                "crypto": "Crypto (VDA): flat 30% + 4% cess on each profitable sale; losses can't be set off against "
                          "anything, and exchanges deduct 1% TDS on sales, which you claim back in your return.",
                "meme": "Crypto (VDA): flat 30% + 4% cess on each profitable sale; losses can't be set off against "
                        "anything, and exchanges deduct 1% TDS on sales, which you claim back in your return.",
                "foreign": "Foreign shares: held over 24 months → 12.5% (no ₹1.25 lakh exemption); otherwise added to your "
                           "income at your slab rate. You must also report foreign holdings in Schedule FA.",
            }.get(mkt, "Listed shares and equity ETFs: sold within 12 months → 20%; after 12 months → 12.5% on gains "
                       "above ₹1.25 lakh a year (the exemption is shared across all your equity gains). Same-day buy and "
                       "sell is speculative business income at your slab rate. Gold, international and debt ETFs follow "
                       "the 24-month rule.")
                       + " Losses here are netted within each group only. **Estimate for planning - not tax advice;** "
                         "confirm with a CA or your broker's tax P&L.")

    # ---- suggested trades with one-click buy
    st.markdown("#### Suggested trades")
    held = {str(x).strip().upper() for x in edited["Symbol"].dropna()}
    try:
        invested = float((pd.to_numeric(edited["Buy price"], errors="coerce") * pd.to_numeric(edited["Qty"], errors="coerce")).sum())
    except Exception:
        invested = 0.0
    cash = max(0.0, capital - invested)
    st.caption(f"Sized for your ₹{capital:,.0f} capital and {risk_pct:g}% risk per trade · ₹{invested:,.0f} already invested · "
               f"**₹{cash:,.0f} available**. New-today signals first. Buy also sets the stop-loss and take-profit (2× risk) "
               "in your holdings - change them there any time. **Buy adds the stock to your holdings here - "
               "it does not place an order at your broker**, so buy it in Groww / Upstox too.")
    sugg, blocked = [], []
    for r in sorted([r for r in results if r.signal in ("STRONG BUY", "BUY") and r.symbol not in held],
                    key=lambda r: (not r.fresh, -r.score)):
        q, tp, why = buy_plan(r, cash)
        if q <= 0:
            if why and ("limit" in why or " risk" in why):
                blocked.append(f"{r.symbol} ({why.replace(' reached', '')})")
            continue
        sugg.append((r, q, tp))
        if len(sugg) == 5:
            break
    if blocked:
        st.caption("Skipped by your risk limits: " + ", ".join(blocked[:8]) + (" …" if len(blocked) > 8 else "")
                   + ". Change them under Risk rules in the sidebar.")
    if not sugg:
        st.write("No affordable buy signals right now (or you already hold them). Staying in cash is also a position.")
    cands = [{"r": r, "key": f"bsel_{r.symbol}_{st.session_state.hold_ver}"} for r, _, _ in sugg]
    _bform = st.form(f"buy_form_{st.session_state.hold_ver}", border=False) if sugg else st.container()
    for r, q, tp in sugg:
        with _bform, st.container(border=True):
            c1, c2 = st.columns([4, 1])
            stretched = r.price > r.entry_high
            c1.markdown(
                f"**{r.symbol}** {badge(r.signal)}{' · new today' if r.fresh else ''} · score {r.score:.0f}<br>"
                f"Buy **{fq(q)}** @ **₹{E.px(r.price)}** = ₹{q * r.price:,.0f} · Stop-loss **₹{E.px(r.stop)}** "
                f"(risk ₹{q * (r.price - r.stop):,.0f}) · Take-profit **₹{E.px(tp)}** "
                f"(+₹{q * (tp - r.price):,.0f})"
                + (f"<br><span class='small'>{plain_verdict(sim_for(r))[0]} · out of 100 practice runs: "
                   f"{per100(sim_for(r)['p_target'])} hit the target, {per100(sim_for(r)['p_stop'])} hit the stop</span>"
                   if sim_for(r) else "")
                + (f"<br><span class='c-warn'>Above the planned entry zone (₹{E.px(r.entry_low)}-{E.px(r.entry_high)}) - "
                   "buying now means a wider stop; waiting for a pullback is the plan.</span>" if stretched else "")
                + earn_html(r.symbol),
                unsafe_allow_html=True)
            c2.form_submit_button(f"Buy {fq(q)}", key=f"buy_{r.symbol}_{st.session_state.hold_ver}", type="primary",
                                  width="stretch", on_click=_buy_many_cb, args=(cands, edited, r.symbol))
            c2.checkbox("Pick", key=f"bsel_{r.symbol}_{st.session_state.hold_ver}")
    if len(sugg) > 1:
        with _bform:
            st.form_submit_button("Buy ticked trades", icon=":material/done_all:", key=f"buy_many_{st.session_state.hold_ver}",
                                  on_click=_buy_many_cb, args=(cands, edited), width="stretch")
            st.caption("Tick **Pick** on several, then press **Buy ticked trades**. Each is re-sized after the ones before "
                       "it, so together they stay within your cash and risk limits.")


# ---------------------------------------------------------------- tab 7: live track record
@st.cache_data(ttl=300, show_spinner=False)
def c_track(_uid):
    # One cached copy for everyone, on purpose: the track record is a single shared row (app_state key 'track',
    # readable by every signed-in account), not per-user data. The leading underscore keeps the account id out of
    # the cache key. Never cache per-user data (portfolios, alert links) this way.
    return X.get_track(AUTH)


def signed_in_track():
    """The track record for signed-in accounts only. Guests never reach the cached copy above."""
    if GUEST:
        return [], None
    return c_track(AUTH["user_id"])


with tab7:
    st.subheader("How the signals actually did")
    st.caption("Unlike the backtest, this is recorded live: the Telegram alert robot saves every new BUY signal the moment "
               "it appears, then scores it on the following days - **target hit**, **stop-loss hit**, or closed at the "
               f"market price after {X.TRACK_DAYS} trading days. Nothing is replayed with hindsight.")
    if GUEST:
        st.info("The live track record is shown after you sign in.")
    else:
        try:
            track, upd = signed_in_track()
        except X.SyncError as e:
            track, upd = [], None
            st.error(str(e))
        if not track:
            st.info("Nothing recorded yet. Signals are recorded from the next alert run during market hours, and results "
                    "appear as they play out - check back in a few days.")
        else:
            tdf = pd.DataFrame(track)
            scope = st.segmented_control("Show", ["This market", "All markets"], default="This market", key="track_scope") \
                or "This market"
            if scope == "This market":
                tdf = tdf[tdf["market"] == mkt]
            sm = X.track_summary(tdf.to_dict("records"))
            k = st.columns(5)
            k[0].metric("Signals recorded", sm["signals"])
            k[1].metric("Finished", sm["closed"], f"{sm['open']} still open", delta_color="off")
            k[2].metric("Win rate", f"{sm['win_rate']:.0%}" if sm["win_rate"] is not None else "—")
            k[3].metric("Avg result per trade", f"{sm['avg_ret']:+.1f}%" if sm["avg_ret"] is not None else "—")
            k[4].metric("Target / stop hit", f"{sm['target']} / {sm['stop']}")
            if sm["closed"] < 20:
                st.caption("Fewer than 20 finished signals - too few to judge yet. Treat these numbers as early.")
            lab = {"open": "Open", "target": "Target hit", "stop": "Stop hit", "timeout": f"{X.TRACK_DAYS} days up"}
            show = tdf.assign(Result=tdf["status"].map(lab), Market=tdf["market"].map(lambda m: plain(E.MARKETS[m]["label"])))
            show = show.rename(columns={"symbol": "Symbol", "signal": "Signal", "score": "Score", "date": "Signal date",
                                        "entry": "Price then", "stop": "Stop", "target": "Target", "exit": "Price now / exit",
                                        "exit_date": "Exit date", "ret": "Return %", "days": "Days"})
            st.dataframe(show.sort_values("Signal date", ascending=False)[
                ["Signal date", "Market", "Symbol", "Signal", "Score", "Price then", "Stop", "Target", "Result",
                 "Exit date", "Price now / exit", "Return %", "Days"]],
                hide_index=True, width="stretch", height=420, column_config={
                    "Price then": st.column_config.NumberColumn(format="₹%.4g"), "Stop": st.column_config.NumberColumn(format="₹%.4g"),
                    "Target": st.column_config.NumberColumn(format="₹%.4g"),
                    "Price now / exit": st.column_config.NumberColumn(format="₹%.4g"),
                    "Return %": st.column_config.NumberColumn(format="%+.1f")})
            st.caption((f"Last updated by the alert robot: {upd}. " if upd else "") +
                       "Returns are from the price when the signal appeared, before costs. Past results don't predict "
                       "future ones.")

# ---------------------------------------------------------------- tab 6: backtest
@st.cache_data(ttl=12 * 3600, show_spinner=False)
def c_prices_long(symbols, suffix=".NS", usd=False):
    p = E.fetch_prices(list(symbols), period="5y", suffix=suffix)
    if usd:
        fx_ = c_fx()
        return E.to_inr(p, fx_) if fx_ else {}
    return p


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def c_bench_long(bench):
    return E.fetch_index(bench, period="5y")


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def c_backtest(key, _prices, _nifty, years, bt_cap, bt_risk, max_pos, thr, cost, regime, target, bench_name, fractional):
    return E.run_backtest(_prices, _nifty, years, bt_cap, bt_risk, max_pos, thr, cost, regime, target,
                          bench_name=bench_name, fractional=fractional)


def best_risk(tr: pd.DataFrame) -> dict:
    """Risk per trade that grew money fastest on these trades (Kelly), halved for safety.
    R multiple = a trade's result in units of its risk (+2 = won twice what it risked, -1 = hit the stop)."""
    R = tr["R multiple"].replace([np.inf, -np.inf], np.nan).dropna().clip(-3, 10).to_numpy() if len(tr) else np.array([])
    out = {"n": len(R), "win": float((R > 0).mean()) if len(R) else 0.0, "avg": float(R.mean()) if len(R) else 0.0}
    if len(R) < 30 or out["avg"] <= 0:
        out.update(full=0.0, per=0.25, cap=2)
        return out
    fs = np.arange(0.0025, 0.3001, 0.0025)
    growth = [np.log1p(f * R).mean() for f in fs]
    full = float(fs[int(np.argmax(growth))])
    per = min(3.0, max(0.25, np.floor(full / 2 * 400) / 4))       # half-Kelly, in 0.25% steps, 0.25-3%
    out.update(full=full * 100, per=float(per), cap=int(min(20, max(2, round(per * 6)))))
    return out


if st.session_state.get("auto_risk") and not (OPTIONS or FUNDS):
    try:
        with st.sidebar, st.spinner("Working out your best risk from past results…"):
            if demo:
                ar_prices, ar_bench = prices, nifty
            else:
                ar_prices = c_prices_long(tuple(uni["symbol"]), M["suffix"], M["usd"])
                ar_bench = c_bench_long(M["bench"])
            ar = c_backtest(("auto", demo, mkt, index_name, len(ar_prices)), ar_prices, ar_bench, 1 if demo else 2,
                            500_000.0, 1.0, 10, 65, 0.5 if M["kind"] == "crypto" else 0.15, True, True,
                            BENCH_NAME, FRAC)
        if "error" in ar:
            raise ValueError(ar["error"])
        b = best_risk(ar["trades"])
        if b["full"] > 0:
            text = (f"Set from {b['n']} past trades ({b['win']:.0%} won, average {b['avg']:+.2f}× the risk). "
                    f"Fastest growth was at {b['full']:.1f}% a trade; using half"
                    f"{' (capped at 3%)' if b['per'] >= 3 else ''}: **{b['per']:g}% per trade, {b['cap']}% total**.")
        elif b["n"] < 30:
            text = f"Only {b['n']} past trades - too few to judge, so risk is kept at the minimum (0.25%)."
        else:
            text = (f"These signals lost money over {b['n']} past trades (average {b['avg']:+.2f}× the risk), so "
                    "risk is kept at the minimum (0.25%). The best bet is not to size up.")
        st.session_state.setdefault("auto_risk_info", {})[mkt] = {"text": text}
        if (st.session_state.risk_pct_in, st.session_state.risk_cap_in) != (b["per"], b["cap"]):
            st.session_state._risk_set = (b["per"], b["cap"])
            st.rerun()
    except Exception as e:
        st.session_state.setdefault("auto_risk_info", {})[mkt] = {
            "text": f"Couldn't work out the best risk right now ({e}), so your settings are unchanged."}


with tab6:
    st.subheader("Would these signals have made money?")
    st.caption("Replays the app's technical BUY/EXIT rules day by day on past prices: buy at the next day's open, "
               "exit at the stop-loss, target, trailing stop or a SELL signal, with costs included.")
    a1, a2, a3, a4 = st.columns(4)
    years = a1.selectbox("Test period", [1, 2, 3, 4] if not demo else [1], index=0 if demo else 1,
                         format_func=lambda y: f"Last {y} year{'s' if y > 1 else ''}")
    bt_cap = a2.number_input("Starting capital (₹)", 500, 100_000_000, int(capital), 500, key="bt_cap")
    bt_risk = a3.slider("Risk per trade (%)", 0.25, 3.0, float(risk_pct), 0.25, key="bt_risk")
    max_pos = a4.slider("Max stocks held at once", 1, 20, 10 if bt_cap >= 50_000 else 3)
    b1, b2, b3, b4 = st.columns(4)
    thr = b1.slider("Buy when technical score ≥", 50, 90, 65, 5)
    cost = b2.slider("Costs per buy/sell (%)", 0.0, 2.0, 0.5 if M["kind"] == "crypto" else 0.15, 0.05,
                     help="Brokerage + STT + exchange charges + slippage. ~0.15% is typical for delivery trades.")
    regime = b3.checkbox(f"Only buy when {BENCH_NAME} is above its 200-DMA", True)
    target = b4.checkbox("Take profit at 3× risk", True)

    if st.button("Run backtest", type="primary"):
        if demo:
            bt_prices, bt_nifty = prices, nifty
        else:
            with st.spinner("Downloading 5 years of prices for every stock (first run ~1 min)…"):
                bt_prices = c_prices_long(tuple(uni["symbol"]), M["suffix"], M["usd"])
                bt_nifty = c_bench_long(M["bench"])
        with st.spinner("Simulating every trading day…"):
            key = (demo, mkt, index_name, len(bt_prices))
            st.session_state.bt = c_backtest(key, bt_prices, bt_nifty, years, float(bt_cap), bt_risk,
                                             max_pos, thr, cost, regime, target, BENCH_NAME, FRAC)
            st.session_state.bt_mkt = mkt
            st.session_state.bt_cap_used = bt_cap

    bt = st.session_state.get("bt") if st.session_state.get("bt_mkt") == mkt else None
    if bt is None:
        st.info("Choose your settings and press **Run backtest**.")
    elif "error" in bt:
        st.error(bt["error"])
    else:
        m, eq, tr = bt["metrics"], bt["equity"], bt["trades"]
        cap0 = st.session_state.get("bt_cap_used", bt_cap)
        s_, n_ = m["strategy"], m.get("nifty")
        if demo:
            st.warning("Demo mode: these results use synthetic prices and mean nothing. Turn demo mode off for a real test.")
        beat = n_ is not None and s_["cagr"] > n_["cagr"]
        if m["trades"] == 0:
            st.error("No trades were taken. Try a lower buy threshold or more capital.")
        elif n_ is not None:
            msg = (f"The strategy returned **{s_['total']:+.1%}** ({s_['cagr']:+.1%} a year) against **{n_['total']:+.1%}** "
                   f"for simply holding {BENCH_THE}. Worst fall from a peak: **{s_['maxdd']:.1%}** vs {n_['maxdd']:.1%}.")
            if beat and s_["total"] > 0:
                st.success(f"Made money and beat {BENCH_THE}. " + msg)
            elif beat:
                st.warning(f"Lost money, but less than {BENCH_THE}. " + msg)
            else:
                st.error(f"Did not beat simply holding {BENCH_THE}. " + msg)
        k = st.columns(6)
        k[0].metric("Final value", f"₹{eq['Strategy'].iloc[-1]:,.0f}", f"{s_['total']:+.1%}")
        k[1].metric("Return per year", f"{s_['cagr']:+.1%}", f"{BENCH_NAME} {n_['cagr']:+.1%}" if n_ else None, delta_color="off")
        k[2].metric("Worst drawdown", f"{s_['maxdd']:.1%}")
        k[3].metric("Trades", f"{m['trades']}")
        if m["trades"]:
            k[4].metric("Win rate", f"{m['win_rate']:.0%}")
            k[5].metric("Profit factor", "∞" if m["profit_factor"] == float("inf") else f"{m['profit_factor']:.2f}",
                        help="Total profit ÷ total loss. Above 1.0 = made money overall; above 1.5 is good.")
            st.caption(f"Average winner {m['avg_win']:+.1f}% · average loser {m['avg_loss']:+.1f}% · "
                       f"average hold {m['avg_days']:.0f} days · average {m['avg_R']:+.2f}R per trade · "
                       f"invested {m['exposure']:.0%} of the time")
        if bt["skipped_afford"]:
            st.caption(f"{bt['skipped_afford']} buy signals were skipped because one share cost more than the capital "
                       f"or risk allowed. {bt['affordable']} of {bt['universe']} stocks were affordable at the start.")

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
        fig.add_trace(go.Scatter(x=eq.index, y=eq["Strategy"], name="Strategy", line=dict(color="#0a7d3b", width=2)), 1, 1)
        if BENCH_NAME in eq:
            fig.add_trace(go.Scatter(x=eq.index, y=eq[BENCH_NAME], name=f"{BENCH_NAME} (buy & hold)",
                                     line=dict(color="#7f8c8d", width=1.5, dash="dot")), 1, 1)
        dd = (eq["Strategy"] / eq["Strategy"].cummax() - 1) * 100
        fig.add_trace(go.Scatter(x=eq.index, y=dd, name="Drawdown %", fill="tozeroy", line=dict(color="#c0392b", width=1)), 2, 1)
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.04, x=0),
                          dragmode="pan", uirevision="backtest")
        fig.update_yaxes(title_text="₹ value", row=1, col=1)
        fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
        st.caption(ZOOM_HINT)
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

        if len(tr):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown("**How trades ended**")
                g = tr.groupby("Exit reason").agg(Trades=("P&L ₹", "size"), Win_rate=("P&L ₹", lambda x: (x > 0).mean() * 100),
                                                  Total_PnL=("P&L ₹", "sum")).reset_index()
                st.dataframe(g, hide_index=True, width="stretch", column_config={
                    "Win_rate": st.column_config.NumberColumn("Win %", format="%.0f"),
                    "Total_PnL": st.column_config.NumberColumn("Total P&L", format="₹%.0f")})
                st.markdown("**Best and worst stocks**")
                bys = tr.groupby("Symbol")["P&L ₹"].sum().sort_values()
                st.dataframe(pd.concat([bys.tail(5)[::-1], bys.head(5)]).rename("P&L ₹").reset_index(), hide_index=True,
                             width="stretch", column_config={"P&L ₹": st.column_config.NumberColumn(format="₹%.0f")})
            with c2:
                st.markdown("**Returns by month**")
                mon = eq["Strategy"].resample("ME").last()
                mon = pd.concat([pd.Series([cap0], index=[eq.index[0] - pd.Timedelta(days=1)]), mon]).pct_change().dropna() * 100
                mt = pd.DataFrame({"Year": mon.index.year, "Month": mon.index.strftime("%b"), "r": mon.values})
                piv = mt.pivot_table(index="Year", columns="Month", values="r", sort=False)
                st.dataframe(piv.style.format("{:+.1f}%", na_rep="").map(
                    lambda v: "" if pd.isna(v) else ("color:#0a7d3b" if v > 0 else "color:#c0392b")), width="stretch")
            st.markdown("**Every trade**")
            st.dataframe(tr.sort_values("Entry date", ascending=False), hide_index=True, width="stretch", height=380,
                         column_config={"Entry": st.column_config.NumberColumn(format=PXF),
                                        "Exit": st.column_config.NumberColumn(format=PXF),
                                        "P&L ₹": st.column_config.NumberColumn(format="₹%.0f"),
                                        "Return %": st.column_config.NumberColumn(format="%+.1f"),
                                        "R multiple": st.column_config.NumberColumn(format="%+.2f")})
            st.download_button("Download trades (CSV)", tr.to_csv(index=False).encode(), "backtest_trades.csv", "text/csv")

        with st.expander("Read before trusting these numbers"):
            st.markdown("""
- **Survivorship bias:** it tests today's index members. Stocks that crashed and left the index over these years are missing,
  so results look **better than reality**.
- **Technical rules only:** past fundamentals and past news aren't available for free, so the fundamental and news parts
  of the live score are not tested.
- **Fills are idealised:** it assumes you got the exact opening price and your stop price (or the opening price on a gap down).
  Real fills, circuits and illiquid stocks can be worse.
- **Past results don't predict future ones.** A rule that worked in a rising market can fail in a falling one.
  Change the settings and see whether results hold up, or only work for one lucky combination.
""")

# ---------------------------------------------------------------- tab 5: method
with tab5:
    st.markdown(f"""
### Markets
Switch market with the buttons at the top: **Indian stocks** (NSE), **Foreign stocks** (large US-listed companies),
**ETFs** (listed on NSE), **Crypto** (major coins) and **Memecoins**. Each has its own signals, news, backtest and portfolio.
Dollar prices are converted to ₹ at the latest exchange rate so everything sizes against your rupee capital.
ETFs and coins have no company fundamentals, so their score uses technicals and news only. Crypto can be bought
in fractions (down to 0.0001 of a coin); memecoins are very volatile - size small.

### Tools
- **Watchlist and search** - in *Stock analysis*, search any symbol (even ones outside the list) and add it to your
  watchlist; watched symbols appear at the top of *Signals* with a Buy button when they turn bullish.
- **Your account** - log in with GitHub or an email link. Holdings, closed trades and watchlists for every market
  save to your account automatically and nobody else can see them; log in on another device to get them there.
- **Track record** - the Telegram alert robot records every new BUY signal when it happens and scores it later
  (target hit, stop-loss hit, or closed after 20 trading days), so you can see how the signals really do.
- **Risk limits** (sidebar) - Buy buttons respect a cap on total risk and on how much goes into one sector.
- **Telegram alerts** (sidebar) - phone messages for new buy signals and exits, run by GitHub even when this page is closed.
- **Results-day warning** - stocks with quarterly results in the next 14 days are flagged on cards and in your portfolio.
- **Risk overview** and **Tax report** - in *My portfolio*.
- **Intraday charts** - 15-minute and 5-minute candles with VWAP in *Stock analysis*, for timing entries.
- **10,000 simulations per buy** - before a buy is suggested, the plan (entry, stop, target) is replayed 10,000 times
  over the next 20 trading days, each day drawn from a real day of that stock's own last two years. Each buy card shows
  how often the target came first versus the stop; tap the ⋮ on the card to see every run, the price paths and the
  outcome chart. Odds from past prices, not a prediction.
- **Brokers** - Indian stocks & ETFs: Groww, Upstox, Angel One, Zerodha, Dhan · Foreign stocks: Alpaca ·
  Crypto & memecoins: CoinDCX, WazirX, Binance. All read-only (balance only).

### How the signals are made
**Overall score = {wt:.2f}×Technical + {wf:.2f}×Fundamental + {wn:.2f}×News** (normalised to 0-100), minus a penalty when the market is weak
(Nifty below its 200-DMA or India VIX above 20). Stocks with no recent news get a smaller news weight.

**Technical (0-100)** - trend (price vs 20-EMA, 50-DMA, 200-DMA), Supertrend (10,3), MACD momentum and crossovers, RSI zones
(rewards pullbacks inside uptrends, penalises overbought >75), ADX trend strength, volume spikes, 20-day breakouts,
52-week high/low and 3-month relative strength vs Nifty.

**Fundamental (0-100)** - ROE, debt/equity (not for financials), revenue and earnings growth, profit margin,
P/E vs the sector median, PEG, losses, and analyst consensus target.

**News (0-100)** - headlines from ET, Moneycontrol, Mint, Business Standard, NDTV Profit and Google News are matched to stocks
and scored with a finance-tuned sentiment model (e.g. *upgrade, order win, profit jumps* vs *downgrade, probe, plunge*). Newer news counts more.

| Signal | Rule |
|---|---|
| STRONG BUY | score ≥ 70, technical ≥ 65, Supertrend up, above 200-DMA |
| BUY | score ≥ 60, technical ≥ 55, Supertrend up |
| SELL / EXIT | score < 40, or Supertrend down + below 50-DMA + weak technicals |
| HOLD / WATCH | everything else |

**New today vs since** - the app replays each stock's signal over recent days (price-based parts change daily; fundamentals and news
are held at today's values) to find when the current bullish / neutral / bearish run began. **New today** means it started on the
latest trading day; "Bullish since 4 Dec" means the stock has qualified every day since then.

**Entry / exit plan** - buy zone near price (or wait for a pullback to the 20-EMA if the stock is stretched more than 1 ATR above it).
Stop-loss = 2×ATR below entry or the Supertrend line. Targets at 2× and 3× the risk. Position size = (capital × risk %) ÷ (entry − stop),
capped at 20% of capital per stock.

**Exit alerts for holdings** - max-loss hit, close below the chandelier trailing stop (22-day high − 3×ATR), Supertrend turning bearish,
below 50-DMA with negative MACD, RSI > 78 with profit, your profit target reached, negative news, or the model turning SELL.

**This is an educational screening tool, not investment advice.** Signals are rule-based and will often be wrong; data can be delayed
or missing. Always confirm with your own research or a SEBI-registered adviser, and never risk money you can't afford to lose.
""")

UI.footer()      # credit line at the very bottom of the page

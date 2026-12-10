"""
NSE Stock Signal App - Streamlit UI
Run:  streamlit run app.py
"""
import math
import os
import time
from zoneinfo import ZoneInfo
from datetime import datetime, time as dtime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import engine as E

st.set_page_config(page_title="Signal Desk", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:4.2rem;max-width:1400px}
.sig{display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;font-size:0.85rem;color:#fff}
.SB{background:#0a7d3b}.B{background:#2e9e5b}.H{background:#8a8a8a}.S{background:#c0392b}
.card{border:1px solid rgba(128,128,128,.3);border-radius:10px;padding:12px 14px;margin-bottom:10px}
.small{font-size:.85rem;opacity:.8}
</style>""", unsafe_allow_html=True)

# Plotly: scroll wheel zooms, drag pans, double-click resets
CHART_CONFIG = {"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
ZOOM_HINT = "Scroll to zoom in/out · drag to move · double-click to reset"

SIG_CLASS = {"STRONG BUY": "SB", "BUY": "B", "HOLD / WATCH": "H", "SELL / EXIT": "S"}


def badge(sig):
    return f"<span class='sig {SIG_CLASS.get(sig, 'H')}'>{sig}</span>"


# ---------------------------------------------------------------- market switcher (each market is its own section)
st.title("📈 Signal Desk")
mkt = st.segmented_control("Market", list(E.MARKETS), format_func=lambda k: E.MARKETS[k]["label"],
                           key="market", default="india", label_visibility="collapsed") or "india"
M = E.MARKETS[mkt]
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


HOLD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "holdings.csv" if mkt == "india" else f"holdings_{mkt}.csv")


# ---------------------------------------------------------------- sidebar
# ---------------------------------------------------------------- broker connection (read-only balance)
def _secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


UPSTOX_CFG = {"key": _secret("UPSTOX_API_KEY"), "secret": _secret("UPSTOX_API_SECRET"),
              "redirect": _secret("UPSTOX_REDIRECT_URI", "https://nse-signal-desk.streamlit.app")}
st.session_state.setdefault("broker_conn", None)
st.session_state.setdefault("broker_err", None)
st.session_state.setdefault("capital_input", 500_000)


def broker_connect(broker, token):
    try:
        amt, _ = E.broker_funds(broker, token)
        st.session_state.broker_conn = {"broker": broker, "token": token.strip() if isinstance(token, str) else token,
                                        "amt": amt, "ts": time.time()}
        st.session_state.broker_err = None
    except E.BrokerError as e:
        st.session_state.broker_err = str(e)


def angel_connect():
    """Angel One: log in with API key + client ID + MPIN + 6-digit code, then read the balance."""
    try:
        sess = E.angel_login(st.session_state.get("angel_key"), st.session_state.get("angel_client"),
                             st.session_state.get("angel_mpin"), st.session_state.get("angel_totp"))
        broker_connect("Angel One", sess)
    except E.BrokerError as e:
        st.session_state.broker_err = str(e)
    # never keep the MPIN or the one-time code around after trying
    st.session_state.angel_mpin = ""
    st.session_state.angel_totp = ""


def broker_disconnect():
    st.session_state.broker_conn = None
    st.session_state.broker_token = ""
    for k in ("angel_mpin", "angel_totp"):
        st.session_state[k] = ""
    st.session_state.broker_err = None


# Upstox sends you back here with ?code=... after you log in
if "code" in st.query_params and UPSTOX_CFG["key"] and UPSTOX_CFG["secret"]:
    try:
        tok = E.upstox_exchange_code(st.query_params["code"], UPSTOX_CFG["key"], UPSTOX_CFG["secret"], UPSTOX_CFG["redirect"])
        st.session_state.broker_name = "Upstox"
        broker_connect("Upstox", tok)
    except E.BrokerError as e:
        st.session_state.broker_err = str(e)
    st.query_params.clear()

# re-read the balance every 5 minutes while connected
_bc = st.session_state.broker_conn
if _bc and time.time() - _bc["ts"] > 300:
    try:
        _bc["amt"], _ = E.broker_funds(_bc["broker"], _bc["token"])
        st.session_state.broker_err = None
    except E.BrokerError as e:
        st.session_state.broker_err = f"Balance not refreshed: {e}"
    _bc["ts"] = time.time()

with st.sidebar:
    st.header("⚙️ Settings")
    if mkt == "india":
        index_name = st.selectbox("Stock universe", list(E.INDEX_CSV), index=2,
                                  help="Official NSE index lists, downloaded live")
    else:
        index_name = mkt
        st.caption(f"Market: **{M['label']}**" + (" · prices shown in ₹ (converted from US$)" if M["usd"] else ""))
    demo = st.toggle("Demo mode (offline sample data)", value=os.environ.get("DEMO") == "1")
    st.subheader("Score weights")
    wt = st.slider("Technical", 0.0, 1.0, 0.5, 0.05)
    wf = st.slider("Fundamental", 0.0, 1.0, 0.3, 0.05, disabled=not M["fund"],
                   help=None if M["fund"] else "ETFs and coins have no company fundamentals, so this is not used here.")
    wn = st.slider("News", 0.0, 1.0, 0.2, 0.05)
    st.subheader("Risk settings")
    conn = st.session_state.broker_conn
    with st.expander("🔗 Connect Groww / Upstox / Angel One" + (f" · {conn['broker']} ✅" if conn else ""), expanded=not conn):
        broker = st.selectbox("Broker", ["Groww", "Upstox", "Angel One"], key="broker_name")
        if broker == "Upstox" and UPSTOX_CFG["key"] and UPSTOX_CFG["secret"]:
            st.link_button("Log in with Upstox", E.upstox_login_url(UPSTOX_CFG["key"], UPSTOX_CFG["redirect"]), width="stretch")
            st.caption("…or paste a token below.")
        if broker == "Angel One":
            st.text_input("SmartAPI key", type="password", key="angel_key",
                          help="Create a free app at smartapi.angelone.in to get an API key.")
            st.text_input("Client ID", key="angel_client", help="Your Angel One client code, e.g. A123456")
            st.text_input("MPIN", type="password", key="angel_mpin", help="Your 4-digit Angel One MPIN. Cleared right after login.")
            st.text_input("6-digit authenticator code", key="angel_totp", max_chars=6,
                          help="The current code from your authenticator app (set up once at smartapi.angelone.in/enable-totp).")
        else:
            st.text_input("Access token", type="password", key="broker_token",
                          help=("Groww app/website → Trading APIs → generate an access token (expires 6 AM daily)."
                                if broker == "Groww" else
                                "Upstox developer app → generate an access token (valid for one day)."))
        k1, k2 = st.columns(2)
        k1.button("Connect", width="stretch", type="primary",
                  on_click=angel_connect if broker == "Angel One" else
                  (lambda: broker_connect(st.session_state.broker_name, st.session_state.broker_token)))
        if conn:
            k2.button("Disconnect", width="stretch", on_click=broker_disconnect)
        if conn:
            st.success(f"{conn['broker']}: ₹{E.px(conn['amt'])} available to trade "
                       f"(checked {datetime.fromtimestamp(conn['ts'], E.IST).strftime('%I:%M %p')})")
        if conn and conn["broker"] == "Angel One":
            st.caption("Angel One's 'available cash' can include margin, so it may be a little more than your own cash.")
        if st.session_state.broker_err:
            st.error(st.session_state.broker_err)
        st.caption("Read-only: the app only reads your balance and never places orders. Your login stays in this "
                   "browser session's memory - it isn't saved or sent anywhere else, and you log in again next visit.")
        use_bal = st.toggle("Use broker balance as trading capital", value=True, disabled=not conn)
    if conn and use_bal:
        st.session_state.capital_input = int(min(100_000_000, max(500, conn["amt"])))
    capital = st.number_input("Trading capital (₹)", 500, 100_000_000, step=500, key="capital_input",
                              disabled=bool(conn and use_bal),
                              help="Set from your broker balance while connected. Minimum ₹500. "
                                   "Below ₹50,000 one stock may use your whole capital.")
    if conn and use_bal and conn["amt"] < 500:
        st.caption(f"Your balance ₹{E.px(conn['amt'])} is below the ₹500 minimum, so ₹500 is used.")
    risk_pct = st.slider("Risk per trade (% of capital)", 0.25, 3.0, 1.0, 0.25)
    max_loss = st.slider("Max loss before exit (%)", 3, 20, 8) / 100
    target_gain = st.slider("Profit-booking target (%)", 5, 60, 20) / 100
    auto = st.toggle("Auto-refresh every 5 min while market is open", value=True,
                     help={"india": "Mon-Fri, 9:15 AM - 3:30 PM IST.", "etf": "Mon-Fri, 9:15 AM - 3:30 PM IST.",
                           "foreign": "Mon-Fri, 9:30 AM - 4 PM New York time (about 8 PM - 2:30 AM IST)."}.get(
                         mkt, "Crypto trades 24/7, so it refreshes all the time.") + " Exchange holidays are not detected.")
    if st.button("🔄 Refresh all data", width="stretch"):
        st.cache_data.clear()
        st.rerun()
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
    return now.weekday() < 5 and dtime(*start) <= now.time() <= dtime(*end)


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def c_fx():
    return E.fetch_usdinr()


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
        st.write(f"📋 {note}")
        syms = tuple(uni["symbol"])
        st.write(f"💹 Downloading 2 years of daily prices for {len(syms)} {UNIT}…")
        prices, fx = c_prices(syms, M["suffix"], M["usd"])
        if M["usd"] and not fx:
            stt.update(label="Could not get the US$ → ₹ exchange rate", state="error")
            return None
        if len(prices) < min(10, max(3, len(syms) // 3)):
            stt.update(label="Could not download prices", state="error")
            return None
        funds = {}
        if M["fund"]:
            st.write(f"🏦 Fundamentals for {len(prices)} {UNIT} (cached 24h; first run takes ~1-2 min)…")
            funds = c_funds(tuple(sorted(prices)), M["suffix"])
        st.write("📰 Reading market news feeds…")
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
loaded = load_all()
if loaded is None:
    st.error("Price download failed (internet / Yahoo Finance blocked?). Switch on **Demo mode** in the sidebar to try the app.")
    st.stop()
uni, note, prices, funds, news, nifty, vix, fx = loaded
regime = E.market_regime(nifty, vix, BENCH_NAME, VIX_NAME or "VIX")
results, ind = E.analyse(uni, prices, funds, news, nifty, regime, (wt, wf, wn),
                         use_fund=M["fund"], bench_name=BENCH_NAME)
by_sym = {r.symbol: r for r in results}
df = E.results_frame(results)
risk_amt = capital * risk_pct / 100


CAP_FRAC = 1.0 if capital < 50_000 else 0.20  # small accounts may put all capital in one stock


def qty_for(r):
    entry = (r.entry_low + r.entry_high) / 2
    per = max(entry - r.stop, 0.01)
    q = qround(risk_amt / per)
    return max(0, min(q, qround(capital * CAP_FRAC / entry)))


def since_text(r):
    if r.fresh:
        return "🆕 <b>New today</b> - signal started on the latest trading day"
    word = {"STRONG BUY": "Bullish", "BUY": "Bullish", "SELL / EXIT": "Bearish"}.get(r.signal, "Neutral")
    return f"{word} since {r.since.strftime('%d %b')} ({r.sessions} sessions)"


def card(r):
    return f"""<div class='card'><b>{r.symbol}</b> <span class='small'>{r.name[:28]}</span><br>
{badge(r.signal)} &nbsp; Score <b>{r.score:.0f}</b> <span class='small'>(T {r.tech:.0f} · F {r.fund:.0f} · N {r.news:.0f})</span><br>
<span class='small'>{since_text(r)}</span><br>
<span class='small'>LTP</span> ₹{E.px(r.price)} &nbsp;<span class='small'>RSI</span> {r.rsi:.0f}<br>
🟢 {r.entry}<br>🔴 Stop-loss ₹{E.px(r.stop)} &nbsp; 🎯 ₹{E.px(r.target1)} / ₹{E.px(r.target2)}<br>
<span class='small'>{qty_text(r)}</span></div>"""


def qty_text(r):
    q = qty_for(r)
    if q > 0:
        return f"Suggested qty: {fq(q)} (risk ₹{risk_amt:,.0f})"
    if r.price > capital and not FRAC:
        return f"1 unit costs ₹{E.px(r.price)} - more than your ₹{capital:,.0f} capital"
    return f"Stop is too far for a ₹{risk_amt:,.0f} risk - 1 share would risk ₹{r.price - r.stop:,.0f}"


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
        st.info("🌐 **Crypto trades 24/7.** Each daily candle closes at 5:30 AM IST (midnight UTC), so signals can change "
                "at any time of day and are most settled just after 5:30 AM. Coins can move 10-20% in a day. "
                + (f"Next auto-refresh around {nxt}." if auto else "Auto-refresh is off."))
    else:
        close_txt = "the 4 PM New York close (about 2:30 AM IST)" if mkt == "foreign" else "the 3:30 PM close"
        st.warning(f"📡 **Market is open - signals are provisional.** Today's candle is still forming, so a BUY or SELL "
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
c4.metric("Breadth (>200 DMA)", f"{above200:.0%}")
c5.metric("News mood", f"{mood:+.2f}", "positive" if mood > 0.05 else ("negative" if mood < -0.05 else "neutral"),
          delta_color="normal" if mood > 0.05 else ("inverse" if mood < -0.05 else "off"))
c6.metric("Buy / Sell ideas", f"{counts.get('STRONG BUY', 0) + counts.get('BUY', 0)} / {counts.get('SELL / EXIT', 0)}")
for n_ in regime.get("notes", []):
    st.info(n_)

# ---------------------------------------------------------------- portfolio state (shared by Signals and My portfolio)
HCOLS = ["Symbol", "Buy price", "Qty", "Stop loss", "Take profit"]


def norm_hold(dfh):
    """Make sure holdings have every column (older CSVs have no stop-loss / take-profit)."""
    dfh = dfh.copy()
    for c in HCOLS:
        if c not in dfh.columns:
            dfh[c] = np.nan
    for c in HCOLS[1:]:
        dfh[c] = pd.to_numeric(dfh[c], errors="coerce")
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
        try:
            st.session_state.hold = pd.read_csv(HOLD_FILE)
        except Exception:
            st.session_state.hold = (pd.DataFrame({"Symbol": ["RELIANCE", "INFY"], "Buy price": [1300.0, 1500.0], "Qty": [10, 10]})
                                     if mkt == "india" else pd.DataFrame(columns=HCOLS))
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
    try:
        st.session_state.hold.to_csv(HOLD_FILE, index=False)
    except Exception:
        pass


def cash_left(dfh=None):
    dfh = st.session_state.hold if dfh is None else dfh
    try:
        invested = float((pd.to_numeric(dfh["Buy price"], errors="coerce") * pd.to_numeric(dfh["Qty"], errors="coerce")).sum())
    except Exception:
        invested = 0.0
    return max(0.0, capital - invested), invested


def buy_plan(r, cash):
    """Quantity to buy now at the latest price, plus a take-profit that is always above the buy price."""
    px, per = r.price, r.price - r.stop
    if per <= 0:
        return 0, None
    q = qround(min(risk_amt / per, capital * CAP_FRAC / px, cash / px))
    tp = r.target1 if r.target1 > px * 1.005 else px + 2 * per
    return max(q, 0), tp


def buy_now(r, q, tp, base=None):
    base = st.session_state.hold if base is None else base
    row = pd.DataFrame({"Symbol": [r.symbol], "Buy price": [round(float(r.price), 2)], "Qty": [q],
                        "Stop loss": [round(float(r.stop), 2)], "Take profit": [round(float(tp), 2)]})
    set_holdings(pd.concat([base.dropna(how="all"), row], ignore_index=True))
    st.toast(f"Added {fq(q)} {r.symbol} @ ₹{E.px(r.price)} · stop ₹{E.px(r.stop)} · take-profit ₹{E.px(tp)}. "
             "Buy it at your broker too, and set the same stop-loss / target there (GTT).")


def buy_button(r, where):
    """Buy button under a signal card: adds the stock to My portfolio in one click."""
    held = {str(x).strip().upper() for x in st.session_state.hold["Symbol"].dropna()}
    if r.symbol in held:
        st.button("✓ In your portfolio", key=f"{where}_held_{r.symbol}", disabled=True, width="stretch")
        return
    q, tp = buy_plan(r, cash_left()[0])
    if q <= 0:
        st.button("Can't afford with your capital", key=f"{where}_na_{r.symbol}", disabled=True, width="stretch")
        return
    if st.button(f"Buy {fq(q)} @ ₹{E.px(r.price)}", key=f"{where}_buy_{r.symbol}_{st.session_state.hold_ver}",
                 type="primary", width="stretch",
                 help=f"Adds {fq(q)} to My portfolio with stop-loss ₹{E.px(r.stop)} and take-profit ₹{E.px(tp)}. "
                      "It does not place an order at your broker."):
        buy_now(r, q, tp)
        st.rerun()


tab1, tab2, tab3, tab4, tab6, tab5 = st.tabs(["🎯 Signals", "🔍 Stock analysis", "📰 News", "💼 My portfolio (exit alerts)", "🧪 Backtest", "ℹ️ How it works"])

# ---------------------------------------------------------------- tab 1: signals
with tab1:
    afford_only = st.checkbox(f"Only show stocks I can afford with ₹{capital:,.0f}", value=capital < 50_000)
    ok = lambda r: not afford_only or qty_for(r) >= 1
    day = asof.strftime('%d %b') if asof else "today"
    fresh_buys = [r for r in results if r.signal in ("STRONG BUY", "BUY") and r.fresh and ok(r)]
    fresh_exits = [r for r in results if r.signal == "SELL / EXIT" and r.fresh]
    st.subheader(f"🆕 Turned bullish today ({day})")
    if fresh_buys:
        cols = st.columns(3)
        for i, r in enumerate(fresh_buys[:9]):
            with cols[i % 3]:
                st.markdown(card(r), unsafe_allow_html=True)
                buy_button(r, "new")
        if len(fresh_buys) > 9:
            st.caption(f"+{len(fresh_buys) - 9} more - tick 'Only new today' in the screener below to see all.")
    else:
        st.write(f"No stock turned bullish on {day}. The ideas below have been bullish for a few days already.")
    if fresh_exits:
        st.caption("🔻 Turned bearish today: " + ", ".join(r.symbol for r in fresh_exits[:20]) +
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
            st.markdown(card(r), unsafe_allow_html=True)
            buy_button(r, "top")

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
    st.download_button("⬇️ Download signals (CSV)", view.to_csv(index=False).encode(), "nse_signals.csv", "text/csv")

# ---------------------------------------------------------------- tab 2: stock
with tab2:
    opts = [r.symbol for r in results]
    pick = st.selectbox("Choose a stock", opts, format_func=lambda s: f"{s} - {by_sym[s].name} ({by_sym[s].signal})")
    r, d = by_sym[pick], ind[pick].iloc[-250:]
    st.markdown(f"### {r.symbol} · {r.name} &nbsp; {badge(r.signal)}", unsafe_allow_html=True)
    st.markdown(f"<span class='small'>{since_text(r)} · prices up to {r.asof.strftime('%d %b %Y')}</span>", unsafe_allow_html=True)
    m = st.columns(6)
    m[0].metric("Price", f"₹{E.px(r.price)}", f"{r.chg1d:+.2%}")
    m[1].metric("Overall score", f"{r.score:.0f}/100")
    m[2].metric("Technical", f"{r.tech:.0f}")
    m[3].metric("Fundamental", f"{r.fund:.0f}")
    m[4].metric("News", f"{r.news:.0f}", f"{r.news_n} headlines", delta_color="off")
    m[5].metric("Trend", r.trend)

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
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
    fig.update_layout(height=680, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.02, x=0), dragmode="pan",
                      uirevision=pick)  # keeps your zoom when the page auto-refreshes
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.caption(ZOOM_HINT)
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

    st.markdown("#### Latest news on this stock")
    sn = [] if demo else c_stock_news(pick, r.name, M["kind"])
    mn = [n for n in news if pick in n.get("symbols", [])]
    allnews = sorted(mn + sn, key=lambda x: x["time"] or datetime(1970, 1, 1, tzinfo=E.timezone.utc), reverse=True)[:15]
    if not allnews:
        st.write("No recent headlines found.")
    for n in allnews:
        s = n["sentiment"]
        dot = "🟢" if s > 0.15 else ("🔴" if s < -0.15 else "⚪")
        t = n["time"].astimezone(E.IST).strftime("%d %b %H:%M") if n["time"] else ""
        link = f"[{n['title']}]({n['link']})" if str(n.get("link", "")).startswith("http") else n["title"]
        st.markdown(f"{dot} {link}  \n<span class='small'>{n['source']} · {t} · sentiment {s:+.2f}</span>", unsafe_allow_html=True)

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
        dot = "🟢" if s > 0.15 else ("🔴" if s < -0.15 else "⚪")
        t = n["time"].astimezone(E.IST).strftime("%d %b %H:%M") if n["time"] else ""
        tags = " ".join(f"`{x}`" for x in n.get("symbols", []))
        link = f"[{n['title']}]({n['link']})" if str(n.get("link", "")).startswith("http") else n["title"]
        st.markdown(f"{dot} {link} {tags}  \n<span class='small'>{n['source']} · {t} · sentiment {s:+.2f}</span>", unsafe_allow_html=True)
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
                                                                                         help="Sell (or book profit) when the price reaches this level")})
    b1, b2 = st.columns(2)
    if b1.button("💾 Save holdings"):
        set_holdings(edited)
        st.success("Saved for this session - download a copy to keep it.")
    b2.download_button("⬇️ Download holdings CSV", edited.to_csv(index=False).encode(), "holdings.csv", "text/csv")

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

        # ---- exit buttons (one click, no confirmation; Undo below)
        st.markdown("#### Exit a position")
        st.caption("One click sells the whole position (Book profit sells half) at your stop-loss / take-profit level if it "
                   "was hit, otherwise at the latest price, and moves it to Closed trades. **It does not sell at your broker** - "
                   "place the sell order in Groww / Upstox too.")
        icon = {"EXIT": "🔴", "BOOK PARTIAL PROFIT": "🟠", "REVIEW": "🟡", "HOLD": "🟢"}
        for i, r in out.iterrows():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"{icon.get(r['Action'], '⚪')} **{r['Symbol']}** · {fq(r['Qty'])} @ ₹{E.px(r['Buy'])} → LTP ₹{E.px(r['LTP'])} "
                        f"· P&L **₹{r['P&L ₹']:,.0f}** ({r['P&L %']:+.1f}%) · {r['Action']}")
            full = float(r["Qty"]) if FRAC else int(r["Qty"])
            half = r["Action"] == "BOOK PARTIAL PROFIT" and full > (0.0002 if FRAC else 1)
            qty = (qround(full / 2) or full) if half else full
            label = f"Book profit ({fq(qty)})" if half else ("Exit now" if r["Action"] == "EXIT" else "Sell")
            if c2.button(label, key=f"exit_{r['_idx']}_{st.session_state.hold_ver}",
                         type="primary" if r["Action"] in ("EXIT", "BOOK PARTIAL PROFIT") else "secondary", width="stretch"):
                px = float(r["_px"]) if pd.notna(r["_px"]) else float(r["LTP"])
                pnl = (px - r["Buy"]) * qty
                st.session_state.last_exit = {"hold": edited.copy(), "n_closed": len(st.session_state.closed),
                                              "text": f"{fq(qty)} {r['Symbol']} @ ₹{E.px(px)}"}
                st.session_state.closed.append({
                    "Symbol": r["Symbol"], "Qty": qty, "Buy": float(r["Buy"]), "Sell": px,
                    "P&L ₹": float(pnl), "Return %": (px / r["Buy"] - 1) * 100,
                    "Exit date": datetime.now(E.IST).strftime("%d %b %Y %H:%M"), "Reason": str(r["Why"]).split(" · ")[0]})
                newh = edited.copy()
                if full - qty > 0:
                    newh.loc[r["_idx"], "Qty"] = full - qty
                else:
                    newh = newh.drop(index=r["_idx"])
                set_holdings(newh)
                st.toast(f"Sold {fq(qty)} {r['Symbol']} @ ₹{E.px(px)} (P&L ₹{pnl:,.0f}) - sell at your broker too.")
                st.rerun()

    le = st.session_state.get("last_exit")
    if le:
        u1, u2 = st.columns([4, 1])
        u1.caption(f"Last sale: {le['text']}. Pressed by mistake? Undo puts it back.")
        if u2.button("↩️ Undo", width="stretch", key=f"undo_{st.session_state.hold_ver}"):
            st.session_state.closed = st.session_state.closed[:le["n_closed"]]
            st.session_state.last_exit = None
            set_holdings(le["hold"])
            st.rerun()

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
        d1.download_button("⬇️ Download closed trades CSV", cl.to_csv(index=False).encode(), "closed_trades.csv", "text/csv")
        if d2.button("Clear closed trades"):
            st.session_state.closed = []
            st.rerun()
        st.caption("Closed trades are kept only while this page is open - download the CSV to keep a record.")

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
    sugg = []
    for r in sorted([r for r in results if r.signal in ("STRONG BUY", "BUY") and r.symbol not in held],
                    key=lambda r: (not r.fresh, -r.score)):
        px = r.price
        per = px - r.stop
        if per <= 0:
            continue
        q = qround(min(risk_amt / per, capital * CAP_FRAC / px, cash / px))
        if q <= 0:
            continue
        tp = r.target1 if r.target1 > px * 1.005 else px + 2 * per  # take-profit always above the buy price
        sugg.append((r, q, tp))
        if len(sugg) == 5:
            break
    if not sugg:
        st.write("No affordable buy signals right now (or you already hold them). Staying in cash is also a position.")
    for r, q, tp in sugg:
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            stretched = r.price > r.entry_high
            c1.markdown(
                f"{'🆕 ' if r.fresh else ''}**{r.symbol}** {badge(r.signal)} · score {r.score:.0f}<br>"
                f"Buy **{fq(q)}** @ **₹{E.px(r.price)}** = ₹{q * r.price:,.0f} · Stop-loss **₹{E.px(r.stop)}** "
                f"(risk ₹{q * (r.price - r.stop):,.0f}) · Take-profit **₹{E.px(tp)}** "
                f"(+₹{q * (tp - r.price):,.0f})"
                + (f"<br><span class='small'>⚠️ Above the planned entry zone (₹{E.px(r.entry_low)}-{E.px(r.entry_high)}) - "
                   "buying now means a wider stop; waiting for a pullback is the plan.</span>" if stretched else ""),
                unsafe_allow_html=True)
            if c2.button(f"Buy {fq(q)}", key=f"buy_{r.symbol}_{st.session_state.hold_ver}", type="primary", width="stretch"):
                row = pd.DataFrame({"Symbol": [r.symbol], "Buy price": [round(float(r.price), 2)], "Qty": [q],
                                    "Stop loss": [round(float(r.stop), 2)], "Take profit": [round(float(tp), 2)]})
                set_holdings(pd.concat([edited.dropna(how="all"), row], ignore_index=True))
                st.toast(f"Added {fq(q)} {r.symbol} @ ₹{E.px(r.price)} · stop ₹{E.px(r.stop)} · take-profit ₹{E.px(tp)}. "
                         "Buy it at your broker too, and set the same stop-loss / target there (GTT).")
                st.rerun()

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

    if st.button("▶️ Run backtest", type="primary"):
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
                st.success(f"✅ Made money and beat {BENCH_THE}. " + msg)
            elif beat:
                st.warning(f"⚠️ Lost money, but less than {BENCH_THE}. " + msg)
            else:
                st.error(f"❌ Did not beat simply holding {BENCH_THE}. " + msg)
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
            st.download_button("⬇️ Download trades (CSV)", tr.to_csv(index=False).encode(), "backtest_trades.csv", "text/csv")

        with st.expander("⚠️ Read before trusting these numbers"):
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
are held at today's values) to find when the current bullish / neutral / bearish run began. **🆕 New today** means it started on the
latest trading day; "Bullish since 4 Dec" means the stock has qualified every day since then.

**Entry / exit plan** - buy zone near price (or wait for a pullback to the 20-EMA if the stock is stretched more than 1 ATR above it).
Stop-loss = 2×ATR below entry or the Supertrend line. Targets at 2× and 3× the risk. Position size = (capital × risk %) ÷ (entry − stop),
capped at 20% of capital per stock.

**Exit alerts for holdings** - max-loss hit, close below the chandelier trailing stop (22-day high − 3×ATR), Supertrend turning bearish,
below 50-DMA with negative MACD, RSI > 78 with profit, your profit target reached, negative news, or the model turning SELL.

⚠️ **This is an educational screening tool, not investment advice.** Signals are rule-based and will often be wrong; data can be delayed
or missing. Always confirm with your own research or a SEBI-registered adviser, and never risk money you can't afford to lose.
""")

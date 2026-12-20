"""Index options for Signal Desk: Nifty 50 (NSE, weekly on Tuesday) and Sensex (BSE, weekly on Thursday).

- expiry dates and lot sizes
- option prices estimated with Black-Scholes from India VIX, or live from Angel One SmartAPI when connected
- a Buy Call / Buy Put plan from the index's own technical signal, with stop-loss and target on the premium
- 10,000 practice runs of the trade to expiry
Buying options only: the most you can lose is the premium paid. Read-only: nothing here places orders.
"""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
RATE = 0.065                       # risk-free rate used in the estimates (about the Indian T-bill yield)
CLOSE = dtime(15, 30)

INDICES = {
    "NIFTY": {"name": "Nifty 50", "ticker": "^NSEI", "step": 50, "weekday": 1, "exch": "NSE", "seg": "NFO",
              "day": "Tuesday", "angel_index": ("NSE", "99926000")},
    "SENSEX": {"name": "Sensex", "ticker": "^BSESN", "step": 100, "weekday": 3, "exch": "BSE", "seg": "BFO",
               "day": "Thursday", "angel_index": ("BSE", "99919000")},
}
# The rules that held up in the 10-year Nifty test (chosen on 2017-2022, confirmed on 2023-2026 data the
# search never saw): enter only on the first day of a new signal (calls only on STRONG BUY), buy 2 strikes in
# the money, an expiry at least 8 trading days away, stop-loss -35% and target +70% of the premium, and sell
# 2 trading days before expiry at the latest.
TESTED = {"min_days": 8, "itm": 2, "stop": 0.35, "target": 0.70, "exit_before": 2}
# Exchange holidays that fall on an expiry day in the window shown; the expiry moves to the trading day before.
HOLIDAYS = {date(2026, 12, 25), date(2027, 1, 26)}


def lot_size(idx: str, expiry: date) -> int:
    """Contract lot size: Nifty 65 (since Jan 2026); Sensex 20 for Dec 2026 expiries, 25 from Jan 2027."""
    if idx == "NIFTY":
        return 65
    return 20 if expiry < date(2027, 1, 1) else 25


def expiries(idx: str, now: datetime | None = None, n: int = 4) -> list[date]:
    """The next n weekly expiry dates (today counts until 3:30 PM)."""
    now = (now or datetime.now(IST)).astimezone(IST)
    wd, out, k = INDICES[idx]["weekday"], [], 0
    while len(out) < n and k < 60:
        day = now.date() + timedelta(days=k)
        k += 1
        if day.weekday() != wd:
            continue
        e = day
        while e in HOLIDAYS or e.weekday() >= 5:
            e -= timedelta(days=1)
        if e < now.date() or (e == now.date() and now.time() >= CLOSE) or e in out:
            continue
        out.append(e)
    return out


def trading_days_left(expiry: date, now: datetime | None = None) -> int:
    """Trading sessions from today (if still open) up to and including expiry day."""
    now = (now or datetime.now(IST)).astimezone(IST)
    d, n = now.date(), 0
    if now.time() >= CLOSE:
        d += timedelta(days=1)
    while d <= expiry:
        if d.weekday() < 5 and d not in HOLIDAYS:
            n += 1
        d += timedelta(days=1)
    return max(n, 1)


def years_to(expiry: date, now: datetime | None = None) -> float:
    now = (now or datetime.now(IST)).astimezone(IST)
    end = datetime.combine(expiry, CLOSE, tzinfo=IST)
    return max((end - now).total_seconds(), 15 * 60) / (365 * 86400)


# ---------------------------------------------------------------- Black-Scholes (numpy, no scipy needed)
def _ncdf(x):
    """Standard normal CDF (Abramowitz-Stegun 7.1.26, error < 1.5e-7)."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x) / math.sqrt(2)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * y)


def _npdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / math.sqrt(2 * math.pi)


def price(S, K, T, sigma, kind: str, r: float = RATE):
    """Option value per unit. At or after expiry (T <= 0) it is worth its intrinsic value."""
    S, K, T, sigma = (np.asarray(v, dtype=float) for v in (S, K, T, sigma))
    intrinsic = np.maximum(S - K, 0.0) if kind == "CE" else np.maximum(K - S, 0.0)
    Tp = np.maximum(T, 1e-9)
    sd = np.maximum(sigma, 1e-4) * np.sqrt(Tp)
    d1 = (np.log(np.maximum(S, 1e-9) / K) + (r + 0.5 * np.maximum(sigma, 1e-4) ** 2) * Tp) / sd
    d2 = d1 - sd
    if kind == "CE":
        v = S * _ncdf(d1) - K * np.exp(-r * Tp) * _ncdf(d2)
    else:
        v = K * np.exp(-r * Tp) * _ncdf(-d2) - S * _ncdf(-d1)
    v = np.maximum(v, intrinsic)
    out = np.where(T <= 0, intrinsic, v)
    return float(out) if out.ndim == 0 else out


def greeks(S, K, T, sigma, kind: str, r: float = RATE) -> dict:
    """delta, gamma, theta (₹ per unit per day), vega (₹ per unit per 1 point of volatility)."""
    T = max(T, 1e-6)
    sigma = max(sigma, 1e-4)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / sd
    d2 = d1 - sd
    pdf = float(_npdf(d1))
    if kind == "CE":
        delta = float(_ncdf(d1))
        theta = -S * pdf * sigma / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * float(_ncdf(d2))
    else:
        delta = float(_ncdf(d1)) - 1
        theta = -S * pdf * sigma / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * float(_ncdf(-d2))
    return {"delta": delta, "gamma": pdf / (S * sd), "theta": theta / 365, "vega": S * pdf * math.sqrt(T) / 100}


def implied_vol(premium: float, S: float, K: float, T: float, kind: str) -> float | None:
    """Volatility that makes the estimate match a real price (bisection). None if the price is impossible."""
    if not premium or premium <= 0 or T <= 0:
        return None
    lo, hi = 0.01, 3.0
    if price(S, K, T, hi, kind) < premium or price(S, K, T, lo, kind) > premium:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if price(S, K, T, mid, kind) > premium:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def atm(S: float, idx: str) -> float:
    step = INDICES[idx]["step"]
    return round(S / step) * step


def strikes_around(S: float, idx: str, n: int = 8) -> list[float]:
    step, c = INDICES[idx]["step"], atm(S, idx)
    return [c + step * k for k in range(-n, n + 1)]


# ---------------------------------------------------------------- the trade plan
def direction(signal: str) -> str | None:
    """Index signal → which option it points to. None = no clear direction."""
    if signal in ("STRONG BUY", "BUY"):
        return "CE"
    if signal == "SELL / EXIT":
        return "PE"
    return None


def tested_entry(res) -> tuple[str | None, str]:
    """What the tested rule says today: ('CE' / 'PE' / None, plain reason)."""
    if res is None:
        return None, "No index signal available."
    side = direction(res.signal)
    if side is None:
        return None, "No clear direction on the index."
    if side == "CE" and res.signal != "STRONG BUY":
        return None, "The index is only a Buy, not a Strong buy - the tested rule waits for a Strong buy before buying calls."
    if not getattr(res, "fresh", False):
        n = getattr(res, "sessions", 0)
        return None, (f"This {'bullish' if side == 'CE' else 'bearish'} signal is {n} sessions old - the tested rule "
                      "only enters on the first day of a new signal (late entries lost money in the test).")
    return side, "A new signal started on the latest day - the tested rule enters now (at or near the close)."


def tested_strike(S: float, idx: str, kind: str) -> float:
    step = INDICES[idx]["step"]
    return atm(S, idx) + (-1 if kind == "CE" else 1) * TESTED["itm"] * step


def plan(idx: str, S: float, res, vol: float, expiry: date, kind: str, strike: float,
         live_premium: float | None = None, now: datetime | None = None) -> dict:
    """Entry, stop-loss and target on the option premium for buying `kind` at `strike`.

    The index levels come from the same technical analysis as stocks (res.stop / res.target1), shrunk to what
    the index can plausibly move before this expiry. The premium stop/target are what the option would be
    worth if the index reached those levels part-way to expiry, kept to a 40% loss at most and double at most."""
    T = years_to(expiry, now)
    em = S * vol * math.sqrt(T)                              # one standard-deviation move by expiry
    dist = abs(float(res.price) - float(res.stop)) if res is not None else em
    d = max(min(dist, em), S * 0.003)
    if kind == "CE":
        u_stop, u_target = S - d, S + 2 * d
    else:
        u_stop, u_target = S + d, S - 2 * d
    est = price(S, strike, T, vol, kind)
    p0 = float(live_premium) if live_premium else est
    iv = implied_vol(p0, S, strike, T, kind) if live_premium else vol
    iv = iv or vol
    # premium levels from the tested rule: stop-loss -35%, target +70% of the premium paid
    stop_p, tgt_p = p0 * (1 - TESTED["stop"]), p0 * (1 + TESTED["target"])
    u_stop = _index_at(stop_p, strike, T * 0.6, iv, kind, S)
    u_target = _index_at(tgt_p, strike, T * 0.5, iv, kind, S)
    tick = 0.05
    r5 = lambda v: round(round(v / tick) * tick, 2)
    return {"idx": idx, "kind": kind, "strike": float(strike), "expiry": expiry, "lot": lot_size(idx, expiry),
            "premium": r5(p0), "estimate": r5(est), "live": bool(live_premium), "iv": iv, "T": T,
            "stop": r5(stop_p), "target": r5(tgt_p), "u_stop": u_stop, "u_target": u_target, "move": em,
            "greeks": greeks(S, strike, T, iv, kind)}


def _index_at(prem: float, K: float, T: float, sigma: float, kind: str, S: float) -> float:
    """Index level at which the option would be worth `prem` (bisection over ±30% of the index)."""
    lo, hi = S * 0.7, S * 1.3
    for _ in range(60):
        mid = (lo + hi) / 2
        up = price(mid, K, T, sigma, kind) > prem
        if (kind == "CE") == up:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def size(p: dict, risk_amt: float, cash: float) -> tuple[int, str | None]:
    """Lots to buy within your risk per trade and free cash, and why-not text when it's 0."""
    lot = p["lot"]
    cost = p["premium"] * lot
    risk = (p["premium"] - p["stop"]) * lot
    if cost <= 0 or risk <= 0:
        return 0, "No price for this option"
    lots = int(min(risk_amt / risk, cash / cost))
    if lots >= 1:
        return lots, None
    if cost > cash:
        return 0, f"1 lot costs ₹{cost:,.0f} - you have ₹{cash:,.0f} free"
    return 0, f"1 lot risks ₹{risk:,.0f} to the stop - more than your ₹{risk_amt:,.0f} risk per trade"


# ---------------------------------------------------------------- practice runs
def simulate(df: pd.DataFrame, S: float, p: dict, days: int, runs: int = 10_000, seed: int = 19) -> dict | None:
    """Replay the trade 10,000 times to expiry. Each run strings together real daily moves of the index (picked
    at random from the last 500 days); the option is valued each day and sold when the premium reaches the
    stop-loss (checked first) or the target, otherwise held to expiry (cash-settled at its intrinsic value)."""
    if df is None or len(df) < 120:
        return None
    rets = np.log(df["Close"].astype(float)).diff().dropna().to_numpy()[-500:]
    rng = np.random.default_rng(seed)
    days = max(1, int(days))
    path = S * np.exp(np.cumsum(rng.choice(rets, size=(runs, days)), axis=1))
    K, kind, iv, T = p["strike"], p["kind"], p["iv"], p["T"]
    left = np.array([T * (1 - (i + 1) / days) for i in range(days)])
    prem = np.column_stack([price(path[:, i], K, left[i], iv, kind) for i in range(days)])
    hit_stop = prem <= p["stop"]
    hit_tgt = prem >= p["target"]
    first_stop = np.where(hit_stop.any(1), hit_stop.argmax(1), days)
    first_tgt = np.where(hit_tgt.any(1), hit_tgt.argmax(1), days)
    stopped = first_stop <= first_tgt
    stopped &= first_stop < days
    targeted = (first_tgt < first_stop) & (first_tgt < days)
    expired = ~(stopped | targeted)
    exit_px = np.where(stopped, p["stop"], np.where(targeted, p["target"], prem[:, -1]))
    pnl_lot = (exit_px - p["premium"]) * p["lot"]
    show = np.column_stack([np.full(runs, p["premium"]), prem])[:200]
    return {"runs": runs, "days": days, "p_target": float(targeted.mean()), "p_stop": float(stopped.mean()),
            "p_exp_win": float((expired & (pnl_lot > 0)).mean()), "p_exp_loss": float((expired & (pnl_lot <= 0)).mean()),
            "avg_lot": float(pnl_lot.mean()), "p_zero": float((expired & (prem[:, -1] < 0.5)).mean()),
            "paths": show}


def verdict(s: dict) -> tuple[str, str, str]:
    """(label, colour class, plain-words reason) from the average result of the practice runs."""
    cost = s.get("cost") or 1.0                  # premium paid for one lot
    if s["avg_lot"] > 0.02 * cost:
        return "Odds look good", "pos", "On average the practice runs made money: the wins were big enough to cover the losses."
    if s["avg_lot"] > -0.05 * cost:
        return "About even", "amb", "On average the practice runs came out close to zero."
    return "Odds look poor", "neg", "On average the practice runs lost money - time decay and the stop-loss cost more than the wins."


# ---------------------------------------------------------------- live prices from Angel One
SCRIP_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
_OBJ = re.compile(r'\{[^{}]*"instrumenttype"\s*:\s*"OPTIDX"[^{}]*\}')


def angel_contracts() -> dict:
    """Nifty and Sensex option contracts from Angel One's public instrument list:
    {(idx, expiry date, strike, 'CE'/'PE'): (token, segment, lot size)}. Parsed lean: only option rows."""
    r = requests.get(SCRIP_URL, timeout=90)
    r.raise_for_status()
    out = {}
    for m in _OBJ.finditer(r.text):
        s = m.group(0)
        if '"NIFTY"' not in s and '"SENSEX"' not in s:
            continue
        try:
            o = json.loads(s)
        except ValueError:
            continue
        name, sym = o.get("name"), str(o.get("symbol", ""))
        if name not in INDICES or not sym.endswith(("CE", "PE")):
            continue
        try:
            exp = datetime.strptime(o["expiry"], "%d%b%Y").date()
            strike = float(o["strike"]) / 100
        except (KeyError, ValueError):
            continue
        out[(name, exp, strike, sym[-2:])] = (str(o["token"]), o.get("exch_seg") or INDICES[name]["seg"],
                                               int(float(o.get("lotsize") or 0)))
    return out


def angel_quotes(session, contracts: dict, idx: str, expiry: date, strike_list: list[float]) -> dict:
    """Live option prices for the strikes shown: {'spot': index level or None, 'lot': lot size,
    (strike, kind): {'ltp', 'oi', 'volume', 'bid', 'ask'}}. Raises on a broker error."""
    seg = INDICES[idx]["seg"]
    want = {}
    for k in strike_list:
        for kind in ("CE", "PE"):
            c = contracts.get((idx, expiry, float(k), kind))
            if c:
                want[c[0]] = (float(k), kind, c[2])
                seg = c[1]
    if not want:
        raise ValueError("Angel One has no contracts listed for this expiry yet.")
    out, toks = {}, list(want)
    for i in range(0, len(toks), 50):
        r = session.getMarketData("FULL", {seg: toks[i:i + 50]}) or {}
        if not r.get("status"):
            raise ValueError(str(r.get("message") or "Angel One did not return prices"))
        for q in (r.get("data") or {}).get("fetched") or []:
            k, kind, lot = want.get(str(q.get("symbolToken")), (None, None, None))
            if k is None:
                continue
            dep = q.get("depth") or {}
            bid = ((dep.get("buy") or [{}])[0] or {}).get("price")
            ask = ((dep.get("sell") or [{}])[0] or {}).get("price")
            out[(k, kind)] = {"ltp": float(q.get("ltp") or 0), "oi": q.get("opnInterest"),
                              "volume": q.get("tradeVolume"), "bid": bid, "ask": ask}
            out["lot"] = lot or out.get("lot")
    try:
        ex, tok = INDICES[idx]["angel_index"]
        r = session.getMarketData("LTP", {ex: [tok]}) or {}
        f = ((r.get("data") or {}).get("fetched") or [{}])[0]
        out["spot"] = float(f.get("ltp")) if f.get("ltp") else None
    except Exception:
        out["spot"] = None
    return out


def angel_ltp(session, contracts: dict, positions: list[dict]) -> dict:
    """Live prices for open positions: {position id: ltp}."""
    by_seg, ids = {}, {}
    for p in positions:
        c = contracts.get((p["idx"], date.fromisoformat(p["expiry"]), float(p["strike"]), p["kind"]))
        if c:
            by_seg.setdefault(c[1], []).append(c[0])
            ids[c[0]] = p["id"]
    out = {}
    for seg, toks in by_seg.items():
        for i in range(0, len(toks), 50):
            r = session.getMarketData("LTP", {seg: toks[i:i + 50]}) or {}
            for q in (r.get("data") or {}).get("fetched") or []:
                if q.get("ltp") and str(q.get("symbolToken")) in ids:
                    out[ids[str(q["symbolToken"])]] = float(q["ltp"])
    return out


# ---------------------------------------------------------------- positions
def contract_name(idx: str, expiry, strike: float, kind: str) -> str:
    e = expiry if isinstance(expiry, date) else date.fromisoformat(str(expiry))
    return f"{idx} {e.strftime('%d %b')} {strike:,.0f} {kind}"


def position_action(pos: dict, ltp: float, now: datetime | None = None, idx_signal: str | None = None) -> tuple[str, str]:
    """(action, reason) for an open option position."""
    now = (now or datetime.now(IST)).astimezone(IST)
    exp = date.fromisoformat(pos["expiry"])
    if ltp <= pos["stop"]:
        return "EXIT", "Premium hit the stop-loss"
    if ltp >= pos["target"]:
        return "BOOK PROFIT", "Premium reached the target"
    if exp == now.date() and now.time() >= dtime(14, 30):
        return "EXIT", "Expires today - sell before 3:30 PM or it settles at its intrinsic value"
    if trading_days_left(exp, now) <= TESTED["exit_before"]:
        return "EXIT", "2 trading days to expiry - the tested rule sells now, before time decay speeds up"
    want = direction(idx_signal or "")
    if want and want != pos["kind"]:
        return "REVIEW", "The index signal has turned the other way"
    return "HOLD", "Within its stop-loss and target"


# ---------------------------------------------------------------- track record: replay the tested rule on history
def _charges(buy_val: float, sell_val: float) -> float:
    """Brokerage ₹20 an order, exchange fees, STT 0.1% on the sale, stamp duty, 18% GST."""
    txn = 0.0003503 * (buy_val + sell_val)
    return 40.0 + txn + 0.001 * sell_val + 0.00003 * buy_val + 0.18 * (40.0 + txn)


def index_signals(df: pd.DataFrame, vix: pd.Series | None) -> pd.DataFrame:
    """The site's index signal for every day (technical score + market-regime penalty, as on the Options page)."""
    import engine as E
    d = df.copy()
    if "Volume" not in d:
        d["Volume"] = 0.0
    ind = E.add_indicators(d)
    t = E.tech_score_series(ind, None)
    c = ind["Close"]
    bull = (c > ind["SMA200"]) & (ind["SMA50"] > ind["SMA200"])
    bear = (c < ind["SMA200"]) & (ind["SMA50"] < ind["SMA200"])
    v = vix.reindex(ind.index).ffill() if vix is not None else pd.Series(13.0, index=ind.index)
    pen = np.where(bear, 6.0, np.where(bull | ind["SMA200"].isna(), 0.0, 2.0)) + np.where(v > 20, 3.0, 0.0)
    score = (0.5 * t + 0.06 * 50) / 0.56 - pen
    ind["sig"] = E.decide_series(score, t, ind)
    ind["vix"] = v.fillna(13.0)
    return ind


def backtest(idx: str, df: pd.DataFrame, vix: pd.Series | None, lot: int | None = None, slip: float = 0.5) -> pd.DataFrame:
    """Replay the tested rule on real index history. Each trade buys the option at the signal day's close,
    priced from that day's India VIX; it is re-priced every day at the index's low / high / close and sold at the
    stop-loss (checked first), the target, or 2 trading days before expiry. ₹0.50 slippage each way plus charges.
    One trade at a time. Returns one row per trade with the profit or loss for one lot."""
    ind = index_signals(df, vix)
    days = ind.index
    lot = lot or lot_size(idx, date.today())
    grp = ind["sig"].map({"STRONG BUY": 1, "BUY": 1, "SELL / EXIT": -1}).fillna(0)
    prev = grp.shift(1).fillna(0)
    step = INDICES[idx]["step"]
    out, k = [], 250
    while k < len(days) - 1:
        r = ind.iloc[k]
        kind = "CE" if r["sig"] == "STRONG BUY" else ("PE" if r["sig"] == "SELL / EXIT" else None)
        if kind is None or prev.iloc[k] == grp.iloc[k]:
            k += 1
            continue
        d0 = days[k].date()
        now0 = datetime.combine(d0, dtime(15, 29), tzinfo=IST)
        exps = expiries(idx, now0, n=6)
        exp = next((e for e in exps if trading_days_left(e, now0) >= TESTED["min_days"]), exps[-1])
        S0, vol0 = float(r["Close"]), float(r["vix"]) / 100
        K = atm(S0, idx) + (-1 if kind == "CE" else 1) * TESTED["itm"] * step
        T0 = years_to(exp, now0)
        p0 = round(float(price(S0, K, T0, vol0, kind)) / 0.05) * 0.05
        stop_p, tgt_p = p0 * (1 - TESTED["stop"]), p0 * (1 + TESTED["target"])
        fut = [i for i in range(k + 1, len(days)) if days[i].date() <= exp]
        if not fut:
            k += 1
            continue
        last_i = fut[-1 - TESTED["exit_before"]] if len(fut) > TESTED["exit_before"] else fut[-1]
        exit_px = reason = None
        for j in fut:
            rj = ind.iloc[j]
            dj = days[j].date()
            v = float(rj["vix"]) / 100
            Tc = max((datetime.combine(exp, CLOSE) - datetime.combine(dj, CLOSE)).total_seconds(), 0) / (365 * 86400)
            o, h, l, c = (float(rj[x]) for x in ("Open", "High", "Low", "Close"))
            fav, adv = (h, l) if kind == "CE" else (l, h)
            p_open = float(price(o, K, Tc + 0.9 / 365, v, kind))
            if p_open <= stop_p:
                exit_px, reason = p_open, "Stop-loss (gap)"
            elif p_open >= tgt_p:
                exit_px, reason = p_open, "Target (gap)"
            elif float(price(adv, K, Tc + 0.25 / 365, v, kind)) <= stop_p:
                exit_px, reason = stop_p, "Stop-loss"
            elif float(price(fav, K, Tc + 0.25 / 365, v, kind)) >= tgt_p:
                exit_px, reason = tgt_p, "Target"
            elif j == last_i:
                exit_px, reason = float(price(c, K, Tc, v, kind)), "Sold before expiry"
            if exit_px is not None:
                break
        if exit_px is None:
            break
        buy, sell = p0 + slip, max(exit_px - slip, 0.0)
        pnl = (sell - buy) * lot - _charges(buy * lot, sell * lot)
        out.append({"Bought": d0, "Sold": days[j].date(), "Option": contract_name(idx, exp, K, kind),
                    "Signal": "Buy Call" if kind == "CE" else "Buy Put", "Index": round(S0), "VIX": round(vol0 * 100, 1),
                    "Buy ₹": round(p0, 2), "Sell ₹": round(exit_px, 2), "Result": reason, "P&L per lot ₹": round(pnl)})
        k = j + 1
    return pd.DataFrame(out)


def track_summary(t: pd.DataFrame) -> dict:
    if t is None or t.empty:
        return {"trades": 0}
    pnl = t["P&L per lot ₹"]
    eq = pnl.cumsum()
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    yrs = pd.to_datetime(t["Bought"]).dt.year
    by_year = t.assign(Year=yrs).groupby("Year")["P&L per lot ₹"].agg(["count", "sum", lambda x: (x > 0).mean()])
    by_year.columns = ["Trades", "P&L per lot ₹", "Win rate"]
    return {"trades": len(t), "win": float((pnl > 0).mean()), "avg": float(pnl.mean()), "total": float(pnl.sum()),
            "pf": float(wins.sum() / max(-losses.sum(), 1e-9)), "maxdd": float((eq - eq.cummax()).min()),
            "years": by_year, "first": t["Bought"].iloc[0], "last": t["Bought"].iloc[-1],
            "profit_years": int((by_year["P&L per lot ₹"] > 0).sum()), "n_years": len(by_year)}

"""
Signal Desk - Telegram alerts. Run by GitHub Actions (.github/workflows/alerts.yml), not by the website.

Sends a Telegram message when
  * a stock / coin TURNS BULLISH TODAY (markets in ALERT_MARKETS, plus your watchlist), and
  * one of your holdings hits its stop-loss or take-profit, or gets an EXIT / book-profit signal
    (needs SYNC_CODE: the same code you use for "Save portfolio online").

Settings come from environment variables (GitHub secrets / variables):
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID   required
  SYNC_CODE                              optional - lets it read your (encrypted) saved portfolio
  ALERT_MARKETS                          optional - markets for new-signal alerts, default "india"
  MARKETS                                optional - force which markets to check now (manual runs)
  SCHEDULE                               set by the workflow: which timetable fired
  TEST                                   "true" -> always send a short summary
It also keeps the live TRACK RECORD (every new BUY signal, scored later) and sends a DAILY SUMMARY at ~4:10 PM IST.
Educational tool, not investment advice. Read-only: nothing here places orders.
"""
from __future__ import annotations

import html
import json
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

import engine as E
import extras as X

CACHE = ".alert_cache"
STATE = os.path.join(CACHE, "state.json")
FUND_CACHE = os.path.join(CACHE, "fundamentals.json")
TRACK = os.path.join(CACHE, "track.json")
ALL = list(E.MARKETS)
SCHEDULES = {                       # cron line in the workflow -> markets it is for
    "*/30 3-10 * * 1-5": ["india", "etf"],
    "15 14-21 * * 1-5": ["foreign"],
    "45 */2 * * *": ["crypto", "meme"],
}
SUMMARY = "40 10 * * 1-5"           # 4:10 PM IST, Mon-Fri: the daily summary


def esc(x) -> str:
    return html.escape(str(x))


def is_open(mkt: str, now: datetime) -> bool:
    """Trading now (or within 45 minutes after the close, so the closing candle is checked)."""
    hours = E.MARKETS[mkt]["hours"]
    if hours is None:
        return True
    tz, start, end = hours
    t = now.astimezone(ZoneInfo(tz))
    close = t.replace(hour=end[0], minute=end[1], second=0, microsecond=0) + timedelta(minutes=45)
    opn = t.replace(hour=start[0], minute=start[1], second=0, microsecond=0)
    return t.weekday() < 5 and not X.is_holiday(mkt, t.date()) and opn <= t <= close


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, default=str)


def market_data(mkt: str, extra: list[str], fund_cache: dict):
    """Same pipeline as the website: prices, fundamentals (cached for the day), news, regime, scores."""
    M = E.MARKETS[mkt]
    uni, _ = E.load_market_universe(mkt, os.environ.get("UNIVERSE", "Nifty 200"))
    syms = list(dict.fromkeys(list(uni["symbol"]) + extra))
    prices = E.fetch_prices(syms, suffix=M["suffix"])
    fx = None
    if M["usd"]:
        fx = E.fetch_usdinr()
        if not fx:
            raise RuntimeError("no US$ -> ₹ rate")
        prices = E.to_inr(prices, fx)
    funds = {}
    if M["fund"]:
        today = datetime.now(E.IST).strftime("%Y-%m-%d")
        cached = fund_cache.get(mkt) or {}
        if cached.get("date") == today:
            funds = cached.get("data", {})
        missing = [s for s in prices if s not in funds]
        if missing:
            funds.update(E.fetch_fundamentals(missing, suffix=M["suffix"]))
        fund_cache[mkt] = {"date": today, "data": funds}
    extra_rows = pd.DataFrame([{"symbol": s, "name": (funds.get(s, {}).get("shortName") or s), "sector": "Unknown"}
                               for s in extra if s not in set(uni["symbol"])], columns=["symbol", "name", "sector"])
    uni = pd.concat([uni, extra_rows], ignore_index=True)
    news = E.tag_news(E.fetch_market_news(E.FEEDS_BY_MARKET[M["news"]]), E.build_alias_map(uni))
    nifty = E.fetch_index(M["bench"])
    vix = E.fetch_index(M["vix"]) if M["vix"] else None
    regime = E.market_regime(nifty, vix, M["bench_name"], M["vix_name"] or "VIX")
    results, ind = E.analyse(uni, prices, funds, news, nifty, regime, (0.5, 0.3, 0.2),
                             use_fund=M["fund"], bench_name=M["bench_name"])
    return results, ind


def holding_alerts(mkt, hold: pd.DataFrame, ind: dict, by_sym: dict) -> list[tuple[str, str]]:
    """(dedupe key, message line) for holdings that need action."""
    out = []
    for _, h in hold.iterrows():
        s = str(h.get("Symbol") or "").strip().upper()
        try:
            buy, qty = float(h.get("Buy price")), float(h.get("Qty"))
        except (TypeError, ValueError):
            continue
        if not s or s not in ind or not buy > 0 or not qty > 0:
            continue
        res = E.exit_check(s, buy, qty, ind[s], by_sym.get(s))
        last = ind[s].iloc[-1]
        sl, tp = pd.to_numeric(h.get("Stop loss"), errors="coerce"), pd.to_numeric(h.get("Take profit"), errors="coerce")
        action, why = res["Action"], res["Why"]
        if pd.notna(sl) and sl > 0 and float(last["Low"]) <= sl:
            action, why = "EXIT", f"Your stop-loss ₹{E.px(sl)} was hit"
        elif pd.notna(tp) and tp > 0 and float(last["High"]) >= tp:
            action, why = "EXIT", f"Your take-profit ₹{E.px(tp)} was reached"
        if action in ("EXIT", "BOOK PARTIAL PROFIT"):
            icon = "🔴" if action == "EXIT" else "🟠"
            out.append((f"{mkt}|hold|{s}|{action}|{last.name.date()}",
                        f"{icon} <b>{esc(s)}</b> {esc(action)} · ₹{E.px(res['LTP'])} ({res['P&L %']:+.1f}%)\n"
                        f"   {esc(why.split(' · ')[0])}"))
    return out


def summary_lines(mkt, hold: pd.DataFrame, ind: dict, results, track: list) -> list[str]:
    """Daily summary for one market: holdings value and today's change, closest stop, new signals, track record."""
    M = E.MARKETS[mkt]
    out, val, prev, cost, near = [], 0.0, 0.0, 0.0, []
    for _, h in hold.iterrows():
        s = str(h.get("Symbol") or "").strip().upper()
        try:
            buy, qty = float(h.get("Buy price")), float(h.get("Qty"))
        except (TypeError, ValueError):
            continue
        if s not in ind or not buy > 0 or not qty > 0:
            continue
        c = ind[s]["Close"]
        val += float(c.iloc[-1]) * qty
        prev += float(c.iloc[-2]) * qty
        cost += buy * qty
        sl = pd.to_numeric(h.get("Stop loss"), errors="coerce")
        if pd.notna(sl) and sl > 0:
            near.append((float(c.iloc[-1]) / sl - 1, s))
    if cost:
        out.append(f"💼 Holdings ₹{val:,.0f} · today {val - prev:+,.0f} ({(val / prev - 1) * 100 if prev else 0:+.1f}%) · "
                   f"total {val - cost:+,.0f} ({(val / cost - 1) * 100:+.1f}%)")
        if near:
            d, s = min(near)
            out.append(f"🛑 Closest to its stop-loss: <b>{esc(s)}</b>, {d * 100:.1f}% above it")
    fresh = [r.symbol for r in results if r.fresh and r.signal in ("STRONG BUY", "BUY")]
    if fresh:
        out.append(f"🆕 Turned bullish today: {esc(', '.join(fresh[:12]))}" + (" …" if len(fresh) > 12 else ""))
    sm = X.track_summary(track, mkt)
    if sm["closed"]:
        out.append(f"📊 Track record: {sm['closed']} finished signals, {sm['win_rate']:.0%} won, "
                   f"average {sm['avg_ret']:+.1f}% each ({sm['open']} still open)")
    return [f"<b>{esc(M['label'])}</b>"] + (out or ["Nothing held and no new signals."])


def main() -> int:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat:
        print("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set - nothing to do.")
        return 0
    test = os.environ.get("TEST", "").lower() == "true"
    now = datetime.now(E.IST)
    signal_mkts = [m.strip() for m in os.environ.get("ALERT_MARKETS", "india").split(",") if m.strip() in ALL]

    saved, books, watch = None, {}, {}
    code = os.environ.get("SYNC_CODE", "").strip()
    if code:
        try:
            saved = X.cloud_load(code)
        except Exception as e:
            print("Could not load the saved portfolio:", e)
        if saved:
            books = {m: X.book_from_json(b)[0] for m, b in (saved.get("books") or {}).items()}
            books = {m: (h if "Symbol" in h.columns else pd.DataFrame(columns=["Symbol", "Buy price", "Qty"]))
                     for m, h in books.items()}       # an empty saved portfolio has no columns
            watch = saved.get("watch") or {}
    held = [m for m, h in books.items() if m in ALL and len(h.dropna(how="all"))]

    forced = [m.strip() for m in os.environ.get("MARKETS", "").split(",") if m.strip() in ALL]
    sched = os.environ.get("SCHEDULE", "").strip()
    summary = sched == SUMMARY or os.environ.get("SUMMARY", "").lower() == "true"
    if forced:
        due = forced
    elif summary:                   # 4:10 PM IST: markets you hold or follow; skip Indian markets on holidays
        due = [m for m in ALL if not (E.MARKETS[m]["hours"] and X.is_holiday(m, now.date()))]
    else:
        due = SCHEDULES.get(sched, ALL)
        due = [m for m in due if is_open(m, now)]
    todo = [m for m in due if m in signal_mkts or m in held or watch.get(m)]
    print("Due:", due, "· checking:", todo)

    state = load_json(STATE, {})
    cutoff = (now - timedelta(days=10)).strftime("%Y-%m-%d")
    state = {k: v for k, v in state.items() if v >= cutoff}
    fund_cache = load_json(FUND_CACHE, {})
    track = load_json(TRACK, [])
    if code:                         # the copy the website shows (may be newer than this machine's cache)
        try:
            online = (X.cloud_load(code + "::track") or {}).get("track")
            if online and len(online) >= len(track):
                track = online
        except Exception as e:
            print("Could not load the track record:", e)
    lines, checked, summ = [], [], []
    for mkt in todo:
        M = E.MARKETS[mkt]
        try:
            extra = [str(s).strip().upper() for s in watch.get(mkt, [])]
            if mkt in books:
                extra += [str(s).strip().upper() for s in books[mkt]["Symbol"].dropna()]
            results, ind = market_data(mkt, list(dict.fromkeys(extra)), fund_cache)
        except Exception as e:
            print(f"{mkt}: failed - {e}")
            continue
        checked.append(f"{M['label']} ({len(results)})")
        by_sym = {r.symbol: r for r in results}
        for r in results:            # live track record: every new BUY signal in the markets you follow
            if r.fresh and r.signal in ("STRONG BUY", "BUY") and mkt in signal_mkts:
                X.track_add(track, mkt, r)
        X.track_update(track, mkt, ind)
        if summary:
            summ.append("\n".join(summary_lines(mkt, books.get(mkt, pd.DataFrame()), ind, results, track)))
            continue
        sec = []
        wl = set(watch.get(mkt, []))
        for r in results:
            if r.fresh and r.signal in ("STRONG BUY", "BUY") and (mkt in signal_mkts or r.symbol in wl):
                key = f"{mkt}|buy|{r.symbol}|{r.asof}"
                if key not in state:
                    state[key] = now.strftime("%Y-%m-%d")
                    sec.append(f"🟢 {'⭐ ' if r.symbol in wl else ''}<b>{esc(r.symbol)}</b> {esc(r.signal)} · score {r.score:.0f}"
                               f" · ₹{E.px(r.price)}\n   stop ₹{E.px(r.stop)} · target ₹{E.px(r.target1)}")
        if mkt in books:
            for key, line in holding_alerts(mkt, books[mkt], ind, by_sym):
                if key not in state:
                    state[key] = now.strftime("%Y-%m-%d")
                    sec.append(line)
        if sec:
            lines.append(f"<b>{esc(M['label'])}</b>\n" + "\n".join(sec[:25])
                         + (f"\n…and {len(sec) - 25} more" if len(sec) > 25 else ""))

    track = track[-1000:]
    save_json(STATE, state)
    save_json(FUND_CACHE, fund_cache)
    save_json(TRACK, track)
    if code:
        try:
            X.cloud_save(code + "::track", {"track": track, "updated": now.strftime("%d %b %Y %I:%M %p IST")})
        except Exception as e:
            print("Could not save the track record:", e)
    if summary:
        if not summ:
            print("Nothing to summarise.")
            return 0
        msg = ("🗒 <b>Signal Desk - daily summary</b> · " + now.strftime("%d %b") + "\n\n" + "\n\n".join(summ) +
               "\n\n<i>Educational signals, not investment advice.</i>")
    elif lines:
        msg = "📈 <b>Signal Desk</b> · " + now.strftime("%d %b %I:%M %p IST") + "\n\n" + "\n\n".join(lines) + \
              "\n\n<i>Educational signals, not investment advice. Nothing was bought or sold.</i>"
    elif test:
        msg = ("✅ <b>Signal Desk alerts are working.</b>\nChecked: " + (", ".join(checked) or "no market is open right now")
               + ("\nPortfolio: loaded from your sync code." if saved else
                  "\nPortfolio: not loaded (add SYNC_CODE for holding alerts)." if not code else
                  "\nPortfolio: nothing saved under this sync code yet.")
               + "\nNothing new to report.")
    else:
        print("Nothing new.")
        return 0
    ok = X.telegram_send(token, chat, msg)
    print("Sent." if ok else "Telegram send failed - check the bot token and chat id.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

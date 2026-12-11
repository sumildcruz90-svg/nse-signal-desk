"""
Signal Desk - Telegram alerts. Run by GitHub Actions (.github/workflows/alerts.yml), not by the website.

Sends a Telegram message when
  * a stock / coin TURNS BULLISH TODAY (markets in ALERT_MARKETS, plus your watchlist), and
  * one of your holdings hits its stop-loss or take-profit, or gets an EXIT / book-profit signal
    (needs SYNC_CODE: the same code you use for "Save portfolio online").

Settings come from environment variables (GitHub secrets / variables):
  TELEGRAM_BOT_TOKEN                     required
  SUPABASE_SERVICE_KEY                   alerts for every website account that linked Telegram (server-side key)
  TELEGRAM_CHAT_ID, SYNC_CODE            optional - the original single-owner setup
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


def _clean_books(data) -> tuple[dict, dict]:
    books = {m: X.book_from_json(b)[0] for m, b in ((data or {}).get("books") or {}).items()}
    books = {m: (h if "Symbol" in h.columns else pd.DataFrame(columns=["Symbol", "Buy price", "Qty"]))
             for m, h in books.items()}       # an empty saved portfolio has no columns
    return books, (data or {}).get("watch") or {}


def handle_links(token, skey, cache_state) -> None:
    """Telegram messages to the bot: '/start <code>' links a website account to that chat, '/stop' unlinks."""
    offset = cache_state.get("_tg_offset")
    ups = X.tg_updates(token, offset)
    for chat, cmd, uid in X.tg_start_codes(ups):
        try:
            if cmd == "/stop":
                X._rest("PATCH", f"alert_links?chat_id=eq.{chat}", service_key=skey, body={"chat_id": None})
                X.telegram_send(token, chat, "🔕 Signal Desk alerts are off for this chat. Turn them on again from "
                                             "the website (sidebar → 📲 Phone alerts).")
            else:
                rows = X._rest("PATCH", f"alert_links?link_code=eq.{cmd}", service_key=skey,
                               body={"chat_id": chat, "linked_at": datetime.utcnow().isoformat() + "Z"},
                               prefer="return=representation")
                if rows:
                    X.telegram_send(token, chat, "✅ Linked to your Signal Desk account. Alerts for your holdings, "
                                                 "watchlist and new signals will arrive here. Send /stop to turn them off.")
        except Exception as e:
            print("Link update failed:", e)
    if ups:
        cache_state["_tg_offset"] = ups[-1]["update_id"] + 1


def recipients(skey) -> list[dict]:
    """Every account that linked Telegram: its chat, chosen markets, holdings and watchlist."""
    links = X._rest("GET", "alert_links?select=user_id,chat_id,markets&chat_id=not.is.null", service_key=skey) or []
    if not links:
        return []
    ids = ",".join(l["user_id"] for l in links)
    ports = {p["user_id"]: p["data"] for p in
             (X._rest("GET", f"portfolios?select=user_id,data&user_id=in.({ids})", service_key=skey) or [])}
    out = []
    for l in links:
        books, watch = _clean_books(ports.get(l["user_id"]))
        out.append({"id": l["user_id"], "chat": l["chat_id"], "markets": [m for m in (l["markets"] or []) if m in ALL],
                    "books": books, "watch": watch, "loaded": l["user_id"] in ports})
    return out


def main() -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        print("TELEGRAM_BOT_TOKEN not set - nothing to do.")
        return 0
    skey = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
    test = os.environ.get("TEST", "").lower() == "true"
    now = datetime.now(E.IST)
    state = load_json(STATE, {})

    people = []
    if skey:
        handle_links(token, skey, state)
        try:
            people = recipients(skey)
        except Exception as e:
            print("Could not load linked accounts:", e)
    # the original single-owner setup (GitHub secrets TELEGRAM_CHAT_ID + SYNC_CODE) keeps working
    owner_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    code = os.environ.get("SYNC_CODE", "").strip()
    if owner_chat and not any(str(p["chat"]) == owner_chat for p in people):
        saved = None
        if code:
            try:
                saved = X.cloud_load(code)
            except Exception as e:
                print("Could not load the saved portfolio:", e)
        books, watch = _clean_books(saved)
        people.append({"id": "owner", "chat": owner_chat, "loaded": bool(saved), "books": books, "watch": watch,
                       "markets": [m.strip() for m in os.environ.get("ALERT_MARKETS", "india").split(",") if m.strip() in ALL]})
    print(f"{len(people)} chat(s) to alert")
    if not people:
        save_json(STATE, state)
        return 0

    forced = [m.strip() for m in os.environ.get("MARKETS", "").split(",") if m.strip() in ALL]
    sched = os.environ.get("SCHEDULE", "").strip()
    summary = sched == SUMMARY or os.environ.get("SUMMARY", "").lower() == "true"
    if forced:
        due = forced
    elif summary:                   # 4:10 PM IST: markets people hold or follow; skip Indian markets on holidays
        due = [m for m in ALL if not (E.MARKETS[m]["hours"] and X.is_holiday(m, now.date()))]
    else:
        due = SCHEDULES.get(sched, ALL)
        due = [m for m in due if is_open(m, now)]

    def wants(p, m):
        return m in p["markets"] or (m in p["books"] and len(p["books"][m].dropna(how="all"))) or p["watch"].get(m)

    todo = [m for m in due if any(wants(p, m) for p in people)]
    print("Due:", due, "· checking:", todo)

    cutoff = (now - timedelta(days=10)).strftime("%Y-%m-%d")
    state = {k: v for k, v in state.items() if k.startswith("_") or v >= cutoff}
    fund_cache = load_json(FUND_CACHE, {})
    track = load_json(TRACK, [])
    if skey:                         # the shared copy the website shows (may be newer than this machine's cache)
        try:
            rows = X._rest("GET", "app_state?select=data&key=eq.track", service_key=skey) or []
            online = (rows[0]["data"] if rows else {}).get("track")
            if online and len(online) >= len(track):
                track = online
        except Exception as e:
            print("Could not load the track record:", e)
    signal_mkts = {m for p in people for m in p["markets"]}
    out = {str(p["chat"]): {"lines": [], "summ": []} for p in people}
    checked = []
    for mkt in todo:
        M = E.MARKETS[mkt]
        extra = []
        for p in people:
            extra += [str(s).strip().upper() for s in p["watch"].get(mkt, [])]
            if mkt in p["books"]:
                extra += [str(s).strip().upper() for s in p["books"][mkt]["Symbol"].dropna()]
        try:
            results, ind = market_data(mkt, list(dict.fromkeys(extra)), fund_cache)
        except Exception as e:
            print(f"{mkt}: failed - {e}")
            continue
        checked.append(f"{M['label']} ({len(results)})")
        by_sym = {r.symbol: r for r in results}
        for r in results:            # live track record: every new BUY signal in the markets people follow
            if r.fresh and r.signal in ("STRONG BUY", "BUY") and mkt in signal_mkts:
                X.track_add(track, mkt, r)
        X.track_update(track, mkt, ind)
        for p in people:
            if not wants(p, mkt):
                continue
            o, chat = out[str(p["chat"])], str(p["chat"])
            hold = p["books"].get(mkt, pd.DataFrame(columns=["Symbol", "Buy price", "Qty"]))
            if summary:
                o["summ"].append("\n".join(summary_lines(mkt, hold, ind, results, track)))
                continue
            sec, wl = [], set(p["watch"].get(mkt, []))
            for r in results:
                if r.fresh and r.signal in ("STRONG BUY", "BUY") and (mkt in p["markets"] or r.symbol in wl):
                    key = f"{chat}|{mkt}|buy|{r.symbol}|{r.asof}"
                    if key not in state:
                        state[key] = now.strftime("%Y-%m-%d")
                        sec.append(f"🟢 {'⭐ ' if r.symbol in wl else ''}<b>{esc(r.symbol)}</b> {esc(r.signal)} · "
                                   f"score {r.score:.0f} · ₹{E.px(r.price)}\n   stop ₹{E.px(r.stop)} · target ₹{E.px(r.target1)}")
            for key, line in holding_alerts(mkt, hold, ind, by_sym):
                key = f"{chat}|{key}"
                if key not in state:
                    state[key] = now.strftime("%Y-%m-%d")
                    sec.append(line)
            if sec:
                o["lines"].append(f"<b>{esc(M['label'])}</b>\n" + "\n".join(sec[:25])
                                  + (f"\n…and {len(sec) - 25} more" if len(sec) > 25 else ""))

    track = track[-1000:]
    save_json(STATE, state)
    save_json(FUND_CACHE, fund_cache)
    save_json(TRACK, track)
    upd = now.strftime("%d %b %Y %I:%M %p IST")
    if skey:
        try:
            X._rest("POST", "app_state", service_key=skey, prefer="resolution=merge-duplicates,return=minimal",
                    body={"key": "track", "data": {"track": track, "updated": upd},
                          "updated_at": datetime.utcnow().isoformat() + "Z"})
        except Exception as e:
            print("Could not save the track record:", e)
    if code:                         # older website versions read the track record from here
        try:
            X.cloud_save(code + "::track", {"track": track, "updated": upd})
        except Exception as e:
            print("Could not save the track record copy:", e)

    sent = failed = 0
    for p in people:
        o = out[str(p["chat"])]
        if summary:
            if not o["summ"]:
                continue
            msg = ("🗒 <b>Signal Desk - daily summary</b> · " + now.strftime("%d %b") + "\n\n" + "\n\n".join(o["summ"]) +
                   "\n\n<i>Educational signals, not investment advice.</i>")
        elif o["lines"]:
            msg = "📈 <b>Signal Desk</b> · " + now.strftime("%d %b %I:%M %p IST") + "\n\n" + "\n\n".join(o["lines"]) + \
                  "\n\n<i>Educational signals, not investment advice. Nothing was bought or sold.</i>"
        elif test:
            msg = ("✅ <b>Signal Desk alerts are working.</b>\nChecked: " + (", ".join(checked) or "no market is open right now")
                   + ("\nPortfolio: loaded from your account." if p["loaded"] else "\nPortfolio: nothing saved yet.")
                   + "\nNothing new to report.")
        else:
            continue
        if X.telegram_send(token, p["chat"], msg):
            sent += 1
        else:
            failed += 1
    print(f"Sent {sent}, failed {failed}.")
    return 0 if not failed or sent else 1


if __name__ == "__main__":
    sys.exit(main())

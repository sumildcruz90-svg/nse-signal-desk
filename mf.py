"""Mutual funds for Signal Desk: every Indian fund's latest NAV and category (AMFI), NAV history (mfapi.in),
returns / risk / ranking within a category, SIP maths, a plain timing note, and tax rules for redemptions.
Read-only: nothing here buys or sells units."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

import numpy as np
import pandas as pd
import requests

AMFI_URL = "https://portal.amfiindia.com/spages/NAVAll.txt"
HIST_URL = "https://api.mfapi.in/mf/{code}"
RF = 0.065                     # risk-free rate for the Sharpe ratio (about the Indian T-bill yield)
UA = {"User-Agent": "Mozilla/5.0 (Signal Desk)"}

# Category groups as shown in the app. Equity-oriented groups are taxed as equity.
EQUITY_TAX = ("Equity", "Index Funds - Equity", "ETF - Equity", "Hybrid - Aggressive", "Hybrid - Arbitrage",
              "Hybrid - Balanced Advantage", "Hybrid - Equity Savings")


def _clean_cat(head: str) -> str:
    """'Open Ended Schemes(Equity Schemes - Large Cap Fund)' → 'Equity - Large Cap Fund' (both AMFI spellings)."""
    c = head.strip()
    c = re.sub(r"^Open Ended Schemes\s*\(", "", c).rstrip(")")
    c = c.replace("â€™", "'").replace("**", "").replace("  ", " ")
    c = re.sub(r"^Equity Schemes?\s*-\s*", "Equity - ", c)
    c = re.sub(r"^Hybrid Schemes?\s*-\s*", "Hybrid - ", c)
    c = re.sub(r"^(Debt Scheme|Income/Debt Oriented Schemes)\s*-\s*", "Debt - ", c)
    c = re.sub(r"^Exchange Traded Funds \(ETFs\)\s*-\s*", "ETF - ", c)
    c = re.sub(r"^Solution Oriented Schemes?\s*-\s*", "Solution - ", c)
    c = c.replace("ELSS- Tax Saver Fund", "ELSS (tax saver)").replace("Equity - ELSS", "Equity - ELSS (tax saver)")
    c = c.replace("Equity - ELSS (tax saver) (tax saver)", "Equity - ELSS (tax saver)")
    c = c.replace("Balanced Advantage Fund/ Dynamic Asset Allocation", "Balanced Advantage")
    c = c.replace("Dynamic Asset Allocation or Balanced Advantage", "Balanced Advantage")
    c = re.sub(r"Equity Savings( Fund)?$", "Equity Savings", c)
    c = re.sub(r"Multi Asset Allocation( Fund)?$", "Multi Asset Allocation", c)
    c = c.replace("Sectoral/ Thematic", "Sectoral / Thematic")
    return c


def group_of(cat: str) -> str:
    """Tax / risk group for a category."""
    if cat.startswith("Equity"):
        return "Equity"
    if cat.startswith("Index Funds - Equity") or cat == "Other Scheme - Index Funds":
        return "Index Funds - Equity"
    if cat.startswith("ETF - Equity"):
        return "ETF - Equity"
    for h in ("Aggressive", "Arbitrage", "Balanced Advantage", "Equity Savings"):
        if cat.startswith("Hybrid") and h in cat:
            return f"Hybrid - {h}"
    if cat.startswith("Debt") or "Gilt" in cat or cat.startswith("Index Funds - Debt") or cat == "ETF - Debt ETF":
        return "Debt"
    return "Other"


def parse_amfi(text: str) -> pd.DataFrame:
    """AMFI's NAVAll.txt → one row per scheme: code, name, plan, option, nav, date, category, group, house."""
    rows, cat, house = [], "", ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("Scheme Code"):
            continue
        if ";" not in line:
            if re.match(r"^(Open|Close|Interval) Ended Schemes", line):
                cat = _clean_cat(line) if line.startswith("Open") else ""
            else:
                house = line
            continue
        if not cat:                 # skip closed-ended / interval schemes: you can't buy them any day
            continue
        p = line.split(";")
        try:
            if len(p) >= 8:
                code, name, plan, opt, nav, d = p[0], p[3], p[4], p[5], p[6], p[7]
            else:
                code, name, nav, d = p[0], p[3], p[4], p[5]
                plan = "Direct Plan" if re.search(r"direct", name, re.I) else "Regular Plan"
                opt = "Growth Option" if re.search(r"growth", name, re.I) else "IDCW Option"
            rows.append({"code": int(code), "name": name.strip(), "plan": plan.strip(), "option": opt.strip(),
                         "nav": float(nav), "date": pd.to_datetime(d, format="%d-%b-%Y", errors="coerce"),
                         "category": cat, "group": group_of(cat), "house": house})
        except (ValueError, IndexError):
            continue
    df = pd.DataFrame(rows)
    if len(df):
        df["direct"] = df["plan"].str.contains("Direct", case=False) | df["name"].str.contains("Direct", case=False)
        df["growth"] = df["option"].str.contains("Growth", case=False) | (
            df["name"].str.contains("Growth", case=False) & ~df["name"].str.contains("IDCW|Dividend", case=False))
        df = df[df["date"].notna() & (df["date"] >= df["date"].max() - pd.Timedelta(days=30))]   # drop dead schemes
    return df.reset_index(drop=True)


def fetch_amfi() -> pd.DataFrame:
    r = requests.get(AMFI_URL, timeout=60, headers=UA)
    r.raise_for_status()
    return parse_amfi(r.content.decode("utf-8", errors="replace"))


def fetch_history(code: int) -> pd.Series | None:
    """Daily NAV history (oldest first) from mfapi.in."""
    try:
        r = requests.get(HIST_URL.format(code=int(code)), timeout=30, headers=UA)
        j = r.json()
        d = pd.DataFrame(j.get("data") or [])
        if d.empty:
            return None
        s = pd.Series(pd.to_numeric(d["nav"], errors="coerce").to_numpy(),
                      index=pd.to_datetime(d["date"], format="%d-%m-%Y", errors="coerce"))
        s = s[s.index.notna() & (s > 0)].sort_index()
        return s[~s.index.duplicated()]
    except Exception:
        return None


def fetch_many(codes: list[int], fetch=fetch_history, workers: int = 8) -> dict:
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(codes, ex.map(fetch, codes)))


# ---------------------------------------------------------------- returns and risk
def _cagr(s: pd.Series, years: float) -> float | None:
    if s is None or len(s) < 2:
        return None
    start = s.index[-1] - pd.DateOffset(days=int(round(years * 365.25)))
    if s.index[0] > start + pd.Timedelta(days=7):
        return None                                        # not enough history
    v0 = s[s.index <= start]
    v0 = float(v0.iloc[-1]) if len(v0) else float(s.iloc[0])
    return (float(s.iloc[-1]) / v0) ** (1 / years) - 1 if years >= 1 else float(s.iloc[-1]) / v0 - 1


def stats(s: pd.Series, bench: pd.Series | None = None) -> dict:
    """Returns (1M/6M simple, 1Y/3Y/5Y yearly), yearly volatility, worst fall, Sharpe, rolling 3-year range."""
    if s is None or len(s) < 30:
        return {}
    out = {"1M": _cagr(s, 1 / 12), "6M": _cagr(s, 0.5), "1Y": _cagr(s, 1), "3Y": _cagr(s, 3), "5Y": _cagr(s, 5)}
    w = s[s.index >= s.index[-1] - pd.DateOffset(years=3)]
    r = w.pct_change().dropna()
    out["vol"] = float(r.std() * np.sqrt(252)) if len(r) > 20 else None
    peak = w.cummax()
    out["maxdd"] = float((w / peak - 1).min()) if len(w) else None
    out["dd_now"] = float(s.iloc[-1] / s[s.index >= s.index[-1] - pd.DateOffset(years=1)].max() - 1)
    yr = out["3Y"] if out["3Y"] is not None else out["1Y"]
    out["sharpe"] = (yr - RF) / out["vol"] if (yr is not None and out["vol"]) else None
    m = s.resample("ME").last().dropna()
    if len(m) > 40:
        roll = (m / m.shift(36)) ** (1 / 3) - 1
        roll = roll.dropna()
        out["roll3"] = (float(roll.min()), float(roll.median()), float(roll.max()), float((roll < 0).mean()))
    if bench is not None and len(bench):
        b = bench[~bench.index.duplicated()]
        out["b1Y"], out["b3Y"], out["b5Y"] = _cagr(b, 1), _cagr(b, 3), _cagr(b, 5)
    out["since"] = s.index[0].date()
    out["nav"] = float(s.iloc[-1])
    out["asof"] = s.index[-1].date()
    return out


def rank(table: pd.DataFrame) -> pd.DataFrame:
    """Score 0-100 within the category: 3Y return 35%, 5Y 15%, 1Y 10%, Sharpe 25%, smaller worst fall 15%.
    A missing 5-year figure counts as average. Verdict from the score."""
    t = table.copy()
    pct = lambda col, asc=True: t[col].rank(pct=True, ascending=asc).fillna(0.5)
    t["Score"] = (35 * pct("3Y") + 15 * pct("5Y") + 10 * pct("1Y") + 25 * pct("sharpe") + 15 * pct("maxdd")).round(0)
    t.loc[t["3Y"].isna(), "Score"] = (t.loc[t["3Y"].isna(), "Score"] * 0.8).round(0)   # under 3 years: less proof
    t["Verdict"] = np.select([t["Score"] >= 75, t["Score"] >= 55, t["Score"] >= 35],
                             ["Top pick", "Good", "Average"], "Weak")
    return t.sort_values("Score", ascending=False)


def timing(s: pd.Series) -> tuple[str, str]:
    """A plain note on lump-sum timing (SIPs are fine at any time)."""
    if s is None or len(s) < 220:
        return "Not enough history", "Fine for a monthly SIP."
    ma = s.rolling(200).mean().iloc[-1]
    gap = float(s.iloc[-1] / ma - 1)
    dd = float(s.iloc[-1] / s.iloc[-250:].max() - 1)
    if dd <= -0.10 or gap < -0.03:
        return "Good time to add", f"NAV is {abs(dd):.0%} below its 1-year high - a lump sum now buys more units than usual."
    if gap > 0.12:
        return "Stretched", f"NAV is {gap:.0%} above its 200-day average - prefer a SIP or spread a lump sum over a few months."
    return "Normal", "Prices are near their usual range - a SIP or a lump sum are both reasonable."


# ---------------------------------------------------------------- SIP and XIRR
def xirr(flows: list[tuple[date, float]]) -> float | None:
    """Yearly return of dated cash flows (money in negative, money out positive)."""
    if len(flows) < 2:
        return None
    d0 = flows[0][0]
    t = np.array([(d - d0).days / 365.25 for d, _ in flows])
    v = np.array([a for _, a in flows], dtype=float)
    if not (v < 0).any() or not (v > 0).any():
        return None
    f = lambda r: float(np.sum(v / (1 + r) ** t))
    lo, hi = -0.99, 10.0
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def sip(s: pd.Series, monthly: float, years: int) -> dict | None:
    """What a monthly SIP of `monthly` would have become if started `years` ago (bought on the first NAV each month)."""
    if s is None or len(s) < 40 or monthly <= 0:
        return None
    start = s.index[-1] - pd.DateOffset(years=years)
    if s.index[0] > start + pd.Timedelta(days=31):
        return None
    w = s[s.index >= start]
    buys = w.groupby([w.index.year, w.index.month]).head(1)
    units = float((monthly / buys).sum())
    value = units * float(s.iloc[-1])
    invested = monthly * len(buys)
    flows = [(d.date(), -monthly) for d in buys.index] + [(s.index[-1].date(), value)]
    return {"months": len(buys), "invested": invested, "value": value, "gain": value - invested, "xirr": xirr(flows)}


# ---------------------------------------------------------------- tax on redemption (India, from 23 Jul 2024)
def tax_note(group: str, bought: date, gain: float, today: date | None = None) -> str:
    today = today or date.today()
    held = (today - bought).days
    if group in EQUITY_TAX:
        if held < 365:
            return f"Short-term (under 1 year): 20% of the gain ≈ ₹{max(gain, 0) * 0.2:,.0f}"
        return "Long-term (over 1 year): 12.5% on gains above ₹1.25 lakh a year (all your equity gains together)"
    if group == "Debt" and bought >= date(2023, 4, 1):
        return "Debt fund bought after 1 Apr 2023: gain taxed at your income-tax slab, however long you hold"
    if held < 730:
        return "Under 2 years: gain taxed at your income-tax slab"
    return "Over 2 years: 12.5% of the gain"


# ---------------------------------------------------------------- demo data (offline)
def make_demo(seed: int = 5):
    rng = np.random.default_rng(seed)
    cats = ["Equity - Flexi Cap Fund", "Equity - Large Cap Fund", "Equity - Mid Cap Fund", "Equity - Small Cap Fund",
            "Index Funds - Equity Funds", "Hybrid - Aggressive Hybrid Fund", "Debt - Liquid Fund"]
    houses = ["Alpha", "Beacon", "Crest", "Delta", "Everest", "Falcon"]
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=1500)
    rows, hist = [], {}
    code = 900000
    for c in cats:
        mu, sd = {"Debt - Liquid Fund": (0.065, 0.003), "Equity - Small Cap Fund": (0.16, 0.22),
                  "Equity - Mid Cap Fund": (0.15, 0.19)}.get(c, (0.12, 0.15))
        for h in houses:
            code += 1
            r = rng.normal(mu / 252 + rng.normal(0, 0.00008), sd / np.sqrt(252), len(idx))
            s = pd.Series(10 * np.exp(np.cumsum(r)), index=idx)
            hist[code] = s
            rows.append({"code": code, "name": f"{h} {c.split(' - ')[1]} - Direct Plan - Growth", "plan": "Direct Plan",
                         "option": "Growth Option", "nav": float(s.iloc[-1]), "date": idx[-1], "category": c,
                         "group": group_of(c), "house": f"{h} Mutual Fund", "direct": True, "growth": True})
    return pd.DataFrame(rows), hist

"""Candlewick look: a dark "trading terminal" skin. Display only - nothing here touches signals, prices or risk."""
import html
from datetime import datetime

import streamlit as st

APP_NAME = "Candlewick"
FOOTER = "The app was created by Sumil D'Cruz"

FONTS = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
         "&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap")

LOGO = """<svg viewBox="0 0 40 40" width="40" height="40" aria-hidden="true">
<defs><linearGradient id="sdg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#a78bfa"/></linearGradient></defs>
<rect x="1" y="1" width="38" height="38" rx="11" fill="rgba(34,211,238,.07)" stroke="url(#sdg)" stroke-width="1.5"/>
<line x1="12" y1="10" x2="12" y2="29" stroke="#2dd4a0" stroke-width="1.5"/><rect x="9" y="14" width="6" height="10" rx="1.5" fill="#2dd4a0"/>
<line x1="20" y1="8" x2="20" y2="25" stroke="#f43f5e" stroke-width="1.5"/><rect x="17" y="11" width="6" height="9" rx="1.5" fill="#f43f5e"/>
<line x1="28" y1="13" x2="28" y2="32" stroke="url(#sdg)" stroke-width="1.5"/><rect x="25" y="16" width="6" height="12" rx="1.5" fill="url(#sdg)"/>
</svg>"""

CSS = """
<style>
@import url('%(fonts)s');
:root{--bg:#060912;--panel:rgba(14,20,34,.72);--panel2:rgba(20,28,46,.85);--line:rgba(120,150,210,.14);
  --line2:rgba(120,150,210,.26);--txt:#e6edf7;--dim:#8b98ae;--cy:#22d3ee;--vi:#a78bfa;--up:#2dd4a0;--dn:#f43f5e;
  --amb:#fbbf24;--glow:0 0 0 1px rgba(34,211,238,.25),0 10px 40px -12px rgba(34,211,238,.35)}
html,body,[data-testid="stApp"]{background:var(--bg)}
[data-testid="stApp"]{background:
  radial-gradient(1100px 520px at 8%% -10%%,rgba(34,211,238,.13),transparent 60%%),
  radial-gradient(900px 480px at 100%% 0%%,rgba(167,139,250,.12),transparent 60%%),
  radial-gradient(800px 600px at 50%% 120%%,rgba(45,212,160,.06),transparent 60%%),var(--bg)}
[data-testid="stApp"]::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(120,150,210,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(120,150,210,.05) 1px,transparent 1px);
  background-size:44px 44px;-webkit-mask-image:radial-gradient(ellipse at 50%% 0%%,#000 0%%,transparent 70%%);
  mask-image:radial-gradient(ellipse at 50%% 0%%,#000 0%%,transparent 70%%)}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.2rem!important}
h1,h2,h3,h4,h5{font-family:"Space Grotesk","Inter",sans-serif!important;letter-spacing:-.01em}
.mono,[data-testid="stMetricValue"],.c-big,.ladder b,.tk-px{font-family:"JetBrains Mono",ui-monospace,monospace!important}

/* ---------- hero header ---------- */
.sd-hero{position:relative;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;
  padding:18px 22px;margin:0 0 14px;border-radius:18px;border:1px solid var(--line);
  background:linear-gradient(135deg,rgba(34,211,238,.08),rgba(167,139,250,.06) 55%%,rgba(14,20,34,.6));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.04),0 20px 60px -30px rgba(34,211,238,.4);overflow:hidden}
.sd-hero::after{content:"";position:absolute;left:-30%%;top:0;height:1px;width:60%%;
  background:linear-gradient(90deg,transparent,var(--cy),transparent);animation:sdscan 6s linear infinite}
@keyframes sdscan{to{left:110%%}}
.sd-brand{display:flex;align-items:center;gap:14px}
.sd-word{font-family:"Space Grotesk",sans-serif;font-weight:700;font-size:clamp(19px,2.2vw,28px);line-height:1.12;letter-spacing:.01em;
  background:linear-gradient(90deg,#e6edf7,#22d3ee 45%%,#a78bfa 75%%,#e6edf7);background-size:250%% 100%%;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:sdshine 9s ease-in-out infinite}
@keyframes sdshine{50%%{background-position:100%% 0}}
.sd-tag{font-size:13px;color:var(--dim);margin-top:6px;letter-spacing:.01em}
.sd-right{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.sd-pill{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;font-size:12px;
  font-family:"JetBrains Mono",monospace;border:1px solid var(--line2);background:rgba(6,9,18,.55);color:var(--txt);white-space:nowrap}
.sd-pill.on{border-color:rgba(45,212,160,.45);color:#b7f5e2}
.sd-pill.off{color:var(--dim)}
.sd-led{width:8px;height:8px;border-radius:50%%;background:var(--dim)}
.sd-pill.on .sd-led{background:var(--up);box-shadow:0 0 0 0 rgba(45,212,160,.6);animation:sdpulse 1.8s infinite}
@keyframes sdpulse{70%%{box-shadow:0 0 0 8px rgba(45,212,160,0)}100%%{box-shadow:0 0 0 0 rgba(45,212,160,0)}}

/* ---------- ticker tape ---------- */
.sd-tape{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:12px;background:rgba(6,9,18,.6);
  margin:6px 0 18px;-webkit-mask-image:linear-gradient(90deg,transparent,#000 6%%,#000 94%%,transparent);
  mask-image:linear-gradient(90deg,transparent,#000 6%%,#000 94%%,transparent)}
.sd-track{display:flex;width:max-content;animation:sdtape 60s linear infinite}
.sd-tape:hover .sd-track{animation-play-state:paused}
@keyframes sdtape{to{transform:translateX(-50%%)}}
.tk{display:inline-flex;align-items:center;gap:8px;padding:9px 18px;border-right:1px solid var(--line);white-space:nowrap;font-size:13px}
.tk-s{font-weight:600;color:var(--txt);letter-spacing:.02em}.tk-px{color:var(--dim)}
.tk-u{color:var(--up)}.tk-d{color:var(--dn)}
@media (prefers-reduced-motion:reduce){.sd-track,.sd-hero::after,.sd-word,.sd-pill.on .sd-led{animation:none}}

/* ---------- market switcher + tabs ---------- */
[data-testid="stButtonGroup"] button{border-radius:10px!important;border:1px solid var(--line)!important;
  background:rgba(14,20,34,.6)!important;color:var(--dim)!important;font-weight:500}
[data-testid="stButtonGroup"] button:hover{color:var(--txt)!important;border-color:var(--line2)!important}
[data-testid="stButtonGroup"] button[kind*="Active"],[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"]{color:#05121a!important;border-color:transparent!important;
  background:linear-gradient(135deg,#22d3ee,#a78bfa)!important;box-shadow:var(--glow)}
[data-testid="stButtonGroup"] button[kind*="Active"] p,[data-testid="stButtonGroup"] button[aria-checked="true"] p{color:#05121a!important;font-weight:600}
[data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line)}
[data-baseweb="tab"]{padding:10px 14px!important;border-radius:10px 10px 0 0;color:var(--dim)}
[data-baseweb="tab"][aria-selected="true"]{color:var(--txt);background:linear-gradient(180deg,rgba(34,211,238,.10),transparent)}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--cy),var(--vi))!important;height:2px!important;
  box-shadow:0 0 12px rgba(34,211,238,.8)}

/* ---------- panels, metrics ---------- */
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stLayoutWrapper"] > div[class*="border"]{border-color:var(--line)!important}
div[data-testid="stVerticalBlock"]:has(> div > .c-top),
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--panel);backdrop-filter:blur(10px);
  transition:border-color .2s,box-shadow .2s,transform .2s}
[data-testid="stVerticalBlockBorderWrapper"]:hover{border-color:var(--line2)!important;box-shadow:0 18px 50px -28px rgba(34,211,238,.45)}
[data-testid="stMetric"]{position:relative;padding:14px 16px 12px;border:1px solid var(--line);border-radius:14px;
  background:linear-gradient(180deg,rgba(20,28,46,.85),rgba(10,15,26,.8));overflow:hidden}
[data-testid="stMetric"]::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;
  background:linear-gradient(90deg,var(--cy),var(--vi));opacity:.75}
[data-testid="stMetricLabel"] p{font-size:11px!important;text-transform:uppercase;letter-spacing:.08em;color:var(--dim)!important;
  white-space:normal!important;overflow:visible!important;text-overflow:clip!important;line-height:1.35}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *{overflow:visible!important;text-overflow:clip!important;max-width:none!important}
[data-testid="stMetric"]{min-height:106px;padding:13px 12px 11px!important}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) > [data-testid="stColumn"]{min-width:min(118px,100%%)!important}
@media (max-width:1180px) and (min-width:641px){
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) > [data-testid="stColumn"]{min-width:calc(33.3%% - 1rem)!important}}
[data-testid="stMetricValue"]{font-size:clamp(1rem,1.3vw,1.5rem)!important;font-weight:600!important;color:var(--txt)}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] *{overflow:visible!important;text-overflow:clip!important;white-space:nowrap}
[data-testid="stExpander"] details{border:1px solid var(--line)!important;border-radius:12px!important;background:rgba(14,20,34,.55)}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--line);backdrop-filter:blur(6px)}
[data-testid="stPlotlyChart"]{border:1px solid var(--line);border-radius:14px;padding:6px;background:rgba(6,9,18,.45)}

/* ---------- buttons ---------- */
[data-testid="stBaseButton-primary"],[data-testid="stBaseLinkButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{
  background:linear-gradient(135deg,#22d3ee,#818cf8 60%%,#a78bfa)!important;border:0!important;color:#05121a!important;
  box-shadow:0 8px 24px -10px rgba(34,211,238,.7)!important}
[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseLinkButton-primary"]:hover{filter:brightness(1.08);
  box-shadow:0 10px 30px -8px rgba(34,211,238,.85)!important}
[data-testid="stBaseButton-primary"] p,[data-testid="stBaseLinkButton-primary"] p,[data-testid="stBaseButton-primaryFormSubmit"] p{color:#05121a!important;font-weight:600}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"],[data-testid="stBaseLinkButton-secondary"]{
  background:rgba(14,20,34,.7)!important;border:1px solid var(--line2)!important}
[data-testid="stBaseButton-secondary"]:hover,[data-testid="stBaseLinkButton-secondary"]:hover{border-color:var(--cy)!important;color:var(--txt)!important}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#070b16,#05070e)!important;border-right:1px solid var(--line)}
[data-testid="stSidebar"]::after{content:"";position:absolute;top:0;right:0;width:1px;height:100%%;
  background:linear-gradient(180deg,transparent,rgba(34,211,238,.6),transparent)}

/* ---------- signal tags + cards (same classes the app already uses) ---------- */
.sig{border:1px solid transparent;letter-spacing:.02em}
.SB{background:rgba(45,212,160,.16);color:#5eead4;border-color:rgba(45,212,160,.45);box-shadow:0 0 14px -4px rgba(45,212,160,.7)}
.B{background:rgba(45,212,160,.08);color:#5eead4;border-color:rgba(45,212,160,.25)}
.H{background:rgba(139,152,174,.08);color:#a3adc2;border-color:rgba(139,152,174,.2)}
.S{background:rgba(244,63,94,.12);color:#fb7185;border-color:rgba(244,63,94,.4);box-shadow:0 0 14px -6px rgba(244,63,94,.7)}
.c-sym{font-family:"Space Grotesk",sans-serif;font-weight:600;font-size:16px}
.c-big{font-weight:600;background:linear-gradient(90deg,#e6edf7,#22d3ee);-webkit-background-clip:text;background-clip:text;color:transparent}
.c-since.new .dot,.dot.amb{background:var(--cy);box-shadow:0 0 8px var(--cy)}
.dot.pos{background:var(--up)}.dot.neg{background:var(--dn)}
.ladder div{border-left-color:var(--line2)}
.ladder .st{border-left-color:var(--dn)}.ladder .st b{color:#fb7185}
.ladder .tg{border-left-color:var(--up)}.ladder .tg b{color:#5eead4}
.c-warn{color:var(--amb)}

/* ---------- landing page ---------- */
.lp{position:relative;padding:28px 4px 8px}
.lp-kicker{display:inline-flex;gap:8px;align-items:center;font:500 12px "JetBrains Mono",monospace;color:#b7f5e2;
  padding:6px 12px;border-radius:999px;border:1px solid rgba(45,212,160,.35);background:rgba(45,212,160,.07)}
.lp h1{font-size:clamp(34px,5vw,58px)!important;line-height:1.04!important;font-weight:700!important;margin:18px 0 14px!important;
  padding:0!important}
.lp h1 span{background:linear-gradient(90deg,#22d3ee,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent}
.lp-sub{font-size:17px;color:#b4c0d4;max-width:640px;line-height:1.6}
.lp-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:26px 0 8px;max-width:720px}
.lp-stat{border:1px solid var(--line);border-radius:14px;padding:14px;background:var(--panel)}
.lp-stat b{display:block;font:600 24px "JetBrains Mono",monospace;color:var(--txt)}
.lp-stat span{font-size:12px;color:var(--dim)}
.lp-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:26px 0 10px}
.lp-f{border:1px solid var(--line);border-radius:16px;padding:18px;background:var(--panel);transition:border-color .2s,transform .2s}
.lp-f:hover{border-color:var(--line2);transform:translateY(-2px)}
.lp-f i{display:inline-block;font-style:normal;font:600 11px "JetBrains Mono",monospace;color:var(--cy);letter-spacing:.1em}
.lp-f b{display:block;font:600 16px "Space Grotesk",sans-serif;margin:8px 0 6px;color:var(--txt)}
.lp-f p{font-size:13.5px;color:var(--dim);line-height:1.55;margin:0}
.st-key-lp_wrap [data-testid="stColumn"]{min-width:min(340px,100%%)!important}
.lp-login{border:1px solid var(--line2);border-radius:18px;padding:6px 4px;background:var(--panel2);box-shadow:var(--glow)}
@media (max-width:900px){.lp-grid{grid-template-columns:1fr 1fr}.lp-stats{grid-template-columns:1fr 1fr}}
@media (max-width:560px){.lp-grid{grid-template-columns:1fr}.sd-word{font-size:19px}.sd-hero{padding:14px}}
.sd-foot{margin:48px 0 8px;padding:18px 0 6px;border-top:1px solid var(--line);text-align:center;font-size:13px;
  color:var(--dim);letter-spacing:.02em}
</style>
""" % {"fonts": FONTS}


def apply():
    """Load the skin. Call once, right after st.set_page_config."""
    st.markdown(CSS, unsafe_allow_html=True)


def hero(subtitle: str, live: bool | None, status: str, when: datetime | None = None):
    """Brand bar: logo, name, one-line description, market status light and the time."""
    pill = "on" if live else "off"
    clock = f"<span class='sd-pill'>{when:%a %d %b · %I:%M %p} IST</span>" if when else ""
    st.markdown(
        f"<div class='sd-hero'><div class='sd-brand'>{LOGO}<div><div class='sd-word'>{html.escape(APP_NAME)}</div>"
        f"<div class='sd-tag'>{html.escape(subtitle)}</div></div></div>"
        f"<div class='sd-right'><span class='sd-pill {pill}'><span class='sd-led'></span>{html.escape(status)}</span>"
        f"{clock}</div></div>", unsafe_allow_html=True)


def ticker(items: list[tuple[str, str, float | None]]):
    """Scrolling tape: (label, price text, % change or None). Shown twice so the loop is seamless."""
    if not items:
        return
    cells = []
    for lab, px, ch in items:
        chg = "" if ch is None else f"<span class='{'tk-u' if ch >= 0 else 'tk-d'}'>{'▲' if ch >= 0 else '▼'} {abs(ch):.2f}%</span>"
        cells.append(f"<span class='tk'><span class='tk-s'>{html.escape(lab)}</span><span class='tk-px'>{html.escape(px)}</span>{chg}</span>")
    row = "".join(cells)
    st.markdown(f"<div class='sd-tape' aria-label='Market ticker'><div class='sd-track'>{row}{row}</div></div>",
                unsafe_allow_html=True)


FEATURES = [
    ("01 · SIGNALS", "Every stock scored daily", "Trend, momentum, news mood and, for stocks, fundamentals combine into one 0-100 "
     "score with a clear Buy, Hold or Exit - and how long the signal has lasted."),
    ("02 · RISK", "Position size done for you", "Set your capital and risk per trade. Each idea comes with an entry zone, "
     "stop-loss, two targets and the exact quantity to buy."),
    ("03 · SIMULATION", "10,000 practice runs", "Before you buy, see how the trade played out across 10,000 replays of "
     "the stock's own past moves: how often it hit the target or the stop."),
    ("04 · OPTIONS", "Nifty & Sensex options", "Buy-call and buy-put plans with Greeks, an entry rule backtested on 10 years "
     "of Nifty data, and live prices when you connect Angel One."),
    ("05 · FUNDS", "Mutual fund ranking", "Open-ended funds ranked on 1, 3 and 5-year returns, risk and worst falls, "
     "with a SIP calculator and XIRR on the funds you add."),
    ("06 · ALERTS", "Telegram alerts", "Link Telegram to get a message when a holding hits its stop-loss or target, "
     "or a stock turns bullish."),
]


def landing_top():
    """Headline, numbers and feature grid shown above the login boxes."""
    stats = "".join(f"<div class='lp-stat'><b>{v}</b><span>{k}</span></div>" for v, k in
                    [("7", "markets & sections"), ("200", "Nifty 200 stocks scored"),
                     ("10,000", "practice runs per trade"), ("10 yrs", "of Nifty data in the options test")])
    feats = "".join(f"<div class='lp-f'><i>{a}</i><b>{b}</b><p>{c}</p></div>" for a, b, c in FEATURES)
    st.markdown(
        f"<div class='lp'><span class='lp-kicker'><span class='sd-led' style='background:#2dd4a0'></span>"
        f"Indian stocks · US stocks · ETFs · crypto · options · mutual funds</span>"
        f"<h1>Trade with a plan,<br><span>not a hunch.</span></h1>"
        f"<div class='lp-sub'>{APP_NAME} scores the market every day, sizes each trade to your risk, and shows you the "
        f"odds before you put money in.</div><div class='lp-stats'>{stats}</div></div>", unsafe_allow_html=True)
    return feats


def landing_features(feats: str):
    st.markdown(f"<div class='lp-grid'>{feats}</div>", unsafe_allow_html=True)


def footer():
    """Credit line at the very bottom of every page (logged in or out)."""
    st.markdown(f"<div class='sd-foot'>{html.escape(FOOTER)}</div>", unsafe_allow_html=True)

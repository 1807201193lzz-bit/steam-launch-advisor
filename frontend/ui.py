"""Display components shared by the pages: styling, hero, KPI cards, the prediction view, the plan, the timeline.

Visual language: an aurora photo behind a frosted-glass sheet, light glass cards, a serif display face
(Instrument Serif) over a clean sans (Instrument Sans) and a muted steel-teal accent. Components built from HTML escape every value that comes from the backend or the LLM
(`esc`), so text in a plan can never inject markup into the page.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

import api

# Diverging pair of the chart palette (validated for colour-vision deficiency): blue raises, red lowers.
RAISES, LOWERS = "Raises the chance", "Lowers the chance"
BLUE, RED = "#3d84c6", "#d9585c"
CYAN, TEAL, GREEN, AMBER, ROSE = "#4d63a3", "#2f8f86", "#1f9a6b", "#c58610", "#d14d4d"
# outlook band (the API's risk_level; "high" = high chance of success) -> (label, colour, explanation).
# Same boundaries and words as the backend (app/ml/predictor.py OUTLOOK_LABELS).
BANDS = {"high": ("Above threshold", GREEN, "At or above the model's success threshold"),
         "moderate": ("Above average", AMBER, "At or above the 2023 average, below the success threshold"),
         "low": ("Below average", ROSE, "Below the 2023 average success rate")}
KIND_LABELS = {"rule": "Steam rule", "recommendation": "Recommended", "estimate": "Estimated date",
               "target": "Your target"}


def outlook_label(risk_level: str) -> str:
    return BANDS.get(risk_level, (risk_level,))[0]

# 24x24 line icons
ICONS = {
    "chart": '<path d="M3 3v18h18"/><path d="M7 14l4-4 3 3 6-7"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    "flag": '<path d="M5 21V4"/><path d="M5 4h11l-2 4 2 4H5"/>',
    "book": '<path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2z"/><path d="M4 19V5"/>',
    "spark": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/>',
    "db": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>',
    "bot": '<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 4v4"/><circle cx="9" cy="14" r="1"/><circle cx="15" cy="14" r="1"/>',
    "trend": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
}


def icon(name: str, size: int = 18, colour: str = CYAN) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{colour}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


# Page backgrounds; choose with the UI_BACKGROUND environment variable ("sunset" is the default).
BACKGROUNDS = {
    # dawn sky drawn in CSS: blue zenith, teal middle, a warm glow on the horizon, plus a fine dot grid
    "dawn": """
.stApp {--sla-shadow: rgba(40,80,110,.28); --sla-panel: rgba(250,252,253,.6); isolation: isolate;
  background:
    radial-gradient(ellipse 60% 38% at 50% 104%, rgba(255,200,150,.85), rgba(255,214,176,.35) 45%, transparent 75%),
    radial-gradient(ellipse 45% 35% at 12% 18%, rgba(255,255,255,.55), transparent 70%),
    radial-gradient(ellipse 40% 30% at 88% 30%, rgba(170,225,220,.55), transparent 70%),
    linear-gradient(180deg, #8fbfe3 0%, #a9d3e8 26%, #c6e6e3 52%, #e7ece2 74%, #f6dcc8 92%, #f4d2bb 100%) fixed;}
.stApp::before {content: ""; position: fixed; inset: 0; pointer-events: none; z-index: -1;
  background-image: radial-gradient(rgba(255,255,255,.75) 1px, transparent 1.4px); background-size: 18px 18px;
  -webkit-mask-image: radial-gradient(ellipse 75% 65% at 70% 30%, #000 10%, transparent 75%);
  mask-image: radial-gradient(ellipse 75% 65% at 70% 30%, #000 10%, transparent 75%);}
""",
    # sunset over calm water, static/sunset.jpg
    "sunset": """
.stApp {--sla-shadow: rgba(70,40,90,.35); --sla-panel: rgba(250,251,253,.62);
  background: #8a6fa0 url("app/static/sunset.jpg") center / cover no-repeat fixed;}
""",
    # the night-sky aurora photo in static/aurora.jpg
    "aurora": """
.stApp {background: #0f3b47 url("app/static/aurora.jpg") center / cover no-repeat fixed;}
""",
}
BACKGROUND = os.getenv("UI_BACKGROUND", "sunset")

CSS = """
<style>
/* ---------- canvas: aurora photo behind everything, content on frosted glass ---------- */
/*BACKGROUND*/
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMain"] {background: transparent;}
.block-container {max-width: min(1180px, calc(100% - 44px)); margin: 22px auto 30px; padding: 2.6rem 3rem 3rem;
  background: var(--sla-panel, rgba(248,251,252,.78)); border: 1px solid rgba(255,255,255,.75); border-radius: 30px;
  backdrop-filter: blur(26px) saturate(1.15); -webkit-backdrop-filter: blur(26px) saturate(1.15);
  box-shadow: 0 30px 80px -30px var(--sla-shadow, rgba(4,30,40,.55));}
[data-testid="stSidebar"] {background: rgba(240,247,249,.62) !important; border-right: 1px solid rgba(255,255,255,.6);
  backdrop-filter: blur(24px) saturate(1.1); -webkit-backdrop-filter: blur(24px) saturate(1.1);}
[data-testid="stSidebar"] > div {background: transparent;}
h1, h2, h3, h4 {font-weight: 400 !important; letter-spacing: -0.01em;}
a {text-decoration: none;}
@keyframes sla-pulse {0% {box-shadow: 0 0 0 0 rgba(31,154,107,.5);} 70% {box-shadow: 0 0 0 7px rgba(31,154,107,0);}
  100% {box-shadow: 0 0 0 0 rgba(31,154,107,0);}}
@keyframes sla-rise {from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: none;}}
.serif {font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;}

/* ---------- glass cards ---------- */
.sla-glass {background: rgba(255,255,255,.62); border: 1px solid rgba(255,255,255,.95); border-radius: 20px;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 1px 0 rgba(255,255,255,.9) inset, 0 12px 30px -18px rgba(20,60,80,.35);}

/* ---------- hero ---------- */
.sla-hero {text-align: center; padding: 26px 0 30px; animation: sla-rise .5s ease-out;}
.sla-orb {width: 74px; height: 74px; margin: 0 auto 18px; border-radius: 50%;
  background: radial-gradient(circle at 32% 28%, #ffffff 0%, #ffe6dc 20%, #f3a7b8 52%, #6d7cc0 100%);
  box-shadow: 0 14px 30px -8px rgba(63,85,145,.55), inset 0 -6px 14px rgba(255,255,255,.45);}
.sla-badge {display: inline-flex; align-items: center; gap: 7px; font-size: .8rem; font-weight: 500; color: #4d63a3;
  padding: 5px 13px 5px 10px; border-radius: 10px; background: rgba(77,99,163,.09); border: 1px solid rgba(77,99,163,.14);}
.sla-h1 {font-family: 'Instrument Serif', Georgia, serif; font-size: 4.4rem; font-weight: 400; line-height: 1.0;
  letter-spacing: -0.015em; color: #10202a; margin: 16px auto 16px; max-width: 860px;}
.sla-h1 em, .sla-h2 em {font-style: italic; color: #3f5591;}
.sla-lead {color: #4b5f6b; font-size: 1.05rem; line-height: 1.6; max-width: 620px; margin: 0 auto;}

/* page header (other pages) */
.sla-head {padding: 4px 0 22px; animation: sla-rise .4s ease-out;}
.sla-h2 {font-family: 'Instrument Serif', Georgia, serif; font-size: 3.2rem; font-weight: 400; line-height: 1.02;
  letter-spacing: -0.01em; color: #10202a; margin: 14px 0 10px;}
.sla-sub {color: #51646f; font-size: .98rem; max-width: 720px; line-height: 1.6;}

/* ---------- KPI cards ---------- */
.sla-kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 6px 0 8px;}
.sla-kpi {padding: 16px 18px;}
.sla-kpi-ico {width: 30px; height: 30px; border-radius: 9px; display: flex; align-items: center; justify-content: center;
  background: rgba(77,99,163,.09); margin-bottom: 12px;}
.sla-kpi-l {font-size: .8rem; color: #5d707b;}
.sla-kpi-v {font-family: 'Instrument Serif', Georgia, serif; font-size: 2.3rem; color: #10202a; line-height: 1.05;
  margin: 4px 0 4px;}
.sla-kpi-v.small {font-size: 1.45rem; line-height: 1.2; padding: 6px 0 4px;}
.sla-kpi-d {font-size: .78rem; color: #6b7d88;}
.sla-up {color: #1f9a6b; font-weight: 600;} .sla-down {color: #d14d4d; font-weight: 600;}

/* ---------- steps ---------- */
.sla-label {font-size: .7rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: #6b7d88;
  margin: 28px 0 10px;}
.sla-steps {display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px;}
.sla-step {padding: 14px 15px;}
.sla-step-n {font-family: 'Instrument Serif', Georgia, serif; font-style: italic; font-size: 1.3rem; color: #4d63a3;}
.sla-step-t {font-weight: 600; font-size: .95rem; color: #14232d; margin: 2px 0 4px;}
.sla-step-d {font-size: .8rem; color: #5d707b; line-height: 1.45;}

/* ---------- sidebar ---------- */
.sla-brand {display: flex; gap: 11px; align-items: center; margin: 2px 0 14px;}
.sla-logo {width: 38px; height: 38px; border-radius: 50%; flex: none;
  background: radial-gradient(circle at 32% 28%, #ffffff 0%, #ffe6dc 20%, #f3a7b8 52%, #6d7cc0 100%);
  box-shadow: 0 6px 14px -4px rgba(63,85,145,.6);}
.sla-brand-name {font-family: 'Instrument Serif', Georgia, serif; font-size: 1.45rem; color: #10202a; line-height: 1;}
.sla-brand-tag {font-size: .75rem; color: #5d707b; margin-top: 3px;}
.sla-status {display: inline-flex; align-items: center; gap: 8px; font-size: .76rem; color: #3d5361;
  background: rgba(255,255,255,.7); border: 1px solid rgba(255,255,255,.95); border-radius: 999px; padding: 5px 12px;}
.sla-dot {width: 7px; height: 7px; border-radius: 50%;}
.sla-dot.live {animation: sla-pulse 2s infinite;}
.sla-facts {margin-top: 18px; display: grid; gap: 8px;}
.sla-fact {display: flex; gap: 10px; align-items: center; font-size: .78rem; color: #51646f;}
.sla-fact b {color: #14232d; font-weight: 600;}
[data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {font-size: .7rem; letter-spacing: .16em;
  text-transform: uppercase; color: #6b7d88;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background: rgba(255,255,255,.78);
  box-shadow: 0 4px 14px -8px rgba(20,60,80,.4);}

/* ---------- buttons ---------- */
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(180deg, #5d73b3, #475d9c); color: #fff; border: 1px solid #41568f; font-weight: 600;
  box-shadow: 0 1px 0 rgba(255,255,255,.25) inset, 0 8px 18px -8px rgba(63,85,145,.7);}
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  filter: brightness(1.07); color: #fff; border-color: #41568f;}
button[data-testid="stBaseButton-secondary"] {background: rgba(255,255,255,.75); border: 1px solid #d5e1e7;}

/* example prompts as glass cards */
.st-key-examples [data-testid="stColumn"] > div, .st-key-examples .stButton, .st-key-examples .stButton > div,
.st-key-examples [data-testid="stElementContainer"], .st-key-examples button {height: 100%;}
.st-key-examples button {text-align: left; justify-content: flex-start; align-items: flex-start; min-height: 150px;
  padding: 16px 18px; border-radius: 20px !important; white-space: normal; background: rgba(255,255,255,.62);
  border: 1px solid rgba(255,255,255,.95); box-shadow: 0 12px 30px -18px rgba(20,60,80,.35);
  transition: transform .2s, box-shadow .2s;}
.st-key-examples button:hover {transform: translateY(-2px); border-color: rgba(77,99,163,.35);
  box-shadow: 0 18px 34px -16px rgba(20,60,80,.45);}
.st-key-examples button * {white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; max-height: none !important;}
.st-key-examples button p {display: block !important; font-size: .86rem; line-height: 1.5; color: #51646f;
  margin: 0 0 6px; text-align: left;}
.st-key-examples button p strong {font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; font-size: 1.35rem;
  color: #10202a;}
.st-key-examples button p:last-child {color: #3f5591; font-size: .8rem; font-weight: 600; margin-top: 8px;}

/* confirmation bar */
.st-key-confirm {background: rgba(255,255,255,.72); border: 1px solid rgba(255,255,255,.95); border-radius: 20px;
  padding: 18px 20px; box-shadow: 0 16px 36px -18px rgba(20,60,80,.5);}

/* ---------- chat ---------- */
[data-testid="stChatMessage"] {background: transparent; padding: 8px 0; gap: 14px;}
[class*="st-key-umsg"] {width: fit-content; max-width: 100%; background: rgba(77,99,163,.10);
  border: 1px solid rgba(77,99,163,.16); border-radius: 20px 20px 20px 6px; padding: 12px 16px;}
[data-testid="stChatMessageAvatarCustom"] {border-radius: 50%; background: rgba(255,255,255,.8);
  border: 1px solid #d5e1e7;}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {background: transparent;}
[data-testid="stChatInput"] {border-radius: 18px; background: rgba(255,255,255,.88); border: 1px solid #fff;
  backdrop-filter: blur(16px); box-shadow: 0 16px 40px -14px rgba(4,30,40,.55);}

/* ---------- containers / expanders / tabs ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]),
div[data-testid="stForm"] {border-radius: 20px; background: rgba(255,255,255,.55); border-color: rgba(255,255,255,.95);}
[data-testid="stExpander"] details {border-radius: 14px; background: rgba(255,255,255,.55);
  border-color: rgba(255,255,255,.95);}
[data-baseweb="select"] > div, [data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
[data-testid="stDateInputField"] {background: rgba(255,255,255,.85) !important;}

/* ---------- prediction ---------- */
.sla-pred {display: grid; grid-template-columns: 250px 1fr; gap: 12px;}
.sla-gauge {padding: 16px; display: flex; flex-direction: column; align-items: center; justify-content: center;}
.sla-pill {display: inline-flex; align-items: center; gap: 6px; font-size: .74rem; font-weight: 600;
  letter-spacing: .04em; padding: 4px 11px; border-radius: 999px; text-transform: uppercase;}
.sla-pred-kpis {display: grid; grid-template-columns: 1fr 1fr; gap: 12px;}
.sla-note {font-size: .76rem; color: #6b7d88; margin-top: 10px;}

/* ---------- plan ---------- */
.sla-plan-head {font-family: 'Instrument Serif', Georgia, serif; font-size: 2.2rem; color: #10202a; line-height: 1.1;
  margin: 30px 0 8px;}
.sla-action {display: flex; gap: 16px; padding: 16px 18px; margin: 10px 0;}
.sla-action-n {flex: none; width: 34px; height: 34px; border-radius: 50%; background: rgba(77,99,163,.10);
  color: #3f5591; font-family: 'Instrument Serif', Georgia, serif; font-style: italic; font-size: 1.25rem;
  display: flex; align-items: center; justify-content: center;}
.sla-action-t {font-weight: 600; color: #14232d; margin-bottom: 5px;}
.sla-action-d {color: #34474f; font-size: .93rem; line-height: 1.55;}
.sla-why {margin-top: 9px; font-size: .83rem; color: #5d707b; display: flex; gap: 8px;}
.sla-why b {color: #3f5591; font-weight: 600;}
.sla-cite {display: inline-block; font-size: .7rem; font-weight: 600; color: #3f5591; background: rgba(77,99,163,.10);
  border-radius: 6px; padding: 0 6px; margin-left: 5px; vertical-align: 2px;}

/* timeline */
.sla-tl {position: relative; margin: 4px 0 4px 7px; padding-left: 24px; border-left: 1px solid rgba(77,99,163,.3);}
.sla-tl-item {position: relative; padding: 0 0 18px;}
.sla-tl-dot {position: absolute; left: -31px; top: 4px; width: 13px; height: 13px; border-radius: 50%;
  background: #fff; border: 2px solid #4d63a3;}
.sla-tl-dot.main {background: #4d63a3; box-shadow: 0 0 0 5px rgba(77,99,163,.16);}
.sla-tl-date {font-size: .76rem; font-weight: 600; color: #4d63a3; letter-spacing: .02em;}
.sla-tl-title {font-family: 'Instrument Serif', Georgia, serif; font-size: 1.3rem; color: #10202a; margin: 1px 0;
  line-height: 1.2;}
.sla-tl-kind {margin-left: 8px; font-size: .68rem; font-weight: 600; letter-spacing: .04em; color: #5d707b;
  background: rgba(255,255,255,.75); border: 1px solid #d5e1e7; border-radius: 999px; padding: 1px 8px;}
.sla-tl-dot.warn {background: #c58610; border-color: #c58610; box-shadow: 0 0 0 5px rgba(197,134,16,.18);}
.sla-tl-warn {font-size: .82rem; color: #8a5a00; background: rgba(245,181,68,.16); border: 1px solid rgba(197,134,16,.3);
  border-radius: 10px; padding: 6px 10px; margin: 4px 0 6px; line-height: 1.45;}
.sla-tl-detail {font-size: .83rem; color: #5d707b; line-height: 1.45;}

/* similar games */
.sla-games {display: grid; gap: 10px; grid-template-columns: minmax(0, 1fr);}
.sla-game {min-width: 0; padding: 12px 14px; display: flex; justify-content: space-between; gap: 10px; align-items: center;}
.sla-game-name {font-weight: 600; color: #14232d; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.sla-game-meta {font-size: .78rem; color: #6b7d88; margin-top: 2px;}
.sla-game-rev {text-align: right; flex: none; font-size: .78rem; color: #6b7d88;}
.sla-game-rev b {display: block; color: #1f9a6b; font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
  font-size: 1.4rem; line-height: 1.1;}
.sla-chip {display: inline-block; font-size: .78rem; color: #34474f; background: rgba(255,255,255,.7);
  border: 1px solid #d5e1e7; padding: 3px 10px; border-radius: 999px; margin: 2px 6px 2px 0;}
.sla-muted {color: #6b7d88;}
.sla-hero {padding: 5px 0 2px}
[data-testid="stVegaLiteChart"] {border-radius:14px;background:rgba(255,255,255,.78)}
[data-testid="stTabs"] [role="tab"] {font-weight:500}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {color:#263f7a;font-weight:650}
@media(max-width:640px){.block-container{max-width:calc(100% - 12px);padding:1.25rem .85rem}.sla-kpi-v{font-size:1.75rem}.sla-h2{font-size:2.25rem}}
.sla-h1 {font-size:clamp(2.65rem,5vw,4.05rem);margin:10px auto 12px}
.sla-orb {height:46px;width:46px;margin-bottom:10px}
.sla-glass {background:rgba(255,255,255,.78)}
.sla-sub,.sla-lead,.sla-note,.sla-kpi-d {color:#364959}
.st-key-launch_prompt [data-testid="stChatInput"] {padding:10px 12px;box-shadow:0 12px 30px #3a356520}
[data-testid="stSidebarNav"] a[aria-current="page"] {box-shadow:inset 3px 0 #4d63a3}
@media(max-width:900px){.sla-steps,.sla-pred{grid-template-columns:1fr}.sla-pred-kpis,.sla-kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.sla-kpi{overflow-wrap:anywhere}}
@media(prefers-reduced-motion:reduce){.sla-head,.sla-hero,.sla-dot{animation:none}}
</style>
"""


# ---------------------------------------------------------------- helpers
def esc(value: Any) -> str:
    """HTML-escape text from the backend or the LLM; '$' is escaped so Streamlit does not read it as LaTeX."""
    return html.escape(str(value)).replace("$", "&#36;")


def esc_md(value: Any) -> str:
    """Escape, then keep the LLM's **bold** as <b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(value))


def md(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; escape dollar signs in prices."""
    return text.replace("$", "\\$")


def raw(markup: str) -> None:
    """Render a block of our own HTML, joined into one line (Markdown would turn indented lines into code)."""
    st.markdown(re.sub(r"\n\s*", " ", markup), unsafe_allow_html=True)


def inject_css() -> None:
    st.html(CSS.replace("/*BACKGROUND*/", BACKGROUNDS.get(BACKGROUND, BACKGROUNDS["sunset"])))


def show_error(exc: Exception) -> None:
    st.error(str(exc), icon=":material/error:")


def section_label(text: str) -> None:
    raw(f'<div class="sla-label">{esc(text)}</div>')


def badge(text: str, glyph: str = "spark") -> str:
    return f'<span class="sla-badge">{icon(glyph, 15)}{esc(text)}</span>'


# ---------------------------------------------------------------- page chrome
def hero(badge_text: str, line1: str, line2: str, lead: str) -> None:
    raw(f"""<div class="sla-hero"><div class="sla-orb"></div>{badge(badge_text)}
        <div class="sla-h1">{esc(line1)}<br><em>{esc(line2)}</em></div>
        <div class="sla-lead">{esc(lead)}</div></div>""")


def page_header(kicker: str, title: str, subtitle: str, glyph: str = "spark") -> None:
    raw(f"""<div class="sla-head">{badge(kicker, glyph)}<div class="sla-h2">{esc(title)}</div>
        <div class="sla-sub">{esc(subtitle)}</div></div>""")


def kpi(glyph: str, label: str, value: str, detail: str = "", small: bool = False, colour: str = CYAN) -> str:
    return (f'<div class="sla-glass sla-kpi"><div class="sla-kpi-ico">{icon(glyph, 16, colour)}</div>'
            f'<div class="sla-kpi-l">{label}</div><div class="sla-kpi-v{" small" if small else ""}">{value}</div>'
            f'<div class="sla-kpi-d">{detail}</div></div>')


def kpi_row(cards: list[str]) -> None:
    raw(f'<div class="sla-kpis">{"".join(cards)}</div>')


@st.cache_data(ttl=30, show_spinner=False)
def backend_status() -> dict[str, Any] | None:
    try:
        status = api.health()
        try:
            status.update(api.services())
        except api.APIError:
            pass
        return status
    except api.APIError:
        return None


def sidebar_brand() -> None:
    status = backend_status()
    if status is None:
        dot, text, live = ROSE, "Backend offline", ""
    else:
        dot, text, live = GREEN, "API connected", " live"
    info = status or {}
    gemini = ("Key configured" if info.get("rag_configured") else "Key missing") if status else "Unknown"
    facts = [("db", "Storage · " + esc(info.get("storage", "Unknown"))),
             ("db", "Vector search · " + esc(info.get("vector_search", "Unknown"))),
             ("bot", "Gemini · " + gemini), ("chart", "Model · " + esc(info.get("model_version", "Unknown")))]
    rows = "".join(f'<div class="sla-fact">{icon(g, 15, "#6b7d88")}<span>{t}</span></div>' for g, t in facts)
    raw(f"""<div class="sla-brand"><div class="sla-logo"></div><div>
        <div class="sla-brand-name">Launch Advisor</div><div class="sla-brand-tag">Steam indie launch planning</div>
        </div></div><span class="sla-status"><span class="sla-dot{live}" style="background:{dot}"></span>{esc(text)}</span>
        <div class="sla-facts">{rows}</div>""")
    if info.get("storage") == "Temporary memory":
        st.warning("Storage is temporary. Keep the backend running until MongoDB reconnects.")
    elif info.get("vector_search") in {"Not ready", "Unavailable"}:
        st.warning("Documentation search is unavailable. Predictions still work.")


# ---------------------------------------------------------------- prediction
def gauge(probability: float, base_rate: float, colour: str) -> str:
    """Ring gauge of the success probability with a tick at the 2023 average."""
    r, c = 62, 2 * math.pi * 62
    arc = max(probability, 0.006) * c
    a = math.radians(base_rate * 360 - 90)
    x1, y1, x2, y2 = 80 + 52 * math.cos(a), 80 + 52 * math.sin(a), 80 + 72 * math.cos(a), 80 + 72 * math.sin(a)
    return (f'<svg width="160" height="160" viewBox="0 0 160 160" role="img" aria-label="Success probability '
            f'{probability:.1%}"><circle cx="80" cy="80" r="{r}" fill="none" stroke="#dfe9ee" stroke-width="12"/>'
            f'<circle cx="80" cy="80" r="{r}" fill="none" stroke="{colour}" stroke-width="12" stroke-linecap="round" '
            f'stroke-dasharray="{arc:.1f} {c:.1f}" transform="rotate(-90 80 80)"/>'
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#14232d" stroke-width="2"/>'
            f'<text x="80" y="90" text-anchor="middle" font-size="36" fill="#10202a" '
            f'font-family="Instrument Serif, Georgia, serif">{probability:.1%}</text>'
            f'<text x="80" y="111" text-anchor="middle" font-size="11" fill="#6b7d88">success chance</text></svg>')


def prediction_summary(pred: dict[str, Any]) -> None:
    label, colour, meaning = BANDS[pred["risk_level"]]
    p, base, thr = pred["success_probability"], pred["recent_base_rate"], pred["decision_threshold"]
    diff = (p - base) * 100
    trend = (f'<span class="sla-up">▲ {diff:+.1f} pts</span>' if diff >= 0
             else f'<span class="sla-down">▼ {diff:.1f} pts</span>')
    gap = (thr - p) * 100
    to_thr = ("<span class='sla-up'>reached</span>" if gap <= 0 else f"{gap:.1f} pts to go")
    warnings = "".join(f'<div class="sla-note">ⓘ {esc(w)}</div>' for w in pred.get("warnings", []))
    pill = (f'<span class="sla-pill" style="color:{colour};background:{colour}1a;border:1px solid {colour}55">'
            f'<span class="sla-dot" style="background:{colour}"></span>{label}</span>')
    cards = "".join([
        kpi("chart", "vs. 2023 average", f"{base:.1%} avg", f"{trend} for your game"),
        kpi("flag", "Success threshold", f"{thr:.2%}", to_thr),
        kpi("layers", "Market segment", esc(pred["segment"]["name"]), "K-means cluster of similar games", small=True),
        kpi("target", "Outlook", label, esc(meaning), small=True, colour=colour),
    ])
    raw(f"""<div class="sla-pred"><div class="sla-glass sla-gauge">{pill}
        <div style="margin-top:8px">{gauge(p, base, colour)}</div>
        <div class="sla-note" style="margin-top:2px">tick = 2023 average</div></div>
        <div class="sla-pred-kpis">{cards}</div></div>
        <div class="sla-note">Success = at least 100 reviews with 70% or more positive · probabilities calibrated on
        2023 releases · model v{esc(pred.get('model_version', ''))}</div>{warnings}""")


def factor_chart(pred: dict[str, Any]) -> None:
    """Top SHAP factors as a diverging horizontal bar chart around zero."""
    rows = [{**f, "direction": RAISES if f["impact"] > 0 else LOWERS, "value": str(f["value"])}
            for f in pred["top_positive_factors"] + pred["top_negative_factors"]]
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("impact", ascending=False)
    df["factor"] = df["label"] + " = " + df["value"]
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=5, height={"band": 0.58}).encode(
        x=alt.X("impact:Q", title="Effect on the prediction (SHAP, log-odds)",
                axis=alt.Axis(grid=True, gridOpacity=0.12, tickCount=5, domain=False)),
        y=alt.Y("factor:N", sort=df["factor"].tolist(), title=None,
                axis=alt.Axis(labelLimit=320, domain=False, ticks=False, labelPadding=8)),
        color=alt.Color("direction:N", title=None, scale=alt.Scale(domain=[RAISES, LOWERS], range=[BLUE, RED]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("label:N", title="Factor"), alt.Tooltip("value:N", title="Your value"),
                 alt.Tooltip("impact:Q", title="SHAP impact", format="+.3f"),
                 alt.Tooltip("direction:N", title="Direction")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeWidth=1, opacity=0.45).encode(x="x:Q")
    chart = (bars + zero).properties(height=32 * len(df) + 40).configure(background="transparent")
    st.altair_chart(chart, use_container_width=True)
    with st.expander("Table view", icon=":material/table:"):
        st.dataframe(df[["label", "value", "impact", "direction"]].rename(columns={
            "label": "Factor", "value": "Your value", "impact": "SHAP impact", "direction": "Direction"}),
            hide_index=True, use_container_width=True)
    st.caption("SHAP shows how much each property pushed this game's score up or down compared with an "
               "average game. It explains the model, not the market: correlation, not guaranteed cause.")


def prediction_view(pred: dict[str, Any]) -> None:
    prediction_summary(pred)
    section_label("What drives this estimate")
    factor_chart(pred)


# ---------------------------------------------------------------- agent output
def how_it_works() -> None:
    steps = [("Understand", "Reads your description and asks back if details are missing."),
             ("Predict", "Calls the model's /predict API for the chance and its factors."),
             ("Research", "Searches the Steamworks docs for each factor that lowers the chance."),
             ("Plan", "Drafts a cited launch plan and a dated timeline."),
             ("You approve", "Only then is it saved, with a PDF and a calendar file.")]
    cells = "".join(f'<div class="sla-glass sla-step"><div class="sla-step-n">0{i}</div>'
                    f'<div class="sla-step-t">{t}</div><div class="sla-step-d">{d}</div></div>'
                    for i, (t, d) in enumerate(steps, 1))
    raw(f'<div class="sla-steps">{cells}</div>')


def trace_view(trace: list[dict[str, Any]]) -> None:
    if not trace:
        return
    total = sum(s.get("ms", 0) for s in trace)
    with st.expander(f"Agent steps · {len(trace)} steps · {total / 1000:.1f} s", icon=":material/account_tree:"):
        for s in trace:
            tool = f"`{s['tool']}`" if s.get("tool") else "_reasoning_"
            status = ":red[✕]" if s.get("error") else ":green[✓]"
            st.markdown(f"{status} **{s['step']}** · {tool} · :gray[{s.get('ms', 0)} ms]")
            detail = {"input": s.get("input"), "output": s.get("output")}
            if s.get("error"):
                detail["error"] = s["error"]
            st.code(json.dumps(detail, ensure_ascii=False, indent=1, default=str)[:1500], language="json")


def plan_actions(plan: dict[str, Any], sources: dict[int, dict]) -> None:
    raw(f'<div class="sla-plan-head">{esc_md(plan["headline"])}</div>'
        f'<div class="sla-sub" style="margin-bottom:8px">{esc_md(plan["summary"])}</div>')
    cards = []
    for i, a in enumerate(plan["actions"], 1):
        cites = "".join(f'<a class="sla-cite" href="{esc(sources[n]["url"])}" target="_blank" '
                        f'title="{esc(sources[n]["title"])} › {esc(sources[n]["section"])}">{n}</a>'
                        for n in a["sources"] if n in sources)
        evidence = "".join(f'<div class="sla-action-d">[{n}] “{esc(q)}”</div>'
                           for n, q in zip(a["sources"], a.get("evidence", [])))
        if evidence:
            evidence = f"<details><summary>Steamworks evidence</summary>{evidence}</details>"
        cards.append(f'<div class="sla-glass sla-action"><div class="sla-action-n">{i}</div><div>'
                     f'<div class="sla-action-t">{esc_md(a["title"])}{cites}</div>'
                     f'<div class="sla-action-d">{esc_md(a["what_to_do"])}</div>'
                     f'<div class="sla-why"><b>Why</b><span>{esc_md(a["why"])}</span></div>{evidence}</div></div>')
    raw("".join(cards))


def timeline(milestones: list[dict[str, Any]]) -> None:
    items = []
    for m in milestones:
        main = " main" if "Release day" in m["title"] else ""
        link = (f' <a href="{esc(m["source"])}" target="_blank" style="font-size:.76rem">Steamworks ↗</a>'
                if m.get("source") else "")
        kind = (f'<span class="sla-tl-kind">{KIND_LABELS[m["kind"]]}</span>' if m.get("kind") in KIND_LABELS
                else "")
        warn = f'<div class="sla-tl-warn">⚠ {esc(m["warning"])}</div>' if m.get("warning") else ""
        dot = " warn" if m.get("warning") else main
        items.append(f'<div class="sla-tl-item"><div class="sla-tl-dot{dot}"></div>'
                     f'<div class="sla-tl-date">{esc(m["date"])}{kind}</div>'
                     f'<div class="sla-tl-title">{esc(m["title"])}</div>{warn}'
                     f'<div class="sla-tl-detail">{esc(m.get("detail", ""))}{link}</div></div>')
    raw(f'<div class="sla-tl">{"".join(items)}</div>')


def similar_games(games: list[dict[str, Any]]) -> None:
    cards = []
    for g in games:
        name = esc(g["name"])
        if g.get("steam_url"):
            name = f'<a href="{esc(g["steam_url"])}" target="_blank" style="color:inherit">{name} ↗</a>'
        langs = f'{g["languages"]} language{"s" if g["languages"] != 1 else ""}'
        cards.append(f'<div class="sla-glass sla-game"><div style="min-width:0">'
                     f'<div class="sla-game-name" title="{esc(g["name"])}">{name}</div>'
                     f'<div class="sla-game-meta">{g["release_year"]} · &#36;{g["price"]:.2f} · {langs}</div></div>'
                     f'<div class="sla-game-rev"><b>{g["positive_ratio"]:.1%}</b>{g["reviews"]:,} reviews</div></div>')
    raw(f'<div class="sla-games">{"".join(cards)}</div>')


def plan_view(result: dict[str, Any]) -> None:
    """Prediction, plan, timeline, similar games and sources of an agent result or a saved plan."""
    pred = result.get("prediction")
    for notice in result.get("notices") or []:
        st.warning(md(notice), icon=":material/warning:")
    sources = {s["number"]: s for s in result.get("sources") or []}
    plan = result.get("plan")
    tabs = ["Overview", "Key factors", "Strategy", "Timeline", "Similar games", f"Sources ({len(sources)})"]
    overview, factors, strategy, dates, games, evidence = st.tabs(tabs)
    with overview:
        if plan:
            st.subheader(md(plan["headline"]))
            st.write(md(plan["summary"]))
        if pred:
            prediction_summary(pred)
    with factors:
        if pred:
            factor_chart(pred)
    with strategy:
        if plan:
            plan_actions(plan, sources)
    with dates:
        timeline(result.get("milestones") or [])
    with games:
        st.caption("Successful releases only. These examples do not represent the entire market.")
        similar_games(result.get("similar_games") or [])
    with evidence:
        if not sources:
            st.info("No documents were available. Check Steamworks before acting.")
        for s in sources.values():
            st.markdown(f"**[{s['number']}]** [{s['title']} › {s['section']}]({s['url']})")


def plan_downloads(plan_id: str, key: str) -> None:
    c1, c2, _ = st.columns([1, 1, 2])
    try:
        c1.download_button("Calendar (.ics)", api.plan_file(plan_id, "calendar.ics"), icon=":material/event:",
                           file_name=f"launch_plan_{plan_id}.ics", mime="text/calendar", key=f"ics-{key}",
                           use_container_width=True)
        c2.download_button("PDF report", api.plan_file(plan_id, "report.pdf"), icon=":material/picture_as_pdf:",
                           file_name=f"launch_plan_{plan_id}.pdf", mime="application/pdf", key=f"pdf-{key}",
                           use_container_width=True, type="primary")
    except api.APIError as exc:
        show_error(exc)


def stat_tiles(tiles: list[tuple[str, str, str]]) -> None:
    """(icon, value, label) tiles."""
    kpi_row([kpi(g, esc(l), esc(v)) for g, v, l in tiles])


def comparison_chart(probabilities: dict[str, float], base: float, threshold: float) -> None:
    data = pd.DataFrame({"Proposal": list(probabilities), "Chance": list(probabilities.values())})
    refs = pd.DataFrame({"Reference": ["2023 average", "Decision threshold"],
                         "Chance": [base * 100, threshold * 100]})
    axis = alt.Axis(labelExpr="datum.value + '%'", tickCount=6, gridOpacity=.15)
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=6, height=22).encode(
        x=alt.X("Chance:Q", axis=axis, title=None, scale=alt.Scale(domain=[0, min(100, max(35, max(probabilities.values()) * 1.12))])),
        y=alt.Y("Proposal:N", title=None, sort=list(probabilities)),
        color=alt.Color("Proposal:N", scale=alt.Scale(range=["#778193", CYAN, TEAL]), legend=None),
        tooltip=["Proposal:N", alt.Tooltip("Chance:Q", title="Probability (%)", format=".1f")])
    rules = alt.Chart(refs).mark_rule(strokeDash=[5, 3], strokeWidth=2).encode(
        x="Chance:Q", color=alt.Color("Reference:N", title=None, legend=alt.Legend(orient="top"),
                                     scale=alt.Scale(range=["#263652", "#a44824"])),
        tooltip=["Reference:N", alt.Tooltip("Chance:Q", title="Probability (%)", format=".2f")])
    chart = (bars + rules).resolve_scale(color="independent").properties(height=158)
    st.altair_chart(chart, width="stretch")

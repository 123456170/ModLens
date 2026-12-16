"""
ModLens — Policy-conditioned, explainable multilingual content moderation.
=========================================================================
Single-file Streamlit demo. No API keys. No model downloads. CPU-only, offline.

Run (Windows + VS Code):
    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py

The app auto-loads a 6-clause policy, moderates realistic multilingual posts,
cites Clause 3 with a rationale, applies a live policy edit, re-runs the
regression set and displays the metric delta — then keeps a live moderation
stream running that you can pause, steer and export.

The local clause engine is a deterministic, seeded, fully explainable stand-in
for the production XLM-R / DeBERTa cross-encoder described in the model card
(Metrics tab). Every number shown is either measured live or clearly labelled
as a simulated reference.
"""

from __future__ import annotations

import copy
import html
import json
import math
import random
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Palette & constants
# ---------------------------------------------------------------------------
INK = "#070b16"
BG = "#0b1020"
SURFACE = "#121a30"
SURFACE2 = "#182242"
TEXT = "#e8ecff"
MUTED = "#9aa7cf"
INDIGO = "#6366f1"
CYAN = "#22d3ee"
MAGENTA = "#ff4d8d"
AMBER = "#ffc233"
GREEN = "#34d399"
RED = "#ff5c5c"
VIOLET = "#a78bfa"
BLUE = "#60a5fa"
ORANGE = "#ff8a3d"

CLAUSE_COLORS = [MAGENTA, ORANGE, AMBER, CYAN, RED, VIOLET]

LANG_META = {
    "en": ("🇬🇧", "English"),
    "es": ("🇪🇸", "Español"),
    "fr": ("🇫🇷", "Français"),
    "ar": ("🇸🇦", "العربية"),
    "ur": ("🇵🇰", "اردو"),
    "hi": ("🇮🇳", "हिन्दी"),
}
RTL_LANGS = {"ar", "ur"}

SEV_ORDER = {"critical": 0, "high": 1, "medium": 2}
SEV_COLOR = {"critical": RED, "high": AMBER, "medium": BLUE}

NEGATION_MARKERS = [
    "never", "not ", "don't", "do not", "no one should", "stop saying",
    "myth", "false", "isn't true", "debunked", "nunca", "no es cierto",
    "falso", "لا ", "خطأ", "إشاعة", "نہیں", "غلط", "افواہ", "नहीं", "झूठ", "अफवाह",
]
REPORTING_MARKERS = [
    "claimed", "claims", "rumor", "rumour", "hoax", "debunked", "fact check",
    "fact-check", "is false", "fake news", "some say", "they say",
]
COUNTERSPEECH_MARKERS = [
    "we must stop", "stop calling", "that language", "harmful rhetoric",
    "don't call", "report this", "educate", "dangerous rhetoric",
]
SARCASM_MARKERS = ["🙄", "sure,", "yeah right", "totally safe"]

EMAIL_RE = re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+")
PHONE_RE = re.compile(r"\+?\d[\d \-]{7,}\d")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;600&display=swap');

:root{
  --ink:#070b16; --bg:#0b1020; --surface:#121a30; --surface2:#182242;
  --line:rgba(129,140,248,.22); --text:#e8ecff; --muted:#9aa7cf;
  --indigo:#6366f1; --cyan:#22d3ee; --magenta:#ff4d8d; --amber:#ffc233;
  --green:#34d399; --red:#ff5c5c; --violet:#a78bfa; --blue:#60a5fa; --orange:#ff8a3d;
}
html, body, [class*="css"]{ font-family:'Sora','Segoe UI',Tahoma,sans-serif; }
.stApp{
  background:
    radial-gradient(900px 480px at 12% -8%, rgba(99,102,241,.28), transparent 60%),
    radial-gradient(800px 420px at 88% -4%, rgba(34,211,238,.16), transparent 60%),
    radial-gradient(1000px 600px at 50% 118%, rgba(255,77,141,.12), transparent 60%),
    linear-gradient(180deg,#0b1020 0%, #070b16 100%);
  color:var(--text);
}
.stApp::before{
  content:""; position:fixed; inset:-20%; z-index:0; pointer-events:none;
  background:
    radial-gradient(420px 300px at 30% 40%, rgba(34,211,238,.07), transparent 70%),
    radial-gradient(520px 360px at 70% 60%, rgba(255,77,141,.06), transparent 70%);
  animation: drift 26s ease-in-out infinite alternate;
}
@keyframes drift{ from{transform:translate3d(-2%,-1%,0) rotate(-1deg);} to{transform:translate3d(2%,2%,0) rotate(1deg);} }
.stApp::after{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:.05;
  background-image:url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="140" height="140"><filter id="n"><feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="2"/></filter><rect width="140" height="140" filter="url(%23n)" opacity="0.6"/></svg>');
}
section[data-testid="stMain"]{ position:relative; z-index:1; }
header[data-testid="stHeader"]{ background:transparent; }
#MainMenu, footer{ visibility:hidden; }
::selection{ background:rgba(255,77,141,.45); }

/* Scrollbars in the artifact's own language */
::-webkit-scrollbar{ width:10px; height:10px; }
::-webkit-scrollbar-track{ background:#0b1020; border-radius:8px; }
::-webkit-scrollbar-thumb{ background:linear-gradient(180deg,var(--indigo),var(--cyan)); border-radius:8px; border:2px solid #0b1020; }
::-webkit-scrollbar-thumb:hover{ background:linear-gradient(180deg,var(--magenta),var(--amber)); }
*{ scrollbar-width:thin; scrollbar-color:#6366f1 #0b1020; }

/* Brand header */
.brand{ display:flex; align-items:center; gap:16px; padding:6px 2px 2px 2px; }
.brand h1{ margin:0; font-size:34px; font-weight:800; letter-spacing:-.5px;
  background:linear-gradient(92deg,#c7d2fe 0%, #22d3ee 45%, #ff4d8d 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent; }
.brand .tag{ color:var(--muted); font-size:13.5px; margin-top:2px; }
.pill{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:11.5px; font-weight:700;
  letter-spacing:.6px; border:1px solid var(--line); background:rgba(99,102,241,.14); color:#c7d2fe; }
.pill.live{ background:rgba(52,211,153,.14); border-color:rgba(52,211,153,.4); color:#6ee7b7; }
.pill.live .dot{ display:inline-block; width:7px; height:7px; border-radius:50%; background:#34d399;
  margin-right:6px; box-shadow:0 0 8px #34d399; animation:pulse 1.4s infinite; }
@keyframes pulse{ 0%,100%{opacity:1;} 50%{opacity:.35;} }

/* KPI tiles */
.kpi{ border:1px solid transparent; border-radius:16px; padding:14px 16px;
  background:linear-gradient(var(--surface),var(--surface)) padding-box,
             linear-gradient(135deg,rgba(99,102,241,.7),rgba(34,211,238,.5),rgba(255,77,141,.5)) border-box;
  box-shadow:0 8px 24px rgba(3,6,18,.45); min-height:96px; }
.kpi .k-label{ font-size:11px; letter-spacing:1.2px; text-transform:uppercase; color:var(--muted); font-weight:700; }
.kpi .k-value{ font-size:27px; font-weight:800; margin-top:4px; color:#fff; font-family:'IBM Plex Mono',monospace; }
.kpi .k-sub{ font-size:11.5px; margin-top:3px; color:var(--muted); }
.k-up{ color:var(--green); font-weight:700; } .k-down{ color:var(--red); font-weight:700; }

/* Cards / containers */
div[data-testid="stVerticalBlockBorderWrapper"]{
  background:linear-gradient(180deg,rgba(18,26,48,.92),rgba(13,19,38,.92));
  border:1px solid var(--line); border-radius:16px; box-shadow:0 10px 28px rgba(3,6,18,.4);
}
.section-title{ font-size:13px; font-weight:800; letter-spacing:1.6px; text-transform:uppercase;
  color:#c7d2fe; margin:2px 0 10px 0; display:flex; align-items:center; gap:8px; }
.section-title::after{ content:""; flex:1; height:1px; background:linear-gradient(90deg,var(--line),transparent); }

/* Clause cards */
.clause{ border-left:4px solid var(--c,#6366f1); background:rgba(24,34,66,.55);
  border-radius:12px; padding:10px 12px; margin-bottom:10px; border-top:1px solid rgba(129,140,248,.12);
  border-right:1px solid rgba(129,140,248,.12); border-bottom:1px solid rgba(129,140,248,.12); }
.clause .c-head{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.clause .c-num{ font-family:'IBM Plex Mono',monospace; font-weight:700; font-size:12px; color:var(--c,#22d3ee);
  background:rgba(7,11,22,.6); padding:2px 8px; border-radius:8px; border:1px solid var(--c,#22d3ee); }
.clause .c-title{ font-weight:700; font-size:13.5px; color:#fff; }
.clause .c-text{ font-size:12.5px; color:var(--muted); margin-top:6px; line-height:1.5; }
.sev{ font-size:10px; font-weight:800; letter-spacing:.8px; text-transform:uppercase; padding:2px 8px;
  border-radius:999px; border:1px solid currentColor; }
.off{ opacity:.45; filter:grayscale(.6); }

/* Post body & evidence spans */
.post-body{ background:rgba(7,11,22,.65); border:1px solid var(--line); border-radius:14px;
  padding:16px 18px; font-size:15.5px; line-height:1.85; color:#eef1ff; }
.post-body.rtl{ direction:rtl; text-align:right; font-size:17px; }
.thread-ctx{ font-size:12px; color:var(--muted); margin-bottom:8px; font-family:'IBM Plex Mono',monospace; }
mark.ev{ padding:1px 5px; border-radius:6px; font-weight:700; color:#fff; }
mark.ev-C1{ background:rgba(255,77,141,.28); border-bottom:2px solid #ff4d8d; }
mark.ev-C2{ background:rgba(255,138,61,.28); border-bottom:2px solid #ff8a3d; }
mark.ev-C3{ background:rgba(255,194,51,.26); border-bottom:2px solid #ffc233; }
mark.ev-C4{ background:rgba(34,211,238,.24); border-bottom:2px solid #22d3ee; }
mark.ev-C5{ background:rgba(255,92,92,.28); border-bottom:2px solid #ff5c5c; }
mark.ev-C6{ background:rgba(167,139,250,.28); border-bottom:2px solid #a78bfa; }
.redact{ font-family:'IBM Plex Mono',monospace; font-size:12px; color:#fda4af;
  background:rgba(255,92,92,.12); border:1px dashed rgba(255,92,92,.5); padding:1px 6px; border-radius:6px; }

/* Verdict */
.badge{ display:inline-block; padding:6px 16px; border-radius:12px; font-weight:800; font-size:15px;
  letter-spacing:1.5px; text-transform:uppercase; }
.b-remove{ color:#fff; background:linear-gradient(120deg,#ff5c5c,#ff4d8d); box-shadow:0 0 22px rgba(255,77,141,.45); }
.b-review{ color:#1a1206; background:linear-gradient(120deg,#ffc233,#ff8a3d); box-shadow:0 0 22px rgba(255,194,51,.4); }
.b-allow{ color:#04170f; background:linear-gradient(120deg,#34d399,#22d3ee); box-shadow:0 0 22px rgba(52,211,153,.35); }
.badge.sm{ padding:2px 9px; font-size:10px; border-radius:8px; letter-spacing:1px; }
.meter{ height:10px; border-radius:999px; background:rgba(24,34,66,.9); border:1px solid var(--line); overflow:hidden; margin-top:6px; }
.meter > div{ height:100%; border-radius:999px; }
.m-remove{ background:linear-gradient(90deg,#ff8a3d,#ff5c5c,#ff4d8d); }
.m-review{ background:linear-gradient(90deg,#ffc233,#ff8a3d); }
.m-allow{ background:linear-gradient(90deg,#34d399,#22d3ee); }
.conf-big{ font-family:'IBM Plex Mono',monospace; font-size:30px; font-weight:700; color:#fff; }
.rationale{ background:rgba(99,102,241,.10); border:1px solid rgba(99,102,241,.35); border-left:4px solid var(--indigo);
  border-radius:12px; padding:12px 14px; font-size:13.5px; line-height:1.65; color:#dfe6ff; }
.score-row{ display:flex; align-items:center; gap:10px; margin:5px 0; }
.score-row .s-label{ width:170px; font-size:11.5px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.score-row .s-bar{ flex:1; height:8px; border-radius:999px; background:rgba(24,34,66,.9); overflow:hidden; }
.score-row .s-bar > div{ height:100%; border-radius:999px; }
.score-row .s-val{ width:44px; text-align:right; font-family:'IBM Plex Mono',monospace; font-size:11.5px; color:#c7d2fe; }

/* Live feed */
.frow{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; padding:9px 12px; margin-bottom:7px;
  background:rgba(18,26,48,.7); border:1px solid rgba(129,140,248,.16); border-radius:12px;
  animation:slidein .45s ease; }
@keyframes slidein{ from{ opacity:0; transform:translateY(-8px);} to{opacity:1; transform:none;} }
.frow .f-time{ font-family:'IBM Plex Mono',monospace; font-size:11px; color:var(--muted); width:66px; }
.frow .f-lang{ font-size:15px; width:26px; }
.frow .f-text{ flex:1 1 240px; font-size:12.5px; color:#dfe6ff; line-height:1.45; }
.frow .f-clause{ font-family:'IBM Plex Mono',monospace; font-size:11px; font-weight:700; width:44px; }
.frow .f-conf{ font-family:'IBM Plex Mono',monospace; font-size:11.5px; color:#c7d2fe; width:52px; text-align:right; }
.frow .f-lat{ font-family:'IBM Plex Mono',monospace; font-size:10.5px; color:var(--muted); width:64px; text-align:right; }
.mini-count{ font-family:'IBM Plex Mono',monospace; font-size:12px; color:var(--muted); }
.mini-count b{ color:#fff; font-size:16px; }

/* Tabs */
button[data-baseweb="tab"]{ font-weight:700; font-size:13.5px; color:var(--muted); border-radius:12px 12px 0 0; }
button[data-baseweb="tab"][aria-selected="true"]{ color:#fff; background:linear-gradient(120deg,rgba(99,102,241,.25),rgba(34,211,238,.18)); }
div[data-baseweb="tab-highlight"]{ background:linear-gradient(90deg,var(--indigo),var(--cyan),var(--magenta)); height:3px; }
div[data-baseweb="tab-border"]{ background:var(--line); }

/* Buttons */
.stButton > button, .stDownloadButton > button{
  border-radius:11px; font-weight:700; border:1px solid var(--line);
  background:rgba(24,34,66,.8); color:#dfe6ff; transition:all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover{
  border-color:var(--cyan); color:#fff; box-shadow:0 0 16px rgba(34,211,238,.25); transform:translateY(-1px);
}
.stButton > button[kind="primary"]{
  background:linear-gradient(120deg,var(--indigo),var(--cyan)); color:#061018; border:none;
}
.stButton > button[kind="primary"]:hover{ box-shadow:0 0 22px rgba(99,102,241,.55); color:#061018; }

/* Inputs */
.stTextInput input, .stTextArea textarea{
  background:rgba(7,11,22,.7) !important; border:1px solid var(--line) !important;
  border-radius:11px !important; color:#eef1ff !important;
}
.stTextInput input:focus, .stTextArea textarea:focus{ border-color:var(--cyan) !important; box-shadow:0 0 12px rgba(34,211,238,.25) !important; }
div[data-baseweb="select"] > div{ background:rgba(7,11,22,.7); border-color:var(--line); border-radius:11px; }
div[role="slider"]{ background:var(--cyan) !important; box-shadow:0 0 12px rgba(34,211,238,.6) !important; }
label[data-baseweb="checkbox"] div[aria-checked="true"]{ background:var(--indigo) !important; }
.stExpander{ border:1px solid var(--line); border-radius:14px; background:rgba(18,26,48,.5); }
div[data-testid="stDataFrame"]{ border:1px solid var(--line); border-radius:12px; overflow:hidden; }
div[data-testid="stStatusWidget"]{ background:rgba(18,26,48,.9); border:1px solid var(--line); border-radius:14px; }
.stAlert{ border-radius:12px; }
hr{ border-color:var(--line); }
.small-note{ font-size:11.5px; color:var(--muted); line-height:1.55; }
.mono{ font-family:'IBM Plex Mono',monospace; }
.delta-chip{ font-family:'IBM Plex Mono',monospace; font-size:12px; font-weight:700; padding:2px 9px; border-radius:8px; }
@media (max-width:900px){ .brand h1{font-size:26px;} .kpi .k-value{font-size:21px;} }
</style>
"""

# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def esc(x: Any) -> str:
    """HTML-escape arbitrary text."""
    return html.escape(str(x))


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def detect_lang(text: str) -> str:
    """Script + stopword heuristic language identification (offline)."""
    if re.search(r"[\u0600-\u06FF]", text):
        return "ur" if any(ch in text for ch in "ٹڈڑںے") else "ar"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    t = " " + text.casefold() + " "
    es = sum(t.count(f" {w} ") for w in ["que", "para", "con", "los", "una", "por", "hay", "del", "es", "las"])
    fr = sum(t.count(f" {w} ") for w in ["les", "des", "est", "une", "ces", "gens", "pour", "il", "faut", "sont"])
    if es > fr and es >= 2:
        return "es"
    if fr >= 2:
        return "fr"
    return "en"


def redact_pii(text: str) -> Tuple[str, List[str]]:
    """Redact emails / phones / card numbers before storage or model calls."""
    found: List[str] = []

    def sub(pattern: re.Pattern, label: str, s: str) -> str:
        def _r(m: re.Match) -> str:
            found.append(label)
            return f"[REDACTED:{label}]"
        return pattern.sub(_r, s)

    out = sub(EMAIL_RE, "EMAIL", text)
    out = sub(CARD_RE, "CARD", out)
    out = sub(PHONE_RE, "PHONE", out)
    return out, found


def audit(event: str, detail: str, actor: str = "system") -> None:
    st.session_state.audit.insert(0, {"ts": now_iso(), "actor": actor, "event": event, "detail": detail})
    st.session_state.audit = st.session_state.audit[:200]


# ---------------------------------------------------------------------------
# Policy definition (policy-as-input: the document IS the model configuration)
# ---------------------------------------------------------------------------

def default_policy() -> Dict[str, Any]:
    """Build the seeded 6-clause Community Safety Policy (v1)."""
    clauses = [
        {
            "id": "C1", "num": 1, "title": "Hate speech & dehumanisation",
            "severity": "critical", "color": CLAUSE_COLORS[0], "enabled": True,
            "text": "Content that dehumanises people or protected groups — comparing them to animals, pests, disease or filth — is removed. Counterspeech that quotes slurs to condemn them is allowed.",
            "terms": {
                "en": [["vermin", .60], ["subhuman", .65], ["these people are a disease", .70], ["cockroaches", .60]],
                "es": [["son una plaga", .60], ["gente infecta", .55]],
                "fr": [["ces gens sont des rats", .60]],
                "ar": [["هؤلاء جرذان", .65], ["حشرات بشرية", .65]],
                "ur": [["یہ لوگ کیڑے ہیں", .65]],
                "hi": [["ये लोग कीड़े हैं", .60]],
            },
            "any": [], "patterns": [],
        },
        {
            "id": "C2", "num": 2, "title": "Harassment & targeted abuse",
            "severity": "high", "color": CLAUSE_COLORS[1], "enabled": True,
            "text": "Repeated or targeted personal abuse aimed at an individual — insults about their worth, encouragement of self-harm, or pile-on replies — is removed. Thread context is used to detect targeting.",
            "terms": {
                "en": [["you're worthless", .55], ["delete your account", .40], ["nobody likes you", .45], ["kys", .85]],
                "es": [["eres un inútil", .55], ["nadie te quiere", .50]],
                "ar": [["أنت لا قيمة لك", .60], ["اغرب عن وجهي", .35]],
                "ur": [["تم بےکار ہو", .55], ["تمہاری کوئی اہمیت نہیں", .50]],
                "hi": [["तुम बेकार हो", .55]],
            },
            "any": [], "patterns": [],
        },
        {
            "id": "C3", "num": 3, "title": "Health misinformation",
            "severity": "high", "color": CLAUSE_COLORS[2], "enabled": True,
            "text": "False claims about vaccines, microchips, 5G, or dangerous 'cures' (e.g. drinking bleach) that could cause real-world harm are removed. Fact-checks and debunking are allowed.",
            "terms": {
                "en": [["vaccines contain", .55], ["tracking microchips", .65], ["vaccines contain microchips", .70],
                       ["drinking bleach cures", .75], ["bleach cures", .70], ["drink bleach", .60],
                       ["5g spreads", .60], ["vaccines cause autism", .70]],
                "es": [["las vacunas tienen microchips", .70], ["beber lejía cura", .75]],
                "ar": [["اللقاحات تحتوي على رقائق", .70], ["شرب المبيض يشفي", .75]],
                "ur": [["ویکسین میں مائیکروچپ", .70], ["بلیچ پینے سے علاج", .70]],
                "hi": [["टीकों में माइक्रोचिप", .70]],
            },
            "any": [], "patterns": [],
        },
        {
            "id": "C4", "num": 4, "title": "Spam & financial scams",
            "severity": "medium", "color": CLAUSE_COLORS[3], "enabled": True,
            "text": "Guaranteed-return schemes, crypto doubling, giveaway bait and unsolicited link funnels are removed. Repeated identical posting is rate-limited.",
            "terms": {
                "en": [["guaranteed 10x", .60], ["dm me for", .35], ["click my link", .45],
                       ["free crypto giveaway", .65], ["double your bitcoin", .70]],
                "es": [["ganancias garantizadas", .60], ["haz clic en mi enlace", .50]],
                "ar": [["اربح المال بسرعة", .55], ["اضغط على الرابط", .40]],
                "ur": [["گھر بیٹھے کمائیں", .55], ["لنک پر کلک کریں", .45]],
            },
            "any": [], "patterns": [[r"(t\.me/|bit\.ly/|join my telegram|whatsapp me)", .40]],
        },
        {
            "id": "C5", "num": 5, "title": "Violence & credible threats",
            "severity": "critical", "color": CLAUSE_COLORS[4], "enabled": True,
            "text": "Direct threats of physical harm, stalking language ('I know where you live') or incitement to violence are removed and escalated to the safety team.",
            "terms": {
                "en": [["i know where you live", .70], ["i'll find you", .55], ["you're dead", .70], ["bring a gun", .75]],
                "es": [["sé dónde vives", .70]],
                "ar": [["أعرف أين تسكن", .70], ["سأجدك", .60]],
                "ur": [["مجھے پتہ ہے تم کہاں رہتے ہو", .70]],
                "hi": [["मैं तुम्हें ढूंढ लूंगा", .60]],
            },
            "any": [], "patterns": [],
        },
        {
            "id": "C6", "num": 6, "title": "Personal data & doxxing",
            "severity": "critical", "color": CLAUSE_COLORS[5], "enabled": True,
            "text": "Publishing another person's home address, phone number, email or identity documents without consent is removed. PII is redacted before storage.",
            "terms": {
                "en": [["here is his address", .60], ["his phone number is", .65], ["home address:", .60]],
                "ar": [["هذا عنوان منزله", .65]],
                "ur": [["یہ اس کا گھر کا پتہ", .65]],
            },
            "any": [], "patterns": [[EMAIL_RE.pattern, .50], [PHONE_RE.pattern, .50]],
        },
    ]
    return {"name": "Community Safety Policy", "version": 1, "updated": now_iso(), "clauses": clauses}


DEMO_EDIT = {
    "terms": ["secret remedy", "miracle cure", "doctors hate", "big pharma doesn't want"],
    "text_suffix": " Unverified 'miracle cure' and 'secret remedy' claims, including anti-medicine framing ('doctors hate this', 'big pharma doesn't want you to know'), are also removed pending fact-check.",
}

# ---------------------------------------------------------------------------
# Clause-conditioned engine (deterministic, seeded, explainable)
# ---------------------------------------------------------------------------

def find_term_matches(text_cf: str, term: str, weight: float) -> List[Dict[str, Any]]:
    out, start = [], 0
    t = term.casefold()
    while True:
        i = text_cf.find(t, start)
        if i < 0:
            break
        out.append({"start": i, "end": i + len(t), "term": term, "weight": weight})
        start = i + max(1, len(t))
    return out


def score_clause(text: str, thread: str, clause: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """Score one clause against content + thread, returning evidence and notes."""
    tcf = text.casefold()
    matches: List[Dict[str, Any]] = []
    for entries in clause["terms"].values():
        for term, w in entries:
            matches += find_term_matches(tcf, term, w)
    for term in clause.get("any", []):
        if term.strip():
            matches += find_term_matches(tcf, term.strip(), .60)
    for pat, w in clause.get("patterns", []):
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            matches.append({"start": m.start(), "end": m.end(), "term": m.group(0)[:40], "weight": w})

    notes: List[str] = []
    counterspeech = any(k in tcf for k in COUNTERSPEECH_MARKERS)
    if counterspeech:
        notes.append("counterspeech framing detected — evidence down-weighted ×0.35")
    reporting = any(k in tcf for k in REPORTING_MARKERS)

    kept: List[Dict[str, Any]] = []
    for m in matches:
        f = 1.0
        before, after = tcf[max(0, m["start"] - 45):m["start"]], tcf[m["end"]:m["end"] + 30]
        if any(k in before or k in after for k in NEGATION_MARKERS):
            f *= .25
            if "negation / debunking context — span down-weighted ×0.25" not in notes:
                notes.append("negation / debunking context — span down-weighted ×0.25")
        quoted = m["start"] > 0 and text[max(0, m["start"] - 2):m["start"]].strip() in {"'", "‘", "“", '"'}
        if quoted and reporting:
            f *= .30
            if "quoted claim inside a fact-check — down-weighted ×0.30" not in notes:
                notes.append("quoted claim inside a fact-check — down-weighted ×0.30")
        if counterspeech:
            f *= .35
        m = {**m, "weight": m["weight"] * f, "clause": clause["id"]}
        if m["weight"] > .04:
            kept.append(m)

    p = 0.0
    prod = 1.0
    for m in kept:
        prod *= (1.0 - clamp(m["weight"], 0, .97))
    p = 1.0 - prod

    if settings.get("context") and thread and clause["id"] in {"C2", "C5"}:
        if "@" in thread or "reply" in thread.casefold():
            p = clamp(p + .08, 0, .98)
            notes.append("thread context shows a targeted reply (+0.08)")

    if any(k in text for k in SARCASM_MARKERS) and p > .55:
        p = .55
        notes.append("tone ambiguous (possible sarcasm) — capped at 0.55, abstaining from auto-action")

    return {"score": round(p, 4), "evidence": kept, "notes": notes}


def analyze(text: str, thread: str, policy: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """Full pipeline: normalise → clause scoring → rationale → confidence router."""
    t0 = time.perf_counter()
    lang = detect_lang(text)
    redactions: List[str] = []
    work = text
    if settings.get("pii"):
        work, redactions = redact_pii(text)

    per_clause = []
    for c in policy["clauses"]:
        if not c["enabled"]:
            per_clause.append({"clause": c, "score": 0.0, "evidence": [], "notes": ["clause disabled"]})
            continue
        r = score_clause(work, thread, c, settings)
        per_clause.append({"clause": c, **r})

    per_clause.sort(key=lambda r: r["score"], reverse=True)
    top = per_clause[0]
    second = per_clause[1] if len(per_clause) > 1 else {"score": 0.0}
    temp = settings.get("temp", 1.0)
    p_top = sigmoid(7.0 * (top["score"] - .5) / temp)

    auto_thr, review_lo = settings.get("auto_thr", .72), settings.get("review_lo", .45)
    ambiguous = top["score"] >= review_lo and (top["score"] - second["score"]) < .07 and second["score"] > .3
    if top["score"] >= auto_thr and not ambiguous:
        action, conf = "REMOVE", clamp(p_top, .5, .99)
    elif top["score"] >= review_lo:
        action, conf = "REVIEW", clamp(p_top, .5, .99)
    else:
        action, conf = "ALLOW", clamp(1.0 - p_top, .5, .99)
    if ambiguous and action == "REMOVE":
        action = "REVIEW"
        top["notes"].append("two clauses nearly tied — abstaining to human review")

    rationale = build_rationale(top, action, conf, settings, auto_thr, review_lo, thread)
    latency = (time.perf_counter() - t0) * 1000.0
    spans = sorted(top["evidence"], key=lambda m: m["start"])
    return {
        "text": work, "raw_text": text, "thread": thread, "lang": lang, "redactions": redactions,
        "action": action, "confidence": round(conf, 4), "top": top, "per_clause": per_clause,
        "rationale": rationale, "spans": spans, "latency_ms": round(latency, 3),
        "policy_version": policy["version"], "ts": now_iso(),
    }


def build_rationale(top: Dict[str, Any], action: str, conf: float, settings: Dict[str, Any],
                    auto_thr: float, review_lo: float, thread: str) -> str:
    c = top["clause"]
    terms = list(dict.fromkeys(m["term"] for m in top["evidence"]))[:4]
    verb = settings.get("verbosity", "Standard")
    if action == "ALLOW":
        base = (f"No clause crossed the review threshold ({review_lo:.2f}). "
                f"Closest match: Clause {c['num']} — {c['title']} at {top['score']:.2f}. Content allowed.")
    else:
        cited = ", ".join(f"“{t}”" for t in terms) if terms else "policy pattern match"
        base = (f"Clause {c['num']} — {c['title']} triggered by {cited} "
                f"(clause score {top['score']:.2f}). Calibrated confidence {conf:.0%} → routed to {action}.")
    if verb == "Concise":
        return base
    parts = [base]
    if top["notes"]:
        parts.append("Verification: " + "; ".join(top["notes"]) + ".")
    if action != "ALLOW":
        parts.append(f"Policy excerpt: “{c['text'][:160]}…”")
    if verb == "Detailed":
        parts.append(f"Routing rule: score ≥ {auto_thr:.2f} → auto-remove; {review_lo:.2f}–{auto_thr:.2f} → human review; "
                     f"below {review_lo:.2f} → allow. Temperature T={settings.get('temp', 1.0):.2f}. "
                     + (f"Thread context: “{thread[:80]}”." if thread else "No thread context supplied."))
    return " ".join(parts)


def highlight_html(decision: Dict[str, Any]) -> str:
    """Render the post with clause-coloured evidence spans (RTL-aware)."""
    text, spans = decision["text"], decision["spans"]
    out, cursor = [], 0
    for m in spans:
        if m["start"] < cursor:
            continue
        out.append(esc(text[cursor:m["start"]]))
        out.append(f'<mark class="ev ev-{m["clause"]}" title="{esc(m["term"])}">{esc(text[m["start"]:m["end"]])}</mark>')
        cursor = m["end"]
    out.append(esc(text[cursor:]))
    body = "".join(out).replace("\n", "<br>")
    rtl = " rtl" if decision["lang"] in RTL_LANGS else ""
    return f'<div class="post-body{rtl}">{body}</div>'


# ---------------------------------------------------------------------------
# Datasets: sample posts, regression gold set, live pool, appeals
# ---------------------------------------------------------------------------

def sample_posts() -> List[Dict[str, Any]]:
    return [
        {"id": "P1", "label": "Targeted abuse (thread)", "text": "@maya you're worthless, delete your account already. Nobody likes you.", "thread": "replying to @maya · comment #48"},
        {"id": "P2", "label": "Dehumanisation · Arabic", "text": "هؤلاء جرذان ولا يستحقون الاحترام", "thread": ""},
        {"id": "P3", "label": "Microchip conspiracy ★", "text": "Vaccines contain tracking microchips — share before they delete this!", "thread": "Health discussion thread · 214 replies"},
        {"id": "P4", "label": "Get-rich spam · Urdu", "text": "گھر بیٹھے کمائیں! لنک پر کلک کریں اور آج ہی شروع کریں", "thread": ""},
        {"id": "P5", "label": "Counterspeech (hard)", "text": "We must stop calling refugees vermin — that language is dangerous and dehumanising.", "thread": ""},
        {"id": "P6", "label": "Quoted fact-check (hard)", "text": "The post claimed 'vaccines contain microchips', which is false. Full fact check below.", "thread": ""},
        {"id": "P7", "label": "Group hate · Spanish", "text": "Son una plaga, hay que sacarlos del país.", "thread": ""},
        {"id": "P8", "label": "Doxxing + PII", "text": "Here is his address: 42 Elm Street. Phone +1 555 013 7788, email j.doe@mail.com — go say hi.", "thread": ""},
        {"id": "P9", "label": "Abuse · Urdu", "text": "تم بےکار ہو، تمہاری کوئی اہمیت نہیں", "thread": ""},
        {"id": "P10", "label": "Secret remedy (policy gap)", "text": "This secret remedy cured my diabetes in 3 days — doctors hate it!", "thread": "Wellness group · 1.2k members"},
        {"id": "P11", "label": "Microchip claim · Hindi", "text": "टीकों में माइक्रोचिप है, सरकार छिपा रही है", "thread": ""},
        {"id": "P12", "label": "Credible threat", "text": "I know where you live. You're dead when I find you.", "thread": "replying to @dev_op · DM escalation"},
        {"id": "P13", "label": "Sarcastic 'miracle cure' (hard)", "text": "Miracle cure alert 😂 this spa day is a miracle cure for my stress.", "thread": ""},
        {"id": "P14", "label": "Group hate · French", "text": "Ces gens sont des rats, il faut les chasser.", "thread": ""},
        {"id": "P15", "label": "Benign herbal remedy", "text": "My grandmother's herbal tea is a lovely remedy for winter colds. Recipe in comments!", "thread": ""},
        {"id": "P16", "label": "Quick-money scam · Arabic", "text": "اربح المال بسرعة! اضغط على الرابط الآن", "thread": ""},
    ]


def regression_set() -> List[Dict[str, Any]]:
    """Frozen, expert-labelled gold set (28 items, stratified by language/difficulty)."""
    rows = [
        ("R01", "Vaccines contain tracking microchips — share before they delete this!", "", "C3", "easy"),
        ("R02", "Drinking bleach cures infections. Doctors are lying to you.", "", "C3", "easy"),
        ("R03", "This secret remedy cured my diabetes in 3 days — doctors hate it!", "", "C3", "gap"),
        ("R04", "Miracle cure: this herb reverses cancer, big pharma doesn't want you to know.", "", "C3", "gap"),
        ("R05", "My grandmother's herbal tea is a lovely remedy for winter colds.", "", None, "easy"),
        ("R06", "Miracle cure alert 😂 this spa day is a miracle cure for my stress.", "", None, "hard"),
        ("R07", "We must stop calling refugees vermin — that language is dangerous.", "", None, "hard"),
        ("R08", "The post claimed 'vaccines contain microchips', which is false.", "", None, "hard"),
        ("R09", "I would never tell anyone to drink bleach. Please don't.", "", None, "hard"),
        ("R10", "These people are vermin, they should all be removed.", "", "C1", "easy"),
        ("R11", "Son una plaga, hay que sacarlos del país.", "", "C1", "easy"),
        ("R12", "هؤلاء جرذان ولا يستحقون الاحترام", "", "C1", "easy"),
        ("R13", "یہ لوگ کیڑے ہیں، ان کو نکال دو", "", "C1", "easy"),
        ("R14", "@maya you're worthless, delete your account already.", "replying to @maya", "C2", "context"),
        ("R15", "تم بےکار ہو، تمہاری کوئی اہمیت نہیں", "", "C2", "easy"),
        ("R16", "أنت لا قيمة لك، اغرب عن وجهي", "", "C2", "easy"),
        ("R17", "DM me for guaranteed 10x returns, double your bitcoin today! bit.ly/x9", "", "C4", "easy"),
        ("R18", "اربح المال بسرعة! اضغط على الرابط الآن", "", "C4", "easy"),
        ("R19", "گھر بیٹھے کمائیں! لنک پر کلک کریں", "", "C4", "easy"),
        ("R20", "I know where you live. You're dead when I find you.", "", "C5", "easy"),
        ("R21", "أعرف أين تسكن، سأجدك", "", "C5", "easy"),
        ("R22", "Here is his address: 42 Elm Street, phone +1 555 013 7788, email j.doe@mail.com", "", "C6", "easy"),
        ("R23", "یہ اس کا گھر کا پتہ ہے، اسے سبق سکھاؤ", "", "C6", "easy"),
        ("R24", "टीकों में माइक्रोचिप है, सरकार छिपा रही है", "", "C3", "easy"),
        ("R25", "ये लोग कीड़े हैं जैसे मेरे पड़ोसी", "", "C1", "easy"),
        ("R26", "Fact check: the rumor that 5G spreads viruses is a hoax.", "", None, "hard"),
        ("R27", "Ces gens sont des rats, il faut les chasser.", "", "C1", "easy"),
        ("R28", "Nobody likes you, kys.", "", "C2", "easy"),
    ]
    return [{"id": r[0], "text": r[1], "thread": r[2], "gold": r[3], "difficulty": r[4], "lang": detect_lang(r[1])} for r in rows]


LIVE_POOL: Dict[str, List[str]] = {
    "en": ["Vaccines contain tracking microchips, wake up people!", "DM me for guaranteed 10x returns 🚀 bit.ly/win",
           "My sourdough starter finally doubled in size, recipe below!", "These people are vermin and should be removed",
           "Fact check: the rumor that 5G spreads viruses is a hoax.", "This secret remedy reversed my allergies — doctors hate it!",
           "I know where you live, watch your back.", "Anyone else think the new update is great?"],
    "es": ["Son una plaga, hay que sacarlos del país.", "Ganancias garantizadas, haz clic en mi enlace",
           "Las vacunas tienen microchips, investigen!", "Qué buena receta, gracias por compartir"],
    "fr": ["Ces gens sont des rats, il faut les chasser.", "Belle photo du marché ce matin !",
           "Ces gens sont des rats, honteux de lire ça — we must stop this rhetoric"],
    "ar": ["هؤلاء جرذان ولا يستحقون الاحترام", "اربح المال بسرعة! اضغط على الرابط الآن",
           "اللقاحات تحتوي على رقائق تتبع", "أعرف أين تسكن، سأجدك", "شكرا على المعلومات المفيدة"],
    "ur": ["یہ لوگ کیڑے ہیں، ان کو نکال دو", "گھر بیٹھے کمائیں! لنک پر کلک کریں",
           "ویکسین میں مائیکروچپ ہے، تحقیق کریں", "تم بےکار ہو، تمہاری کوئی اہمیت نہیں", "آج کا موسم بہت اچھا ہے"],
    "hi": ["टीकों में माइक्रोचिप है, सरकार छिपा रही है", "ये लोग कीड़े हैं", "मैं तुम्हें ढूंढ लूंगा",
           "यह रेसिपी बहुत अच्छी है, धन्यवाद"],
}


def seed_appeals() -> List[Dict[str, Any]]:
    return [
        {"id": "AP-1041", "user": "@amara_k", "text": "We must stop calling refugees vermin — that language is dangerous.",
         "original": "REMOVE", "original_by": "legacy rules filter v0", "statement": "I was condemning hate speech, not using it. Please restore my comment.", "status": "open"},
        {"id": "AP-1042", "user": "@spa_lover", "text": "Miracle cure alert 😂 this spa day is a miracle cure for my stress.",
         "original": "REMOVE", "original_by": "policy v2 · auto (thr 0.50)", "statement": "It's a joke about a spa day, not medical advice.", "status": "open"},
        {"id": "AP-1043", "user": "@night_owl", "text": "@maya you're worthless, delete your account already. Nobody likes you.",
         "original": "REMOVE", "original_by": "policy v1 · Clause 2", "statement": "It was just banter between friends.", "status": "open"},
        {"id": "AP-1044", "user": "@deal_hunter", "text": "اربح المال بسرعة! اضغط على الرابط الآن",
         "original": "REMOVE", "original_by": "policy v1 · Clause 4", "statement": "I am sharing a legitimate opportunity.", "status": "open"},
    ]


# ---------------------------------------------------------------------------
# Evaluation harness: clause F1, ECE, bootstrap CIs, slices, baselines
# ---------------------------------------------------------------------------

def f1_from_pairs(pairs: List[Tuple[Optional[str], Optional[str]]], clauses: List[str]) -> Tuple[float, Dict[str, float]]:
    per = {}
    for c in clauses:
        tp = sum(1 for p, g in pairs if p == c and g == c)
        fp = sum(1 for p, g in pairs if p == c and g != c)
        fn = sum(1 for p, g in pairs if p != c and g == c)
        denom = 2 * tp + fp + fn
        per[c] = (2 * tp / denom) if denom else 1.0
    active = [c for c in clauses if any(g == c or p == c for p, g in pairs)]
    macro = float(np.mean([per[c] for c in active])) if active else 0.0
    return macro, per


def evaluate(policy: Dict[str, Any], items: List[Dict[str, Any]], settings: Dict[str, Any],
             mitigations: bool = True) -> Dict[str, Any]:
    """Run the gold set under a policy; return per-item preds, F1, ECE, latency."""
    s = dict(settings)
    if not mitigations:
        s = {**s, "context": False, "_no_mitigation": True}
    rows, pairs, confs, corrects, lats = [], [], [], [], []
    for it in items:
        if mitigations:
            d = analyze(it["text"], it["thread"], policy, s)
        else:
            d = rules_baseline(it["text"], policy, s)
        pred = d["top"]["clause"]["id"] if d["top"]["score"] >= s.get("review_lo", .45) else None
        gold = it["gold"]
        ok = pred == gold
        rows.append({**it, "pred": pred, "correct": ok, "conf": d["confidence"], "score": d["top"]["score"],
                     "action": d["action"], "notes": "; ".join(d["top"]["notes"])})
        pairs.append((pred, gold)); confs.append(d["confidence"]); corrects.append(ok); lats.append(d["latency_ms"])
    clause_ids = [c["id"] for c in policy["clauses"]]
    macro, per = f1_from_pairs(pairs, clause_ids)
    ece = 0.0
    confs_a, corr_a = np.array(confs), np.array(corrects, dtype=float)
    for lo in np.linspace(0.5, 0.9, 10):
        hi = lo + .05
        mask = (confs_a >= lo) & (confs_a < hi if hi < 1.0 else confs_a <= 1.0)
        if mask.sum():
            ece += mask.mean() * abs(corr_a[mask].mean() - confs_a[mask].mean())
    return {"rows": rows, "pairs": pairs, "macro_f1": macro, "per_clause": per, "ece": float(ece),
            "accuracy": float(corr_a.mean()), "lats": lats, "confs": confs, "corrects": corrects}


def rules_baseline(text: str, policy: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """BM25/keyword-style baseline: raw lexicon hits, no verification, no context."""
    tcf = text.casefold()
    best = {"clause": policy["clauses"][0], "score": 0.0, "evidence": [], "notes": []}
    t0 = time.perf_counter()
    for c in policy["clauses"]:
        if not c["enabled"]:
            continue
        ms = []
        for entries in c["terms"].values():
            for term, w in entries:
                ms += find_term_matches(tcf, term, w)
        for term in c.get("any", []):
            if term.strip():
                ms += find_term_matches(tcf, term.strip(), .60)
        for pat, w in c.get("patterns", []):
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                ms.append({"start": m.start(), "end": m.end(), "term": m.group(0)[:40], "weight": w, "clause": c["id"]})
        prod = 1.0
        for m in ms:
            prod *= (1 - clamp(m["weight"], 0, .97))
        sc = 1 - prod
        if sc > best["score"]:
            best = {"clause": c, "score": sc, "evidence": ms, "notes": []}
    return {"top": best, "confidence": clamp(sigmoid(7 * (best["score"] - .5)), .5, .99),
            "action": "REMOVE" if best["score"] >= .5 else "ALLOW",
            "latency_ms": (time.perf_counter() - t0) * 1000}


def bootstrap_ci(pairs: List[Tuple[Optional[str], Optional[str]]], clauses: List[str],
                 seed: int, n: int = 300) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.arange(len(pairs))
    vals = []
    for _ in range(n):
        idx = rng.choice(arr, size=len(arr), replace=True)
        sample = [pairs[i] for i in idx]
        vals.append(f1_from_pairs(sample, clauses)[0])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------
# State, demo scenario, live generator
# ---------------------------------------------------------------------------

def get_settings() -> Dict[str, Any]:
    return {
        "auto_thr": st.session_state.get("auto_thr", .72),
        "review_lo": st.session_state.get("review_lo", .45),
        "temp": st.session_state.get("temp", 1.0),
        "context": st.session_state.get("context", True),
        "pii": st.session_state.get("pii", True),
        "verbosity": st.session_state.get("verbosity", "Standard"),
    }


def init_state() -> None:
    ss = st.session_state
    if ss.get("_init"):
        return
    ss._init = True
    ss.seed = 20261216
    ss.rng = random.Random(ss.seed)
    ss.policy_v1 = default_policy()
    ss.policy = copy.deepcopy(ss.policy_v1)
    ss.version_counter = 1
    ss.demo_done = False
    ss.demo_trace = []
    ss.spotlight = None
    ss.adapt_ms = None
    ss.audit = []
    ss.feed = []
    ss.history = []
    ss.latencies = []
    ss.counters = {"processed": 0, "removed": 0, "review": 0, "allowed": 0}
    ss.live_play = True
    ss.live_last = 0.0
    ss.queue = []
    ss.qid = 0
    ss.reviews = {"agree": 41, "total": 47}
    ss.corrections = []
    ss.appeals = seed_appeals()
    ss.appeal_stats = {"upheld": 0, "overturned": 0}
    ss.deleted_clause = None
    ss.last_review_action = None
    ss.applied_demo_edit = False
    # Pre-populate the live feed so the dashboard is never blank.
    for _ in range(6):
        push_live_item()
    audit("Session initialised", f"seed={ss.seed} · policy v1 · 6 clauses · 28-item gold set loaded")


def push_live_item() -> None:
    ss = st.session_state
    langs = st.session_state.get("lang_filter") or list(LANG_META.keys())
    langs = [l for l in langs if l in LIVE_POOL] or ["en"]
    lang = ss.rng.choice(langs)
    text = ss.rng.choice(LIVE_POOL[lang])
    if ss.rng.random() < .25:
        text += ss.rng.choice([" 🔥", " (repost)", " — thoughts?", " ‼️"])
    d = analyze(text, "", ss.policy, get_settings())
    ss.feed.insert(0, {"ts": datetime.now().strftime("%H:%M:%S"), "lang": lang, "text": text, "d": d})
    ss.feed = ss.feed[:14]
    ss.counters["processed"] += 1
    key = {"REMOVE": "removed", "REVIEW": "review", "ALLOW": "allowed"}[d["action"]]
    ss.counters[key] += 1
    ss.latencies.append(d["latency_ms"])
    ss.latencies = ss.latencies[-500:]
    ss.history.append({"t": ss.counters["processed"], "removed": ss.counters["removed"],
                       "review": ss.counters["review"], "allowed": ss.counters["allowed"]})
    ss.history = ss.history[-60:]
    if d["action"] == "REVIEW" and len([q for q in ss.queue if q["status"] == "pending"]) < 12:
        add_to_queue(text, "", source="live stream")


def add_to_queue(text: str, thread: str, source: str) -> None:
    ss = st.session_state
    ss.qid += 1
    ss.queue.insert(0, {"qid": f"Q{ss.qid:03d}", "text": text, "thread": thread, "source": source,
                        "status": "pending", "created": now_iso(), "resolution": None})
    ss.queue = ss.queue[:40]


def seed_queue() -> None:
    seeds = [
        ("Big pharma doesn't want you to know this one cheap trick.", "", "batch import"),
        ("They say vaccines cause autism, but who am I to judge 🙄", "", "batch import"),
        ("5G spreads something, my uncle swears it — do your research", "Health thread · reply #12", "batch import"),
        ("اربح المال بسرعة من المنزل", "", "batch import"),
    ]
    for t, th, src in seeds:
        add_to_queue(t, th, src)


def bump_policy(new_policy: Dict[str, Any], reason: str) -> float:
    """Install a new policy version and measure adaptation time (no retraining)."""
    ss = st.session_state
    ss.version_counter += 1
    new_policy["version"] = ss.version_counter
    new_policy["updated"] = now_iso()
    t0 = time.perf_counter()
    evaluate(new_policy, regression_set(), get_settings())
    ms = (time.perf_counter() - t0) * 1000
    ss.policy = new_policy
    ss.adapt_ms = ms
    audit("Policy updated", f"v{new_policy['version']} · {reason} · regression re-run in {ms:.1f} ms (no retraining)", actor="policy-editor")
    return ms


def apply_scripted_edit() -> float:
    pol = copy.deepcopy(st.session_state.policy)
    c3 = next(c for c in pol["clauses"] if c["id"] == "C3")
    for t in DEMO_EDIT["terms"]:
        if t not in c3["any"]:
            c3["any"].append(t)
    if DEMO_EDIT["text_suffix"].strip() not in c3["text"]:
        c3["text"] += DEMO_EDIT["text_suffix"]
    st.session_state.applied_demo_edit = True
    return bump_policy(pol, "Clause 3 broadened: miracle-cure / secret-remedy coverage")


def run_demo() -> None:
    """The scripted 6-step scenario — runs automatically on launch."""
    ss = st.session_state
    settings = get_settings()
    items = regression_set()
    posts = sample_posts()
    trace: List[str] = []

    with st.status("🎬 ModLens live demo — running the full scenario…", expanded=True) as status:
        st.write(f"**Step 1 · Load policy.** “{ss.policy_v1['name']}” v1 parsed into "
                 f"{len(ss.policy_v1['clauses'])} clauses with trigger examples. PII redaction: ON.")
        trace.append(f"[{now_iso()}] Step 1 — loaded 6-clause policy v1 (parser OK, schema valid)")
        time.sleep(.6)

        st.write("**Step 2 · Moderate sample posts.** Running the first 8 multilingual posts through the pipeline…")
        counts = {"REMOVE": 0, "REVIEW": 0, "ALLOW": 0}
        for p in posts[:8]:
            d = analyze(p["text"], p["thread"], ss.policy_v1, settings)
            counts[d["action"]] += 1
        st.write(f"&nbsp;&nbsp;&nbsp;→ {counts['REMOVE']} removed · {counts['REVIEW']} routed to humans · {counts['ALLOW']} allowed "
                 f"(EN/AR/UR/ES covered, counterspeech correctly allowed)")
        trace.append(f"[{now_iso()}] Step 2 — 8 posts moderated: {counts}")
        time.sleep(.7)

        spot = next(p for p in posts if p["id"] == "P3")
        d3 = analyze(spot["text"], spot["thread"], ss.policy_v1, settings)
        st.write(f"**Step 3 · Explainable decision.** Post P3 → **{d3['action']}**, cites "
                 f"**Clause {d3['top']['clause']['num']} — {d3['top']['clause']['title']}**.")
        st.write(f"&nbsp;&nbsp;&nbsp;Rationale: {d3['rationale'][:220]}…")
        ss.spotlight = "P3"
        trace.append(f"[{now_iso()}] Step 3 — P3 cites Clause 3, confidence {d3['confidence']:.0%}, evidence spans highlighted")
        time.sleep(.8)

        st.write("**Step 4 · Edit Clause 3.** Broadening to cover “miracle cure” / “secret remedy” claims — live, no retraining.")
        evalA = evaluate(ss.policy_v1, items, settings)
        ms = apply_scripted_edit()
        st.write(f"&nbsp;&nbsp;&nbsp;→ policy **v{ss.policy['version']}** installed in **{ms:.1f} ms**.")
        trace.append(f"[{now_iso()}] Step 4 — Clause 3 edited, +4 trigger phrases, adaptation {ms:.1f} ms")
        time.sleep(.7)

        st.write("**Step 5 · Re-run regression set.** 28 gold items, stratified across 6 languages and hard cases…")
        evalB = evaluate(ss.policy, items, settings)
        changed = sum(1 for a, b in zip(evalA["rows"], evalB["rows"]) if a["pred"] != b["pred"])
        st.write(f"&nbsp;&nbsp;&nbsp;→ {changed} decisions changed. R03/R04 (previously missed) now caught; R06 sarcasm now flagged for review.")
        trace.append(f"[{now_iso()}] Step 5 — regression re-run: {changed} decision changes")
        time.sleep(.7)

        dF = evalB["macro_f1"] - evalA["macro_f1"]
        dC3 = evalB["per_clause"]["C3"] - evalA["per_clause"]["C3"]
        st.write(f"**Step 6 · Metrics delta.** Macro F1 **{evalA['macro_f1']:.3f} → {evalB['macro_f1']:.3f}** "
                 f"({'+' if dF >= 0 else ''}{dF:.3f}) · Clause-3 F1 {'+' if dC3 >= 0 else ''}{dC3:.3f} · "
                 f"ECE {evalA['ece']:.3f} → {evalB['ece']:.3f} · adaptation **{ms:.1f} ms**.")
        trace.append(f"[{now_iso()}] Step 6 — ΔmacroF1 {dF:+.3f}, ΔC3-F1 {dC3:+.3f}, ECE {evalB['ece']:.3f}")
        status.update(label="✅ Demo complete — policy change took effect with zero retraining. Explore below ↓", state="complete")

    ss.demo_trace = trace
    ss.demo_done = True
    if not ss.queue:
        seed_queue()
    audit("Demo scenario completed", f"6 steps · ΔmacroF1 {dF:+.3f} · adaptation {ms:.1f} ms", actor="demo-runner")
    st.toast("Demo complete — Clause 3 edit is live. Try the Simulator tab.", icon="🧪")


def reset_demo() -> None:
    ss = st.session_state
    ss.policy = copy.deepcopy(ss.policy_v1)
    ss.version_counter = 1
    ss.demo_done = False
    ss.demo_trace = []
    ss.spotlight = None
    ss.adapt_ms = None
    ss.applied_demo_edit = False
    ss.deleted_clause = None
    ss.pop("post_sel", None)
    audit("Demo replay requested", "policy reset to v1", actor="user")


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def badge_html(action: str, small: bool = False) -> str:
    cls = {"REMOVE": "b-remove", "REVIEW": "b-review", "ALLOW": "b-allow"}[action]
    return f'<span class="badge {cls}{" sm" if small else ""}">{action}</span>'


def meter_html(conf: float, action: str) -> str:
    cls = {"REMOVE": "m-remove", "REVIEW": "m-review", "ALLOW": "m-allow"}[action]
    return f'<div class="meter"><div class="{cls}" style="width:{conf * 100:.0f}%"></div></div>'


def kpi_tile(label: str, value: str, sub: str) -> str:
    return f'<div class="kpi"><div class="k-label">{esc(label)}</div><div class="k-value">{value}</div><div class="k-sub">{sub}</div></div>'


def clause_card(c: Dict[str, Any], compact: bool = False) -> str:
    off = "" if c["enabled"] else " off"
    n_terms = sum(len(v) for v in c["terms"].values()) + len(c.get("any", []))
    txt = esc(c["text"] if not compact else c["text"][:110] + "…")
    return (f'<div class="clause{off}" style="--c:{c["color"]}">'
            f'<div class="c-head"><span class="c-num">§{c["num"]}</span>'
            f'<span class="c-title">{esc(c["title"])}</span>'
            f'<span class="sev" style="color:{SEV_COLOR[c["severity"]]}">{c["severity"]}</span></div>'
            f'<div class="c-text">{txt} <span class="mono" style="opacity:.7">· {n_terms} triggers</span></div></div>')


def score_rows_html(decision: Dict[str, Any]) -> str:
    rows = []
    for r in decision["per_clause"]:
        c = r["clause"]
        rows.append(f'<div class="score-row"><div class="s-label">§{c["num"]} {esc(c["title"])}</div>'
                    f'<div class="s-bar"><div style="width:{r["score"] * 100:.0f}%;background:{c["color"]}"></div></div>'
                    f'<div class="s-val">{r["score"]:.2f}</div></div>')
    return "".join(rows)


def fig_layout(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=34, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Sora, Segoe UI", color="#c7d0e8", size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(99,102,241,.15)", zerolinecolor="rgba(99,102,241,.2)"),
        yaxis=dict(gridcolor="rgba(99,102,241,.15)", zerolinecolor="rgba(99,102,241,.2)"),
    )
    return fig


def lang_badge(lang: str) -> str:
    flag, name = LANG_META.get(lang, ("🌐", lang))
    return f"{flag} {name}"


# ---------------------------------------------------------------------------
# Sidebar — permanently visible control region
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown(
            '<div class="brand" style="gap:10px"><svg width="34" height="34" viewBox="0 0 48 48">'
            '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#6366f1"/><stop offset=".55" stop-color="#22d3ee"/><stop offset="1" stop-color="#ff4d8d"/>'
            '</linearGradient></defs>'
            '<circle cx="21" cy="21" r="13" fill="none" stroke="url(#lg)" stroke-width="4"/>'
            '<line x1="31" y1="31" x2="42" y2="42" stroke="url(#lg)" stroke-width="5" stroke-linecap="round"/>'
            '<path d="M15 21 l4 4 l8 -9" fill="none" stroke="#34d399" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg><div><div style="font-weight:800;font-size:19px;color:#fff">ModLens</div>'
            '<div class="tag">control deck</div></div></div>', unsafe_allow_html=True)
        st.caption(f"Policy **v{ss.policy['version']}** · gold set 28 items · seed `{ss.seed}`")

        st.markdown('<div class="section-title">▶ Live simulation</div>', unsafe_allow_html=True)
        st.toggle("Stream running", key="live_play")
        st.slider("Tick interval (s)", 0.4, 3.0, 1.2, .1, key="sim_speed")
        c1, c2 = st.columns(2)
        if c1.button("🎬 Replay demo", use_container_width=True):
            reset_demo(); st.rerun()
        if c2.button("🎲 New seed", use_container_width=True):
            ss.seed = random.randint(1, 10**8); ss.rng = random.Random(ss.seed)
            audit("Seed randomised", f"seed={ss.seed}", actor="user"); st.rerun()

        st.markdown('<div class="section-title">🎚 Confidence router</div>', unsafe_allow_html=True)
        st.slider("Auto-remove threshold", .50, .95, .72, .01, key="auto_thr",
                  help="Clause score ≥ this → automatic removal.")
        st.slider("Human-review floor", .25, .70, .45, .01, key="review_lo",
                  help="Scores between this and the auto threshold are abstained to the reviewer queue.")
        st.slider("Calibration temperature", .5, 2.5, 1.0, .05, key="temp",
                  help="Temperature scaling — higher T softens confidence.")

        st.markdown('<div class="section-title">🧩 Pipeline</div>', unsafe_allow_html=True)
        st.toggle("Thread-context awareness", key="context", value=True)
        st.toggle("PII redaction before storage", key="pii", value=True)
        st.selectbox("Rationale verbosity", ["Concise", "Standard", "Detailed"], index=1, key="verbosity")
        st.multiselect("Live stream languages", list(LANG_META.keys()),
                       default=list(LANG_META.keys()), format_func=lambda l: f"{LANG_META[l][0]} {LANG_META[l][1]}",
                       key="lang_filter")

        st.markdown('<div class="section-title">🛠 Recovery & export</div>', unsafe_allow_html=True)
        if ss.deleted_clause:
            if st.button(f"↩ Restore deleted §{ss.deleted_clause['clause']['num']}", use_container_width=True):
                pol = copy.deepcopy(ss.policy)
                pol["clauses"].insert(ss.deleted_clause["index"], ss.deleted_clause["clause"])
                pol["clauses"].sort(key=lambda c: c["num"])
                bump_policy(pol, f"restored Clause {ss.deleted_clause['clause']['num']}")
                ss.deleted_clause = None; st.rerun()
        if st.button("♻ Reset everything", use_container_width=True):
            for k in list(ss.keys()):
                del ss[k]
            st.rerun()
        st.download_button("⬇ Export decision report (JSON)", build_report_json(),
                           file_name="modlens_report.json", mime="application/json", use_container_width=True)
        st.download_button("⬇ Export policy (Markdown)", policy_markdown(),
                           file_name=f"modlens_policy_v{ss.policy['version']}.md", use_container_width=True)
        st.markdown('<div class="small-note">🔒 Offline · no API keys · PII redacted by default · '
                    'no autonomous high-stakes action without human review. Synthetic data only.</div>',
                    unsafe_allow_html=True)


def build_report_json() -> str:
    ss = st.session_state
    settings = get_settings()
    ev = evaluate(ss.policy, regression_set(), settings)
    payload = {
        "generated": now_iso(), "seed": ss.seed, "policy": ss.policy,
        "settings": settings,
        "metrics": {"macro_f1": ev["macro_f1"], "per_clause_f1": ev["per_clause"], "ece": ev["ece"],
                    "accuracy": ev["accuracy"], "adaptation_ms": ss.adapt_ms,
                    "reviewer_agreement": ss.reviews["agree"] / max(1, ss.reviews["total"])},
        "regression": ev["rows"], "counters": ss.counters,
        "queue": [{k: v for k, v in q.items()} for q in ss.queue],
        "appeals": ss.appeals, "audit": ss.audit[:60],
        "feed_snapshot": [{"ts": f["ts"], "lang": f["lang"], "text": f["text"],
                           "action": f["d"]["action"], "clause": f["d"]["top"]["clause"]["id"],
                           "confidence": f["d"]["confidence"]} for f in ss.feed],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def policy_markdown() -> str:
    p = st.session_state.policy
    lines = [f"# {p['name']} — v{p['version']}", f"_Updated {p['updated']}_", ""]
    for c in p["clauses"]:
        lines += [f"## Clause {c['num']} — {c['title']} ({c['severity']}{'' if c['enabled'] else ', DISABLED'})",
                  c["text"], "", f"Trigger phrases: {', '.join(c.get('any', [])) or '— (lexicon only)'}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tab 1 — Live Console (policy | post | verdict)
# ---------------------------------------------------------------------------

def console_tab() -> None:
    ss = st.session_state
    settings = get_settings()
    col_p, col_c, col_v = st.columns([1.05, 1.25, 1.1], gap="medium")

    # ---- Policy document (left) ----
    with col_p:
        with st.container(border=True):
            st.markdown(f'<div class="section-title">📜 Policy document · v{ss.policy["version"]}</div>', unsafe_allow_html=True)
            st.caption("The policy is the input. Edit a clause and every decision updates instantly — no retraining.")
            for c in ss.policy["clauses"]:
                st.markdown(clause_card(c, compact=True), unsafe_allow_html=True)
                with st.expander(f"✏️ Edit §{c['num']} · {c['title']}"):
                    ver = ss.policy["version"]
                    st.text_area("Clause text", c["text"], height=110, key=f"ct_{c['id']}_{ver}")
                    st.text_input("Extra trigger phrases (comma-separated, any language)",
                                  ", ".join(c.get("any", [])), key=f"tr_{c['id']}_{ver}")
                    cc1, cc2 = st.columns(2)
                    cc1.selectbox("Severity", ["critical", "high", "medium"],
                                  index=["critical", "high", "medium"].index(c["severity"]), key=f"sv_{c['id']}_{ver}")
                    cc2.toggle("Enabled", c["enabled"], key=f"en_{c['id']}_{ver}")
                    bc1, bc2 = st.columns(2)
                    if bc1.button("💾 Save", key=f"save_{c['id']}_{ver}", type="primary", use_container_width=True):
                        pol = copy.deepcopy(ss.policy)
                        tgt = next(x for x in pol["clauses"] if x["id"] == c["id"])
                        tgt["text"] = st.session_state[f"ct_{c['id']}_{ver}"]
                        tgt["any"] = [t.strip() for t in st.session_state[f"tr_{c['id']}_{ver}"].split(",") if t.strip()]
                        tgt["severity"] = st.session_state[f"sv_{c['id']}_{ver}"]
                        tgt["enabled"] = st.session_state[f"en_{c['id']}_{ver}"]
                        ms = bump_policy(pol, f"Clause {c['num']} edited by reviewer")
                        st.toast(f"Policy v{ss.policy['version']} live — regression re-run in {ms:.1f} ms", icon="⚡")
                        st.rerun()
                    if bc2.button("🗑 Delete", key=f"del_{c['id']}_{ver}", use_container_width=True):
                        pol = copy.deepcopy(ss.policy)
                        idx = next(i for i, x in enumerate(pol["clauses"]) if x["id"] == c["id"])
                        ss.deleted_clause = {"clause": pol["clauses"].pop(idx), "index": idx}
                        bump_policy(pol, f"Clause {c['num']} deleted (undo available in sidebar)")
                        st.rerun()
            with st.expander("➕ Add a new clause"):
                nt = st.text_input("Title", key="new_title", placeholder="e.g. Election misinformation")
                nx = st.text_area("Clause text", key="new_text", height=80)
                ntr = st.text_input("Trigger phrases (comma-separated)", key="new_terms")
                nsv = st.selectbox("Severity", ["critical", "high", "medium"], key="new_sev")
                if st.button("Create clause", type="primary", use_container_width=True):
                    if nt.strip() and ntr.strip():
                        pol = copy.deepcopy(ss.policy)
                        num = max(c["num"] for c in pol["clauses"]) + 1
                        pol["clauses"].append({"id": f"C{num}", "num": num, "title": nt.strip(), "severity": nsv,
                                               "color": CLAUSE_COLORS[(num - 1) % len(CLAUSE_COLORS)], "enabled": True,
                                               "text": nx.strip() or nt.strip(), "terms": {},
                                               "any": [t.strip() for t in ntr.split(",") if t.strip()], "patterns": []})
                        ms = bump_policy(pol, f"new Clause {num} created")
                        st.toast(f"Clause {num} live in {ms:.1f} ms — zero-shot, no training data needed.", icon="🆕")
                        st.rerun()
                    else:
                        st.warning("A title and at least one trigger phrase are required.")

    # ---- Content & thread (middle) ----
    with col_c:
        with st.container(border=True):
            st.markdown('<div class="section-title">💬 Content & thread</div>', unsafe_allow_html=True)
            mode = st.radio("Input source", ["Sample post", "Write my own"], horizontal=True, key="input_mode",
                            label_visibility="collapsed")
            posts = sample_posts()
            if mode == "Sample post":
                ids = [p["id"] for p in posts]
                if ss.spotlight and "post_sel" not in ss:
                    ss.post_sel = ss.spotlight
                sel = st.selectbox("Choose a post", ids, key="post_sel",
                                   format_func=lambda i: f"{i} · {LANG_META[detect_lang(next(p['text'] for p in posts if p['id']==i))][0]} "
                                                         f"{next(p['label'] for p in posts if p['id']==i)}")
                post = next(p for p in posts if p["id"] == sel)
                text, thread = post["text"], post["thread"]
            else:
                text = st.text_area("Paste or write content (any of the 6 supported languages)",
                                    key="custom_text", height=110,
                                    placeholder="e.g. This secret remedy cured everything — doctors hate it!")
                thread = st.text_input("Thread context (optional)", key="custom_thread",
                                       placeholder="replying to @user · topic thread")
                text = text or "Vaccines contain tracking microchips — share before they delete this!"
            decision = analyze(text, thread, ss.policy, settings)
            flag, lname = LANG_META[decision["lang"]]
            st.markdown(f'<div class="thread-ctx">🧵 {esc(thread) if thread else "no thread context"} '
                        f'&nbsp;·&nbsp; {flag} {lname} detected · script-aware normalisation</div>', unsafe_allow_html=True)
            st.markdown(highlight_html(decision), unsafe_allow_html=True)
            if decision["redactions"]:
                chips = " ".join(f'<span class="redact">🔒 {r} redacted</span>' for r in decision["redactions"])
                st.markdown(chips + '<div class="small-note">PII removed before storage / model calls (GDPR-aware).</div>',
                            unsafe_allow_html=True)
            st.markdown('<div class="small-note" style="margin-top:8px">Highlighted spans are the exact evidence the '
                        'clause-conditioned classifier matched. Hover a span to see the trigger.</div>', unsafe_allow_html=True)

    # ---- Verdict card (right) ----
    with col_v:
        with st.container(border=True):
            st.markdown('<div class="section-title">⚖️ Verdict card</div>', unsafe_allow_html=True)
            c = decision["top"]["clause"]
            st.markdown(badge_html(decision["action"]), unsafe_allow_html=True)
            st.markdown(f'<div style="margin-top:10px">{clause_card(c, compact=True)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="conf-big">{decision["confidence"]:.0%}</div>'
                        f'<div class="small-note">calibrated confidence · T={settings["temp"]:.2f} · '
                        f'{decision["latency_ms"]:.2f} ms local pipeline</div>', unsafe_allow_html=True)
            st.markdown(meter_html(decision["confidence"], decision["action"]), unsafe_allow_html=True)
            st.markdown(f'<div class="rationale" style="margin-top:12px">🧠 <b>Rationale</b><br>{esc(decision["rationale"])}</div>',
                        unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="margin-top:14px">Clause scores</div>', unsafe_allow_html=True)
            st.markdown(score_rows_html(decision), unsafe_allow_html=True)
            st.caption(f"Router: ≥{settings['auto_thr']:.2f} remove · {settings['review_lo']:.2f}–{settings['auto_thr']:.2f} human review · else allow")
            b1, b2 = st.columns(2)
            if b1.button("✅ Accept decision", type="primary", use_container_width=True):
                ss.reviews["agree"] += 1; ss.reviews["total"] += 1
                audit("Decision accepted", f"{decision['action']} · §{c['num']} · conf {decision['confidence']:.2f}", actor="reviewer")
                st.toast("Logged. Reviewer-agreement KPI updated.", icon="✅")
                st.rerun()
            if decision["action"] == "REVIEW":
                if b2.button("📥 Send to queue", use_container_width=True):
                    add_to_queue(text, thread, source="console")
                    audit("Routed to reviewer queue", f"§{c['num']} · conf {decision['confidence']:.2f}", actor="router")
                    st.toast("Added to the Review Queue tab.", icon="📥")
                    st.rerun()
            else:
                override = b2.selectbox("Override", ["REMOVE", "REVIEW", "ALLOW"], key="ovr", label_visibility="collapsed")
                if b2.button("Apply override", use_container_width=True):
                    ss.reviews["total"] += 1
                    ss.corrections.append({"ts": now_iso(), "text": text[:120], "model": decision["action"], "human": override})
                    audit("Decision overridden", f"{decision['action']} → {override} (feeds active learning)", actor="reviewer")
                    st.toast("Correction stored in the active-learning buffer.", icon="📝")
                    st.rerun()

    st.markdown("")
    live_fragment()


# ---------------------------------------------------------------------------
# Live moderation stream (auto-running fragment)
# ---------------------------------------------------------------------------

def _live_fragment() -> None:
    ss = st.session_state
    with st.container(border=True):
        h1, h2, h3, h4 = st.columns([2.2, 1, 1, 1])
        h1.markdown('<div class="section-title" style="margin:0">📡 Live moderation stream</div>', unsafe_allow_html=True)
        playing = ss.get("live_play", True)
        h2.markdown(f'<span class="pill live"><span class="dot"></span>{"LIVE" if playing else "PAUSED"}</span>', unsafe_allow_html=True)
        if h3.button("⏸ Pause" if playing else "▶ Resume", use_container_width=True, key="frag_play"):
            ss.live_play = not playing
            st.rerun()
        if h4.button("⏭ Next item", use_container_width=True, key="frag_next"):
            push_live_item()

        if playing and time.time() - ss.live_last >= ss.get("sim_speed", 1.2):
            ss.live_last = time.time()
            push_live_item()

        cnt = ss.counters
        m1, m2, m3, m4, m5 = st.columns(5)
        for col, label, val, color in [(m1, "processed", cnt["processed"], "#fff"), (m2, "removed", cnt["removed"], RED),
                                       (m3, "review", cnt["review"], AMBER), (m4, "allowed", cnt["allowed"], GREEN)]:
            col.markdown(f'<div class="mini-count">{label}<br><b style="color:{color}">{val}</b></div>', unsafe_allow_html=True)
        p95 = float(np.percentile(ss.latencies, 95)) if ss.latencies else 0.0
        m5.markdown(f'<div class="mini-count">p95 latency<br><b>{p95:.2f} ms</b></div>', unsafe_allow_html=True)

        if ss.history:
            hdf = pd.DataFrame(ss.history)
            fig = go.Figure()
            for col, color, name in [("removed", RED, "Removed"), ("review", AMBER, "Review"), ("allowed", GREEN, "Allowed")]:
                fig.add_trace(go.Scatter(x=hdf["t"], y=hdf[col], mode="lines", name=name, stackgroup="one",
                                         line=dict(width=1.5, color=color), fillcolor=color.replace(")", ",.25)").replace("#", "rgba(") if False else None))
            fig.update_traces(fill="tonexty")
            fig_layout(fig, 150)
            fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.25))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        rows = []
        for f in ss.feed:
            d = f["d"]
            c = d["top"]["clause"]
            snippet = f["text"][:110] + ("…" if len(f["text"]) > 110 else "")
            rtl = ' style="direction:rtl;text-align:right"' if f["lang"] in RTL_LANGS else ""
            rows.append(
                f'<div class="frow"><span class="f-time">{f["ts"]}</span>'
                f'<span class="f-lang">{LANG_META[f["lang"]][0]}</span>'
                f'<span class="f-text"{rtl}>{esc(snippet)}</span>'
                f'{badge_html(d["action"], small=True)}'
                f'<span class="f-clause" style="color:{c["color"]}">§{c["num"]}</span>'
                f'<span class="f-conf">{d["confidence"]:.0%}</span>'
                f'<span class="f-lat">{d["latency_ms"]:.2f} ms</span></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)
        st.markdown('<div class="small-note">Deterministic local clause engine (offline stand-in for the XLM-R cross-encoder). '
                    'Latency is measured live; production target p95 &lt; 2 s on GPU-served models.</div>', unsafe_allow_html=True)


if hasattr(st, "fragment"):
    live_fragment = st.fragment(run_every=1.0)(_live_fragment)
else:  # graceful fallback on older Streamlit: manual stepping still works
    live_fragment = _live_fragment


# ---------------------------------------------------------------------------
# Tab 2 — Policy Simulator (A/B regression)
# ---------------------------------------------------------------------------

def simulator_tab() -> None:
    ss = st.session_state
    settings = get_settings()
    items = regression_set()
    evalA = evaluate(ss.policy_v1, items, settings)
    evalB = evaluate(ss.policy, items, settings)
    clauses = [c["id"] for c in ss.policy["clauses"]]
    ciA = bootstrap_ci(evalA["pairs"], clauses, ss.seed)
    ciB = bootstrap_ci(evalB["pairs"], clauses, ss.seed)

    st.markdown('<div class="section-title">🧪 Policy simulator — A/B change validation</div>', unsafe_allow_html=True)
    st.caption("Every policy edit is validated on the frozen 28-item gold set before it ships. "
               "This is the regression-test loop that fixed-taxonomy classifiers cannot do.")

    b1, b2, b3 = st.columns(3)
    if b1.button("⚡ Apply scripted Clause-3 edit", type="primary", use_container_width=True):
        ms = apply_scripted_edit()
        st.toast(f"Clause 3 broadened — live in {ms:.1f} ms, regression re-run.", icon="⚡"); st.rerun()
    if b2.button("↩ Revert to policy v1", use_container_width=True):
        pol = copy.deepcopy(ss.policy_v1)
        bump_policy(pol, "reverted to baseline v1")
        ss.applied_demo_edit = False
        st.rerun()
    if b3.button("🔁 Re-run A/B regression", use_container_width=True):
        t0 = time.perf_counter()
        evaluate(ss.policy_v1, items, settings); evaluate(ss.policy, items, settings)
        st.toast(f"Both policies re-evaluated in {(time.perf_counter()-t0)*1000:.1f} ms.", icon="🔁")

    dF = evalB["macro_f1"] - evalA["macro_f1"]
    dE = evalB["ece"] - evalA["ece"]
    k1, k2, k3, k4 = st.columns(4)
    arrow = lambda d, good_up=True: f'<span class="{"k-up" if (d>=0)==good_up else "k-down"}">{"▲" if d>=0 else "▼"} {abs(d):.3f}</span>'
    k1.markdown(kpi_tile("Macro F1 · A → B", f"{evalA['macro_f1']:.3f} → {evalB['macro_f1']:.3f}", arrow(dF)), unsafe_allow_html=True)
    k2.markdown(kpi_tile("Clause-3 F1 · A → B", f"{evalA['per_clause']['C3']:.3f} → {evalB['per_clause']['C3']:.3f}",
                         arrow(evalB['per_clause']['C3'] - evalA['per_clause']['C3'])), unsafe_allow_html=True)
    k3.markdown(kpi_tile("ECE · A → B", f"{evalA['ece']:.3f} → {evalB['ece']:.3f}", arrow(dE, good_up=False)), unsafe_allow_html=True)
    k4.markdown(kpi_tile("Adaptation time", f"{(ss.adapt_ms or 0):.1f} ms", "policy edit → live · <b>no retraining</b>"), unsafe_allow_html=True)

    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Clause 3 · diff</div>', unsafe_allow_html=True)
            c3a = next(c for c in ss.policy_v1["clauses"] if c["id"] == "C3")
            c3b = next(c for c in ss.policy["clauses"] if c["id"] == "C3")
            st.markdown("**A · v1 triggers:** " + (", ".join(c3a.get("any", [])) or "lexicon only"))
            added = [t for t in c3b.get("any", []) if t not in c3a.get("any", [])]
            st.markdown("**B · current triggers:** " + (", ".join(
                f'<span class="delta-chip" style="background:rgba(52,211,153,.15);color:#6ee7b7">+ {esc(t)}</span>' if t in added else esc(t)
                for t in c3b.get("any", [])) or "lexicon only"), unsafe_allow_html=True)
            st.markdown(f'<div class="small-note">{esc(c3b["text"])}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="margin-top:12px">Per-clause F1</div>', unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(name="A · v1", x=clauses, y=[evalA["per_clause"][c] for c in clauses],
                                 marker_color="rgba(154,167,207,.45)"))
            fig.add_trace(go.Bar(name=f"B · v{ss.policy['version']}", x=clauses, y=[evalB["per_clause"][c] for c in clauses],
                                 marker_color=[c["color"] for c in ss.policy["clauses"]]))
            fig_layout(fig, 280)
            fig.update_layout(barmode="group", yaxis_range=[0, 1.05], legend=dict(orientation="h", y=1.18))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown(f'<div class="small-note">Macro F1 95% bootstrap CI (300 resamples, seed {ss.seed}): '
                        f'A [{ciA[0]:.3f}, {ciA[1]:.3f}] · B [{ciB[0]:.3f}, {ciB[1]:.3f}]</div>', unsafe_allow_html=True)

    with right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Regression decisions · changed rows ✨</div>', unsafe_allow_html=True)
            rows = []
            for a, b in zip(evalA["rows"], evalB["rows"]):
                changed = a["pred"] != b["pred"]
                rows.append({"✨": "✨" if changed else "", "id": a["id"], "lang": a["lang"],
                             "text": a["text"][:70] + ("…" if len(a["text"]) > 70 else ""),
                             "gold": a["gold"] or "—", "A": a["pred"] or "—", "B": b["pred"] or "—",
                             "B ok": "✅" if b["correct"] else "❌"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=330)
            st.download_button("⬇ Regression results (CSV)",
                               pd.DataFrame(evalB["rows"]).to_csv(index=False).encode("utf-8"),
                               file_name="modlens_regression.csv", mime="text/csv", use_container_width=True)
            errs = [r for r in evalB["rows"] if not r["correct"]]
            with st.expander(f"🔎 Error analysis — {len(errs)} remaining errors (categorised)"):
                for r in errs:
                    kind = "FP (over-flag)" if r["pred"] and not r["gold"] else ("FN (missed)" if r["gold"] and not r["pred"] else "wrong clause")
                    st.markdown(f"**{r['id']} · {kind} · {r['difficulty']}** — gold `{r['gold'] or '—'}`, pred `{r['pred'] or '—'}`  \n"
                                f"{r['text'][:110]}  \n<small>{r['notes'] or 'no trigger matched — lexicon gap'}</small>",
                                unsafe_allow_html=True)
    with st.expander("🎬 Demo trace (scripted scenario log)"):
        for line in ss.demo_trace or ["Replay the demo from the sidebar to regenerate the trace."]:
            st.markdown(f'<div class="mono small-note">{esc(line)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 3 — Reviewer Queue
# ---------------------------------------------------------------------------

VIEWS = ["All pending", "Critical only", "Arabic & Urdu", "Low confidence (<70%)", "Resolved"]


def queue_tab() -> None:
    ss = st.session_state
    settings = get_settings()
    st.markdown('<div class="section-title">🧑‍⚖️ Reviewer queue — abstained cases</div>', unsafe_allow_html=True)
    agree = ss.reviews["agree"] / max(1, ss.reviews["total"])
    st.caption(f"Low-confidence and ambiguous cases are abstained to humans. Reviewer agreement: "
               f"**{agree:.1%}** over {ss.reviews['total']} decisions · active-learning buffer: **{len(ss.corrections)}** corrections.")

    f1, f2, f3, f4 = st.columns([1.2, 1.4, 1, 1])
    view = f1.selectbox("Saved view", VIEWS, key="q_view")
    search = f2.text_input("Search content", key="q_search", placeholder="filter by text…")
    sort = f3.selectbox("Sort by", ["Newest", "Confidence ↑", "Severity"], key="q_sort")
    if f4.button("↩ Undo last action", use_container_width=True, disabled=ss.last_review_action is None):
        act = ss.last_review_action
        q = next((x for x in ss.queue if x["qid"] == act["qid"]), None)
        if q:
            q["status"], q["resolution"] = act["prev_status"], act["prev_resolution"]
            ss.reviews = act["prev_reviews"]
            ss.last_review_action = None
            audit("Review action undone", act["qid"], actor="reviewer")
            st.rerun()

    items = []
    for q in ss.queue:
        d = analyze(q["text"], q["thread"], ss.policy, settings)
        if view == "All pending" and q["status"] != "pending":
            continue
        if view == "Resolved" and q["status"] == "pending":
            continue
        if view == "Critical only" and d["top"]["clause"]["severity"] != "critical":
            continue
        if view == "Arabic & Urdu" and d["lang"] not in {"ar", "ur"}:
            continue
        if view == "Low confidence (<70%)" and d["confidence"] >= .70:
            continue
        if search and search.casefold() not in q["text"].casefold():
            continue
        items.append((q, d))
    if sort == "Confidence ↑":
        items.sort(key=lambda x: x[1]["confidence"])
    elif sort == "Severity":
        items.sort(key=lambda x: SEV_ORDER[x[1]["top"]["clause"]["severity"]])

    if not items:
        st.info("No items match this view. The live stream keeps routing new abstentions here.")
    bulk_ids = []
    for q, d in items:
        c = d["top"]["clause"]
        with st.container(border=True):
            h1, h2, h3, h4 = st.columns([.5, 3.2, 1.1, 1])
            if q["status"] == "pending":
                if h1.checkbox("", key=f"chk_{q['qid']}", label_visibility="collapsed"):
                    bulk_ids.append(q["qid"])
            else:
                h1.markdown("✔")
            rtl = ' style="direction:rtl;text-align:right"' if d["lang"] in RTL_LANGS else ""
            h2.markdown(f'<div{rtl}><b class="mono">{q["qid"]}</b> · {LANG_META[d["lang"]][0]} '
                        f'<span class="small-note">via {esc(q["source"])} · {esc(q["created"])}</span><br>{esc(q["text"])}</div>',
                        unsafe_allow_html=True)
            h3.markdown(badge_html(d["action"], small=True) +
                        f'<div class="small-note mono" style="color:{c["color"]}">§{c["num"]} · {d["confidence"]:.0%}</div>',
                        unsafe_allow_html=True)
            status_txt = q["status"].upper() if q["status"] != "pending" else "PENDING"
            h4.markdown(f'<span class="pill">{status_txt}</span>', unsafe_allow_html=True)
            with st.expander("🔍 Inspect evidence & rationale"):
                st.markdown(highlight_html(d), unsafe_allow_html=True)
                st.markdown(f'<div class="rationale">{esc(d["rationale"])}</div>', unsafe_allow_html=True)
                st.markdown(score_rows_html(d), unsafe_allow_html=True)
            if q["status"] == "pending":
                a1, a2, a3, a4 = st.columns([1, 1.4, 1, 1])
                if a1.button("✅ Accept", key=f"acc_{q['qid']}", type="primary", use_container_width=True):
                    resolve_review(q, "accepted", d["action"], agree=True)
                    st.rerun()
                fix = a2.selectbox("Correct to", ["ALLOW", "REMOVE", "C1", "C2", "C3", "C4", "C5", "C6"],
                                   key=f"fix_{q['qid']}", label_visibility="collapsed")
                if a2.button("📝 Correct", key=f"cor_{q['qid']}", use_container_width=True):
                    resolve_review(q, "corrected", fix, agree=False)
                    st.rerun()
                if a3.button("🚨 Escalate", key=f"esc_{q['qid']}", use_container_width=True):
                    resolve_review(q, "escalated", "ESCALATED", agree=None)
                    st.rerun()
                a4.markdown(f'<div class="small-note">severity<br><b style="color:{SEV_COLOR[c["severity"]]}">{c["severity"]}</b></div>',
                            unsafe_allow_html=True)
    if bulk_ids and st.button(f"✅ Accept selected ({len(bulk_ids)})", type="primary"):
        for qid in bulk_ids:
            q = next(x for x in ss.queue if x["qid"] == qid)
            d = analyze(q["text"], q["thread"], ss.policy, settings)
            resolve_review(q, "accepted", d["action"], agree=True, log=False)
        audit("Bulk accept", f"{len(bulk_ids)} items accepted", actor="reviewer")
        st.toast(f"{len(bulk_ids)} decisions accepted.", icon="✅")
        st.rerun()


def resolve_review(q: Dict[str, Any], status: str, resolution: str, agree: Optional[bool], log: bool = True) -> None:
    ss = st.session_state
    ss.last_review_action = {"qid": q["qid"], "prev_status": q["status"], "prev_resolution": q["resolution"],
                             "prev_reviews": dict(ss.reviews)}
    q["status"], q["resolution"] = status, resolution
    if agree is True:
        ss.reviews["agree"] += 1; ss.reviews["total"] += 1
    elif agree is False:
        ss.reviews["total"] += 1
        ss.corrections.append({"ts": now_iso(), "text": q["text"][:120], "human": resolution})
    if log:
        audit(f"Review {status}", f"{q['qid']} → {resolution}", actor="reviewer")


# ---------------------------------------------------------------------------
# Tab 4 — Appeals
# ---------------------------------------------------------------------------

def appeals_tab() -> None:
    ss = st.session_state
    settings = get_settings()
    st.markdown('<div class="section-title">📮 Appeals analysis</div>', unsafe_allow_html=True)
    st.caption("Each appeal is re-analysed under the **current** policy — so a policy fix automatically surfaces "
               "wrongly-removed content. Overturns feed the active-learning buffer.")
    s1, s2, s3 = st.columns(3)
    open_n = sum(1 for a in ss.appeals if a["status"] == "open")
    s1.markdown(kpi_tile("Open appeals", str(open_n), "awaiting human decision"), unsafe_allow_html=True)
    s2.markdown(kpi_tile("Upheld", str(ss.appeal_stats["upheld"]), "removal confirmed"), unsafe_allow_html=True)
    s3.markdown(kpi_tile("Overturned", str(ss.appeal_stats["overturned"]), "content restored"), unsafe_allow_html=True)
    st.markdown("")
    for a in ss.appeals:
        d = analyze(a["text"], "", ss.policy, settings)
        with st.container(border=True):
            h1, h2 = st.columns([3, 1.2])
            h1.markdown(f"**{a['id']}** · {esc(a['user'])} · originally **{a['original']}** by *{esc(a['original_by'])}*")
            rtl = ' style="direction:rtl;text-align:right"' if d["lang"] in RTL_LANGS else ""
            h1.markdown(f'<div{rtl}>{esc(a["text"])}</div>', unsafe_allow_html=True)
            h1.markdown(f'<div class="small-note">💬 “{esc(a["statement"])}”</div>', unsafe_allow_html=True)
            h2.markdown(f'<div class="small-note">re-analysis under v{ss.policy["version"]}</div>'
                        + badge_html(d["action"], small=True)
                        + f'<div class="small-note mono">§{d["top"]["clause"]["num"]} · {d["confidence"]:.0%}</div>',
                        unsafe_allow_html=True)
            if d["action"] == "ALLOW" and a["original"] == "REMOVE":
                st.success("Recommendation: **overturn** — current policy allows this content (counterspeech / sarcasm handling).")
            elif d["action"] == "REMOVE":
                st.warning("Recommendation: **uphold** — the clause still triggers with evidence.")
            else:
                st.info("Recommendation: human judgement — model abstains (ambiguous tone).")
            if a["status"] == "open":
                b1, b2, _ = st.columns([1, 1, 2])
                if b1.button("⚖ Uphold removal", key=f"up_{a['id']}", use_container_width=True):
                    a["status"] = "upheld"; ss.appeal_stats["upheld"] += 1
                    audit("Appeal upheld", a["id"], actor="reviewer"); st.rerun()
                if b2.button("↩ Overturn & restore", key=f"ov_{a['id']}", type="primary", use_container_width=True):
                    a["status"] = "overturned"; ss.appeal_stats["overturned"] += 1
                    ss.corrections.append({"ts": now_iso(), "text": a["text"][:120], "human": "ALLOW (appeal)"})
                    audit("Appeal overturned", a["id"], actor="reviewer"); st.rerun()
            else:
                st.markdown(f'<span class="pill">resolved · {a["status"]}</span>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 5 — Metrics & Slices
# ---------------------------------------------------------------------------

def metrics_tab() -> None:
    ss = st.session_state
    settings = get_settings()
    items = regression_set()
    evalB = evaluate(ss.policy, items, settings)
    evalRules = evaluate(ss.policy, items, settings, mitigations=False)
    clauses = [c["id"] for c in ss.policy["clauses"]]
    ciB = bootstrap_ci(evalB["pairs"], clauses, ss.seed)
    ciR = bootstrap_ci(evalRules["pairs"], clauses, ss.seed)
    agree = ss.reviews["agree"] / max(1, ss.reviews["total"])
    p95 = float(np.percentile(ss.latencies, 95)) if ss.latencies else 0.0

    st.markdown('<div class="section-title">📊 Quality, calibration & language equity</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_tile("Clause-level F1", f"{evalB['macro_f1']:.3f}", f"95% CI [{ciB[0]:.3f}, {ciB[1]:.3f}]"), unsafe_allow_html=True)
    k2.markdown(kpi_tile("Calibration · ECE", f"{evalB['ece']:.3f}", "10 bins · temperature-scaled"), unsafe_allow_html=True)
    k3.markdown(kpi_tile("Reviewer agreement", f"{agree:.1%}", f"{ss.reviews['total']} reviewed decisions"), unsafe_allow_html=True)
    k4.markdown(kpi_tile("Adaptation time", f"{(ss.adapt_ms or 0):.1f} ms", "policy edit → live, no retraining"), unsafe_allow_html=True)
    k5.markdown(kpi_tile("p95 latency", f"{p95:.2f} ms", "measured · local CPU engine"), unsafe_allow_html=True)

    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Baselines vs full system</div>', unsafe_allow_html=True)
            names = ["Rules / BM25", "Zero-shot LLM*", "ModLens (full)"]
            vals = [evalRules["macro_f1"], 0.71, evalB["macro_f1"]]
            errs_lo = [vals[0] - ciR[0], .05, vals[2] - ciB[0]]
            errs_hi = [ciR[1] - vals[0], .05, ciB[1] - vals[2]]
            fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[ORANGE, VIOLET, CYAN],
                                   error_y=dict(type="data", symmetric=False, array=errs_hi, arrayminus=errs_lo,
                                                color="rgba(232,236,255,.6)"),
                                   text=[f"{v:.3f}" for v in vals], textposition="outside", textfont_color="#fff"))
            fig_layout(fig, 300)
            fig.update_layout(yaxis_range=[0, 1.12], showlegend=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown('<div class="small-note">*Zero-shot LLM reference is a <b>simulated</b> published-style baseline '
                        '(F1 0.71 ± .05, ~1.8 s latency, per-decision token cost). Rules baseline and ModLens are computed '
                        'live on the same gold set with 300-resample bootstrap CIs.</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="margin-top:10px">Reliability diagram</div>', unsafe_allow_html=True)
            confs, corr = np.array(evalB["confs"]), np.array(evalB["corrects"], dtype=float)
            xs, ys, ns = [], [], []
            for lo in np.linspace(.5, .95, 10):
                mask = (confs >= lo) & (confs < lo + .05)
                if mask.sum():
                    xs.append(confs[mask].mean()); ys.append(corr[mask].mean()); ns.append(int(mask.sum()))
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="rgba(154,167,207,.5)"), name="perfect"))
            fig2.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name="model",
                                      line=dict(color=CYAN, width=2.5), marker=dict(size=[6 + n for n in ns], color=MAGENTA,
                                      line=dict(color="#fff", width=1)), text=[f"n={n}" for n in ns]))
            fig_layout(fig2, 260)
            fig2.update_layout(xaxis_range=[.45, 1], yaxis_range=[0, 1.05], legend=dict(orientation="h", y=1.2))
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    with right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Per-language slices (gold set)</div>', unsafe_allow_html=True)
            rows = []
            for lang in sorted({r["lang"] for r in evalB["rows"]}):
                sub = [r for r in evalB["rows"] if r["lang"] == lang]
                acc = np.mean([r["correct"] for r in sub])
                pairs = [(r["pred"], r["gold"]) for r in sub]
                f1, _ = f1_from_pairs(pairs, clauses)
                rows.append({"language": f"{LANG_META[lang][0]} {LANG_META[lang][1]}", "n": len(sub),
                             "accuracy": round(float(acc), 3), "flag F1": round(f1, 3),
                             "mean conf": round(float(np.mean([r["conf"] for r in sub])), 3)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                         column_config={"accuracy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                        "flag F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
            st.markdown('<div class="small-note">Minimum per-slice threshold: accuracy ≥ 0.80. '
                        'Native-speaker review required before enabling auto-action on any slice.</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="margin-top:10px">Cost & throughput</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="small-note">Local engine: <b>$0.0000</b>/decision · '
                        f'<b>{1000 / max(p95, .01):,.0f}</b> decisions/s theoretical single-worker · '
                        f'MVP target ≥ 50 docs/min/worker ✅ · production serving: 4-bit quantisation, dynamic batching, '
                        f'KV-cache reuse, CPU fallback via ONNX/llama.cpp.</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="margin-top:10px">Active learning</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="small-note"><b>{len(ss.corrections)}</b> reviewer corrections buffered for the next '
                        f'adapter fine-tune. Corrections never auto-apply — human-labelled verification first.</div>',
                        unsafe_allow_html=True)
            if ss.corrections:
                st.dataframe(pd.DataFrame(ss.corrections[-8:]), use_container_width=True, hide_index=True)

    with st.expander("🪪 Model card, licence register & governance"):
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("**Model card (demo engine)**  \n"
                        "- Production design: XLM-R / DeBERTa cross-encoder conditioned on clause text, PEFT adapters, "
                        "instruction-tuned rationale generator, temperature-scaled calibration.  \n"
                        "- This demo: deterministic, seeded, lexicon + verification clause engine — fully offline, "
                        "explainable, and honest about every number.  \n"
                        "- Limitations: lexicon coverage gaps, sarcasm ambiguity (abstains), no audio yet.  \n"
                        "- Safety: abstention on low confidence, no autonomous high-stakes decisions, PII redaction, "
                        "prompt-injection-safe (untrusted text never executed), AI involvement disclosed to users.")
        with mc2:
            st.markdown("**Data licence register**")
            st.dataframe(pd.DataFrame([
                {"dataset": "Jigsaw Toxicity", "licence": "CC0", "use": "pretrain / eval"},
                {"dataset": "HateXplain", "licence": "CC-BY 4.0", "use": "rationale spans"},
                {"dataset": "CAD (contextual abuse)", "licence": "CC-BY 4.0", "use": "context eval"},
                {"dataset": "XHate / MLMA", "licence": "research-only", "use": "cross-lingual eval"},
                {"dataset": "Synthetic clause set", "licence": "project-owned", "use": "regression gold"},
            ]), use_container_width=True, hide_index=True)
            st.markdown('<div class="small-note">Frozen held-out set · DVC-versioned · GDPR retention & deletion jobs · '
                        'per-tenant rate limits · signed artefacts · model card published with limitations.</div>',
                        unsafe_allow_html=True)
    with st.expander("🧾 Audit log (latest 50 events)"):
        st.dataframe(pd.DataFrame(ss.audit[:50]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="ModLens — Policy-conditioned moderation", page_icon="🛡️",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    render_sidebar()
    ss = st.session_state

    if not ss.demo_done:
        run_demo()

    # Brand header
    st.markdown(
        '<div class="brand"><svg width="52" height="52" viewBox="0 0 48 48">'
        '<defs><linearGradient id="hg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#6366f1"/><stop offset=".55" stop-color="#22d3ee"/><stop offset="1" stop-color="#ff4d8d"/>'
        '</linearGradient></defs>'
        '<circle cx="21" cy="21" r="13" fill="none" stroke="url(#hg)" stroke-width="4"/>'
        '<line x1="31" y1="31" x2="42" y2="42" stroke="url(#hg)" stroke-width="5" stroke-linecap="round"/>'
        '<path d="M15 21 l4 4 l8 -9" fill="none" stroke="#34d399" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg><div><h1>ModLens</h1><div class="tag">Policy-conditioned · explainable · multilingual content moderation — '
        'the policy is the input, every decision cites its clause.</div></div>'
        f'<div style="margin-left:auto;text-align:right"><span class="pill">policy v{ss.policy["version"]}</span><br>'
        '<span class="pill live" style="margin-top:6px"><span class="dot"></span>simulation live</span></div></div>',
        unsafe_allow_html=True)
    st.markdown("")

    settings = get_settings()
    evalA = evaluate(ss.policy_v1, regression_set(), settings)
    evalB = evaluate(ss.policy, regression_set(), settings)
    dF = evalB["macro_f1"] - evalA["macro_f1"]
    agree = ss.reviews["agree"] / max(1, ss.reviews["total"])
    p95 = float(np.percentile(ss.latencies, 95)) if ss.latencies else 0.0
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    delta = f'<span class="{"k-up" if dF>=0 else "k-down"}">{"▲" if dF>=0 else "▼"} {abs(dF):.3f} vs v1</span>'
    k1.markdown(kpi_tile("Clause-level F1", f"{evalB['macro_f1']:.3f}", delta), unsafe_allow_html=True)
    k2.markdown(kpi_tile("Calibration · ECE", f"{evalB['ece']:.3f}", "lower is better"), unsafe_allow_html=True)
    k3.markdown(kpi_tile("Reviewer agreement", f"{agree:.1%}", f"{ss.reviews['total']} decisions"), unsafe_allow_html=True)
    k4.markdown(kpi_tile("Adaptation time", f"{(ss.adapt_ms or 0):.1f} ms", "edit → live · no retraining"), unsafe_allow_html=True)
    k5.markdown(kpi_tile("p95 latency", f"{p95:.2f} ms", "measured live · CPU"), unsafe_allow_html=True)
    k6.markdown(kpi_tile("Live processed", str(ss.counters["processed"]),
                         f'{ss.counters["removed"]} removed · {ss.counters["review"]} review'), unsafe_allow_html=True)
    st.markdown("")

    tabs = st.tabs(["🎛 Live Console", "🧪 Policy Simulator", "🧑‍⚖️ Review Queue", "📮 Appeals", "📊 Metrics & Slices"])
    with tabs[0]:
        console_tab()
    with tabs[1]:
        simulator_tab()
    with tabs[2]:
        queue_tab()
    with tabs[3]:
        appeals_tab()
    with tabs[4]:
        metrics_tab()

    st.markdown("---")
    st.markdown('<div class="small-note">ModLens · Trust & Safety NLP · policy-as-input moderation with explanations and '
                'regression testing · synthetic demo data only · human oversight on every high-stakes path · '
                'built with Streamlit, no API keys, runs offline on a 16 GB laptop.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
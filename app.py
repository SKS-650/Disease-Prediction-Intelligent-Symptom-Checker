"""
app.py  —  MediAI Disease Prediction Platform
Premium Streamlit UI  |  Version 2.0.0
"""
from __future__ import annotations
import os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.utils import (
    COMPARISON_PATH, MLP_HISTORY_PATH, MLP_RESULTS_PATH,
    PROJECT_INFO, RF_RESULTS_PATH, SAVED_MODELS_DIR,
    SYMPTOM_CATEGORIES, available_inference_models,
    missing_inference_artifacts, missing_shared_inference_artifacts,
    load_object,
    pretty_disease_name, HIGH_RISK_DISEASES, MEDIUM_RISK_DISEASES,
)
from src.disease_info import DISCLAIMER, get_disease_info, DISEASE_INFO
from src.visualization import (
    plot_confusion_matrix, plot_feature_importance,
    plot_metrics_comparison_bar, plot_probability_bar,
    plot_radar_chart, plot_roc_auc_comparison,
    plot_training_history, plot_model_timing,
    plot_disease_distribution, plot_symptom_frequency,
    plot_class_distribution_pie, plot_symptom_count_distribution,
    plot_correlation_heatmap,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediAI — Disease Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS  —  Accessible Bright and Dark Purple Themes
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Reset & Base ── */
html,body,[class*="css"]{font-family:'Inter',sans-serif!important;}
.stApp{background:linear-gradient(135deg,#FAF5FF 0%,#F3E8FF 30%,#EDE9FE 60%,#F5F3FF 100%)!important;min-height:100vh;}
#MainMenu,footer,header,.stDeployButton{visibility:hidden!important;display:none!important;}
.block-container{padding:2rem 2.5rem 1rem!important;max-width:1400px!important;}

/* ══════════════════════════════════════
   HIDE SIDEBAR — USE TOP NAV INSTEAD
══════════════════════════════════════ */
[data-testid="stSidebar"]{display:none!important;}
[data-testid="stSidebarCollapseButton"]{display:none!important;}
[data-testid="stSidebarCollapsedControl"]{display:none!important;}
.block-container{padding:0 2rem 2rem!important;max-width:1400px!important;}

/* ══════════════════════════════════════
   TOP NAVIGATION BAR
══════════════════════════════════════ */
.topnav{
  background:linear-gradient(135deg,#2D1B69 0%,#4C1D95 40%,#6D28D9 75%,#7C3AED 100%);
  padding:0 28px;display:flex;align-items:center;justify-content:space-between;
  box-shadow:0 4px 32px rgba(109,40,217,.45);
  border-radius:0 0 24px 24px;margin-bottom:28px;min-height:68px;
  position:sticky;top:0;z-index:9999;
}
.topnav-brand{
  display:flex;align-items:center;gap:10px;color:#fff;
  font-weight:900;font-size:1.25rem;letter-spacing:-.02em;white-space:nowrap;
}
.topnav-links{display:flex;align-items:center;gap:2px;flex-wrap:nowrap;}
.topnav-btn{
  background:transparent;border:none;color:rgba(255,255,255,.82);
  font-family:'Inter',sans-serif;font-size:.8rem;font-weight:500;
  padding:8px 12px;border-radius:10px;cursor:pointer;
  transition:all .2s ease;white-space:nowrap;
}
.topnav-btn:hover{background:rgba(255,255,255,.18);color:#fff;transform:translateY(-1px);}
.topnav-btn-active{
  background:rgba(255,255,255,.25)!important;color:#fff!important;
  font-weight:700!important;box-shadow:0 2px 12px rgba(0,0,0,.2)!important;
}
.topnav-status{
  display:flex;align-items:center;gap:6px;background:rgba(255,255,255,.12);
  border-radius:20px;padding:5px 12px;color:#fff;font-size:.75rem;
  font-weight:600;white-space:nowrap;backdrop-filter:blur(4px);
}

/* ══════════════════════════════════════
   HERO SECTION
══════════════════════════════════════ */
.hero{
  background:linear-gradient(135deg,#2D1B69 0%,#4C1D95 25%,#6D28D9 55%,#8B5CF6 80%,#A78BFA 100%);
  border-radius:28px;padding:60px 52px;color:#fff;position:relative;overflow:hidden;
  box-shadow:0 24px 80px rgba(109,40,217,.4);margin-bottom:36px;
}
.hero::before{
  content:'';position:absolute;top:-40%;right:-5%;width:600px;height:600px;
  background:radial-gradient(circle,rgba(255,255,255,.07) 0%,transparent 65%);
}
.hero::after{
  content:'';position:absolute;bottom:-50%;left:-8%;width:400px;height:400px;
  background:radial-gradient(circle,rgba(196,181,253,.15) 0%,transparent 70%);
}
.hero-title{font-size:2.9rem;font-weight:900;margin-bottom:14px;line-height:1.1;position:relative;z-index:1;letter-spacing:-.03em;}
.hero-subtitle{font-size:1.1rem;opacity:.88;margin-bottom:30px;max-width:600px;position:relative;z-index:1;line-height:1.65;}
.hero-badges{display:flex;gap:10px;flex-wrap:wrap;position:relative;z-index:1;}
.hero-badge{
  background:rgba(255,255,255,.15);backdrop-filter:blur(12px);
  border:1px solid rgba(255,255,255,.3);border-radius:22px;
  padding:7px 18px;font-size:.84rem;font-weight:600;letter-spacing:.01em;
}

/* ══════════════════════════════════════
   METRIC CARDS
══════════════════════════════════════ */
.metric-card{
  background:#fff;border:1.5px solid #EDE9FE;border-radius:22px;
  padding:28px 20px;text-align:center;
  box-shadow:0 4px 24px rgba(109,40,217,.1);
  transition:transform .25s,box-shadow .25s;
}
.metric-card:hover{transform:translateY(-4px);box-shadow:0 12px 40px rgba(109,40,217,.18);}
.metric-value{font-size:2.5rem;font-weight:900;background:linear-gradient(135deg,#4C1D95,#7C3AED);-webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.1;}
.metric-label{font-size:.78rem;font-weight:700;color:#6B7280;margin-top:8px;text-transform:uppercase;letter-spacing:.06em;}

/* ══════════════════════════════════════
   SECTION HEADER
══════════════════════════════════════ */
.section-hdr{
  font-size:1.45rem;font-weight:800;
  background:linear-gradient(135deg,#4C1D95,#7C3AED);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  border-left:4px solid #8B5CF6;padding-left:14px;
  margin:36px 0 20px;letter-spacing:-.025em;
}

/* ══════════════════════════════════════
   GLASS CARDS
══════════════════════════════════════ */
.card{
  background:rgba(255,255,255,.92);border:1px solid #EDE9FE;border-radius:20px;
  padding:26px;box-shadow:0 4px 20px rgba(109,40,217,.08);
  backdrop-filter:blur(8px);transition:box-shadow .25s,transform .25s;
}
.card:hover{box-shadow:0 8px 36px rgba(109,40,217,.16);transform:translateY(-3px);}

/* ══════════════════════════════════════
   PREDICTION CARD
══════════════════════════════════════ */
.pred-card{
  background:linear-gradient(135deg,#FAF5FF,#fff 60%);
  border:2px solid #8B5CF6;border-radius:24px;padding:36px;
  box-shadow:0 12px 50px rgba(139,92,246,.2);
  animation:fadeUp .45s cubic-bezier(.16,1,.3,1);
}
@keyframes fadeUp{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
.pred-disease{font-size:2.1rem;font-weight:900;color:#2D1B69;margin-bottom:10px;letter-spacing:-.03em;}
.conf-badge{
  display:inline-block;
  background:linear-gradient(135deg,#6D28D9,#4C1D95);
  color:#fff;border-radius:24px;padding:7px 20px;
  font-size:.9rem;font-weight:700;letter-spacing:.02em;
  box-shadow:0 4px 14px rgba(109,40,217,.35);
}

/* ══════════════════════════════════════
   RISK BADGES
══════════════════════════════════════ */
.risk-high{background:#FEF2F2;color:#991B1B;border:1.5px solid #FCA5A5;border-radius:10px;padding:5px 16px;font-weight:700;font-size:.83rem;display:inline-block;}
.risk-med {background:#FFFBEB;color:#92400E;border:1.5px solid #FCD34D;border-radius:10px;padding:5px 16px;font-weight:700;font-size:.83rem;display:inline-block;}
.risk-low {background:#F5F3FF;color:#4C1D95;border:1.5px solid #C4B5FD;border-radius:10px;padding:5px 16px;font-weight:700;font-size:.83rem;display:inline-block;}

/* ── Symptom tag ── */
.sym-tag{
  display:inline-block;background:linear-gradient(135deg,#F5F3FF,#EDE9FE);
  border:1px solid #C4B5FD;color:#4C1D95;border-radius:22px;
  padding:5px 14px;font-size:.78rem;font-weight:600;margin:3px;
}

/* ══════════════════════════════════════
   INFO / ALERT BOXES
══════════════════════════════════════ */
.info-box{background:linear-gradient(135deg,#EFF6FF,#F5F3FF);border-left:4px solid #6D28D9;border-radius:0 14px 14px 0;padding:14px 20px;margin:14px 0;color:#1E1B4B;}
.warn-box{background:#FFFBEB;border-left:4px solid #F59E0B;border-radius:0 14px 14px 0;padding:14px 20px;margin:14px 0;color:#78350F;}
.success-box{background:linear-gradient(135deg,#F5F3FF,#EDE9FE);border-left:4px solid #7C3AED;border-radius:0 14px 14px 0;padding:14px 20px;margin:14px 0;color:#2D1B69;}
.danger-box{background:#FEF2F2;border-left:4px solid #EF4444;border-radius:0 14px 14px 0;padding:14px 20px;margin:14px 0;color:#7F1D1D;}
.disclaimer-box{background:linear-gradient(135deg,#FAF5FF,#F5F3FF);border:1px solid #C4B5FD;border-radius:14px;padding:13px 18px;font-size:.78rem;color:#4C1D95;text-align:center;margin-top:18px;}

/* ══════════════════════════════════════
   BUTTONS
══════════════════════════════════════ */
.stButton>button{
  background:linear-gradient(135deg,#7C3AED,#4C1D95)!important;
  color:#fff!important;border:none!important;border-radius:14px!important;
  font-weight:700!important;padding:12px 32px!important;
  box-shadow:0 4px 18px rgba(124,58,237,.4)!important;
  transition:all .25s ease!important;letter-spacing:.02em!important;
  font-size:.9rem!important;
}
.stButton>button:hover{
  transform:translateY(-3px)!important;
  box-shadow:0 8px 28px rgba(124,58,237,.55)!important;
  background:linear-gradient(135deg,#6D28D9,#3B0764)!important;
}

/* ══════════════════════════════════════
   TABS
══════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"]{
  background:rgba(237,233,254,.6)!important;border-radius:14px!important;
  padding:5px!important;gap:4px!important;backdrop-filter:blur(6px)!important;
}
.stTabs [data-baseweb="tab"]{
  border-radius:10px!important;font-weight:600!important;
  color:#4C1D95!important;padding:8px 20px!important;font-size:.85rem!important;
}
.stTabs [aria-selected="true"]{
  background:#fff!important;color:#2D1B69!important;
  box-shadow:0 2px 12px rgba(109,40,217,.18)!important;font-weight:800!important;
}

/* ══════════════════════════════════════
   INPUTS & SELECTS
══════════════════════════════════════ */
.stTextInput>div>div>input{
  border-radius:14px!important;border:1.5px solid #C4B5FD!important;
  background:#FAF5FF!important;color:#1E1B4B!important;
  padding:10px 16px!important;font-size:.9rem!important;
}
.stTextInput>div>div>input:focus{border-color:#7C3AED!important;box-shadow:0 0 0 3px rgba(124,58,237,.15)!important;}
.stMultiSelect>div{border-radius:14px!important;border-color:#C4B5FD!important;}
.stSelectbox>div>div{border-radius:14px!important;}

/* ══════════════════════════════════════
   FEATURE & PIPELINE
══════════════════════════════════════ */
.feat-icon{font-size:2.4rem;margin-bottom:10px;}
.feat-title{font-size:.95rem;font-weight:800;color:#4C1D95;margin-bottom:6px;letter-spacing:-.01em;}
.feat-desc{font-size:.82rem;color:#6B7280;line-height:1.6;}
.pipe-step{text-align:center;padding:14px 4px;}
.pipe-icon{font-size:1.7rem;margin-bottom:5px;}
.pipe-label{font-size:.7rem;font-weight:700;color:#4C1D95;line-height:1.4;}

/* ══════════════════════════════════════
   SIDEBAR BRAND
══════════════════════════════════════ */
.sb-brand{text-align:center;padding:24px 16px 18px;border-bottom:1px solid rgba(255,255,255,.18);margin-bottom:10px;}
.sb-icon{font-size:3.2rem;display:block;margin-bottom:8px;filter:drop-shadow(0 4px 12px rgba(0,0,0,.25));}
.sb-name{font-size:1.5rem;font-weight:900;letter-spacing:-.03em;color:#fff!important;}
.sb-tag{font-size:.73rem;opacity:.75;margin-top:3px;color:#fff!important;}
.sb-status{text-align:center;padding:12px;background:rgba(255,255,255,.12);border-radius:14px;font-size:.78rem;margin-top:16px;color:#fff!important;backdrop-filter:blur(4px);}

/* ══════════════════════════════════════
   TABLE & DATAFRAME
══════════════════════════════════════ */
.stDataFrame{border-radius:14px!important;overflow:hidden!important;border:1px solid #EDE9FE!important;}

/* ══════════════════════════════════════
   SCROLLBAR
══════════════════════════════════════ */
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:#F5F3FF;}
::-webkit-scrollbar-thumb{background:#A78BFA;border-radius:4px;}
::-webkit-scrollbar-thumb:hover{background:#7C3AED;}

/* ══════════════════════════════════════
   MISC STREAMLIT OVERRIDES
══════════════════════════════════════ */
[data-testid="stMetricValue"]{color:#4C1D95!important;font-weight:800!important;}
[data-testid="stMetricDelta"]{color:#7C3AED!important;}
.stRadio>div{gap:12px!important;}
.stRadio label{background:#F5F3FF!important;border:1.5px solid #C4B5FD!important;border-radius:12px!important;padding:8px 16px!important;cursor:pointer!important;transition:all .2s!important;}
.stRadio label:hover{border-color:#7C3AED!important;background:#EDE9FE!important;}
.stAlert{border-radius:14px!important;}
hr{border-color:#EDE9FE!important;}
</style>""", unsafe_allow_html=True)

    dark_mode = bool(st.session_state.get("dark_mode", False))
    if dark_mode:
        palette = {
            "PAGE_BG": "linear-gradient(135deg,#0D0B14 0%,#13101D 45%,#181426 100%)",
            "SURFACE": "#1B1926",
            "SURFACE_ALT": "#252132",
            "TEXT": "#F5F1FF",
            "MUTED": "#C2B9D2",
            "ACCENT": "#C4B5FD",
            "ACCENT_2": "#A78BFA",
            "BORDER": "#40364F",
            "INPUT_BG": "#211E2C",
            "INFO_BG": "#20263A",
            "INFO_TEXT": "#D8E2FF",
            "WARN_BG": "#332817",
            "WARN_TEXT": "#FFE3B0",
            "SUCCESS_BG": "#1D2C25",
            "SUCCESS_TEXT": "#C8F5D9",
            "DANGER_BG": "#321F28",
            "DANGER_TEXT": "#FFD1D9",
        }
    else:
        palette = {
            "PAGE_BG": "linear-gradient(135deg,#FAF5FF 0%,#F3E8FF 30%,#EDE9FE 60%,#F5F3FF 100%)",
            "SURFACE": "#FFFFFF",
            "SURFACE_ALT": "#F8F5FF",
            "TEXT": "#241735",
            "MUTED": "#5B536B",
            "ACCENT": "#4C1D95",
            "ACCENT_2": "#7C3AED",
            "BORDER": "#DED5EF",
            "INPUT_BG": "#FFFFFF",
            "INFO_BG": "#EFF6FF",
            "INFO_TEXT": "#1E1B4B",
            "WARN_BG": "#FFFBEB",
            "WARN_TEXT": "#78350F",
            "SUCCESS_BG": "#F1F8F2",
            "SUCCESS_TEXT": "#14532D",
            "DANGER_BG": "#FEF2F2",
            "DANGER_TEXT": "#7F1D1D",
        }

    theme_css = """
<style>
:root {
  --page-bg: @@PAGE_BG@@;
  --surface: @@SURFACE@@;
  --surface-alt: @@SURFACE_ALT@@;
  --text-primary: @@TEXT@@;
  --text-muted: @@MUTED@@;
  --accent: @@ACCENT@@;
  --accent-2: @@ACCENT_2@@;
  --border: @@BORDER@@;
  --input-bg: @@INPUT_BG@@;
  --info-bg: @@INFO_BG@@;
  --info-text: @@INFO_TEXT@@;
  --warn-bg: @@WARN_BG@@;
  --warn-text: @@WARN_TEXT@@;
  --success-bg: @@SUCCESS_BG@@;
  --success-text: @@SUCCESS_TEXT@@;
  --danger-bg: @@DANGER_BG@@;
  --danger-text: @@DANGER_TEXT@@;
}
.stApp,[data-testid="stAppViewContainer"] {
  background:var(--page-bg)!important;color:var(--text-primary)!important;
}
[data-testid="stHeader"] {background:transparent!important;}
[data-testid="stMarkdownContainer"] {color:var(--text-primary)!important;}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {color:var(--text-primary)!important;}
[data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"] {color:var(--text-muted)!important;}
[data-testid="stMetricValue"] {color:var(--accent)!important;}
.section-hdr {
  background:linear-gradient(135deg,var(--accent),var(--accent-2))!important;
  -webkit-background-clip:text!important;background-clip:text!important;
  -webkit-text-fill-color:transparent!important;
}
.metric-card,.card,.pred-card {
  background:var(--surface)!important;border-color:var(--border)!important;
  color:var(--text-primary)!important;
}
.pred-disease {color:var(--accent)!important;}
.sym-tag {background:var(--surface-alt)!important;color:var(--accent)!important;border-color:var(--border)!important;}
.metric-label,.feat-desc {color:var(--text-muted)!important;}
.metric-value {background:linear-gradient(135deg,var(--accent),var(--accent-2))!important;-webkit-background-clip:text!important;}
.feat-title,.pipe-label {color:var(--accent)!important;}
.info-box {background:var(--info-bg)!important;color:var(--info-text)!important;border-color:var(--accent-2)!important;}
.warn-box {background:var(--warn-bg)!important;color:var(--warn-text)!important;}
.success-box {background:var(--success-bg)!important;color:var(--success-text)!important;}
.danger-box {background:var(--danger-bg)!important;color:var(--danger-text)!important;}
.disclaimer-box {background:var(--surface-alt)!important;color:var(--text-primary)!important;border-color:var(--border)!important;}
.stTabs [data-baseweb="tab-list"] {background:var(--surface-alt)!important;}
.stTabs [data-baseweb="tab"],.stTabs [data-baseweb="tab"] p {color:var(--text-primary)!important;}
.stTabs [aria-selected="true"] {background:var(--surface)!important;color:var(--accent)!important;}
.stRadio label {background:var(--surface-alt)!important;color:var(--text-primary)!important;border-color:var(--border)!important;}
.stRadio label:hover {background:var(--surface)!important;border-color:var(--accent-2)!important;}
.stTextInput input,.stTextArea textarea,[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,[data-baseweb="select"] > div {
  background:var(--input-bg)!important;color:var(--text-primary)!important;
  border-color:var(--border)!important;
}
[data-baseweb="popover"],[data-baseweb="menu"],[role="listbox"] {
  background:var(--surface)!important;color:var(--text-primary)!important;
}
[data-testid="stExpander"] {background:var(--surface)!important;border-color:var(--border)!important;}
[data-testid="stAlert"] {background:var(--surface-alt)!important;color:var(--text-primary)!important;border-color:var(--border)!important;}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {color:var(--text-primary)!important;}
[data-testid="stCode"] pre,[data-testid="stJson"] {background:var(--surface-alt)!important;color:var(--text-primary)!important;}
.stButton > button,.stButton > button * {color:#FFFFFF!important;}
.stDataFrame {background:var(--surface)!important;border-color:var(--border)!important;}
hr {border-color:var(--border)!important;}
</style>
"""
    for name, value in palette.items():
        theme_css = theme_css.replace(f"@@{name}@@", value)

    if dark_mode:
        theme_css = theme_css.replace(
            "</style>",
            """
[data-testid="stMarkdownContainer"] [style*="color:#374151"],
[data-testid="stMarkdownContainer"] [style*="color: #374151"],
[data-testid="stMarkdownContainer"] [style*="color:#2D1B69"],
[data-testid="stMarkdownContainer"] [style*="color: #2D1B69"] {color:var(--text-primary)!important;}
[data-testid="stMarkdownContainer"] [style*="color:#4C1D95"],
[data-testid="stMarkdownContainer"] [style*="color: #4C1D95"] {color:var(--accent)!important;}
[data-testid="stMarkdownContainer"] [style*="color:#6B7280"],
[data-testid="stMarkdownContainer"] [style*="color: #6B7280"] {color:var(--text-muted)!important;}
[data-testid="stMarkdownContainer"] [style*="background:#FAF5FF"],
[data-testid="stMarkdownContainer"] [style*="background:#F5F3FF"],
[data-testid="stMarkdownContainer"] [style*="background:#fff"] {background:var(--surface-alt)!important;}
[data-testid="stMarkdownContainer"] pre {background:var(--surface-alt)!important;color:var(--text-primary)!important;border-color:var(--border)!important;}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {color:var(--text-primary)!important;}
</style>
""",
        )

    st.markdown(theme_css, unsafe_allow_html=True)


def render_plotly_chart(figure, **kwargs):
    """Apply the app's active color palette to a Plotly figure."""
    dark_mode = bool(st.session_state.get("dark_mode", False))
    surface = "#1B1926" if dark_mode else "#FFFFFF"
    text_color = "#F5F1FF" if dark_mode else "#241735"
    figure.update_layout(
        template="plotly_dark" if dark_mode else "plotly_white",
        paper_bgcolor=surface,
        plot_bgcolor=surface,
        font_color=text_color,
    )
    kwargs.setdefault("width", "stretch")
    return st.plotly_chart(figure, theme=None, **kwargs)


def render_dataframe(data, **kwargs):
    """Render a table using the selected Bright or Dark palette."""
    if st.session_state.get("dark_mode", False) and isinstance(data, pd.DataFrame):
        data = data.style.set_properties(
            **{
                "background-color": "#1B1926",
                "color": "#F5F1FF",
                "border-color": "#40364F",
            }
        )
    return st.dataframe(data, **kwargs)



# ─────────────────────────────────────────────────────────────────────────────
# CACHED LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    from src.preprocessing import load_raw_data, clean_data, engineer_features
    try:
        return engineer_features(clean_data(load_raw_data()))
    except Exception:
        return pd.DataFrame()

@st.cache_resource(show_spinner=False)
def load_models():
    try:
        from src.inference import load_artifacts
        return load_artifacts()
    except Exception as exc:
        return {"_load_error": f"Could not load inference artifacts ({type(exc).__name__}): {exc}"}

@st.cache_data(show_spinner=False)
def load_comparison() -> dict:
    if COMPARISON_PATH.exists():
        try: return load_object(COMPARISON_PATH)
        except Exception: pass
    return {}

@st.cache_data(show_spinner=False)
def load_rf_results() -> dict:
    if RF_RESULTS_PATH.exists():
        try: return load_object(RF_RESULTS_PATH)
        except Exception: pass
    return {}

@st.cache_data(show_spinner=False)
def load_mlp_results() -> dict:
    if MLP_RESULTS_PATH.exists():
        try: return load_object(MLP_RESULTS_PATH)
        except Exception: pass
    return {}

@st.cache_data(show_spinner=False)
def load_mlp_history() -> dict:
    if MLP_HISTORY_PATH.exists():
        try: return load_object(MLP_HISTORY_PATH)
        except Exception: pass
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# TOP NAVIGATION BAR  (replaces sidebar)
# ─────────────────────────────────────────────────────────────────────────────
PAGES = [
    ("�", "Home"),
    ("🤒", "Symptom Checker"),
    ("📊", "Analytics"),
    ("🧠", "AI Models"),
    ("📈", "Performance"),
    ("🩺", "Disease Library"),
    ("📚", "About"),
    ("⚙️", "Settings"),
]

def render_topnav() -> str:
    """Render a sticky top navigation bar. Returns selected page name."""
    if "page" not in st.session_state:
        st.session_state.page = "Home"
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False

    available = set(available_inference_models())
    all_artifacts_present = available == {"rf", "mlp"}
    status_dot = "🟢" if all_artifacts_present else ("🟡" if available else "🔴")
    status_txt = "Artifacts Present" if all_artifacts_present else (
        ", ".join(name.upper() for name in sorted(available)) + " Files Present"
        if available else "Artifacts Missing"
    )

    # Build nav HTML
    links_html = ""
    for icon, name in PAGES:
        active_class = "topnav-btn-active" if st.session_state.page == name else ""
        links_html += f'<button class="topnav-btn {active_class}" onclick="">{icon} {name}</button>'

    st.markdown(f"""
    <div class="topnav">
        <div class="topnav-brand">
            <span style="font-size:1.8rem;">🏥</span>
            <div>
                <div style="font-size:1.15rem;font-weight:900;line-height:1.1;">MediAI</div>
                <div style="font-size:.65rem;opacity:.75;font-weight:400;">AI Disease Prediction</div>
            </div>
        </div>
        <div class="topnav-links" id="topnav-links">
            {links_html}
        </div>
        <div class="topnav-status">{status_dot} Models: {status_txt}</div>
    </div>""", unsafe_allow_html=True)

    # Streamlit controls provide functional navigation and the persistent theme switch.
    cols = st.columns([1] * len(PAGES) + [1.15])
    for col, (icon, name) in zip(cols, PAGES):
        with col:
            if st.button(f"{icon} {name}", key=f"nav_{name}", width="stretch",
                        type="primary" if st.session_state.page == name else "secondary"):
                st.session_state.page = name
                st.rerun()
    with cols[-1]:
        st.toggle("🌙 Dark mode", key="dark_mode", help="Turn on Dark mode. Switch it off for Bright mode.")

    return st.session_state.page


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────────────────────────────────────
def page_home():
    # Hero
    st.markdown("""
    <div class="hero">
        <div class="hero-title">🏥 MediAI — Disease Prediction</div>
        <div class="hero-subtitle">
            An AI-powered intelligent symptom checker combining
            <strong>Random Forest</strong> &amp; <strong>Deep Learning (MLP)</strong>
            to predict diseases from clinical symptoms with high accuracy.
        </div>
        <div class="hero-badges">
            <span class="hero-badge">⚡ 96,088 Samples</span>
            <span class="hero-badge">🧬 100 Diseases</span>
            <span class="hero-badge">🤒 230 Symptoms</span>
            <span class="hero-badge">🤖 2 AI Models</span>
            <span class="hero-badge">📊 11 Metrics</span>
        </div>
    </div>""", unsafe_allow_html=True)

    # Metric cards
    cols = st.columns(4)
    metrics = [
        ("96K+","📊 Training Samples"),
        ("100","🧬 Disease Classes"),
        ("230","🤒 Symptom Features"),
        ("2","🤖 ML/DL Models"),
    ]
    for col,(val,lbl) in zip(cols,metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    # Features
    st.markdown('<div class="section-hdr">✨ Platform Features</div>', unsafe_allow_html=True)
    feats = [
        ("🎯","Intelligent Diagnosis","Select symptoms → instant AI disease prediction with confidence scores."),
        ("🔀","Dual Model Comparison","Compare Random Forest and MLP predictions side by side."),
        ("🧠","Deep Learning MLP","BatchNorm + Dropout + EarlyStopping + LR scheduling."),
        ("📈","Performance Analytics","Accuracy, F1, ROC AUC, Confusion Matrix, Cohen Kappa, MCC."),
        ("🌳","Random Forest","GridSearchCV + RandomizedSearchCV hyperparameter optimization."),
        ("🩺","Disease Library","100+ diseases with causes, symptoms, treatment & lifestyle advice."),
    ]
    r1, r2 = st.columns(3), st.columns(3)
    for i,(icon,title,desc) in enumerate(feats):
        col = (r1 if i < 3 else r2)[i % 3]
        with col:
            st.markdown(f"""
            <div class="card" style="margin-bottom:16px;">
                <div class="feat-icon">{icon}</div>
                <div class="feat-title">{title}</div>
                <div class="feat-desc">{desc}</div>
            </div>""", unsafe_allow_html=True)

    # Status
    st.markdown('<div class="section-hdr">🔧 System Status</div>', unsafe_allow_html=True)
    available = set(available_inference_models())
    if available == {"rf", "mlp"}:
        st.markdown('<div class="success-box">✅ <strong>Both trained model files are present.</strong> The Symptom Checker validates model loading before prediction.</div>', unsafe_allow_html=True)
    elif available:
        present = ", ".join(name.upper() for name in sorted(available))
        missing = ", ".join(missing_inference_artifacts())
        st.markdown(f'''<div class="info-box">ℹ️ <strong>{present} model files are present.</strong>
        The full model set is not packaged: <code>{missing}</code>. To enable every trained model,
        run the Docker image on a host with persistent model storage and set <code>DISEASE_MODEL_DIR</code>.</div>''', unsafe_allow_html=True)
    else:
        missing = ", ".join(missing_shared_inference_artifacts() or missing_inference_artifacts())
        st.markdown(f"""<div class="warn-box">⚠️ <strong>Model artifacts are unavailable.</strong>
        Missing: <code>{missing}</code>. Mount the existing artifacts and set
        <code>DISEASE_MODEL_DIR</code> to their directory.</div>""", unsafe_allow_html=True)

    # Pipeline
    st.markdown('<div class="section-hdr">🔄 ML Pipeline</div>', unsafe_allow_html=True)
    steps = [("📂","Dataset"),("🧹","Cleaning\n& EDA"),("🔧","Feature\nEng."),("✂️","Train/Test\nSplit"),
             ("🌳","Random\nForest"),("🧠","MLP\nTraining"),("🔍","Hyperparameter\nOpt."),
             ("📊","Evaluation\n& Comparison"),("💾","Save\nModels"),("🚀","Deploy")]
    cols = st.columns(len(steps))
    for col,(icon,lbl) in zip(cols,steps):
        with col:
            st.markdown(f'<div class="pipe-step"><div class="pipe-icon">{icon}</div><div class="pipe-label">{lbl}</div></div>',
                       unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: SYMPTOM CHECKER
# ─────────────────────────────────────────────────────────────────────────────
def page_symptom_checker():
    st.markdown('<div class="section-hdr">🤒 Intelligent Symptom Checker</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">💡 Select your symptoms below, choose an AI model, then click <strong>Predict Disease</strong>.</div>', unsafe_allow_html=True)

    artifacts = load_models()
    if artifacts is None or "_load_error" in artifacts:
        if artifacts is None:
            st.error("Model artifacts are unavailable. Check DISEASE_MODEL_DIR and the required files.")
        else:
            st.error(artifacts["_load_error"])
        return

    available = {
        name for name in ("rf", "mlp")
        if artifacts.get("rf_model" if name == "rf" else "mlp_model") is not None
    }
    if not available:
        st.error("No trained model is available with the installed preprocessing artifacts.")
        return

    # Model selection
    st.markdown('<div class="section-hdr" style="font-size:1.05rem;margin-top:8px;">🤖 Select AI Model</div>', unsafe_allow_html=True)
    model_map = {}
    if "rf" in available:
        model_map["🌳 Random Forest"] = "rf"
    if "mlp" in available:
        model_map["🧠 MLP (Neural Network)"] = "mlp"
    if available == {"rf", "mlp"}:
        model_map["🔀 Compare Both"] = "both"
    model_choice = st.radio("Choose an AI model",
        list(model_map),
        horizontal=True, label_visibility="collapsed")
    selected_model = model_map[model_choice]

    # Session state
    if "sel_symptoms" not in st.session_state:
        st.session_state.sel_symptoms = []

    # Search
    st.markdown('<div class="section-hdr" style="font-size:1.05rem;margin-top:8px;">🤒 Select Your Symptoms</div>', unsafe_allow_html=True)
    all_syms = sorted({s for syms in SYMPTOM_CATEGORIES.values() for s in syms})
    search = st.text_input("🔍 Search symptoms:", placeholder="e.g. fever, headache, cough...", label_visibility="collapsed")

    if search.strip():
        matches = [s for s in all_syms if search.lower() in s.lower()]
        if matches:
            picked = st.multiselect("Matching symptoms:", matches,
                default=[s for s in st.session_state.sel_symptoms if s in matches],
                key="search_ms")
            for s in picked:
                if s not in st.session_state.sel_symptoms:
                    st.session_state.sel_symptoms.append(s)

    # Category browsing
    with st.expander("📋 Browse Symptoms by Category", expanded=True):
        for cat, syms in SYMPTOM_CATEGORIES.items():
            c1, c2 = st.columns([1, 4])
            with c1:
                st.markdown(f"<div style='padding-top:8px;font-weight:700;color:#4C1D95;font-size:.85rem;'>{cat}</div>",
                           unsafe_allow_html=True)
            with c2:
                sel = st.multiselect(f"Symptoms in {cat}", syms,
                    default=[s for s in st.session_state.sel_symptoms if s in syms],
                    key=f"cat_{cat}", label_visibility="collapsed")
            for s in sel:
                if s not in st.session_state.sel_symptoms: st.session_state.sel_symptoms.append(s)
            for s in syms:
                if s not in sel and s in st.session_state.sel_symptoms:
                    st.session_state.sel_symptoms.remove(s)

    # Selected tags
    if st.session_state.sel_symptoms:
        st.markdown(f"<div style='margin:12px 0 4px;font-weight:700;color:#4C1D95;'>✅ {len(st.session_state.sel_symptoms)} symptom(s) selected:</div>", unsafe_allow_html=True)
        tags = "".join(f'<span class="sym-tag">🤒 {s.title()}</span>' for s in st.session_state.sel_symptoms)
        st.markdown(tags, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_p, col_c = st.columns([2,1])
    with col_p: predict_btn = st.button("🎯 Predict Disease", width="stretch")
    with col_c:
        if st.button("🗑️ Clear All", width="stretch"):
            st.session_state.sel_symptoms = []
            st.rerun()

    if predict_btn:
        if not st.session_state.sel_symptoms:
            st.warning("⚠️ Please select at least one symptom.")
        else:
            with st.spinner("🧠 Analyzing symptoms..."):
                from src.inference import predict
                result = predict(st.session_state.sel_symptoms, selected_model, top_k=5, artifacts=artifacts)
            if "error" in result:
                st.error(result["error"])
            else:
                _render_prediction(result, selected_model)


def _render_prediction(result: dict, model_choice: str):
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-hdr">🏆 Prediction Results</div>', unsafe_allow_html=True)
    st.markdown('<div class="disclaimer-box">' + DISCLAIMER + '</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    def render_one(pred: dict):
        if "error" in pred: st.error(pred["error"]); return
        disease = pred["predicted_disease"]
        dp = pred["predicted_disease_pretty"]
        conf = pred["confidence"]
        risk = pred["risk_label"]
        rcol = pred["risk_color"]
        info = get_disease_info(disease)

        rlabel_html = f'<span class="risk-{"high" if "HIGH" in risk else "med" if "MED" in risk else "low"}">{risk}</span>'
        st.markdown(f"""
        <div class="pred-card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;">
            <div>
              <div style="font-size:.82rem;color:#6B7280;font-weight:600;margin-bottom:4px;">🤖 {pred['model']}</div>
              <div class="pred-disease">🧬 {dp}</div>
              <div style="margin-top:10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
                <span class="conf-badge">📊 Confidence: {pred['confidence_pct']}</span>
                {rlabel_html}
              </div>
            </div>
            <div style="font-size:4rem;opacity:.2;">🏥</div>
          </div>
        </div>""", unsafe_allow_html=True)

        fig = plot_probability_bar(pred["top_k_diseases"])
        render_plotly_chart(fig, width="stretch")

        t1,t2,t3,t4,t5 = st.tabs(["📋 Overview","💊 Treatment","🥗 Diet & Lifestyle","🚨 Emergency","👨‍⚕️ Specialist"])
        with t1:
            st.markdown(f"**📖 Description:** {info['description']}")
            c1,c2 = st.columns(2)
            with c1:
                st.markdown("**🔍 Causes:**")
                for x in info["causes"]: st.markdown(f"  • {x}")
            with c2:
                st.markdown("**🤒 Key Symptoms:**")
                for x in info["key_symptoms"]: st.markdown(f"  • {x}")
        with t2:
            st.markdown("**💊 General Medicines** *(consult doctor)*:")
            for x in info["medicines_general"]: st.markdown(f"  • {x}")
            st.markdown("**🛡️ Precautions:**")
            for x in info["precautions"]: st.markdown(f"  • {x}")
        with t3:
            c1,c2 = st.columns(2)
            with c1:
                st.markdown("**🥗 Diet:**")
                for x in info["diet"]: st.markdown(f"  • {x}")
            with c2:
                st.markdown("**🌿 Lifestyle:**")
                for x in info["lifestyle"]: st.markdown(f"  • {x}")
        with t4:
            st.markdown('<div class="danger-box">🚨 <strong>Seek immediate attention if:</strong></div>', unsafe_allow_html=True)
            for x in info["emergency_signs"]: st.markdown(f"  🚨 {x}")
        with t5:
            st.markdown(f'<div class="success-box">👨‍⚕️ <strong>Recommended Specialist:</strong> {info["specialist"]}</div>', unsafe_allow_html=True)

    if model_choice == "both" and result.get("combined"):
        c = result["combined"]
        agree_txt = "✅ Both models agree" if c["models_agree"] else "⚡ Models differ — see below"
        st.markdown(f"""
        <div class="card" style="border:2px solid #7C3AED;margin-bottom:20px;">
          <div style="font-size:.8rem;font-weight:700;color:#6B7280;margin-bottom:6px;">🔀 ENSEMBLE CONSENSUS</div>
          <div style="font-size:1.6rem;font-weight:900;color:#2D1B69;">{c['predicted_disease_pretty']}</div>
          <div style="margin-top:8px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;">
            <span class="conf-badge">Confidence: {c['confidence_pct']}</span>
            <span style="background:#F5F3FF;color:#4C1D95;border-radius:8px;padding:4px 12px;font-size:.82rem;font-weight:600;">{agree_txt}</span>
          </div>
        </div>""", unsafe_allow_html=True)
        col_rf, col_mlp = st.columns(2)
        with col_rf:
            st.markdown("#### 🌳 Random Forest")
            if "rf" in result: render_one(result["rf"])
        with col_mlp:
            st.markdown("#### 🧠 MLP Neural Network")
            if "mlp" in result: render_one(result["mlp"])
    elif model_choice == "rf" and "rf" in result:
        render_one(result["rf"])
    elif model_choice == "mlp" and "mlp" in result:
        render_one(result["mlp"])


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
def page_analytics():
    st.markdown('<div class="section-hdr">📊 Data Analytics & EDA</div>', unsafe_allow_html=True)
    with st.spinner("Loading dataset..."):
        df = load_dataset()
    if df.empty:
        st.error("❌ Dataset not found.")
        return

    feat_cols = [c for c in df.columns if c not in ("diseases","symptom_count","symptom_density")]
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.markdown(f'<div class="metric-card"><div class="metric-value">{len(df):,}</div><div class="metric-label">📋 Total Samples</div></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="metric-card"><div class="metric-value">{df["diseases"].nunique()}</div><div class="metric-label">🧬 Diseases</div></div>', unsafe_allow_html=True)
    with c3: st.markdown(f'<div class="metric-card"><div class="metric-value">{len(feat_cols)}</div><div class="metric-label">🤒 Symptoms</div></div>', unsafe_allow_html=True)
    with c4:
        avg = f"{df['symptom_count'].mean():.1f}" if "symptom_count" in df.columns else "N/A"
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg}</div><div class="metric-label">📊 Avg Symptoms/Sample</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1,tab2,tab3,tab4,tab5 = st.tabs(["📊 Disease Distribution","🤒 Symptom Analysis","🔥 Correlations","📦 Per-Disease","🔢 Raw Data"])

    with tab1:
        n = st.slider("Top N diseases:", 10, 100, 30, key="dist_n")
        render_plotly_chart(plot_disease_distribution(df, n), width="stretch")
        render_plotly_chart(plot_class_distribution_pie(df, 20), width="stretch")

    with tab2:
        n2 = st.slider("Top N symptoms:", 10, 50, 30, key="sym_n")
        render_plotly_chart(plot_symptom_frequency(df, n2), width="stretch")
        if "symptom_count" in df.columns:
            render_plotly_chart(plot_symptom_count_distribution(df), width="stretch")

    with tab3:
        n3 = st.slider("Features in heatmap:", 10, 40, 25, key="corr_n")
        with st.spinner("Computing correlations..."):
            render_plotly_chart(plot_correlation_heatmap(df, n3), width="stretch")

    with tab4:
        from src.visualization import plot_symptoms_per_disease
        n4 = st.slider("Top N diseases (box):", 5, 30, 20, key="box_n")
        render_plotly_chart(plot_symptoms_per_disease(df, n4), width="stretch")

    with tab5:
        q = st.text_input("🔍 Filter by disease:", key="raw_q")
        disp = df[df["diseases"].str.contains(q, case=False, na=False)] if q else df
        st.caption(f"Showing {min(len(disp),1000):,} of {len(disp):,} rows")
        render_dataframe(disp.head(1000), width="stretch", height=400)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: AI MODELS
# ─────────────────────────────────────────────────────────────────────────────
def page_ai_models():
    st.markdown('<div class="section-hdr">🧠 AI Models</div>', unsafe_allow_html=True)
    tab_rf, tab_mlp = st.tabs(["🌳 Random Forest", "🧠 MLP Neural Network"])

    with tab_rf:
        st.markdown("### 🌳 Random Forest Classifier")
        if "rf" not in available_inference_models():
            st.warning("The trained Random Forest metrics are shown below, but its 2.5 GB model file is not bundled with this deployment. Mount the full model directory on a host with enough memory to enable RF predictions.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div class="card">
              <div style="font-weight:800;font-size:1rem;color:#4C1D95;margin-bottom:12px;">📐 Architecture</div>
              <ul style="color:#374151;font-size:.88rem;line-height:1.8;margin:0;padding-left:18px;">
                <li>Ensemble of decision trees (bagging)</li>
                <li>Bootstrap sampling with feature randomness</li>
                <li>Majority vote for classification</li>
                <li>Built-in feature importance ranking</li>
                <li>Calibrated class probabilities</li>
              </ul>
              <div style="font-weight:800;font-size:1rem;color:#4C1D95;margin:16px 0 8px;">⚙️ Hyperparameter Tuning</div>
              <ul style="color:#374151;font-size:.88rem;line-height:1.8;margin:0;padding-left:18px;">
                <li><strong>GridSearchCV</strong>: exhaustive 5-fold CV</li>
                <li><strong>RandomizedSearchCV</strong>: 30 iterations, 5-fold CV</li>
                <li>Parameters: n_estimators, max_depth, min_samples_split,<br>min_samples_leaf, max_features, criterion, bootstrap</li>
              </ul>
            </div>""", unsafe_allow_html=True)
        with c2:
            rf = load_rf_results()
            if rf:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("**📊 Training Results**")
                if "baseline" in rf:
                    b_acc = rf["baseline"].get("test_accuracy", 0)
                    st.metric("Baseline Test Accuracy", f"{b_acc:.4f}", f"{b_acc*100:.2f}%")
                if "best" in rf:
                    best_acc = rf["best"].get("test_accuracy", 0)
                    baseline_acc = rf["baseline"].get("test_accuracy", 0) if "baseline" in rf else 0
                    delta = best_acc - baseline_acc
                    st.metric("Best Model Test Accuracy", f"{best_acc:.4f}", f"+{delta*100:.2f}% vs baseline")
                    if "cv_mean" in rf["best"]:
                        st.metric("Cross-Val Accuracy (5-fold)", f"{rf['best']['cv_mean']:.4f} ± {rf['best'].get('cv_std',0):.4f}")
                    if "best_params" in rf["best"]:
                        st.markdown("**Best Parameters:**")
                        params = {k: str(v) for k,v in rf["best"]["best_params"].items()
                                  if k in ("n_estimators","max_depth","min_samples_split","criterion","max_features")}
                        st.json(params)
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="info-box">ℹ️ Random Forest training metrics are not included in this deployment.</div>', unsafe_allow_html=True)

        # Feature importance if available
        comp = load_comparison()
        rf_after = comp.get("rf_after", {}).get("test", {})
        if rf_after.get("classification_report"):
            st.markdown("---")
            st.markdown("#### 📊 Classification Report")
            rows = [{"Disease": k.title(), "Precision": round(v.get("precision",0),3),
                     "Recall": round(v.get("recall",0),3), "F1": round(v.get("f1-score",0),3),
                     "Support": int(v.get("support",0))}
                    for k,v in rf_after["classification_report"].items()
                    if isinstance(v,dict) and k not in ("accuracy","macro avg","weighted avg")]
            if rows:
                render_dataframe(pd.DataFrame(rows), width="stretch", height=350)

    with tab_mlp:
        st.markdown("### 🧠 Multi-Layer Perceptron (MLP)")
        if "mlp" in available_inference_models():
            st.info("The trained MLP file is present. The Symptom Checker validates model loading before prediction.")
        else:
            st.warning("The trained MLP model file is not present in this deployment.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div class="card">
              <div style="font-weight:800;font-size:1rem;color:#4C1D95;margin-bottom:12px;">📐 Architecture</div>
              <pre style="background:#FAF5FF;padding:14px;border-radius:10px;font-size:.8rem;color:#2D1B69;border:1px solid #EDE9FE;">
Input (232 features)
    ↓
Dense(256) + BatchNorm + Dropout(0.3)
    ↓
Dense(128) + BatchNorm + Dropout(0.3)
    ↓
Dense(64)  + BatchNorm + Dropout(0.3)
    ↓
Dense(100, Softmax)  ← Output</pre>
              <div style="font-weight:800;font-size:1rem;color:#4C1D95;margin:14px 0 8px;">🔧 Callbacks</div>
              <ul style="color:#374151;font-size:.88rem;line-height:1.8;margin:0;padding-left:18px;">
                <li><strong>EarlyStopping</strong>: patience=15, monitors val_loss</li>
                <li><strong>ReduceLROnPlateau</strong>: factor=0.5, patience=7</li>
                <li><strong>ModelCheckpoint</strong>: saves best val_accuracy</li>
                <li><strong>Loss</strong>: Sparse Categorical Crossentropy</li>
                <li><strong>Optimizer</strong>: Adam (lr=1e-3)</li>
              </ul>
            </div>""", unsafe_allow_html=True)
        with c2:
            mlp = load_mlp_results()
            if mlp:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("**📊 Training Results**")
                if "baseline" in mlp:
                    b = mlp["baseline"].get("test_accuracy",0)
                    st.metric("Baseline Test Accuracy", f"{b:.4f}", f"{b*100:.2f}%")
                if "best" in mlp:
                    best = mlp["best"].get("test_accuracy",0)
                    base = mlp["baseline"].get("test_accuracy",0) if "baseline" in mlp else 0
                    st.metric("Best Model Test Accuracy", f"{best:.4f}", f"+{(best-base)*100:.2f}% vs baseline")
                    if "hparams" in mlp["best"] and mlp["best"]["hparams"]:
                        st.markdown("**Best Hyperparameters:**")
                        st.json({k: str(v) for k,v in mlp["best"]["hparams"].items()})
                st.markdown('</div>', unsafe_allow_html=True)
                history = load_mlp_history()
                if history:
                    render_plotly_chart(plot_training_history(history), width="stretch")
            else:
                st.markdown('<div class="info-box">ℹ️ MLP training metrics are not included in this deployment.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
def page_performance():
    st.markdown('<div class="section-hdr">📈 Model Performance & Comparison</div>', unsafe_allow_html=True)
    comp = load_comparison()
    if not comp:
        st.markdown('<div class="warn-box">⚠️ Evaluation result files are unavailable. Add the saved results to <code>deployment_artifacts/</code> or mount the model directory.</div>', unsafe_allow_html=True)
        return

    # Rebuild comparison dataframe
    from src.evaluate import build_comparison_table
    try:
        if isinstance(comp.get("comparison_df"), dict):
            comparison_df = pd.DataFrame(comp["comparison_df"])
        else:
            comparison_df = build_comparison_table(
                comp.get("rf_before",{}), comp.get("rf_after",{}),
                comp.get("mlp_before",{}), comp.get("mlp_after",{}))
    except Exception as e:
        st.error(f"Could not load comparison data: {e}"); return

    model_cols = [c for c in comparison_df.columns if c != "Metric"]

    # Accuracy cards
    acc_row = comparison_df[comparison_df["Metric"] == "Accuracy"]
    if not acc_row.empty:
        colors = ["#7C3AED","#4C1D95","#A78BFA","#EC4899"]
        cols = st.columns(len(model_cols))
        for col,mc,clr in zip(cols, model_cols, colors):
            with col:
                val = float(acc_row[mc].values[0])
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-value" style="color:{clr};font-size:1.9rem;">{val:.2%}</div>
                  <div class="metric-label">🎯 {mc}</div>
                </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Full table
    st.markdown("#### 📋 Full Metrics Comparison Table")
    try:
        styled = comparison_df.style.background_gradient(
            subset=model_cols, cmap="Greens", axis=None).format(
            {c: "{:.4f}" for c in model_cols}, na_rep="N/A")
        render_dataframe(styled, width="stretch", height=440)
    except Exception:
        render_dataframe(comparison_df, width="stretch", height=440)

    # Charts
    tab1,tab2,tab3,tab4,tab5 = st.tabs(
        ["📊 Bar Chart","🎯 Radar","📊 ROC AUC","⏱️ Timing","🔥 Confusion Matrix"])

    with tab1:
        render_plotly_chart(plot_metrics_comparison_bar(comparison_df), width="stretch")
    with tab2:
        render_plotly_chart(plot_radar_chart(comparison_df), width="stretch")
    with tab3:
        render_plotly_chart(plot_roc_auc_comparison(comparison_df), width="stretch")
    with tab4:
        render_plotly_chart(plot_model_timing(comparison_df), width="stretch")
    with tab5:
        model_sel = st.selectbox("Select model:", ["RF After Tuning","MLP After Tuning"])
        key = "rf_after" if "RF" in model_sel else "mlp_after"
        cm_data = comp.get(key,{}).get("test",{}).get("confusion_matrix")
        cls_names = [k.title() for k,v in comp.get(key,{}).get("test",{}).get("classification_report",{}).items()
                     if isinstance(v,dict) and k not in ("accuracy","macro avg","weighted avg")]
        if cm_data:
            render_plotly_chart(plot_confusion_matrix(cm_data, cls_names, f"Confusion Matrix — {model_sel}"),
                           width="stretch")
        else:
            st.info("Confusion matrix not available yet.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: DISEASE LIBRARY
# ─────────────────────────────────────────────────────────────────────────────
def page_disease_library():
    st.markdown('<div class="section-hdr">🩺 Disease Library</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">📚 Search and browse 100+ diseases. Click any disease card to see detailed medical information.</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([3,1])
    with c1: search = st.text_input("🔍 Search disease:", placeholder="e.g. asthma, diabetes, anxiety...", label_visibility="collapsed")
    with c2: risk_f = st.selectbox("Risk:", ["All","🚨 High","⚠️ Medium","✅ Low"], label_visibility="collapsed")

    # Build disease list from dataset
    all_diseases = []
    try:
        df = load_dataset()
        if not df.empty:
            all_diseases = sorted(df["diseases"].unique().tolist())
    except Exception:
        all_diseases = sorted(DISEASE_INFO.keys())
    if not all_diseases:
        all_diseases = sorted(DISEASE_INFO.keys())

    if search:
        all_diseases = [d for d in all_diseases if search.lower() in d.lower()]
    if risk_f != "All":
        if "High" in risk_f:
            all_diseases = [d for d in all_diseases if d.lower() in HIGH_RISK_DISEASES]
        elif "Medium" in risk_f:
            all_diseases = [d for d in all_diseases if d.lower() in MEDIUM_RISK_DISEASES]
        else:
            all_diseases = [d for d in all_diseases if d.lower() not in HIGH_RISK_DISEASES and d.lower() not in MEDIUM_RISK_DISEASES]

    st.markdown(f"<div style='color:#6B7280;font-size:.82rem;margin-bottom:12px;'>Showing <strong>{len(all_diseases)}</strong> diseases</div>", unsafe_allow_html=True)

    # Grid of buttons
    cols_per_row = 4
    for row_start in range(0, len(all_diseases), cols_per_row):
        cols = st.columns(cols_per_row)
        batch = all_diseases[row_start:row_start + cols_per_row]
        for col, disease in zip(cols, batch):
            with col:
                d_lower = disease.lower()
                if d_lower in HIGH_RISK_DISEASES:
                    badge, bg = "🚨", "#FEF2F2"
                elif d_lower in MEDIUM_RISK_DISEASES:
                    badge, bg = "⚠️", "#FFFBEB"
                else:
                    badge, bg = "✅", "#F5F3FF"
                if st.button(f"{badge} {disease.title()[:22]}", key=f"dl_{disease}", width="stretch"):
                    st.session_state["disease_detail"] = disease

    # Detail panel
    if "disease_detail" in st.session_state:
        sel = st.session_state["disease_detail"]
        info = get_disease_info(sel)
        st.markdown("---")
        risk_html = '<span class="risk-high">🚨 HIGH RISK</span>' if sel.lower() in HIGH_RISK_DISEASES else \
                    '<span class="risk-med">⚠️ MEDIUM RISK</span>' if sel.lower() in MEDIUM_RISK_DISEASES else \
                    '<span class="risk-low">✅ LOW RISK</span>'
        st.markdown(f"""
        <div class="pred-card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;">
            <div>
              <div class="pred-disease">🩺 {sel.title()}</div>
              <div style="margin-top:6px;">{risk_html}</div>
              <div style="margin-top:12px;color:#374151;font-size:.92rem;max-width:700px;">{info['description']}</div>
            </div>
            <div style="font-size:3.5rem;opacity:.2;">🏥</div>
          </div>
        </div>""", unsafe_allow_html=True)

        t1,t2,t3,t4 = st.tabs(["📋 Overview","💊 Treatment","🥗 Diet & Lifestyle","🚨 Emergency"])
        with t1:
            c1,c2 = st.columns(2)
            with c1:
                st.markdown("**🔍 Causes:**")
                for x in info["causes"]: st.markdown(f"  • {x}")
            with c2:
                st.markdown("**🤒 Key Symptoms:**")
                for x in info["key_symptoms"]: st.markdown(f"  • {x}")
        with t2:
            st.markdown(f"**👨‍⚕️ Specialist:** {info['specialist']}")
            c1,c2 = st.columns(2)
            with c1:
                st.markdown("**💊 Medicines:**")
                for x in info["medicines_general"]: st.markdown(f"  • {x}")
            with c2:
                st.markdown("**🛡️ Precautions:**")
                for x in info["precautions"]: st.markdown(f"  • {x}")
        with t3:
            c1,c2 = st.columns(2)
            with c1:
                st.markdown("**🥗 Diet:**")
                for x in info["diet"]: st.markdown(f"  • {x}")
            with c2:
                st.markdown("**🌿 Lifestyle:**")
                for x in info["lifestyle"]: st.markdown(f"  • {x}")
        with t4:
            st.markdown('<div class="danger-box">🚨 <strong>Emergency Warning Signs:</strong></div>', unsafe_allow_html=True)
            for x in info["emergency_signs"]: st.markdown(f"  🚨 {x}")
        st.markdown('<div class="disclaimer-box">' + DISCLAIMER + '</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────────────────────────────────────
def page_about():
    st.markdown('<div class="section-hdr">📚 About This Project</div>', unsafe_allow_html=True)
    t1,t2,t3,t4 = st.tabs(["🎯 Overview","📊 Dataset","🧪 Methodology","🔭 Future Scope"])

    with t1:
        c1,c2 = st.columns([2,1])
        with c1:
            st.markdown("""
            <div class="card">
              <div style="font-size:1.2rem;font-weight:800;color:#4C1D95;margin-bottom:12px;">🏥 Disease Prediction & Intelligent Symptom Checker</div>
              <p style="color:#374151;line-height:1.7;">An AI-powered medical decision-support system that uses machine learning
              and deep learning to predict diseases from patient-reported symptoms with high accuracy.</p>
              <div style="font-weight:700;color:#4C1D95;margin:16px 0 8px;">🎯 Objectives</div>
              <ul style="color:#374151;line-height:1.9;font-size:.9rem;padding-left:18px;">
                <li>Train &amp; compare Random Forest vs MLP on the same 96K-sample dataset</li>
                <li>Complete preprocessing, EDA, feature engineering pipeline</li>
                <li>Optimize with GridSearchCV &amp; RandomizedSearchCV</li>
                <li>Evaluate with 11 comprehensive metrics</li>
                <li>Deploy as premium Streamlit healthcare platform</li>
              </ul>
              <div style="font-weight:700;color:#4C1D95;margin:16px 0 8px;">🛠️ Tech Stack</div>
              <div style="display:flex;flex-wrap:wrap;gap:8px;">
              """ + "".join(f'<span style="background:#F5F3FF;color:#4C1D95;border:1px solid #C4B5FD;border-radius:8px;padding:4px 12px;font-size:.8rem;font-weight:600;">{t}</span>'
                            for t in ["Python 3.11","scikit-learn","TensorFlow 2.15","Keras","Streamlit","Plotly","Pandas","NumPy","joblib"]) +
              "</div></div>", unsafe_allow_html=True)
        with c2:
            for k,v in PROJECT_INFO.items():
                st.markdown(f"""
                <div class="card" style="margin-bottom:10px;padding:14px 16px;">
                  <div style="font-size:.7rem;font-weight:700;color:#6B7280;text-transform:uppercase;">{k.replace('_',' ')}</div>
                  <div style="font-size:.85rem;font-weight:600;color:#4C1D95;margin-top:2px;">{v}</div>
                </div>""", unsafe_allow_html=True)

    with t2:
        st.markdown("""
        <div class="card">
          <div style="font-size:1.1rem;font-weight:800;color:#4C1D95;margin-bottom:16px;">📂 Dataset Description</div>
          <table style="width:100%;border-collapse:collapse;">""" +
          "".join(f"""<tr style="{'background:#FAF5FF' if i%2==0 else 'background:#fff'}">
            <td style="padding:10px 14px;border:1px solid #EDE9FE;font-weight:600;color:#374151;font-size:.88rem;">{row[0]}</td>
            <td style="padding:10px 14px;border:1px solid #EDE9FE;color:#4C1D95;font-weight:700;font-size:.88rem;">{row[1]}</td>
          </tr>""" for i,row in enumerate([
              ("Source File","Diseases_and_Symptoms_dataset.csv"),
              ("Total Samples","96,088 rows"),("Total Columns","231 (1 target + 230 symptoms)"),
              ("Target Variable","diseases (100 unique classes)"),("Feature Type","Binary (0=absent, 1=present)"),
              ("Missing Values","0 (none)"),("Duplicate Rows","0 (none)"),("Train Split","76,870 samples (80%)"),
              ("Test Split","19,218 samples (20%)"),("Stratification","Yes (class-balanced split)"),
              ("Cross-Validation","5-fold Stratified K-Fold"),("Feature Engineering","symptom_count, symptom_density"),
          ])) + "</table></div>", unsafe_allow_html=True)

    with t3:
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div class="card">
              <div style="font-weight:800;color:#4C1D95;margin-bottom:10px;">🔧 Preprocessing Steps</div>
              <ol style="color:#374151;font-size:.88rem;line-height:1.9;padding-left:18px;">
                <li>Load raw CSV dataset</li>
                <li>Data validation (types, ranges)</li>
                <li>Duplicate removal &amp; null fill</li>
                <li>Feature engineering (symptom_count, density)</li>
                <li>LabelEncoder for target variable</li>
                <li>StandardScaler for MLP features</li>
                <li>Stratified 80/20 train/test split</li>
              </ol>
              <div style="font-weight:800;color:#4C1D95;margin:14px 0 10px;">🌳 Random Forest Pipeline</div>
              <ol style="color:#374151;font-size:.88rem;line-height:1.9;padding-left:18px;">
                <li>Baseline: 100 trees, default params</li>
                <li>GridSearchCV: 5-fold, param grid</li>
                <li>RandomizedSearchCV: 30 iters, 5-fold</li>
                <li>Best model by cross-val accuracy</li>
              </ol>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="card">
              <div style="font-weight:800;color:#4C1D95;margin-bottom:10px;">🧠 MLP Pipeline</div>
              <ol style="color:#374151;font-size:.88rem;line-height:1.9;padding-left:18px;">
                <li>Baseline: 2-layer (128→64→100)</li>
                <li>Tuning over 5 architectures</li>
                <li>EarlyStopping, ReduceLROnPlateau</li>
                <li>ModelCheckpoint (best val_acc)</li>
                <li>Best model by validation accuracy</li>
              </ol>
              <div style="font-weight:800;color:#4C1D95;margin:14px 0 10px;">📊 Evaluation Metrics (11)</div>
              <ul style="color:#374151;font-size:.88rem;line-height:1.9;padding-left:18px;">
                <li>Accuracy, Precision, Recall, F1</li>
                <li>ROC AUC (macro OvR), Log Loss</li>
                <li>Cohen Kappa, MCC</li>
                <li>Confusion Matrix (per-class)</li>
                <li>Training Time, Prediction Time</li>
              </ul>
            </div>""", unsafe_allow_html=True)

    with t4:
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div class="card">
              <div style="font-weight:800;color:#4C1D95;margin-bottom:10px;">🔭 Future Enhancements</div>
              <ul style="color:#374151;font-size:.88rem;line-height:1.9;padding-left:18px;">
                <li>🌐 REST API for hospital integration</li>
                <li>📱 React Native mobile application</li>
                <li>🧬 Expand to 500+ disease classes</li>
                <li>🔬 Lab results as additional features</li>
                <li>🌍 Multi-language support</li>
                <li>🤝 Live doctor consultation booking</li>
                <li>📊 XGBoost / LightGBM variants</li>
                <li>🔒 HIPAA-compliant data handling</li>
              </ul>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="card">
              <div style="font-weight:800;color:#4C1D95;margin-bottom:10px;">⚠️ Limitations</div>
              <ul style="color:#374151;font-size:.88rem;line-height:1.9;padding-left:18px;">
                <li>Binary symptoms miss severity/duration</li>
                <li>Not trained on real EHR data</li>
                <li>Cannot replace clinical examination</li>
                <li>May miss rare disease presentations</li>
                <li>No patient history context</li>
              </ul>
            </div>""", unsafe_allow_html=True)
    st.markdown('<div class="disclaimer-box">' + DISCLAIMER + '</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
def page_settings():
    st.markdown('<div class="section-hdr">⚙️ Settings & System Info</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**🎨 Display Settings**")
        st.caption("Use the Dark mode switch in the navigation row to change the app colors.")
        st.toggle("Show confidence bars", value=True, key="show_conf")
        st.toggle("Show symptom count", value=True, key="show_sym_cnt")
        st.toggle("Auto-expand disease details", value=False, key="auto_exp")
        st.slider("Top predictions to show:", 3, 10, 5, key="top_k")
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**🔧 Model Status**")
        available = set(available_inference_models())
        if available == {"rf", "mlp"}:
            st.info("✅ Both trained model files are present")
        elif available:
            st.info("✅ Model files present: " + ", ".join(name.upper() for name in sorted(available)))
            st.caption("Mount the full artifact directory to enable the other model.")
        else:
            st.warning("⚠️ Required inference artifacts are missing")
            st.write(", ".join(missing_shared_inference_artifacts() or missing_inference_artifacts()))
            st.code("DISEASE_MODEL_DIR=/path/to/saved_models", language="bash")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-hdr" style="font-size:1.1rem;">📁 Saved Model Files</div>', unsafe_allow_html=True)
    from src.utils import RF_MODEL_PATH,MLP_MODEL_PATH,LABEL_ENCODER_PATH,SCALER_PATH,FEATURE_NAMES_PATH
    files = {"🌳 Random Forest":RF_MODEL_PATH,"🧠 MLP Model":MLP_MODEL_PATH,
             "🔤 Label Encoder":LABEL_ENCODER_PATH,"📏 Scaler":SCALER_PATH,
             "📋 Feature Names":FEATURE_NAMES_PATH,"📊 Comparison":COMPARISON_PATH}
    rows = []
    for name,path in files.items():
        exists = path.exists()
        size = f"{path.stat().st_size/1024:.0f} KB" if exists else "—"
        rows.append({"File": name, "Status": "✅ Ready" if exists else "❌ Missing",
                     "Filename": path.name, "Size": size})
    render_dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    inject_css()
    page = render_topnav()
    {
        "Home":            page_home,
        "Symptom Checker": page_symptom_checker,
        "Analytics":       page_analytics,
        "AI Models":       page_ai_models,
        "Performance":     page_performance,
        "Disease Library": page_disease_library,
        "About":           page_about,
        "Settings":        page_settings,
    }.get(page, page_home)()

if __name__ == "__main__":
    main()


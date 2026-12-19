"""Shared light-enterprise design system for the MRE Streamlit dashboard."""

import streamlit as st

# Palette (light theme only).
BG = "#F8FAFC"
CARD = "#FFFFFF"
TEXT = "#1E293B"
MUTED = "#64748B"
ACCENT = "#0F766E"
SUCCESS = "#16A34A"
WARNING = "#D97706"
FAILURE = "#DC2626"
BORDER = "#E2E8F0"

_CSS = f"""
<style>
:root {{
    --mre-bg: {BG};
    --mre-card: {CARD};
    --mre-text: {TEXT};
    --mre-muted: {MUTED};
    --mre-accent: {ACCENT};
    --mre-success: {SUCCESS};
    --mre-warning: {WARNING};
    --mre-failure: {FAILURE};
    --mre-border: {BORDER};
}}
.stApp {{ background-color: {BG}; }}
[data-testid="stHeader"] {{ background: rgba(248, 250, 252, 0.92); }}
.block-container {{ padding-top: 1.4rem; max-width: 1180px; }}
h1, h2, h3, h4 {{ color: {TEXT}; }}
p, label, [data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
[data-testid="stSidebar"] {{
    background-color: {CARD};
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] * {{ color: {TEXT}; }}
hr {{ border-color: {BORDER}; }}
.mre-kpi {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    min-height: 96px;
    margin-bottom: 8px;
}}
.mre-kpi .label {{
    font-size: 0.72rem;
    font-weight: 600;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.mre-kpi .value {{
    font-size: 1.5rem;
    font-weight: 650;
    color: {TEXT};
    line-height: 1.25;
    margin-top: 4px;
}}
.mre-kpi .sub {{ font-size: 0.78rem; color: {MUTED}; margin-top: 2px; }}
.mre-badge {{
    display: inline-block;
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    margin: 2px 4px 2px 0;
}}
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def _tone_color(tone):
    return {
        "success": SUCCESS,
        "failure": FAILURE,
        "warning": WARNING,
        "accent": ACCENT,
        "muted": MUTED,
    }.get(tone, TEXT)


def kpi_card(label, value, sub=None, tone=None):
    color = _tone_color(tone)
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="mre-kpi"><div class="label">{label}</div>'
        f'<div class="value" style="color:{color};">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def badge(text, tone):
    color = _tone_color(tone)
    st.markdown(
        f'<span class="mre-badge" style="color:{color};'
        f'background:{color}1A;border:1px solid {color}40;">{text}</span>',
        unsafe_allow_html=True,
    )


def section(title, subtitle=None):
    st.markdown(f"### {title}")
    if subtitle:
        st.markdown(
            f'<p style="color:{MUTED};font-size:0.9rem;margin-top:-8px;">'
            f"{subtitle}</p>",
            unsafe_allow_html=True,
        )

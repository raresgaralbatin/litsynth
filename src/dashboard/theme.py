"""Modern theme for the dashboard.

A single ``apply_theme()`` call injects:
  - Inter font (the de-facto modern UI font, also used by shadcn/ui, Vercel, Linear)
  - A refined color palette anchored on slate/zinc neutrals + a single accent
  - Tighter spacing for a more information-dense look
  - Card-style metric containers with subtle shadows
  - Better focus rings on inputs / buttons (accessibility)
  - Slimmer sidebar with clear section headings

Design philosophy: shadcn/ui-inspired — neutral surfaces, single accent
color, generous typography, soft shadows. The dashboard reads as a
professional research tool rather than a notebook prototype.
"""

from __future__ import annotations

import streamlit as st


# ---- design tokens -----------------------------------------------------------

# A muted research-tool palette: zinc neutrals + a single deep accent.
# Mirrors the Tailwind v3 zinc scale + a slate-blue accent that won't fight
# Plotly's default Viridis palette in the heatmaps.

COLORS = {
    "accent": "#1e293b",        # deep slate — the "primary" color
    "accent_hover": "#0f172a",
    "accent_subtle": "#f1f5f9",  # for hovers / selected backgrounds
    "border": "#e2e8f0",
    "border_strong": "#cbd5e1",
    "bg": "#ffffff",
    "bg_subtle": "#f8fafc",
    "text": "#0f172a",
    "text_muted": "#64748b",
    "success": "#16a34a",
    "warning": "#d97706",
    "error": "#dc2626",
}

FONT_STACK = (
    "'Inter', -apple-system, BlinkMacSystemFont, 'SF Pro Display', "
    "'Segoe UI', Roboto, sans-serif"
)
MONO_STACK = (
    "'JetBrains Mono', 'SF Mono', 'Cascadia Mono', Menlo, Consolas, monospace"
)


def apply_theme() -> None:
    """Inject the modern CSS theme. Call once at the top of app.py."""
    st.markdown(_CSS, unsafe_allow_html=True)


def section_header(title: str, subtitle: str | None = None) -> None:
    """Render a clean, opinionated section header.

    Use this instead of st.header / st.markdown("## …") for section starts —
    it provides consistent vertical rhythm and adds a small subtitle line.
    """
    sub_html = (
        f'<div class="rs-section-subtitle">{subtitle}</div>' if subtitle else ""
    )
    st.markdown(
        f'<div class="rs-section-header">'
        f'<div class="rs-section-title">{title}</div>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def page_hero(title: str, subtitle: str, accent: str | None = None) -> None:
    """Render a page hero block — title + subtitle + optional accent tag.

    Replaces the old st.title + st.caption pair on each page.
    """
    accent_html = (
        f'<span class="rs-hero-accent">{accent}</span>' if accent else ""
    )
    st.markdown(
        f'<div class="rs-page-hero">'
        f"{accent_html}"
        f'<h1 class="rs-hero-title">{title}</h1>'
        f'<p class="rs-hero-subtitle">{subtitle}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


# ---- CSS ---------------------------------------------------------------------


_CSS = f"""
<!-- Inter + Material Symbols from Google Fonts -->
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=block" rel="stylesheet">
<link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">

<style>
/* ---- root + typography -------------------------------------------------- */

html, body, [data-testid="stAppViewContainer"] * {{
    font-family: {FONT_STACK} !important;
}}

/* Restore Streamlit's icon font on every icon span — the global rule above
   force-applied Inter to everything, including the elements that need the
   Material Symbols ligature font; that broke the expander chevrons, the
   sidebar collapse arrows, the dialog close button etc. and showed the
   raw ligature names ("arrow_drop_down", "keyboard_double_arrow_left").
   The selectors below cover Streamlit 1.58's three icon mount points. */
.material-symbols-rounded,
.material-icons,
[data-testid="stIconMaterial"],
span[data-baseweb="icon"] svg,
.stMarkdown .material-symbols-rounded,
[class*="material-symbols-"],
[class*="material-icons-"] {{
    font-family: 'Material Symbols Rounded',
                 'Material Icons',
                 'Material Symbols Outlined' !important;
    font-feature-settings: 'liga' !important;
    -webkit-font-feature-settings: 'liga' !important;
    font-display: block !important;
}}

code, pre, [data-testid="stCode"] * {{
    font-family: {MONO_STACK} !important;
    font-size: 0.85rem !important;
}}

h1 {{
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
    color: {COLORS["text"]} !important;
}}
h2, h3 {{
    font-weight: 600 !important;
    letter-spacing: -0.015em !important;
    color: {COLORS["text"]} !important;
}}

/* ---- main container spacing -------------------------------------------- */

[data-testid="stMain"] .block-container {{
    padding-top: 2rem !important;
    padding-bottom: 4rem !important;
    max-width: 1280px !important;
}}

/* ---- sidebar ---------------------------------------------------------- */

[data-testid="stSidebar"] {{
    background: {COLORS["bg_subtle"]} !important;
    border-right: 1px solid {COLORS["border"]} !important;
}}

[data-testid="stSidebar"] [data-testid="stMarkdown"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdown"] h3,
[data-testid="stSidebar"] .stHeadingContainer h2 {{
    font-size: 0.7rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: {COLORS["text_muted"]} !important;
    font-weight: 600 !important;
    margin-top: 1rem !important;
}}

/* ---- page hero (custom component) ------------------------------------- */

.rs-page-hero {{
    margin-bottom: 2rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid {COLORS["border"]};
}}

.rs-hero-accent {{
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {COLORS["text_muted"]};
    margin-bottom: 0.5rem;
}}

.rs-hero-title {{
    font-size: 2rem !important;
    line-height: 1.1 !important;
    margin: 0 !important;
}}

.rs-hero-subtitle {{
    margin-top: 0.5rem !important;
    color: {COLORS["text_muted"]} !important;
    font-size: 0.95rem !important;
    max-width: 65ch;
}}

/* ---- section header --------------------------------------------------- */

.rs-section-header {{
    margin-top: 2.5rem;
    margin-bottom: 1rem;
}}

.rs-section-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: {COLORS["text"]};
    letter-spacing: -0.01em;
}}

.rs-section-subtitle {{
    margin-top: 0.25rem;
    font-size: 0.85rem;
    color: {COLORS["text_muted"]};
}}

/* ---- metrics ---------------------------------------------------------- */

[data-testid="stMetric"] {{
    background: {COLORS["bg"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    padding: 1rem 1.25rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}}

/* ---- sidebar run-metadata strip + track chips ------------------------- */

.rs-meta-strip {{
    margin: 0.4rem 0 0.9rem 0;
    font-size: 0.85rem;
    color: {COLORS["text_muted"]};
    line-height: 1.3;
    font-variant-numeric: tabular-nums;
}}

.rs-meta-num {{
    color: {COLORS["text"]};
    font-weight: 600;
    margin-right: 0.25rem;
}}

.rs-meta-label {{
    color: {COLORS["text_muted"]};
    font-weight: 400;
    margin-right: 0.15rem;
}}

.rs-meta-dot {{
    color: {COLORS["border_strong"]};
    margin: 0 0.5rem;
}}

.rs-chip-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.3rem 0 0.6rem 0;
}}

.rs-chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    background: {COLORS["bg"]};
    border: 1px solid {COLORS["border"]};
    font-size: 0.78rem;
    color: {COLORS["text"]};
    line-height: 1;
    font-weight: 500;
}}

.rs-chip-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}}
.rs-chip-dot-on  {{ background: {COLORS["success"]}; }}
.rs-chip-dot-off {{ background: {COLORS["border_strong"]}; }}

[data-testid="stMetricLabel"] {{
    color: {COLORS["text_muted"]} !important;
    font-size: 0.78rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    font-weight: 500 !important;
}}

[data-testid="stMetricValue"] {{
    font-size: 1.75rem !important;
    font-weight: 600 !important;
    color: {COLORS["text"]} !important;
    line-height: 1.1 !important;
}}

/* ---- buttons ---------------------------------------------------------- */

.stButton > button {{
    border-radius: 6px !important;
    font-weight: 500 !important;
    border: 1px solid {COLORS["border_strong"]} !important;
    transition: all 0.15s ease !important;
}}

.stButton > button:hover {{
    border-color: {COLORS["accent"]} !important;
    background: {COLORS["accent_subtle"]} !important;
}}

.stButton > button[kind="primary"] {{
    background: {COLORS["accent"]} !important;
    color: white !important;
    border-color: {COLORS["accent"]} !important;
}}

.stButton > button[kind="primary"]:hover {{
    background: {COLORS["accent_hover"]} !important;
    border-color: {COLORS["accent_hover"]} !important;
}}

/* ---- inputs ----------------------------------------------------------- */

[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] {{
    border-radius: 6px !important;
}}

[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within,
[data-baseweb="select"]:focus-within {{
    border-color: {COLORS["accent"]} !important;
    box-shadow: 0 0 0 3px {COLORS["accent_subtle"]} !important;
}}

/* ---- tabs ------------------------------------------------------------- */

.stTabs [data-baseweb="tab-list"] {{
    border-bottom: 1px solid {COLORS["border"]} !important;
    gap: 0 !important;
}}

.stTabs [data-baseweb="tab"] {{
    padding: 0.5rem 1rem !important;
    border-radius: 0 !important;
    color: {COLORS["text_muted"]} !important;
    font-weight: 500 !important;
}}

.stTabs [data-baseweb="tab"][aria-selected="true"] {{
    color: {COLORS["text"]} !important;
    border-bottom: 2px solid {COLORS["accent"]} !important;
}}

/* ---- dividers --------------------------------------------------------- */

hr {{
    border-color: {COLORS["border"]} !important;
    margin: 1.5rem 0 !important;
}}

/* ---- code blocks ------------------------------------------------------ */

[data-testid="stCode"], pre code {{
    background: {COLORS["bg_subtle"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 6px !important;
}}

/* ---- alerts / info ---------------------------------------------------- */

[data-testid="stAlert"] {{
    border-radius: 8px !important;
    border: 1px solid {COLORS["border"]} !important;
    padding: 1rem 1.25rem !important;
}}

/* ---- expanders -------------------------------------------------------- */

[data-testid="stExpander"] {{
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 8px !important;
    background: {COLORS["bg"]} !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}}

[data-testid="stExpander"] summary {{
    font-weight: 500 !important;
    color: {COLORS["text"]} !important;
}}

/* ---- dataframes ------------------------------------------------------- */

[data-testid="stDataFrame"] {{
    border-radius: 8px !important;
    border: 1px solid {COLORS["border"]} !important;
    overflow: hidden;
}}

/* ---- hide Streamlit deploy / menu in production --------------------- */

[data-testid="stDeployButton"], [data-testid="stToolbar"] {{
    visibility: hidden !important;
}}

/* ---- navigation list in sidebar -------------------------------------- */

[data-testid="stSidebarNav"] li > div:has(a[aria-current="true"]) {{
    background: {COLORS["accent_subtle"]} !important;
    border-left: 3px solid {COLORS["accent"]};
}}

[data-testid="stSidebarNav"] a {{
    font-weight: 500 !important;
    color: {COLORS["text"]} !important;
}}
</style>
"""


__all__ = ["apply_theme", "section_header", "page_hero", "COLORS"]

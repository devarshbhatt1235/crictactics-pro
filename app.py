import html
import json
import os
from datetime import date
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.etl_pipeline import (
    validate_and_enrich_deliveries,
    build_explicit_name_resolver,
    attach_explicit_resolved_names,
    generate_demo_deliveries,
    generate_demo_t20i_deliveries,
)
from src.ml_engine import train_and_validate_win_probability, find_similar_players
from src.backtesting import run_squad_selector_backtest, run_auction_value_backtest
from src.stats_engine import (
    compute_team_dominance_and_form,
    compute_player_profiles_with_rar_war,
    compute_player_form_tracker,
    compute_batter_phase_stats,
    compute_bowler_phase_stats,
    compute_matchup_matrix_bayesian,
    build_opposition_intelligence,
    compute_venue_intelligence,
    compute_post_match_review,
    recommend_death_over_bowler,
)
from src.optimizers import (
    validate_custom_auction_csv,
    optimize_squad_universal,
    evaluate_impact_player_scenarios,
    validate_manual_xi,
    explain_bench_players,
    allocate_bowling_plans,
    validate_manual_bowling_plan,
    simulate_correlated_match_scenarios,
    compare_ai_vs_edited_xi,
    optimize_auction_bundles,
)
from src.workspace_state import (
    create_scenario_record,
    scenarios_to_dataframe,
    create_post_match_note,
    export_workspace_json,
    import_workspace_json,
)
from src.reports import (
    generate_pre_match_dossier_html,
    generate_opposition_report_html,
    generate_death_bowling_memo_html,
    generate_post_match_report_html,
    generate_mi_case_study_html,
    build_excel_workbook_bytes,
)

# Floodlight Navy + Gold Semantic Palette (No pure #000 or pure #FFF)
BG_NAVY = "#0B1220"
PANEL_NAVY = "#131C2E"
PRIMARY_BLUE = "#1F6FEB"
ACCENT_GOLD = "#F5B301"
TEXT_OFFWHITE = "#E6EDF7"
GOOD_GREEN = "#22C55E"
WARN_AMBER = "#F59E0B"
RISK_RED = "#EF4444"
NEUTRAL_SLATE = "#94A3B8"
UNCERTAINTY_BLUE = "#60A5FA"
CHART_SEQ = ["#1F6FEB", "#F5B301", "#22C55E", "#EF4444"]

st.set_page_config(
    page_title="CricTactics Pro | Coach-Controlled T20 Decision Support",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- FLOODLIGHT NAVY + GOLD DESIGN SYSTEM CSS ---
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {TEXT_OFFWHITE};
    }}
    header[data-testid="stHeader"] {{
        background: rgba(11, 18, 32, 0.90) !important;
        backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    }}
    .block-container {{
        padding-top: 3.75rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 1.8rem !important;
        padding-right: 1.8rem !important;
        max-width: 1500px;
    }}
    section[data-testid="stSidebar"] {{
        background: {PANEL_NAVY} !important;
        border-right: 1px solid rgba(148, 163, 184, 0.15);
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
        background: rgba(11, 18, 32, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 9px;
        padding: 8px 11px !important;
        margin-bottom: 6px !important;
        transition: border-color 0.15s ease;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
        border-color: {ACCENT_GOLD};
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
        background: linear-gradient(90deg, rgba(31, 111, 235, 0.28) 0%, rgba(19, 28, 46, 0.95) 100%) !important;
        border: 1px solid {ACCENT_GOLD} !important;
        border-left: 4px solid {ACCENT_GOLD} !important;
    }}

    /* High-Contrast Buttons (Accessible Gold/Blue) */
    .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
        background: {PRIMARY_BLUE} !important;
        color: {TEXT_OFFWHITE} !important;
        border: 1px solid #60A5FA !important;
        font-weight: 700 !important;
        border-radius: 9px !important;
        white-space: nowrap !important;
    }}
    .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
        background: #2563EB !important;
        border-color: {ACCENT_GOLD} !important;
    }}
    .stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {{
        background: {PANEL_NAVY} !important;
        color: {TEXT_OFFWHITE} !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        font-weight: 600 !important;
        border-radius: 9px !important;
        white-space: nowrap !important;
    }}

    /* Calm, Authoritative Hero Header */
    .hero-banner {{
        background: linear-gradient(120deg, #0E1729 0%, #132342 60%, #111C33 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-left: 5px solid {ACCENT_GOLD};
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }}
    .hero-eyebrow {{
        font-size: 0.69rem; font-weight: 800; letter-spacing: 0.12em; text-transform: uppercase; color: {ACCENT_GOLD}; margin-bottom: 3px;
    }}
    .hero-title {{
        font-family: 'Space Grotesk', sans-serif; font-size: 1.62rem; font-weight: 700; color: {TEXT_OFFWHITE}; margin: 0; line-height: 1.2;
    }}
    .hero-sub {{ color: {NEUTRAL_SLATE}; font-size: 0.85rem; margin-top: 4px; }}
    .pill-row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .pill {{ padding: 4px 11px; border-radius: 999px; font-size: 0.71rem; font-weight: 700; white-space: nowrap; }}
    .pill-blue {{ background: rgba(31, 111, 235, 0.18); border: 1px solid rgba(96, 165, 250, 0.45); color: #93C5FD; }}
    .pill-gold {{ background: rgba(245, 179, 1, 0.15); border: 1px solid rgba(245, 179, 1, 0.50); color: #FDE047; }}
    .pill-green {{ background: rgba(34, 197, 94, 0.15); border: 1px solid rgba(34, 197, 94, 0.45); color: #86EFAC; }}

    /* Headline Recommendation Card (Gold Highlight on Every Hero Page) */
    .headline-rec {{
        background: linear-gradient(95deg, rgba(31, 111, 235, 0.16) 0%, {PANEL_NAVY} 100%);
        border: 1px solid rgba(245, 179, 1, 0.45);
        border-left: 5px solid {ACCENT_GOLD};
        border-radius: 12px;
        padding: 15px 20px;
        margin: 10px 0 14px 0;
    }}
    .headline-q {{ font-size: 0.72rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.08em; color: {ACCENT_GOLD}; }}
    .headline-ans {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.22rem; font-weight: 700; color: {TEXT_OFFWHITE}; margin-top: 4px; line-height: 1.3; }}
    .headline-sub {{ font-size: 0.83rem; color: #CBD5E1; margin-top: 5px; line-height: 1.45; }}

    /* Uncertainty & Limitation Callout (Soft Shaded Blue) */
    .uncertainty-box {{
        background: rgba(96, 165, 250, 0.09);
        border: 1px solid rgba(96, 165, 250, 0.28);
        border-left: 4px solid {UNCERTAINTY_BLUE};
        border-radius: 10px;
        padding: 11px 15px;
        margin: 12px 0;
        font-size: 0.83rem;
        color: #CBD5E1;
        line-height: 1.48;
    }}

    /* Semantic KPI Cards */
    .kpi-card {{
        background: {PANEL_NAVY};
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid var(--accent, {PRIMARY_BLUE});
        border-radius: 11px;
        padding: 13px 15px;
        margin-bottom: 10px;
    }}
    .kpi-label {{ font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: {NEUTRAL_SLATE}; }}
    .kpi-value {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.48rem; font-weight: 700; color: {TEXT_OFFWHITE}; margin-top: 4px; line-height: 1.15; }}
    .kpi-value-gold {{ color: {ACCENT_GOLD} !important; }}
    .kpi-delta {{ font-size: 0.75rem; font-weight: 600; margin-top: 5px; }}
    .d-good {{ color: {GOOD_GREEN}; }} .d-warn {{ color: {WARN_AMBER}; }} .d-risk {{ color: {RISK_RED}; }} .d-neu {{ color: {UNCERTAINTY_BLUE}; }}

    /* Section Header */
    .sec-hdr {{
        font-family: 'Space Grotesk', sans-serif; font-size: 1.04rem; font-weight: 700; color: {TEXT_OFFWHITE};
        border-left: 4px solid {ACCENT_GOLD}; padding-left: 10px; margin: 14px 0 9px 0;
    }}

    /* XI Cards */
    .xi-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 8px; }}
    .xi-player {{
        background: {PANEL_NAVY}; border: 1px solid rgba(148, 163, 184, 0.20); border-top: 3px solid {PRIMARY_BLUE};
        border-radius: 10px; padding: 11px 12px; display: flex; flex-direction: column; justify-content: space-between; min-height: 124px;
    }}
    .xi-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
    .xi-num {{ font-size: 0.66rem; font-weight: 800; color: {NEUTRAL_SLATE}; text-transform: uppercase; }}
    .xi-score {{ background: rgba(245, 179, 1, 0.16); color: {ACCENT_GOLD}; font-weight: 800; font-size: 0.74rem; padding: 2px 7px; border-radius: 6px; white-space: nowrap; }}
    .xi-name {{ font-family: 'Space Grotesk', sans-serif; font-size: 0.94rem; font-weight: 700; color: {TEXT_OFFWHITE}; margin: 4px 0 3px 0; }}
    .xi-tags {{ font-size: 0.71rem; color: {NEUTRAL_SLATE}; display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }}
    .badge {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.65rem; font-weight: 700; white-space: nowrap; }}
    .b-blue {{ background: rgba(31, 111, 235, 0.22); color: #93C5FD; }}
    .b-gold {{ background: rgba(245, 179, 1, 0.20); color: #FDE047; }}
    .b-green {{ background: rgba(34, 197, 94, 0.20); color: #86EFAC; }}
    .b-warn {{ background: rgba(245, 158, 11, 0.22); color: #FCD34D; }}
    .xi-why {{ font-size: 0.72rem; color: #CBD5E1; margin-top: 6px; line-height: 1.38; border-top: 1px solid rgba(148,163,184,0.14); padding-top: 5px; }}

    /* Scout Card */
    .scout-card {{ background: {PANEL_NAVY}; border: 1px solid rgba(148, 163, 184, 0.22); border-top: 4px solid {ACCENT_GOLD}; border-radius: 12px; padding: 16px; }}
    .pct-row {{ margin: 9px 0; }}
    .pct-head {{ display: flex; justify-content: space-between; font-size: 0.78rem; font-weight: 600; color: {TEXT_OFFWHITE}; margin-bottom: 4px; }}
    .pct-track {{ background: rgba(148, 163, 184, 0.16); border-radius: 999px; height: 8px; overflow: hidden; }}
    .pct-fill {{ height: 100%; border-radius: 999px; }}

    /* App Footer */
    .app-footer {{
        margin-top: 28px; padding-top: 12px; border-top: 1px solid rgba(148, 163, 184, 0.16);
        font-size: 0.76rem; color: {NEUTRAL_SLATE}; text-align: center;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def show_chart(fig: go.Figure, height: int = 385, legend_bottom: bool = True) -> None:
    """Matches Floodlight Navy + Gold template with guaranteed zero title/legend overlap."""
    legend_cfg = (
        dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, title_text="")
        if legend_bottom
        else dict(bgcolor="rgba(0,0,0,0)", orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02, title_text="")
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_NAVY,
        plot_bgcolor=PANEL_NAVY,
        font=dict(family="Inter, sans-serif", color=TEXT_OFFWHITE, size=12),
        title=dict(font=dict(family="Space Grotesk, sans-serif", size=14, color=TEXT_OFFWHITE), x=0.01, xanchor="left", y=0.97, yanchor="top"),
        height=height,
        margin=dict(l=18, r=18, t=52, b=74 if legend_bottom else 30),
        hoverlabel=dict(bgcolor=PANEL_NAVY, bordercolor=ACCENT_GOLD, font_size=12),
        xaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.25)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.25)"),
        legend=legend_cfg,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "displayModeBar": "hover", "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})


def render_kpi(label: str, value: str, delta: str = "", dtype: str = "neu", accent: str = PRIMARY_BLUE, gold_value: bool = False):
    cls = {"good": "d-good", "warn": "d-warn", "risk": "d-risk", "neu": "d-neu"}.get(dtype, "d-neu")
    vcls = "kpi-value kpi-value-gold" if gold_value else "kpi-value"
    st.markdown(
        f'<div class="kpi-card" style="--accent:{accent};"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="{vcls}">{html.escape(value)}</div>'
        f'<div class="kpi-delta {cls}">{html.escape(delta)}</div></div>',
        unsafe_allow_html=True,
    )


def render_headline_card(question: str, answer: str, sub: str):
    st.markdown(
        f'<div class="headline-rec"><div class="headline-q">{html.escape(question)}</div>'
        f'<div class="headline-ans">{html.escape(answer)}</div>'
        f'<div class="headline-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def render_uncertainty_note(text: str):
    st.markdown(f'<div class="uncertainty-box"><strong>📏 Uncertainty &amp; Scope Note:</strong> {html.escape(text)}</div>', unsafe_allow_html=True)


def section_header(text: str):
    st.markdown(f'<div class="sec-hdr">{html.escape(text)}</div>', unsafe_allow_html=True)


def pct_color(p: int) -> str:
    return GOOD_GREEN if p >= 80 else (PRIMARY_BLUE if p >= 55 else (WARN_AMBER if p >= 35 else RISK_RED))


@st.cache_data(show_spinner="Loading & validating Cricsheet match engine...")
def load_competition_engine(comp_mode: str):
    is_t20i = (comp_mode == "India T20I / ICC Scouting")
    parquet_path = os.path.join("data", "t20i_deliveries.parquet" if is_t20i else "ipl_deliveries.parquet")
    squads_path = os.path.join("data", "india_t20i_squads.csv" if is_t20i else "ipl_2027_squads.csv")
    shortlist_path = os.path.join("data", "ipl_2027_auction_shortlist.csv")
    purses_path = os.path.join("data", "ipl_2027_purses.csv")

    data_mode = "Historical Cricsheet T20I" if is_t20i else "Historical Cricsheet T20"
    if not os.path.exists(parquet_path):
        if is_t20i:
            generate_demo_t20i_deliveries("data", n_matches_per_season=12)
            data_mode = "Synthetic T20I Demo Mode"
        else:
            generate_demo_deliveries("data", n_matches_per_season=18)
            data_mode = "Synthetic T20 Demo Mode"

    raw = pd.read_parquet(parquet_path)
    clean_df, quality_report = validate_and_enrich_deliveries(raw, "data")
    if (clean_df["match_id"].astype(str).str.startswith(("9000", "9500"))).all():
        data_mode = "Synthetic T20I Demo Mode" if is_t20i else "Synthetic T20 Demo Mode"
    quality_report["data_mode"] = data_mode

    modeled_df, model_meta = train_and_validate_win_probability(clean_df)
    for col in modeled_df.select_dtypes(include=["float64"]).columns:
        modeled_df[col] = modeled_df[col].astype("float32")
    for col in modeled_df.select_dtypes(include=["int64"]).columns:
        if col != "match_id":
            modeled_df[col] = pd.to_numeric(modeled_df[col], downcast="integer")

    squads = pd.read_csv(squads_path) if os.path.exists(squads_path) else pd.DataFrame()
    shortlist = pd.read_csv(shortlist_path) if os.path.exists(shortlist_path) else pd.DataFrame()
    purses = pd.read_csv(purses_path) if os.path.exists(purses_path) else pd.DataFrame()

    resolver = build_explicit_name_resolver(modeled_df, "data")
    if not squads.empty:
        squads = attach_explicit_resolved_names(squads, resolver)
    if not shortlist.empty:
        shortlist = attach_explicit_resolved_names(shortlist, resolver)

    return modeled_df, squads, shortlist, purses, resolver, quality_report, model_meta


if "saved_scenarios" not in st.session_state:
    st.session_state["saved_scenarios"] = []
if "post_match_notes" not in st.session_state:
    st.session_state["post_match_notes"] = []

# --- SIDEBAR: FOCUSED 3 HERO PAGES + ADVANCED GROUP (Priority B) ---
st.sidebar.markdown(
    f"""
    <div style="padding:2px 2px 10px 2px;">
        <div style="font-size:0.67rem;font-weight:800;letter-spacing:0.12em;color:{ACCENT_GOLD};text-transform:uppercase;">DECISION SUPPORT FOR COACHES</div>
        <div style="font-family:'Space Grotesk';font-size:1.36rem;font-weight:700;color:{TEXT_OFFWHITE};margin-top:2px;">🏏 CricTactics Pro</div>
    </div>
    """,
    unsafe_allow_html=True,
)

comp_mode = st.sidebar.radio(
    "Competition Mode",
    ["Franchise T20 (2027 Snapshot)", "India T20I / ICC Scouting"],
    horizontal=False,
)
is_t20i_mode = (comp_mode == "India T20I / ICC Scouting")

df_raw, squads_df, shortlist_default, purses_df, name_resolver, q_report, model_meta = load_competition_engine(comp_mode)

st.sidebar.markdown("##### ⭐ Core Matchday Tools")
HERO_PAGES = [
    "🎯 Opposition & Matchups",
    "🧩 Impact XI & Squad Studio",
    "🔥 Phase & Death Bowling Plan",
]
ADVANCED_PAGES = [
    "📊 Backtests & Model Audit",
    "👤 Player 360° & Form",
    "🏟️ Venue & Toss Lab",
    "💰 Auction Knapsack",
    "📝 Post-Match Review",
    "📄 Case Study, Memos & Export",
]

nav_group = st.sidebar.radio("Navigation", HERO_PAGES + ["⚙️ Advanced Modules..."], label_visibility="collapsed")
if nav_group == "⚙️ Advanced Modules...":
    active_page = st.sidebar.selectbox("Select Advanced Module", ADVANCED_PAGES)
else:
    active_page = nav_group

st.sidebar.markdown("---")
st.sidebar.markdown("##### 🔍 Data Filters")
seasons = sorted(df_raw["season"].unique().tolist())
sel_seasons = st.sidebar.slider("Season Window", int(min(seasons)), int(max(seasons)), (max(int(min(seasons)), int(max(seasons)) - 4), int(max(seasons))))
innings_filter = st.sidebar.radio("Innings Scope", ["All Innings", "1st Innings (Setting)", "2nd Innings (Chasing)"])
active_only_toggle = st.sidebar.toggle("Active Registered Players Only", value=True)
analyst_actor = st.sidebar.text_input("Analyst / Coach Name", value="Performance Analyst")

df = df_raw[(df_raw["season"] >= sel_seasons[0]) & (df_raw["season"] <= sel_seasons[1])].copy()
if innings_filter == "1st Innings (Setting)":
    df = df[df["innings"] == 1]
elif innings_filter == "2nd Innings (Chasing)":
    df = df[df["innings"] == 2]

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    <div class="kpi-card" style="padding:10px;--accent:{GOOD_GREEN};">
        <div class="kpi-label">Data &amp; Model Status</div>
        <div style="font-size:0.86rem;font-weight:700;color:{TEXT_OFFWHITE};margin-top:2px;">{html.escape(q_report['data_mode'])}</div>
        <div style="font-size:0.74rem;color:{UNCERTAINTY_BLUE};margin-top:2px;">{len(df):,} balls &bull; Held-out Brier {model_meta['val_brier']:.4f}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- HERO BANNER ---
st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <div class="hero-eyebrow">{'INDIA NATIONAL TEAM & ICC SCOUTING MODE' if is_t20i_mode else 'COACH-CONTROLLED T20 SQUAD & MATCH DECISION SUPPORT'}</div>
            <div class="hero-title">CricTactics Pro</div>
            <div class="hero-sub">An independent decision-support tool that recommends playing XIs, bowling plans and opposition matchups from ball-by-ball data, while the coach keeps the final call.</div>
        </div>
        <div class="pill-row">
            <span class="pill pill-green">✓ {q_report['matches_count']:,} MATCHES</span>
            <span class="pill pill-blue">{html.escape(model_meta['active_model_name'])} (Brier {model_meta['val_brier']:.4f})</span>
            <span class="pill pill-gold">SAVED SCENARIOS: {len(st.session_state['saved_scenarios'])}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- GLOBAL TOP RIBBON: TEAM, OPPONENT, VENUE, DATE ---
teams_list = sorted(squads_df["team"].unique().tolist())
venues_list = sorted(df["venue"].unique().tolist())

with st.container(border=True):
    gc1, gc2, gc3, gc4, gc5 = st.columns([1.25, 1.25, 1.65, 0.95, 0.95])
    def_team = "India" if (is_t20i_mode and "India" in teams_list) else ("Mumbai Indians" if "Mumbai Indians" in teams_list else teams_list[0])
    ctx_team = gc1.selectbox("🏏 Focus Team", teams_list, index=teams_list.index(def_team), key=f"g_team_{is_t20i_mode}")
    opp_choices = [t for t in teams_list if t != ctx_team]
    ctx_opp = gc2.selectbox("⚔️ Opponent", opp_choices, index=0, key=f"g_opp_{is_t20i_mode}")
    def_v = "Wankhede Stadium, Mumbai" if "Wankhede Stadium, Mumbai" in venues_list else venues_list[0]
    ctx_venue = gc3.selectbox("🏟️ Venue", venues_list, index=venues_list.index(def_v), key=f"g_ven_{is_t20i_mode}")
    ctx_date = gc4.date_input("📅 Match Date", value=date(2027, 4, 12), key="g_date")
    gc5.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    ctx_impact = gc5.toggle("Impact 12", value=(not is_t20i_mode), disabled=is_t20i_mode, key=f"g_imp_{is_t20i_mode}")

enforce_os_cap = not is_t20i_mode
ctx_key = f"{comp_mode}|{ctx_team}|{ctx_opp}|{ctx_venue}|{ctx_impact}|{sel_seasons}"


@st.cache_data(show_spinner=False)
def cached_venue_intel(df_slice: pd.DataFrame, ven: str, sq_df: pd.DataFrame):
    return compute_venue_intelligence(df_slice, ven, sq_df)


def get_ai_and_opp_baselines():
    opp_res = optimize_squad_universal(df, squads_df, ctx_opp, ctx_venue, include_impact_sub=ctx_impact, enforce_overseas_cap=enforce_os_cap)
    ai_res = optimize_squad_universal(df, squads_df, ctx_team, ctx_venue, include_impact_sub=ctx_impact, enforce_overseas_cap=enforce_os_cap, opp_xi_df=opp_res["xi_df"])
    if st.session_state.get("studio_ctx_key") != ctx_key:
        st.session_state["studio_ctx_key"] = ctx_key
        base_names = ai_res["xi_df"]["player_full"].tolist() if ai_res["status"] == "optimal" else []
        st.session_state["edited_xi_names"] = list(base_names)
        st.session_state["undo_stack"] = []
        st.session_state["locked_players"] = []
        st.session_state["excluded_players"] = []
        st.session_state["manual_bowling_plan"] = None
        st.session_state["last_override_meta"] = {"actor": analyst_actor, "reason": "AI Baseline (No Override)", "notes": "", "status": "Draft"}
    return ai_res, opp_res


def push_undo():
    st.session_state["undo_stack"].append(list(st.session_state["edited_xi_names"]))


active_names_set = set(squads_df["resolved_name"]) | (set() if is_t20i_mode else set(shortlist_default["resolved_name"]))
player_lookup = {r["resolved_name"]: (r["team"], r["status"], r["batting_hand"], r["bowling_group"], r.get("bowling_style", "Pace")) for _, r in squads_df.iterrows()}
if not is_t20i_mode:
    for _, r in shortlist_default.iterrows():
        player_lookup.setdefault(r["resolved_name"], ("Curated Shortlist", r["auction_source"], r["batting_hand"], r["bowling_group"], r.get("bowling_style", "Pace")))


# ==============================================================================
# HERO PAGE 1: OPPOSITION & MATCHUPS
# ==============================================================================
if active_page == HERO_PAGES[0]:
    opp_intel = build_opposition_intelligence(df, squads_df, ctx_team, ctx_opp)
    opp_memo_html = generate_opposition_report_html(ctx_team, ctx_opp, ctx_venue, opp_intel)

    # 1. Headline Recommendation Card + Print Coach Memo
    top_threat = opp_intel["bat_threats"].iloc[0] if not opp_intel["bat_threats"].empty else None
    top_vuln = opp_intel["style_vulnerabilities"].iloc[0] if not opp_intel["style_vulnerabilities"].empty else None

    h_col, b_col = st.columns([3.2, 1.0])
    with h_col:
        if top_threat is not None and top_vuln is not None:
            ans_txt = f"Primary Threat: {top_threat['player_full']} (+{top_threat['RAR']:.1f} RAR) | Key Exploitable Matchup: Target {top_vuln['striker']} with {top_vuln['bowling_style']}"
            sub_txt = f"Against {top_vuln['bowling_style']}, {top_vuln['striker']} scores at Bayesian Adj SR <b>{top_vuln['adj_sr']:.1f}</b> ({int(top_vuln['runs'])} runs off {int(top_vuln['balls'])} balls, {int(top_vuln['dismissals'])} dismissals &bull; Sample: {top_vuln['confidence']})."
        else:
            ans_txt = f"Opposition Scouting Brief: {ctx_opp} at {ctx_venue.split(',')[0]}"
            sub_txt = "Review batter threats, bowling-style vulnerabilities, and Bayesian head-to-head intervals below."
        render_headline_card(f"HOW DO WE EXPLOIT {ctx_opp.upper()}?", ans_txt, sub_txt)
    with b_col:
        st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
        st.download_button("🖨️ Print Coach Memo (1-Page)", data=opp_memo_html, file_name=f"Coach_Memo_Opposition_{ctx_opp.replace(' ','_')}.html", mime="text/html", type="primary", use_container_width=True)

    # 2. Evidence
    c_th1, c_th2 = st.columns(2)
    with c_th1:
        section_header(f"{ctx_opp} Top Batting Threats (Ranked by Runs Above Replacement)")
        if not opp_intel["bat_threats"].empty:
            st.dataframe(opp_intel["bat_threats"], use_container_width=True, hide_index=True, height=250)
    with c_th2:
        section_header(f"{ctx_opp} Bowling-Style Vulnerabilities (Min 15 Balls)")
        if not opp_intel["style_vulnerabilities"].empty:
            st.dataframe(opp_intel["style_vulnerabilities"], use_container_width=True, hide_index=True, height=250)

    section_header("Head-to-Head Bayesian Matchup Matrix (95% Credible Intervals)")
    phase_mu = st.radio("Phase Filter", ["All", "Powerplay", "Middle", "Death"], horizontal=True)
    opp_bat_def = squads_df[(squads_df["team"] == ctx_opp) & (squads_df["role"].isin(["Batter", "WK-Batter", "All-Rounder"]))]["resolved_name"].head(6).tolist()
    our_bowl_def = squads_df[(squads_df["team"] == ctx_team) & (squads_df["role"].isin(["Bowler", "All-Rounder"])) & (squads_df["bowling_group"] != "None")]["resolved_name"].head(6).tolist()

    all_bats = sorted(df["striker"].unique().tolist())
    all_bowls = sorted(df["bowler"].unique().tolist())
    m1, m2 = st.columns(2)
    sel_bats = m1.multiselect("Opposition Batters", all_bats, default=[b for b in opp_bat_def if b in all_bats][:6] or all_bats[:5])
    sel_bowls = m2.multiselect(f"{ctx_team} Bowlers", all_bowls, default=[b for b in our_bowl_def if b in all_bowls][:6] or all_bowls[:5])

    if sel_bats and sel_bowls:
        h2h = compute_matchup_matrix_bayesian(df, sel_bats, sel_bowls, phase_filter=phase_mu)
        chm, cstat = st.columns([1.25, 1])
        with chm:
            if not h2h.empty:
                piv_v = h2h.pivot(index="striker", columns="bowler", values="adj_sr").reindex(index=sel_bats, columns=sel_bowls)
                piv_t = h2h.pivot(index="striker", columns="bowler", values="label").reindex(index=sel_bats, columns=sel_bowls).fillna("—")
                fig_hm = go.Figure(data=go.Heatmap(
                    z=piv_v.fillna(132.0).values, x=piv_v.columns.tolist(), y=piv_v.index.tolist(),
                    text=piv_t.values, texttemplate="%{text}", textfont=dict(size=11),
                    colorscale=[[0.0, "#991B1B"], [0.5, PANEL_NAVY], [1.0, "#15803D"]], zmid=132.0, colorbar=dict(title="Adj SR"),
                ))
                fig_hm.update_layout(title=f"Bayesian Matchup Matrix ({phase_mu} Phase) — Red = Bowler Edge | Green = Batter Edge")
                show_chart(fig_hm, height=390, legend_bottom=False)
            else:
                st.info("No direct ball-by-ball encounters found for this pair/phase.")
        with cstat:
            st.markdown("##### Statistical Evidence & Sample-Size Warnings")
            if not h2h.empty:
                hd = h2h.sort_values("adj_sr")[["striker", "bowler", "label", "adj_sr", "ci_low", "ci_high", "confidence", "stat_note"]].copy()
                hd["95% CI"] = hd.apply(lambda r: f"[{r['ci_low']:.0f}–{r['ci_high']:.0f}]", axis=1)
                st.dataframe(hd[["striker", "bowler", "label", "adj_sr", "95% CI", "confidence", "stat_note"]], use_container_width=True, hide_index=True, height=355)

    # 3. Uncertainty & Limitations
    render_uncertainty_note("All matchup strike rates apply Normal-Normal Bayesian shrinkage (k=24 balls toward 132 par) so 6-ball flukes are not over-trusted. Cricsheet does not include ball-tracking line/length or fielding positions.")


# ==============================================================================
# HERO PAGE 2: IMPACT XI & SQUAD SELECTION STUDIO (HUMAN-IN-THE-LOOP)
# ==============================================================================
elif active_page == HERO_PAGES[1]:
    ai_baseline_res, opp_baseline_res = get_ai_and_opp_baselines()
    v_info_global = cached_venue_intel(df, ctx_venue, squads_df)

    if ai_baseline_res["status"] != "optimal":
        st.error(f"Strict MILP Optimization Infeasible — No Invalid Fallback Returned: {ai_baseline_res['reason']}")
    else:
        full_squad = ai_baseline_res["full_squad"]
        spin_friendly = ai_baseline_res["spin_friendly"]
        all_sq_names = full_squad["player_full"].tolist()

        val_res = validate_manual_xi(st.session_state["edited_xi_names"], full_squad, include_impact_sub=ctx_impact, spin_friendly=spin_friendly)
        edited_xi_df = val_res["ordered_df"]
        edited_bal = val_res["balance"]
        bench_df = explain_bench_players(full_squad, st.session_state["edited_xi_names"], excluded_players=st.session_state["excluded_players"])

        ai_sim = simulate_correlated_match_scenarios(v_info_global, ai_baseline_res["xi_df"], opp_baseline_res["xi_df"], n_sims=1500)
        ed_sim = simulate_correlated_match_scenarios(v_info_global, edited_xi_df, opp_baseline_res["xi_df"], n_sims=1500)
        comp_diff = compare_ai_vs_edited_xi(ai_baseline_res["xi_df"], edited_xi_df, ai_sim, ed_sim, ai_baseline_res["balance"], edited_bal)

        cur_bp_df = st.session_state.get("manual_bowling_plan")
        if not isinstance(cur_bp_df, pd.DataFrame) or cur_bp_df.empty:
            cur_bp_df = ai_baseline_res["bowling_plans"].get("Defending (Attacking)", pd.DataFrame())

        pre_memo_html = generate_pre_match_dossier_html(
            team=ctx_team, opp_team=ctx_opp, venue=ctx_venue, match_date=str(ctx_date),
            v_info=v_info_global, ai_xi_df=ai_baseline_res["xi_df"], final_xi_df=edited_xi_df,
            final_balance=edited_bal, impact_plan=ai_baseline_res["impact_plan"],
            bowling_plan_df=cur_bp_df, sim=ed_sim, comp_diff=comp_diff,
            override_meta=st.session_state.get("last_override_meta", {}),
            matchup_alerts=pd.DataFrame(), model_meta=model_meta, season_window=sel_seasons,
        )

        # 1. Headline Recommendation Card + Print Coach Memo
        h_c, b_c = st.columns([3.2, 1.0])
        with h_c:
            ord_note = edited_xi_df["order_strategy_note"].iloc[0] if ("order_strategy_note" in edited_xi_df.columns and not edited_xi_df.empty) else "Role-aware batting order"
            render_headline_card(
                f"WHO SHOULD PLAY FOR {ctx_team.upper()} AT {ctx_venue.split(',')[0].upper()}?",
                f"Projected Win Prob: {ed_sim['team_win_prob']}% (±{ed_sim['mc_se_pct']}%) | Score Band: {int(ed_sim['team_p10_p50_p90'][0])}–{int(ed_sim['team_p10_p50_p90'][2])} Runs",
                f"<b>Batting Order Logic:</b> {html.escape(str(ord_note))}. &bull; <b>Impact Plan:</b> {html.escape(ai_baseline_res['impact_plan'])}",
            )
        with b_c:
            st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
            st.download_button("🖨️ Print Coach Memo (1-Page)", data=pre_memo_html, file_name=f"Coach_Memo_XI_{ctx_team.replace(' ','_')}.html", mime="text/html", type="primary", use_container_width=True)

        # Toolbar: Locks, Exclusions (Availability/Workload), Optimize Around Edits, Undo, Reset
        with st.container(border=True):
            tb1, tb2, tb3, tb4, tb5 = st.columns([1.8, 1.8, 1.25, 0.75, 0.90])
            locked_sel = tb1.multiselect("🔒 Lock Must-Play Players", options=all_sq_names, default=[p for p in st.session_state["locked_players"] if p in all_sq_names])
            st.session_state["locked_players"] = locked_sel
            excluded_sel = tb2.multiselect("🚫 Exclude (Rested / Clash / Doubtful)", options=[p for p in all_sq_names if p not in locked_sel], default=[p for p in st.session_state["excluded_players"] if p in all_sq_names and p not in locked_sel])
            st.session_state["excluded_players"] = excluded_sel

            tb3.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if tb3.button("⚡ Optimize Edits", type="primary", use_container_width=True):
                reopt = optimize_squad_universal(
                    df, squads_df, ctx_team, ctx_venue, include_impact_sub=ctx_impact,
                    enforce_overseas_cap=enforce_os_cap, locked_players=locked_sel, excluded_players=excluded_sel,
                    opp_xi_df=opp_baseline_res["xi_df"],
                )
                if reopt["status"] == "optimal":
                    push_undo()
                    st.session_state["edited_xi_names"] = reopt["xi_df"]["player_full"].tolist()
                    st.session_state["manual_bowling_plan"] = None
                    st.success("Optimized remaining slots around your locks & exclusions!")
                    st.rerun()
                else:
                    st.error(f"Infeasible: {reopt['reason']}")

            tb4.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if tb4.button("↩️ Undo", use_container_width=True, disabled=(len(st.session_state["undo_stack"]) == 0)):
                st.session_state["edited_xi_names"] = st.session_state["undo_stack"].pop()
                st.session_state["manual_bowling_plan"] = None
                st.rerun()

            tb5.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if tb5.button("🔄 Reset AI", use_container_width=True):
                push_undo()
                st.session_state["edited_xi_names"] = ai_baseline_res["xi_df"]["player_full"].tolist()
                st.session_state["locked_players"] = []
                st.session_state["excluded_players"] = []
                st.session_state["manual_bowling_plan"] = None
                st.rerun()

        # 3-Column Studio
        col_pool, col_ed, col_val = st.columns([1.05, 1.65, 1.0])
        with col_pool:
            section_header("Bench Pool & 'Why Left Out?'")
            q_s = st.text_input("Search bench", placeholder="Filter player...", label_visibility="collapsed")
            b_view = bench_df[bench_df["player_full"].str.contains(q_s, case=False, na=False)] if q_s else bench_df
            for _, br in b_view.iterrows():
                nat_b = '<span class="badge b-gold">OS</span>' if br["is_overseas"] else '<span class="badge b-blue">IND</span>'
                wl_b = f'<span class="badge b-warn">{html.escape(str(br.get("workload_flag", "")))}</span>' if str(br.get("workload_flag", "Normal")) != "Normal" else ""
                st.markdown(
                    f"""<div class="kpi-card" style="padding:10px 12px;margin-bottom:7px;--accent:#475569;">
                        <div class="xi-top"><span style="font-weight:700;font-size:0.86rem;">{html.escape(str(br['player_full']))}</span><span class="xi-score">{br['impact_score']:.1f}</span></div>
                        <div class="xi-tags" style="margin-top:3px;"><span>{html.escape(str(br['role']))}</span> &bull; <span>{br['batting_hand']}</span> {nat_b if enforce_os_cap else ''} {wl_b}</div>
                        <div style="font-size:0.71rem;color:{ACCENT_GOLD};margin-top:5px;"><strong>Why left out:</strong> {html.escape(str(br['why_not_selected']))}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        with col_ed:
            section_header(f"Selected Lineup & Batting Order ({ctx_team})")
            ed_names = st.session_state["edited_xi_names"]
            bench_names = bench_df["player_full"].tolist()

            rc1, rc2, rc3 = st.columns([1.25, 1.25, 0.75])
            out_pick = rc1.selectbox("Player Out", ed_names, key="rep_out")
            in_pick = rc2.selectbox("Player In (Bench)", bench_names if bench_names else ["None"], key="rep_in")
            rc3.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if rc3.button("🔁 Swap", use_container_width=True, disabled=(len(bench_names) == 0)):
                push_undo()
                nl = list(ed_names)
                nl[ed_names.index(out_pick)] = in_pick
                st.session_state["edited_xi_names"] = nl
                st.session_state["manual_bowling_plan"] = None
                st.rerun()

            oc1, oc2, oc3 = st.columns([1.7, 0.75, 0.75])
            move_pick = oc1.selectbox("Reorder Batting Position", [f"#{i+1} {p}" for i, p in enumerate(ed_names)], key="move_p")
            m_idx = int(move_pick.split(" ")[0].replace("#", "")) - 1
            oc2.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if oc2.button("⬆️ Up", use_container_width=True, disabled=(m_idx <= 0)):
                push_undo()
                nl = list(ed_names)
                nl[m_idx - 1], nl[m_idx] = nl[m_idx], nl[m_idx - 1]
                st.session_state["edited_xi_names"] = nl
                st.rerun()
            oc3.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if oc3.button("⬇️ Down", use_container_width=True, disabled=(m_idx >= len(ed_names) - 1)):
                push_undo()
                nl = list(ed_names)
                nl[m_idx + 1], nl[m_idx] = nl[m_idx], nl[m_idx + 1]
                st.session_state["edited_xi_names"] = nl
                st.rerun()

            cards_html = '<div class="xi-grid">'
            for _, r in edited_xi_df.iterrows():
                nat_html = ('<span class="badge b-gold">OS</span>' if r["is_overseas"] else '<span class="badge b-blue">IND</span>') if enforce_os_cap else ""
                lock_html = '<span class="badge b-green">LOCKED</span>' if r["player_full"] in locked_sel else ""
                wl_html = '<span class="badge b-warn">WORKLOAD</span>' if str(r.get("workload_flag", "Normal")) != "Normal" else ""
                cards_html += (
                    f'<div class="xi-player">'
                    f'<div>'
                    f'  <div class="xi-top"><span class="xi-num">Bat #{int(r["Bat #"])} &bull; {html.escape(str(r["role"]))}</span><span class="xi-score">{r["impact_score"]:.1f}</span></div>'
                    f'  <div class="xi-name">{html.escape(str(r["player_full"]))}</div>'
                    f'  <div class="xi-tags"><span>{r["batting_hand"]}</span> &bull; <span>{html.escape(str(r["bowling_style"]))}</span> {nat_html} {lock_html} {wl_html}</div>'
                    f'</div>'
                    f'<div class="xi-why">{html.escape(str(r["selection_reason"]))}</div>'
                    f'</div>'
                )
            cards_html += "</div>"
            st.markdown(cards_html, unsafe_allow_html=True)

        with col_val:
            section_header("Rules, Balance & Save")
            if val_res["blocking_errors"]:
                for err in val_res["blocking_errors"]:
                    st.error(f"⛔ BLOCKING: {err}")
            elif val_res["advisory_warnings"]:
                st.warning(f"⚠️ {val_res['status_label']}")
                for w in val_res["advisory_warnings"]:
                    st.caption(f"• {w}")
            else:
                st.success("✓ ALL RULES & BALANCE CHECKS PASSED")

            if edited_bal:
                os_line = f"• Overseas Players: <b style='color:{ACCENT_GOLD};'>{edited_bal['overseas_count']} / 4</b><br>" if enforce_os_cap else ""
                st.markdown(
                    f"""<div class="kpi-card" style="padding:12px;--accent:{ACCENT_GOLD};">
                        <div class="kpi-label">Live Team Balance</div>
                        <div style="font-size:0.83rem;margin-top:6px;line-height:1.7;">
                            {os_line}
                            • Wicketkeepers: <b>{edited_bal['wk_count']}</b><br>
                            • Bowling Options: <b>{edited_bal['bowling_options']}</b> ({edited_bal['pace_spin_balance']})<br>
                            • Top-6 Hand Mix: <b>{edited_bal['top6_lr_mix']}</b><br>
                            • Batting Depth: <b>{edited_bal['batting_depth_index']}</b>
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            scen_name = st.text_input("Scenario Name", value=f"{ctx_team[:3].upper()} vs {ctx_opp[:3].upper()} @ {ctx_venue.split(',')[0]}")
            ov_reason = st.selectbox("Override Reason", ["Tactical Matchup", "Pitch Read", "Workload / Back-to-Back", "International Clash / Availability", "Recent Form", "Coach Preference", "AI Baseline (No Override)"])
            ov_notes = st.text_area("Coach Notes", placeholder="Why was this change made?", height=62)
            wf_status = st.selectbox("Status", ["Draft", "Analyst Review", "Coach Review", "Final"])
            save_disabled = (wf_status == "Final" and not val_res["can_finalize"])
            if st.button("💾 Save Scenario Snapshot", type="primary", use_container_width=True, disabled=save_disabled):
                rec = create_scenario_record(
                    st.session_state["saved_scenarios"], scen_name, ctx_team, ctx_opp, ctx_venue,
                    str(ctx_date), wf_status, analyst_actor, ov_reason, ov_notes,
                    ai_baseline_res["xi_df"]["player_full"].tolist(), st.session_state["edited_xi_names"],
                    locked_sel, cur_bp_df.to_dict("records") if isinstance(cur_bp_df, pd.DataFrame) else [],
                    {"status": val_res["status_label"], "errors": val_res["blocking_errors"], "warnings": val_res["advisory_warnings"]},
                    comp_diff, f"{q_report['seasons_span']} ({q_report['matches_count']}m)", model_meta["model_version"],
                )
                st.session_state["saved_scenarios"].append(rec)
                st.session_state["last_override_meta"] = {"actor": analyst_actor, "reason": ov_reason, "notes": ov_notes, "status": wf_status}
                st.success(f"Saved Scenario #{rec['id']} ({wf_status})!")

        # Dedicated Impact Player Decision Model (Priority B Hero Feature)
        if ctx_impact and not is_t20i_mode:
            st.markdown("---")
            section_header("⚡ Impact Player Decision Model (Toss & Match-State Scenarios)")
            imp_df = evaluate_impact_player_scenarios(edited_xi_df, bench_df)
            if not imp_df.empty:
                st.dataframe(imp_df, use_container_width=True, hide_index=True)

        # AI vs Edited XI Comparison
        st.markdown("---")
        section_header("⚖️ AI Recommended XI vs. Edited XI — Scenario Impact")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            chg = f"In: {', '.join(comp_diff['players_in']) or 'Order Only'} | Out: {', '.join(comp_diff['players_out']) or 'None'}" if comp_diff["has_changes"] else "Matches AI Baseline"
            render_kpi("Lineup Changes", f"{len(comp_diff['players_in'])} Swap(s)", chg, "neu", PRIMARY_BLUE)
        with c2:
            render_kpi("Edited Win Prob", f"{ed_sim['team_win_prob']}% (±{ed_sim['mc_se_pct']}%)", f"{comp_diff['wp_delta_pct']:+.1f}% vs AI ({ai_sim['team_win_prob']}%)", "good" if comp_diff["wp_delta_pct"] >= 0 else "risk", GOOD_GREEN if comp_diff["wp_delta_pct"] >= 0 else RISK_RED, gold_value=True)
        with c3:
            p10, p50, p90 = ed_sim["team_p10_p50_p90"]
            render_kpi("Score Band (P10–50–90)", f"{int(p10)} – {int(p50)} – {int(p90)}", f"Mean {ed_sim['team_proj_score']} ({comp_diff['score_delta']:+.1f} vs AI)", "neu", PRIMARY_BLUE)
        with c4:
            render_kpi("Sim Convergence", f"±{ed_sim['convergence_delta_pct']}%", f"500 vs {ed_sim['n_sims']} runs", "good" if ed_sim["convergence_delta_pct"] < 1.5 else "warn", GOOD_GREEN)

        render_uncertainty_note("Impact scores combine Bayesian phase performance with IPL/T20I workload. Workload badges are user-managed operational flags, not medical or GPS fitness predictions.")


# ==============================================================================
# HERO PAGE 3: PHASE & DEATH BOWLING PLAN ("WHO BOWLS THE 18TH OVER?")
# ==============================================================================
elif active_page == HERO_PAGES[2]:
    ai_baseline_res, opp_baseline_res = get_ai_and_opp_baselines()
    if ai_baseline_res["status"] != "optimal":
        st.error(ai_baseline_res["reason"])
    else:
        val_res = validate_manual_xi(st.session_state["edited_xi_names"], ai_baseline_res["full_squad"], include_impact_sub=ctx_impact, spin_friendly=ai_baseline_res["spin_friendly"])
        active_xi = val_res["ordered_df"] if val_res["can_finalize"] else ai_baseline_res["xi_df"]

        # Interactive Over-Specific Question Selector ("Who should bowl the 18th over against this batter?")
        opp_batters = squads_df[(squads_df["team"] == ctx_opp) & (squads_df["role"].isin(["Batter", "WK-Batter", "All-Rounder"]))]["resolved_name"].tolist()
        avail_strikers = sorted(df["striker"].unique().tolist())
        opp_in_data = [b for b in opp_batters if b in avail_strikers] or avail_strikers[:10]

        q1, q2, q3 = st.columns([1.4, 0.9, 1.1])
        target_batter = q1.selectbox("Opposition Batter at the Crease", opp_in_data, index=0)
        target_over = q2.slider("Target Over # (Death Focus: 16–20)", 1, 20, 18)
        plan_mode = q3.radio("Match Plan Mode", ["Defending (Attacking)", "Chasing / Containing"], horizontal=True)

        death_rec = recommend_death_over_bowler(df, active_xi, target_batter, target_over_num=target_over)
        bowl_stats_now = compute_bowler_phase_stats(df)
        auto_plans = allocate_bowling_plans(active_xi, bowl_stats_now)
        auto_bp = auto_plans.get(plan_mode, pd.DataFrame())

        # 1. Headline Recommendation Card + Print Coach Memo
        h_c, b_c = st.columns([3.2, 1.0])
        with h_c:
            best_why = death_rec.get("best", {}).get("Why This Pick", "")
            render_headline_card(
                f"WHO SHOULD BOWL OVER {target_over} AGAINST {target_batter.upper()}?",
                death_rec["headline"],
                f"<b>Why this pick:</b> {html.escape(best_why)}",
            )
        with b_c:
            st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
            memo_html = generate_death_bowling_memo_html(ctx_team, ctx_opp, ctx_venue, target_over, target_batter, death_rec, auto_bp, plan_mode)
            st.download_button("🖨️ Print Coach Memo (1-Page)", data=memo_html, file_name=f"Coach_Memo_Over{target_over}_{ctx_team.replace(' ','_')}.html", mime="text/html", type="primary", use_container_width=True)

        # 2. Evidence: Ranked Over-Specific Bowlers + Manual 20-Over Editor
        c_left, c_right = st.columns([1.15, 1.15])
        with c_left:
            section_header(f"Over {target_over} Bowler Suitability Ranking vs {target_batter}")
            if not death_rec["ranked_df"].empty:
                st.dataframe(death_rec["ranked_df"], use_container_width=True, hide_index=True, height=280)

                rdf = death_rec["ranked_df"].sort_values("Suitability")
                fig_d = go.Figure(go.Bar(
                    x=rdf["Suitability"], y=rdf["Bowler"], orientation="h",
                    marker_color=[ACCENT_GOLD if i == len(rdf) - 1 else PRIMARY_BLUE for i in range(len(rdf))],
                    text=rdf["Suitability"].apply(lambda v: f"{v:.1f}"), textposition="outside",
                ))
                fig_d.update_layout(title=f"Over {target_over} Suitability Score (Gold = Top Recommendation)", xaxis_title="Composite Suitability Score")
                show_chart(fig_d, height=290, legend_bottom=True)

        with c_right:
            section_header(f"Manual 20-Over Bowling Plan Builder ({plan_mode})")
            st.caption("Edit Powerplay (6), Middle (9), and Death (5) overs — max 4 overs/bowler, total = 20:")
            if not auto_bp.empty:
                edited_bp = st.data_editor(
                    auto_bp[["Bowler", "Style", "PP Overs", "Mid Overs", "Death Overs"]],
                    disabled=["Bowler", "Style"], use_container_width=True, hide_index=True,
                    key=f"hero_bp_{plan_mode}_{ctx_key}_{hash(tuple(st.session_state['edited_xi_names']))}",
                )
                bp_val = validate_manual_bowling_plan(edited_bp)
                st.session_state["manual_bowling_plan"] = bp_val["validated_df"]

                if not bp_val["valid"]:
                    st.error("⛔ Rule Error: " + " | ".join(bp_val["errors"]))
                elif bp_val["warnings"]:
                    st.warning("⚠️ Advisory: " + " | ".join(bp_val["warnings"]))
                else:
                    st.success("✓ Valid 20-Over Allocation (PP=6, Mid=9, Death=5, all bowlers ≤ 4 overs)")

                vdf_bp = bp_val["validated_df"]
                fig_bp = go.Figure()
                for cname, clr, lbl in [("PP Overs", PRIMARY_BLUE, "Powerplay (1–6)"), ("Mid Overs", ACCENT_GOLD, "Middle (7–15)"), ("Death Overs", RISK_RED, "Death (16–20)")]:
                    fig_bp.add_trace(go.Bar(y=vdf_bp["Bowler"], x=vdf_bp[cname], name=lbl, orientation="h", marker_color=clr, text=vdf_bp[cname].replace(0, ""), textposition="inside"))
                fig_bp.update_layout(barmode="stack", title="20-Over Phase Allocation", xaxis=dict(title="Overs", dtick=1, range=[0, 4.5]))
                show_chart(fig_bp, height=290, legend_bottom=True)

        # 3. Uncertainty & Limitations
        render_uncertainty_note(death_rec["uncertainty_note"])


# ==============================================================================
# ADVANCED 1: BACKTESTS & MODEL VALIDATION AUDIT (PRIORITY A & D)
# ==============================================================================
elif active_page == ADVANCED_PAGES[0]:
    render_headline_card(
        "DOES THE MODEL ACTUALLY WORK ON UNSEEN DATA?",
        f"Active Win-Prob Model: {model_meta['active_model_name']} — Held-Out Brier {model_meta['val_brier']:.4f} (95% CI [{model_meta['val_brier_ci_95'][0]}, {model_meta['val_brier_ci_95'][1]}])",
        html.escape(model_meta["parsimony_note"]),
    )

    section_header("1. Chronological Win-Probability Model Comparison (HGB vs. Logistic vs. Naive 0.50)")
    if not model_meta["model_comparison_df"].empty:
        st.dataframe(model_meta["model_comparison_df"], use_container_width=True, hide_index=True)

    c_cal, c_imp = st.columns(2)
    with c_cal:
        rel_df = model_meta.get("reliability_df", pd.DataFrame())
        if not rel_df.empty:
            fig_rel = go.Figure()
            fig_rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=NEUTRAL_SLATE), name="Perfect Calibration"))
            fig_rel.add_trace(go.Scatter(x=rel_df["Predicted Prob"], y=rel_df["Observed Win Freq"], mode="lines+markers", line=dict(color=PRIMARY_BLUE, width=3), marker=dict(size=8, color=ACCENT_GOLD), name="Held-Out Observed"))
            fig_rel.update_layout(title=f"Reliability Diagram ({model_meta['val_matches']} Unseen Matches)", xaxis_title="Predicted Win Prob", yaxis_title="Observed Win Rate")
            show_chart(fig_rel, height=360, legend_bottom=True)
    with c_imp:
        fimp = model_meta.get("feature_importance_df", pd.DataFrame())
        if not fimp.empty:
            fig_fi = px.bar(fimp.sort_values("Brier Importance"), x="Brier Importance", y="Feature", orientation="h", color_discrete_sequence=[PRIMARY_BLUE], title="Feature Importance (Includes Venue Par, Toss, Dew Proxy & Pitch Index)")
            show_chart(fig_fi, height=360, legend_bottom=True)

    # Priority A: Historical Squad Selector Backtest + Auction Value Backtest
    st.markdown("---")
    bt_sq = run_squad_selector_backtest(df_raw, max_eval_matches=80)
    bt_auc = run_auction_value_backtest(df_raw, shortlist_default, purse_cr=25.0) if not is_t20i_mode else {"status": "n/a"}

    cb1, cb2 = st.columns(2)
    with cb1:
        section_header("2. Historical Squad Selector Backtest (Chronological Split)")
        if bt_sq["status"] == "ok":
            s = bt_sq["summary"]
            bk1, bk2 = st.columns(2)
            with bk1:
                render_kpi("Mean XI Overlap", f"{s['mean_overlap_pct']}%", f"Across {s['eval_matches']} unseen matches", "neu", PRIMARY_BLUE, gold_value=True)
            with bk2:
                hi_w = f"{s['high_overlap_win_pct']}%" if pd.notna(s["high_overlap_win_pct"]) else "N/A"
                lo_w = f"{s['low_overlap_win_pct']}%" if pd.notna(s["low_overlap_win_pct"]) else "N/A"
                render_kpi("High vs Low Overlap Win %", f"{hi_w} vs {lo_w}", f"High n={s['high_overlap_n']} | Low n={s['low_overlap_n']}", "good", GOOD_GREEN)
            st.markdown("##### Honest Failure Cases (High Model Alignment Yet Lost)")
            if not bt_sq["failure_cases_df"].empty:
                st.dataframe(bt_sq["failure_cases_df"][["season", "team", "venue", "overlap_pct", "actual_prior_val", "failure_note"]], use_container_width=True, hide_index=True, height=220)
        else:
            st.info("Need at least 15 matches to run chronological squad backtest.")

    with cb2:
        section_header("3. Auction Value-for-Money Backtest (Held-Out Season)")
        if bt_auc.get("status") == "ok":
            st.dataframe(bt_auc["comparison_df"], use_container_width=True, hide_index=True, height=160)
            st.caption("Evaluates prior-season Value-per-₹Cr picks on realized held-out season Replacement Value (RAR + RSAR) vs. naive highest-price stars and 200 random feasible bundles.")
        else:
            st.info("Auction backtest applies in Franchise T20 mode with >=2 seasons.")

        section_header("4. Explicit Data & Model Limitations")
        st.markdown(
            """
            * **No ball-tracking or line/length data:** Cricsheet records delivery outcomes, not Hawk-Eye pitch coordinates, seam/swing movement, or bowling speeds.
            * **No fielding or fitness data:** Catches dropped, boundary saves, injury risk, and GPS workload are not captured; availability flags are manual staff inputs.
            * **Observational dew proxy:** 2nd-innings spin economy shift is historical venue correlation, not a live humidity/moisture sensor reading.
            * **Curated auction estimates:** The 62-player shortlist is a dated analyst shortlist with estimated price bands, not the complete official BCCI auction register.
            """
        )


# ==============================================================================
# ADVANCED 2: PLAYER 360° & FORM TRACKER
# ==============================================================================
elif active_page == ADVANCED_PAGES[1]:
    bat_prof, bowl_prof, rep_baselines = compute_player_profiles_with_rar_war(df, active_names=(active_names_set if active_only_toggle else None))
    s1, s2, s3 = st.columns([1.0, 1.5, 1.4])
    scout_disc = s1.radio("Discipline", ["Batter 360°", "Bowler 360°"], horizontal=True)

    if scout_disc == "Batter 360°" and not bat_prof.empty:
        blist = bat_prof.sort_values("RAR", ascending=False)["striker"].tolist()
        sel_p = s2.selectbox("Primary Batter", blist)
        compare_ps = s3.multiselect("Compare Side-by-Side", [b for b in blist if b != sel_p], default=[])
        prow = bat_prof[bat_prof["striker"] == sel_p].iloc[0]
        form_res = compute_player_form_tracker(df_raw, sel_p, "Batting")
        p_team, p_stat, p_hand, _, _ = player_lookup.get(sel_p, ("Historical", "Inactive", "RHB", "None", "None"))

        c1, c2, c3 = st.columns([1.05, 1.25, 1.0])
        with c1:
            bars = [
                ("Value Above Repl. (RAR)", int(prow["pct_rae"]), f"{prow['RAR']:+.1f} runs"),
                ("Scoring Speed (SR)", int(prow["pct_sr"]), f"{prow['sr']:.1f}"),
                ("Boundary Power %", int(prow["pct_bnd"]), f"{prow['boundary_pct']:.1f}%"),
                ("Dot-Ball Avoidance", int(prow["pct_rot"]), f"{100 - prow['dot_pct']:.1f}%"),
                ("Clutch WPA / Match", int(prow["pct_wpa"]), f"{prow['wpa_per_match']:+.2f}%"),
            ]
            bars_html = "".join([f'<div class="pct-row"><div class="pct-head"><span>{l}</span><span>{rv} <strong style="color:{pct_color(pc)};">({pc}th)</strong></span></div><div class="pct-track"><div class="pct-fill" style="width:{max(pc,4)}%;background:{pct_color(pc)};"></div></div></div>' for l, pc, rv in bars])
            st.markdown(f'<div class="scout-card"><div style="font-size:0.71rem;font-weight:700;color:{ACCENT_GOLD};">{html.escape(p_team.upper())} &bull; {p_hand} &bull; {prow["confidence"]} (n={int(prow["balls"])}b)</div><div style="font-family:Space Grotesk;font-size:1.5rem;font-weight:700;margin:3px 0;">{html.escape(sel_p)}</div><div style="font-size:0.76rem;color:#93C5FD;margin-bottom:10px;">Role: {html.escape(str(prow["Archetype"]))} &bull; Form: {form_res["status"]} &bull; Consistency: {form_res["consistency"]}%</div>{bars_html}</div>', unsafe_allow_html=True)
        with c2:
            section_header("Last 5 / 10 / 20 Innings Form")
            if not form_res["summary_df"].empty:
                st.dataframe(form_res["summary_df"], use_container_width=True, hide_index=True, height=175)
            if not form_res["inns_df"].empty:
                fig_f = px.line(form_res["inns_df"].tail(25), x="inn_num", y="rolling_5_sr", markers=True, color_discrete_sequence=[PRIMARY_BLUE], title="Rolling 5-Innings Strike Rate")
                fig_f.add_hline(y=prow["sr"], line_dash="dash", line_color=ACCENT_GOLD)
                show_chart(fig_f, height=270, legend_bottom=True)
        with c3:
            b_ph = compute_batter_phase_stats(df)
            p_ph = b_ph[b_ph["striker"] == sel_p].copy()
            if not p_ph.empty:
                fig_ph = go.Figure(go.Bar(x=p_ph["phase"], y=p_ph["adj_true_sr"], error_y=dict(type="data", array=(p_ph["ci_high"] - p_ph["adj_true_sr"]), visible=True, color=UNCERTAINTY_BLUE), marker_color=[GOOD_GREEN if v >= 0 else RISK_RED for v in p_ph["adj_true_sr"]], text=p_ph["adj_true_sr"].apply(lambda v: f"{v:+.1f}"), textposition="outside"))
                fig_ph.add_hline(y=0, line_dash="dash", line_color=NEUTRAL_SLATE)
                fig_ph.update_layout(title="Bayesian True SR by Phase (95% CI)")
                show_chart(fig_ph, height=260, legend_bottom=True)
            sim_p = find_similar_players(bat_prof, "striker", sel_p, ["sr", "dot_pct", "boundary_pct", "pp_share", "death_share"], top_n=5)
            if not sim_p.empty:
                st.dataframe(sim_p[["striker", "Archetype", "sr", "Similarity Index"]].rename(columns={"striker": "Player"}), use_container_width=True, hide_index=True, height=195)
        if compare_ps:
            st.dataframe(bat_prof[bat_prof["striker"].isin([sel_p] + compare_ps)][["striker", "Archetype", "matches", "runs", "sr", "RAR", "pressure_sr", "confidence"]], use_container_width=True, hide_index=True)

    elif scout_disc == "Bowler 360°" and not bowl_prof.empty:
        wlist = bowl_prof.sort_values("RSAR", ascending=False)["bowler"].tolist()
        sel_p = s2.selectbox("Primary Bowler", wlist)
        compare_ps = s3.multiselect("Compare Side-by-Side", [w for w in wlist if w != sel_p], default=[])
        prow = bowl_prof[bowl_prof["bowler"] == sel_p].iloc[0]
        form_res = compute_player_form_tracker(df_raw, sel_p, "Bowling")
        p_team, _, _, _, p_style = player_lookup.get(sel_p, ("Historical", "Inactive", "RHB", "Pace", "Pace"))

        c1, c2, c3 = st.columns([1.05, 1.25, 1.0])
        with c1:
            bars = [
                ("Runs Saved AR (RSAR)", int(prow["pct_saved"]), f"{prow['RSAR']:+.1f} runs"),
                ("Bowler Economy", int(prow["pct_econ"]), f"{prow['econ']:.2f} rpo"),
                ("Dot-Ball Pressure %", int(prow["pct_dot"]), f"{prow['dot_pct']:.1f}%"),
                ("Wickets Above Repl.", int(prow["pct_sr"]), f"{prow['WAR_wkts']:+.1f} wkts"),
                ("Clutch WPA / Match", int(prow["pct_wpa"]), f"{prow['wpa_per_match']:+.2f}%"),
            ]
            bars_html = "".join([f'<div class="pct-row"><div class="pct-head"><span>{l}</span><span>{rv} <strong style="color:{pct_color(pc)};">({pc}th)</strong></span></div><div class="pct-track"><div class="pct-fill" style="width:{max(pc,4)}%;background:{pct_color(pc)};"></div></div></div>' for l, pc, rv in bars])
            st.markdown(f'<div class="scout-card"><div style="font-size:0.71rem;font-weight:700;color:{ACCENT_GOLD};">{html.escape(p_team.upper())} &bull; {html.escape(p_style)} &bull; {prow["confidence"]} (n={int(prow["balls"])}b)</div><div style="font-family:Space Grotesk;font-size:1.5rem;font-weight:700;margin:3px 0;">{html.escape(sel_p)}</div><div style="font-size:0.76rem;color:#93C5FD;margin-bottom:10px;">Role: {html.escape(str(prow["Archetype"]))} &bull; Form: {form_res["status"]} &bull; Consistency: {form_res["consistency"]}%</div>{bars_html}</div>', unsafe_allow_html=True)
        with c2:
            section_header("Last 5 / 10 / 20 Match Form")
            if not form_res["summary_df"].empty:
                st.dataframe(form_res["summary_df"], use_container_width=True, hide_index=True, height=175)
            if not form_res["inns_df"].empty:
                fig_f = px.line(form_res["inns_df"].tail(25), x="inn_num", y="rolling_5_econ", markers=True, color_discrete_sequence=[GOOD_GREEN], title="Rolling 5-Match Bowler Economy")
                fig_f.add_hline(y=prow["econ"], line_dash="dash", line_color=ACCENT_GOLD)
                show_chart(fig_f, height=270, legend_bottom=True)
        with c3:
            w_ph = compute_bowler_phase_stats(df)
            p_ph = w_ph[w_ph["bowler"] == sel_p].copy()
            if not p_ph.empty:
                fig_ph = go.Figure(go.Bar(x=p_ph["phase"], y=p_ph["adj_true_econ"], error_y=dict(type="data", array=(p_ph["ci_high"] - p_ph["adj_true_econ"]), visible=True, color=UNCERTAINTY_BLUE), marker_color=[GOOD_GREEN if v >= 0 else RISK_RED for v in p_ph["adj_true_econ"]], text=p_ph["adj_true_econ"].apply(lambda v: f"{v:+.2f}"), textposition="outside"))
                fig_ph.add_hline(y=0, line_dash="dash", line_color=NEUTRAL_SLATE)
                fig_ph.update_layout(title="Bayesian True Econ by Phase (95% CI)")
                show_chart(fig_ph, height=260, legend_bottom=True)
            sim_w = find_similar_players(bowl_prof, "bowler", sel_p, ["econ", "dot_pct", "bowl_sr", "pp_share", "death_share"], top_n=5)
            if not sim_w.empty:
                st.dataframe(sim_w[["bowler", "Archetype", "econ", "Similarity Index"]], use_container_width=True, hide_index=True, height=195)


# ==============================================================================
# ADVANCED 3: VENUE & TOSS LAB
# ==============================================================================
elif active_page == ADVANCED_PAGES[2]:
    v_info = cached_venue_intel(df, ctx_venue, squads_df)
    toss_rec = "BOWL FIRST (CHASE)" if v_info["chase_win_pct"] >= 53.0 else ("BAT FIRST (DEFEND)" if v_info["bat_first_win_pct"] >= 53.0 else "NEUTRAL (READ PITCH)")
    render_headline_card(
        f"WHAT DOES HISTORY SAY ABOUT {ctx_venue.upper()}?",
        f"Toss Call: {toss_rec} — Chasing Win Rate {v_info['chase_win_pct']}% (n={v_info['total_matches']} matches)",
        f"95% Confidence Interval: [{v_info['chase_ci_95'][0]}%–{v_info['chase_ci_95'][1]}%] &bull; 1st Innings Par: <b>{v_info['avg_1st_score']}</b> &bull; Observational 2nd-Innings Spin Shift: <b>{v_info['inn2_spin_shift']:+.2f} rpo</b>.",
    )
    c1, c2 = st.columns(2)
    with c1:
        ov = v_info["over_profile"]
        if not ov.empty:
            fig_ov = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ov.add_trace(go.Bar(x=ov["over_num"], y=ov["rpo"], name="Run Rate (RPO)", marker_color=PRIMARY_BLUE), secondary_y=False)
            fig_ov.add_trace(go.Scatter(x=ov["over_num"], y=ov["wkt_per_over"], name="Wickets / Over", mode="lines+markers", line=dict(color=ACCENT_GOLD, width=2.8)), secondary_y=True)
            fig_ov.update_layout(title="Over-by-Over Scoring Rate & Wicket Risk (Overs 1–20)")
            fig_ov.update_xaxes(dtick=1)
            show_chart(fig_ov, height=375, legend_bottom=True)
    with c2:
        tc = v_info["target_curve_df"]
        if not tc.empty:
            fig_tc = px.line(tc, x="1st Innings Score", y="Chase Win Prob (%)", markers=True, color_discrete_sequence=[GOOD_GREEN], title="Logistic Chase Win Probability by 1st-Innings Target")
            fig_tc.add_hline(y=50, line_dash="dash", line_color=NEUTRAL_SLATE)
            fig_tc.add_vline(x=v_info["avg_1st_score"], line_dash="dot", line_color=ACCENT_GOLD)
            show_chart(fig_tc, height=375, legend_bottom=True)
    render_uncertainty_note("2nd-innings spin economy shift is observational; without live humidity or dew sensors, correlation does not prove dew causation.")


# ==============================================================================
# ADVANCED 4: AUCTION KNAPSACK OPTIMIZER
# ==============================================================================
elif active_page == ADVANCED_PAGES[3]:
    if is_t20i_mode:
        st.info("Auction Knapsack Optimizer applies to **Franchise T20** mode. Switch Competition Mode in the sidebar to run franchise auction planning.")
    else:
        p_row = purses_df[purses_df["team"] == ctx_team]
        def_purse = float(p_row["purse_remaining_cr"].values[0]) if not p_row.empty else 25.0
        def_slots = int(p_row["slots_available"].values[0]) if not p_row.empty else 6
        def_os = int(p_row["overseas_slots_available"].values[0]) if not p_row.empty else 2

        with st.container(border=True):
            a1, a2, a3, a4, a5 = st.columns(5)
            purse_cr = a1.number_input("Purse Remaining (₹ Cr)", 2.0, 60.0, def_purse, step=0.25)
            max_os = a2.number_input("Open OS Slots", 0, 4, def_os, step=1)
            num_t = a3.slider(f"Target Signings (Max {def_slots})", 1, max(1, def_slots), min(3, max(1, def_slots)))
            min_p = a4.number_input("Min Pacers", 0, 3, 1)
            min_s = a5.number_input("Min Spinners", 0, 3, 0)

            sc1, sc2, sc3 = st.columns([1.2, 1.2, 1.1])
            sl_names = shortlist_default["player_full"].tolist()
            auc_locked = sc1.multiselect("🔒 Lock Shortlist Target(s)", sl_names, default=[])
            auc_excl = sc2.multiselect("🚫 Exclude Candidate(s)", [p for p in sl_names if p not in auc_locked], default=[])
            up_csv = sc3.file_uploader("Upload Custom Shortlist CSV", type=["csv"])

        active_sl = shortlist_default
        if up_csv is not None:
            up_df = pd.read_csv(up_csv)
            ok, msg = validate_custom_auction_csv(up_df)
            if ok:
                st.success(msg)
                active_sl = attach_explicit_resolved_names(up_df, name_resolver)
            else:
                st.error(msg)

        auc_res = optimize_auction_bundles(
            df, squads_df, active_sl, ctx_team, purse_cr=purse_cr, total_slots_avail=def_slots,
            max_new_overseas=int(max_os), num_targets=int(num_t), min_pacers=int(min_p), min_spinners=int(min_s),
            locked_candidates=auc_locked, excluded_candidates=auc_excl,
        )
        prim_b = auc_res["bundles"].get("Primary Optimal (Mid Est.)", {}).get("df", pd.DataFrame())
        top_names = ", ".join(prim_b["Player"].tolist()) if not prim_b.empty else "No feasible bundle"
        render_headline_card(
            f"WHICH CURATED TARGETS BEST CLOSE {ctx_team.upper()}'S SQUAD GAPS?",
            f"Primary Bundle: {top_names}",
            html.escape(auc_res.get("sensitivity_note", "")),
        )

        g1, g2 = st.columns([1, 1.25])
        with g1:
            gap_df = auc_res["gap_df"]
            fig_g = go.Figure()
            fig_g.add_trace(go.Scatterpolar(r=gap_df["Retained Squad Score"].tolist() + [gap_df["Retained Squad Score"].iloc[0]], theta=gap_df["Tactical Bucket"].tolist() + [gap_df["Tactical Bucket"].iloc[0]], fill="toself", name=f"{ctx_team} Retained", line=dict(color=PRIMARY_BLUE, width=2.5), fillcolor="rgba(31,111,235,0.22)"))
            fig_g.add_trace(go.Scatterpolar(r=gap_df["League Top-Quartile"].tolist() + [gap_df["League Top-Quartile"].iloc[0]], theta=gap_df["Tactical Bucket"].tolist() + [gap_df["Tactical Bucket"].iloc[0]], fill="toself", name="League Top-Quartile", line=dict(color=GOOD_GREEN, width=2), fillcolor="rgba(34,197,94,0.12)"))
            fig_g.update_layout(polar=dict(bgcolor=PANEL_NAVY, radialaxis=dict(visible=True)), title="6-Axis Retained Squad Gap Audit")
            show_chart(fig_g, height=390, legend_bottom=True)
        with g2:
            pool_df = auc_res["pool_df"]
            if not pool_df.empty:
                fig_gem = px.scatter(pool_df, x="Est. Mid", y="Deficit Closure", color="Role", size="Value / ₹Cr", hover_name="Player", hover_data={"Source": True, "Price Range (Est.)": True}, color_discrete_sequence=CHART_SEQ, title="Curated Shortlist Value Map (Analyst Price Estimates)")
                if not prim_b.empty:
                    fig_gem.add_trace(go.Scatter(x=prim_b["Est. Mid"], y=prim_b["Deficit Closure"], mode="markers+text", text=prim_b["Player"], textposition="top center", marker=dict(size=14, color=ACCENT_GOLD, symbol="star"), name="Primary Pick"))
                show_chart(fig_gem, height=390, legend_bottom=True)

        b_tabs = st.tabs(list(auc_res["bundles"].keys()))
        for bt, (bname, bdata) in zip(b_tabs, auc_res["bundles"].items()):
            with bt:
                if bdata["status"] != "optimal" or bdata["df"].empty:
                    st.warning(f"Infeasible: {bdata['status']}")
                else:
                    bd = bdata["df"].copy()
                    bd["Nat"] = bd["is_overseas"].map({True: "OS", False: "IND"})
                    st.dataframe(bd[["Player", "Source", "Role", "Nat", "Price Range (Est.)", "Est. Mid", "Primary Strength", "Deficit Closure", "Verification Date"]], use_container_width=True, hide_index=True)

        render_uncertainty_note("Built-in shortlist contains 62 curated candidates (verified 2026-11-20), NOT the complete official auction register. All Low/Mid/High prices are analyst estimates.")


# ==============================================================================
# ADVANCED 5: POST-MATCH REVIEW & LEARNINGS
# ==============================================================================
elif active_page == ADVANCED_PAGES[4]:
    match_meta = df_raw.groupby("match_id", as_index=False).agg(season=("season", "first"), venue=("venue", "first"), t1=("batting_team", "first"), t2=("batting_team", "last"), winner=("winner", "first")).tail(100)
    match_meta["label"] = match_meta.apply(lambda r: f"[{r['season']}] {r['t1']} vs {r['t2']} @ {r['venue'].split(',')[0]} (Won: {r['winner']})", axis=1)
    sel_pm_lbl = st.selectbox("Select Completed Match", match_meta["label"].tolist()[::-1])
    sel_pm_id = match_meta.loc[match_meta["label"] == sel_pm_lbl, "match_id"].values[0]
    pm_rev = compute_post_match_review(df_raw, sel_pm_id)
    st.session_state["last_pm_rev"] = pm_rev

    if pm_rev:
        render_headline_card("WHAT DECIDED THIS MATCH (EXPECTED VS. ACTUAL)?", f"{pm_rev['team1']} vs {pm_rev['team2']} — Winner: {pm_rev['winner']}", "<br>".join([t.replace("**", "") for t in pm_rev["takeaways"]]))
        c1, c2 = st.columns([1.2, 1])
        with c1:
            mdf = pm_rev["deliveries"].reset_index(drop=True)
            t1_n = pm_rev["team1"]
            mdf["t1_wp"] = np.where(mdf["batting_team"] == t1_n, mdf["wp_after"], 1.0 - mdf["wp_after"]) * 100.0
            mdf["ball_seq"] = np.arange(1, len(mdf) + 1)
            fig_w = go.Figure()
            fig_w.add_trace(go.Scatter(x=mdf["ball_seq"], y=mdf["t1_wp"], mode="lines", fill="tozeroy", fillcolor="rgba(31,111,235,0.16)", line=dict(color=PRIMARY_BLUE, width=2.8), name=f"{t1_n} Win %"))
            fig_w.add_hline(y=50, line_dash="dash", line_color=NEUTRAL_SLATE)
            wkts = mdf[mdf["is_team_wicket"] == 1]
            if not wkts.empty:
                fig_w.add_trace(go.Scatter(x=wkts["ball_seq"], y=wkts["t1_wp"], mode="markers", marker=dict(color=RISK_RED, size=7, symbol="diamond"), name="Wickets"))
            fig_w.update_yaxes(range=[0, 100], title=f"{t1_n} Win %")
            fig_w.update_layout(title="Match Win-Probability Trajectory")
            show_chart(fig_w, height=350, legend_bottom=True)
        with c2:
            pe = pm_rev["phase_exec"]
            fig_pe = px.bar(pe, x="phase", y="runs_vs_exp", color="batting_team", barmode="group", category_orders={"phase": ["Powerplay", "Middle", "Death"]}, text=pe["runs_vs_exp"].apply(lambda v: f"{v:+.1f}"), color_discrete_sequence=[PRIMARY_BLUE, ACCENT_GOLD], title="Phase Execution (Actual Minus Expected Runs)")
            fig_pe.add_hline(y=0, line_dash="dash", line_color=NEUTRAL_SLATE)
            fig_pe.update_traces(textposition="outside")
            show_chart(fig_pe, height=350, legend_bottom=True)

        ln1, ln2, ln3 = st.columns([1, 2.5, 0.85])
        ntag = ln1.selectbox("Learning Tag", ["Death Bowling", "Powerplay", "Spin Matchup", "Batting Order", "Impact Sub"])
        ntxt = ln2.text_input("Next-Meeting Takeaway", placeholder="Capture evidence-based learning...")
        ln3.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        if ln3.button("➕ Save Note", type="primary", use_container_width=True, disabled=(not ntxt.strip())):
            st.session_state["post_match_notes"].append(create_post_match_note(st.session_state["post_match_notes"], str(sel_pm_id), sel_pm_lbl, pm_rev["team2"], ntag, analyst_actor, ntxt))
            st.success("Learning saved to workspace!")
            st.rerun()


# ==============================================================================
# ADVANCED 6: CASE STUDY PDF, SAVED SCENARIOS & MULTI-SHEET EXPORTS
# ==============================================================================
elif active_page == ADVANCED_PAGES[5]:
    ai_baseline_res, opp_baseline_res = get_ai_and_opp_baselines()
    v_info_global = cached_venue_intel(df, ctx_venue, squads_df)
    bat_prof, bowl_prof, _ = compute_player_profiles_with_rar_war(df, active_names=(active_names_set if active_only_toggle else None))

    section_header("Mumbai Indians Wankhede Case Study (Print-to-PDF Portfolio Deliverable)")
    if not is_t20i_mode and "Mumbai Indians" in squads_df["team"].values:
        v_wank = cached_venue_intel(df, "Wankhede Stadium, Mumbai" if "Wankhede Stadium, Mumbai" in venues_list else venues_list[0], squads_df)
        mi_xi = optimize_squad_universal(df, squads_df, "Mumbai Indians", "Wankhede Stadium, Mumbai" if "Wankhede Stadium, Mumbai" in venues_list else venues_list[0], include_impact_sub=True, enforce_overseas_cap=True)
        mi_p = purses_df[purses_df["team"] == "Mumbai Indians"].iloc[0]
        mi_auc = optimize_auction_bundles(df, squads_df, shortlist_default, "Mumbai Indians", purse_cr=float(mi_p["purse_remaining_cr"]), total_slots_avail=int(mi_p["slots_available"]), max_new_overseas=int(mi_p["overseas_slots_available"]), num_targets=3, min_pacers=1)
        mi_opp = build_opposition_intelligence(df, squads_df, "Mumbai Indians", "Chennai Super Kings")
        bt_sq = run_squad_selector_backtest(df_raw, max_eval_matches=60)
        bt_au = run_auction_value_backtest(df_raw, shortlist_default, purse_cr=25.0)
        mi_case_html = generate_mi_case_study_html(v_wank, mi_xi, mi_auc, mi_opp, model_meta, bt_sq, bt_au)

        st.download_button(
            "📘 Download Mumbai Indians Wankhede Case Study (.html -> Ctrl+P to PDF)",
            data=mi_case_html, file_name="CricTactics_Pro_Mumbai_Indians_Case_Study.html", mime="text/html", type="primary",
        )
    else:
        st.info("Switch to **Franchise T20** mode in the sidebar to generate the Mumbai Indians Wankhede Case Study.")

    st.markdown("---")
    section_header("Saved Scenarios & Portable JSON Workspace (Zero Database)")
    saved_list = st.session_state["saved_scenarios"]
    saved_df = scenarios_to_dataframe(saved_list)
    ws1, ws2 = st.columns([1.4, 1])
    with ws1:
        if not saved_df.empty:
            st.dataframe(saved_df, use_container_width=True, hide_index=True, height=195)
        else:
            st.info("Save a lineup override in **Impact XI & Squad Studio** to log your first decision.")
    with ws2:
        ws_json = export_workspace_json(saved_list, st.session_state["post_match_notes"])
        st.download_button("⬇️ Download Workspace (.json)", data=ws_json, file_name=f"CricTactics_Workspace_{ctx_team.replace(' ','_')}.json", mime="application/json", use_container_width=True)
        up_ws = st.file_uploader("⬆️ Import Workspace (.json)", type=["json"])
        if up_ws is not None:
            ok, msg, imp_s, imp_n = import_workspace_json(up_ws.read().decode("utf-8"))
            if ok:
                st.session_state["saved_scenarios"], st.session_state["post_match_notes"] = imp_s, imp_n
                st.success(msg)
            else:
                st.error(msg)

    if ai_baseline_res["status"] == "optimal":
        xlsx_bytes = build_excel_workbook_bytes({
            "Selected_XI": ai_baseline_res["xi_df"][["Bat #", "player_full", "role", "batting_hand", "bowling_style", "impact_score", "selection_reason"]],
            "Batter_RAR": bat_prof.head(60),
            "Bowler_RSAR": bowl_prof.head(60),
        })
        st.download_button("📊 Export Multi-Sheet Excel Pack (.xlsx)", data=xlsx_bytes, file_name=f"CricTactics_Pro_{ctx_team.replace(' ','_')}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# --- REQUIRED INDEPENDENT DISCLAIMER FOOTER ---
st.markdown(
    '<div class="app-footer"><strong>CricTactics Pro</strong> (End-to-End T20 Cricket Decision-Support System) &bull; '
    'Independent project. Not affiliated with the IPL, BCCI or any franchise. Built on open Cricsheet data.</div>',
    unsafe_allow_html=True,
)

import html
import io
from datetime import datetime, timezone
import pandas as pd
from src.stats_engine import get_team_brand


def generate_pre_match_dossier_html(
    team: str,
    opp_team: str,
    venue: str,
    match_date: str,
    v_info: dict,
    ai_xi_df: pd.DataFrame,
    final_xi_df: pd.DataFrame,
    final_balance: dict,
    impact_plan: str,
    bowling_plan_df: pd.DataFrame,
    sim: dict,
    comp_diff: dict,
    override_meta: dict,
    matchup_alerts: pd.DataFrame,
    model_meta: dict,
    season_window: tuple[int, int],
) -> str:
    """
    v3.0 Reproducible Pre-Match Coach Dossier HTML:
    Shows Final Selected XI (plain-English reasons), AI vs Human Override Audit Trail,
    Manual/AI Bowling Plan, Model/Data versions, and Generation Timestamp.
    """
    brand = get_team_brand(team)
    now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    toss_rec = (
        "BOWL FIRST (CHASE)" if v_info["chase_win_pct"] >= 53.0
        else ("BAT FIRST (DEFEND)" if v_info["bat_first_win_pct"] >= 53.0 else "NEUTRAL (READ PITCH)")
    )

    xi_rows = ""
    for _, r in final_xi_df.iterrows():
        nat = "OS" if r["is_overseas"] else "IND"
        xi_rows += (
            f"<tr><td><strong>{int(r['Bat #'])}</strong></td><td><strong>{html.escape(str(r['player_full']))}</strong></td>"
            f"<td>{html.escape(str(r['role']))}</td><td>{r['batting_hand']}</td><td>{html.escape(str(r.get('bowling_style', r['bowling_group'])))}</td>"
            f"<td>{nat}</td><td><strong>{r['impact_score']:.1f}</strong></td>"
            f"<td style='font-size:10.5px;color:#334155;'>{html.escape(str(r['selection_reason']))}</td></tr>"
        )

    plan_rows = ""
    if not bowling_plan_df.empty:
        for _, r in bowling_plan_df.iterrows():
            if int(r["Total Overs"]) == 0:
                continue
            plan_rows += (
                f"<tr><td><strong>{html.escape(str(r['Bowler']))}</strong></td><td>{html.escape(str(r.get('Style', r.get('Type', ''))))}</td>"
                f"<td>{int(r['PP Overs'])}</td><td>{int(r['Mid Overs'])}</td><td>{int(r['Death Overs'])}</td>"
                f"<td><strong>{int(r['Total Overs'])}</strong></td></tr>"
            )

    mu_rows = ""
    if not matchup_alerts.empty:
        for _, r in matchup_alerts.iterrows():
            clr = "#15803d" if r["adj_sr"] < 124 else "#b91c1c"
            mu_rows += (
                f"<tr><td>{html.escape(str(r['striker']))}</td><td>{html.escape(str(r['bowler']))}</td>"
                f"<td>{html.escape(str(r['label']))}</td><td style='color:{clr};font-weight:700;'>{r['adj_sr']:.1f} "
                f"<span style='font-weight:400;color:#64748b;'>[{r['ci_low']:.0f}–{r['ci_high']:.0f}]</span></td>"
                f"<td>{html.escape(str(r['confidence']))}</td></tr>"
            )
    else:
        mu_rows = "<tr><td colspan='5'>Insufficient direct head-to-head sample; use phase and bowling-style splits.</td></tr>"

    if comp_diff.get("has_changes"):
        in_txt = ", ".join(comp_diff.get("players_in", [])) or "None (batting order change only)"
        out_txt = ", ".join(comp_diff.get("players_out", [])) or "None"
        override_block = f"""
        <div class="audit-box">
          <strong>Human-in-the-Loop Override Recorded ({html.escape(override_meta.get('status', 'Draft'))}):</strong>
          Changed by <strong>{html.escape(override_meta.get('actor', 'Analyst'))}</strong> &bull;
          Reason: <strong>{html.escape(override_meta.get('reason', 'Tactical Preference'))}</strong><br>
          <strong>Players In:</strong> {html.escape(in_txt)} &nbsp;|&nbsp; <strong>Players Out:</strong> {html.escape(out_txt)} &nbsp;|&nbsp;
          <strong>Win-Prob Shift vs AI Baseline:</strong> {comp_diff.get('wp_delta_pct', 0):+.1f}%
          {f"<br><em>Note: {html.escape(override_meta.get('notes', ''))}</em>" if override_meta.get('notes') else ""}
        </div>"""
    else:
        override_block = '<div class="note"><strong>Lineup Basis:</strong> Matches AI/MILP Recommendation with zero manual overrides.</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{html.escape(team)} vs {html.escape(opp_team)} — Pre-Match Dossier</title>
<style>
  body {{ font-family: 'Inter', -apple-system, sans-serif; color: #0f172a; margin: 20px; background: #fff; }}
  .hdr {{ background: linear-gradient(135deg, #070b14 0%, {brand['primary']} 100%); color: #fff; padding: 18px 24px; border-radius: 10px; display: flex; justify-content: space-between; align-items: center; border-bottom: 4px solid {brand['accent']}; }}
  .hdr h1 {{ margin: 0; font-size: 18px; }} .hdr p {{ margin: 4px 0 0; font-size: 12px; color: #e2e8f0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 14px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-top: 3px solid {brand['primary']}; border-radius: 8px; padding: 10px; }}
  .kpi .l {{ font-size: 10px; text-transform: uppercase; color: #64748b; font-weight: 700; }}
  .kpi .v {{ font-size: 16px; font-weight: 800; margin-top: 3px; }}
  .kpi .s {{ font-size: 10px; color: #2563eb; margin-top: 2px; }}
  h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; border-bottom: 2px solid {brand['primary']}; padding-bottom: 3px; margin-top: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }}
  th {{ background: #f1f5f9; text-align: left; padding: 6px; border-bottom: 1px solid #cbd5e1; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  .note {{ background: #f8fafc; border-left: 3px solid #0ea5e9; padding: 8px 12px; font-size: 11px; margin-top: 10px; color: #334155; }}
  .audit-box {{ background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #f59e0b; padding: 9px 12px; font-size: 11px; margin-top: 10px; color: #78350f; }}
  .foot {{ margin-top: 16px; font-size: 10px; color: #64748b; text-align: center; border-top: 1px solid #e2e8f0; padding-top: 6px; }}
  @media print {{ body {{ margin: 8px; }} .hdr, .kpi, .audit-box {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} }}
</style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>PRE-MATCH TACTICAL DOSSIER — PROTOTYPE DECISION SUPPORT</h1>
      <p><strong>{html.escape(team)}</strong> vs <strong>{html.escape(opp_team)}</strong> &bull; {html.escape(venue)} &bull; Target Date: {html.escape(str(match_date))}</p>
    </div>
    <div style="text-align:right;">
      <div style="font-size:10px;color:#cbd5e1;">SIMULATED WIN PROB ({sim['n_sims']} RUNS)</div>
      <div style="font-size:24px;font-weight:900;color:{brand['accent']};">{sim['team_win_prob']}% &plusmn;{sim['mc_se_pct']}%</div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="l">Toss Call (n={v_info['total_matches']})</div><div class="v">{toss_rec}</div><div class="s">Chase: {v_info['chase_win_pct']}% [{v_info['chase_ci_95'][0]}–{v_info['chase_ci_95'][1]}%]</div></div>
    <div class="kpi"><div class="l">Venue Par Score</div><div class="v">{v_info['avg_1st_score']} Runs</div><div class="s">2nd-Inn Spin Shift: {v_info['inn2_spin_shift']:+.2f} rpo</div></div>
    <div class="kpi"><div class="l">Squad Balance</div><div class="v">{final_balance.get('top6_lr_mix', '')}</div><div class="s">{final_balance.get('pace_spin_balance', '')} | OS: {final_balance.get('overseas_count', 0)}/4</div></div>
    <div class="kpi"><div class="l">Score Bands (P10–50–90)</div><div class="v">{int(sim['team_p10_p50_p90'][0])}–{int(sim['team_p10_p50_p90'][1])}–{int(sim['team_p10_p50_p90'][2])}</div><div class="s">Avg Proj: {sim['team_proj_score']} vs {sim['opp_proj_score']}</div></div>
  </div>

  {override_block}
  <div class="note"><strong>Impact Player Plan:</strong> {html.escape(impact_plan)}</div>

  <h2>1. Selected Batting Order &amp; Plain-English Selection Reasoning</h2>
  <table>
    <thead><tr><th>#</th><th>Player</th><th>Role</th><th>Hand</th><th>Bowling Style</th><th>Nat</th><th>Rating</th><th>Why Selected (Plain English)</th></tr></thead>
    <tbody>{xi_rows}</tbody>
  </table>

  <h2>2. 20-Over Phase Bowling Plan</h2>
  <table>
    <thead><tr><th>Bowler</th><th>Style</th><th>Powerplay (1–6)</th><th>Middle (7–15)</th><th>Death (16–20)</th><th>Total</th></tr></thead>
    <tbody>{plan_rows}</tbody>
  </table>

  <h2>3. Key Opposition Matchups (Bayesian 95% Uncertainty Interval)</h2>
  <table>
    <thead><tr><th>Opp Batter</th><th>Our Bowler</th><th>H2H Record</th><th>Adj SR [95% CI]</th><th>Sample Tier</th></tr></thead>
    <tbody>{mu_rows}</tbody>
  </table>

  <div class="foot">
    Generated: {now_ts} &bull; Data Window: {season_window[0]}–{season_window[1]} (Cricsheet Historical) &bull; Model: {html.escape(str(model_meta.get('model_version', 'v3.0')))} (Held-Out Brier: {model_meta.get('val_brier', 'N/A')})<br>
    Independent decision-support prototype — not officially affiliated with BCCI/IPL. Verify live availability and competition rules before matchday.
  </div>
</body>
</html>"""


def generate_opposition_report_html(our_team: str, opp_team: str, venue: str, opp_intel: dict) -> str:
    """Section 4.1 of v3.0 Roadmap: Printable 1-Page Opposition Match Preparation Report."""
    now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    threats_html = ""
    if not opp_intel["bat_threats"].empty:
        for _, r in opp_intel["bat_threats"].head(6).iterrows():
            threats_html += (
                f"<tr><td><strong>{html.escape(str(r['player_full']))}</strong></td><td>{r['batting_hand']}</td>"
                f"<td>{html.escape(str(r['Archetype']))}</td><td>{int(r['runs'])}</td><td>{r['sr']:.1f}</td>"
                f"<td><strong>{r['RAR']:+.1f}</strong></td><td>{r['confidence']}</td></tr>"
            )
    vuln_html = ""
    if not opp_intel["style_vulnerabilities"].empty:
        for _, r in opp_intel["style_vulnerabilities"].head(8).iterrows():
            vuln_html += (
                f"<tr><td><strong>{html.escape(str(r['striker']))}</strong></td><td>{html.escape(str(r['bowling_style']))}</td>"
                f"<td>{int(r['runs'])} ({int(r['balls'])}) | {int(r['dismissals'])}W</td>"
                f"<td><strong>{r['adj_sr']:.1f}</strong></td><td>{r['confidence']}</td></tr>"
            )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Opposition Plan — {html.escape(opp_team)}</title>
<style>
  body {{ font-family: 'Inter', sans-serif; color: #0f172a; margin: 20px; background: #fff; }}
  .hdr {{ background: #0f172a; color: #fff; padding: 16px 22px; border-radius: 10px; border-bottom: 4px solid #f59e0b; }}
  h1 {{ margin: 0; font-size: 18px; }} p {{ margin: 4px 0 0; font-size: 12px; color: #cbd5e1; }}
  h2 {{ font-size: 12px; text-transform: uppercase; border-bottom: 2px solid #f59e0b; padding-bottom: 3px; margin-top: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }}
  th {{ background: #f1f5f9; text-align: left; padding: 6px; border-bottom: 1px solid #cbd5e1; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #e2e8f0; }}
  .foot {{ margin-top: 14px; font-size: 10px; color: #64748b; text-align: center; }}
</style></head><body>
  <div class="hdr"><h1>OPPOSITION PREPARATION REPORT: {html.escape(opp_team.upper())}</h1>
  <p>Prepared for: <strong>{html.escape(our_team)}</strong> &bull; Venue: {html.escape(venue)} &bull; Generated: {now_ts}</p></div>
  <h2>1. Highest-Impact Opposition Batters (Ranked by Runs Above Replacement)</h2>
  <table><thead><tr><th>Batter</th><th>Hand</th><th>Role Profile</th><th>Runs</th><th>SR</th><th>RAR</th><th>Sample</th></tr></thead><tbody>{threats_html}</tbody></table>
  <h2>2. Exploitable Bowling-Style Matchups (Min 15 Balls — Check Sample Tier)</h2>
  <table><thead><tr><th>Opp Batter</th><th>Target Bowling Style</th><th>Record</th><th>Adj SR</th><th>Confidence</th></tr></thead><tbody>{vuln_html}</tbody></table>
  <div class="foot">Historical Cricsheet Prototype Report &bull; Distinguish measured weaknesses (High sample) from small-sample observations.</div>
</body></html>"""


def generate_post_match_report_html(review: dict, saved_notes: pd.DataFrame | None = None) -> str:
    if not review:
        return "<html><body><p>No match data available.</p></body></html>"
    phase_rows = ""
    for _, r in review["phase_exec"].iterrows():
        clr = "#15803d" if r["runs_vs_exp"] >= 0 else "#b91c1c"
        phase_rows += (
            f"<tr><td>Inn {int(r['innings'])}</td><td><strong>{html.escape(str(r['batting_team']))}</strong></td>"
            f"<td>{html.escape(str(r['phase']))}</td><td>{int(r['actual_runs'])}/{int(r['wickets_lost'])}</td>"
            f"<td>{r['exp_runs']:.1f}</td><td style='color:{clr};font-weight:700;'>{r['runs_vs_exp']:+.1f}</td>"
            f"<td>{r['wpa_swing_pct']:+.1f}%</td></tr>"
        )
    takes_html = "".join([f"<li>{t.replace('**', '')}</li>" for t in review["takeaways"]])
    notes_html = ""
    if saved_notes is not None and not saved_notes.empty:
        notes_html = "<h2>3. Saved Analyst Learnings &amp; Next-Meeting Actions</h2><ul>" + "".join([
            f"<li><strong>[{html.escape(str(r['tag']))}]</strong> {html.escape(str(r['note_text']))} <em>({html.escape(str(r['actor']))}, {r['created_at']})</em></li>"
            for _, r in saved_notes.iterrows()
        ]) + "</ul>"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Post-Match Review</title>
<style>
  body {{ font-family: 'Inter', sans-serif; color: #0f172a; margin: 20px; background: #fff; }}
  .hdr {{ background: #0f172a; color: #fff; padding: 16px 22px; border-radius: 10px; border-bottom: 4px solid #06B6D4; }}
  h1 {{ margin: 0; font-size: 18px; }} p {{ margin: 4px 0 0; font-size: 12px; color: #94a3b8; }}
  h2 {{ font-size: 12px; text-transform: uppercase; border-bottom: 2px solid #06B6D4; padding-bottom: 3px; margin-top: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }}
  th {{ background: #f1f5f9; text-align: left; padding: 6px; border-bottom: 1px solid #cbd5e1; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #e2e8f0; }}
</style></head><body>
  <div class="hdr"><h1>POST-MATCH PERFORMANCE REVIEW</h1>
  <p><strong>{html.escape(review['team1'])}</strong> vs <strong>{html.escape(review['team2'])}</strong> &bull; {html.escape(review['venue'])} &bull; Winner: <strong>{html.escape(str(review['winner']))}</strong></p></div>
  <h2>1. Evidence-Backed Findings (Correlation Note: Metrics Show Execution Gaps, Not Sole Causation)</h2><ul>{takes_html}</ul>
  <h2>2. Phase Execution: Actual vs. Expected Runs</h2>
  <table><thead><tr><th>Inn</th><th>Team</th><th>Phase</th><th>Actual</th><th>Expected</th><th>Diff vs Par</th><th>WPA Swing</th></tr></thead><tbody>{phase_rows}</tbody></table>
  {notes_html}
</body></html>"""


def build_excel_workbook_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            if frame is not None and not frame.empty:
                frame.to_excel(writer, sheet_name=name[:31], index=False)
    return buf.getvalue()


def generate_death_bowling_memo_html(
    team: str,
    opp_team: str,
    venue: str,
    target_over: int,
    target_batter: str,
    death_rec: dict,
    plan_df: pd.DataFrame,
    plan_mode: str,
) -> str:
    """1-Page Printable Coach Memo for Hero Page 3 (Phase & Death Bowling Plan)."""
    now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ranked_rows = ""
    if not death_rec["ranked_df"].empty:
        for _, r in death_rec["ranked_df"].iterrows():
            ranked_rows += (
                f"<tr><td><strong>{html.escape(str(r['Bowler']))}</strong></td><td>{html.escape(str(r['Style']))}</td>"
                f"<td><strong>{r['Suitability']:.1f}</strong></td><td>{r['Runs Saved / Ov']:+.2f} {r['95% CI']}</td>"
                f"<td>{html.escape(str(r['H2H Record']))}</td><td>{html.escape(str(r['Sample']))}</td>"
                f"<td style='font-size:10px;'>{html.escape(str(r['Why This Pick']))}</td></tr>"
            )
    plan_rows = ""
    if not plan_df.empty:
        for _, r in plan_df.iterrows():
            plan_rows += (
                f"<tr><td><strong>{html.escape(str(r['Bowler']))}</strong></td><td>{html.escape(str(r.get('Style', '')))}</td>"
                f"<td>{int(r['PP Overs'])}</td><td>{int(r['Mid Overs'])}</td><td>{int(r['Death Overs'])}</td><td><strong>{int(r['Total Overs'])}</strong></td></tr>"
            )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Coach Memo — Bowling Plan ({html.escape(team)})</title>
<style>
  body {{ font-family: 'Inter', sans-serif; color: #0F172A; margin: 20px; background: #FFF; }}
  .hdr {{ background: #0B1220; color: #E6EDF7; padding: 16px 22px; border-radius: 10px; border-bottom: 4px solid #F5B301; }}
  h1 {{ margin: 0; font-size: 18px; }} p {{ margin: 4px 0 0; font-size: 12px; color: #94A3B8; }}
  .callout {{ background: #F1F5F9; border-left: 4px solid #1F6FEB; padding: 10px 14px; margin: 12px 0; font-size: 12px; }}
  h2 {{ font-size: 12px; text-transform: uppercase; border-bottom: 2px solid #0B3D91; padding-bottom: 3px; margin-top: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }}
  th {{ background: #F1F5F9; text-align: left; padding: 6px; border-bottom: 1px solid #CBD5E1; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #E2E8F0; vertical-align: top; }}
  .foot {{ margin-top: 14px; font-size: 10px; color: #64748B; text-align: center; border-top: 1px solid #E2E8F0; padding-top: 6px; }}
</style></head><body>
  <div class="hdr">
    <h1>CRICTACTICS PRO — 1-PAGE BOWLING COACH MEMO</h1>
    <p><strong>{html.escape(team)}</strong> vs <strong>{html.escape(opp_team)}</strong> &bull; {html.escape(venue)} &bull; Generated: {now_ts}</p>
  </div>
  <div class="callout">
    <strong>Headline Call (Over {target_over} vs {html.escape(target_batter)}):</strong> {html.escape(death_rec.get('headline', ''))}<br>
    <span style="color:#475569;font-size:11px;">{html.escape(death_rec.get('uncertainty_note', ''))}</span>
  </div>
  <h2>1. Over {target_over} Bowler Suitability Ranking vs {html.escape(target_batter)}</h2>
  <table><thead><tr><th>Bowler</th><th>Style</th><th>Score</th><th>Runs Saved [95% CI]</th><th>H2H</th><th>Sample</th><th>Why This Pick</th></tr></thead><tbody>{ranked_rows}</tbody></table>
  <h2>2. 20-Over Phase Allocation ({html.escape(plan_mode)})</h2>
  <table><thead><tr><th>Bowler</th><th>Style</th><th>PP (1–6)</th><th>Mid (7–15)</th><th>Death (16–20)</th><th>Total</th></tr></thead><tbody>{plan_rows}</tbody></table>
  <div class="foot">Independent project. Not affiliated with the IPL, BCCI or any franchise. Built on open Cricsheet data.</div>
</body></html>"""


def generate_mi_case_study_html(
    v_wankhede: dict,
    mi_xi_res: dict,
    mi_auc_res: dict,
    opp_intel_csk: dict,
    model_meta: dict,
    bt_squad: dict,
    bt_auc: dict,
) -> str:
    """
    Priority C Deliverable: Printable Multi-Page Analytical Case Study for Mumbai Indians @ Wankhede.
    Covers Wankhede patterns, toss & 2nd-innings shift, 2027 squad gaps, curated auction targets
    within remaining purse, opening-fixture opposition notes, backtests, and explicit limitations.
    """
    now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    xi_df = mi_xi_res.get("xi_df", pd.DataFrame())
    gap_df = mi_auc_res.get("gap_df", pd.DataFrame())
    prim_b = mi_auc_res.get("bundles", {}).get("Primary Optimal (Mid Est.)", {}).get("df", pd.DataFrame())

    xi_html = "".join([
        f"<tr><td>{int(r['Bat #'])}</td><td><strong>{html.escape(str(r['player_full']))}</strong></td><td>{r['role']}</td><td>{r['batting_hand']}</td><td>{r['impact_score']:.1f}</td><td style='font-size:10px;'>{html.escape(str(r['selection_reason']))}</td></tr>"
        for _, r in xi_df.iterrows()
    ]) if not xi_df.empty else ""

    gap_html = "".join([
        f"<tr><td><strong>{html.escape(str(r['Tactical Bucket']))}</strong></td><td>{r['Retained Squad Score']:+.2f}</td><td>{r['League Top-Quartile']:+.2f}</td><td style='color:{'#15803D' if r['Gap']>=0 else '#B91C1C'};font-weight:700;'>{r['Gap']:+.2f}</td></tr>"
        for _, r in gap_df.iterrows()
    ]) if not gap_df.empty else ""

    auc_html = "".join([
        f"<tr><td><strong>{html.escape(str(r['Player']))}</strong></td><td>{html.escape(str(r['Source']))}</td><td>{r['Role']}</td><td>{r['Price Range (Est.)']}</td><td>{html.escape(str(r['Primary Strength']))}</td><td><strong>{r['Deficit Closure']:.2f}</strong></td></tr>"
        for _, r in prim_b.iterrows()
    ]) if not prim_b.empty else ""

    vuln_html = "".join([
        f"<tr><td><strong>{html.escape(str(r['striker']))}</strong></td><td>{html.escape(str(r['bowling_style']))}</td><td>{int(r['runs'])}({int(r['balls'])}) | {int(r['dismissals'])}W</td><td>{r['adj_sr']:.1f}</td><td>{r['confidence']}</td></tr>"
        for _, r in opp_intel_csk.get("style_vulnerabilities", pd.DataFrame()).head(6).iterrows()
    ])

    sq_sum = bt_squad.get("summary", {})
    auc_sum = bt_auc.get("summary", {})

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Independent Case Study — Mumbai Indians Tactical & Auction Brief</title>
<style>
  body {{ font-family: 'Inter', -apple-system, sans-serif; color: #0F172A; margin: 24px; background: #FFF; line-height: 1.45; }}
  .cover {{ background: linear-gradient(135deg, #0B1220 0%, #1F6FEB 100%); color: #E6EDF7; padding: 24px 28px; border-radius: 12px; border-bottom: 5px solid #F5B301; }}
  .cover h1 {{ margin: 0; font-size: 22px; }} .cover p {{ margin: 6px 0 0; font-size: 13px; color: #CBD5E1; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 16px 0; }}
  .kpi {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-top: 3px solid #1F6FEB; border-radius: 8px; padding: 10px; }}
  .kpi .l {{ font-size: 10px; text-transform: uppercase; color: #64748B; font-weight: 700; }}
  .kpi .v {{ font-size: 17px; font-weight: 800; margin-top: 3px; }}
  h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px; color: #0B3D91; border-bottom: 2px solid #F5B301; padding-bottom: 4px; margin-top: 20px; page-break-after: avoid; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 8px; }}
  th {{ background: #F1F5F9; text-align: left; padding: 6px; border-bottom: 1px solid #CBD5E1; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #E2E8F0; vertical-align: top; }}
  .box {{ background: #F8FAFC; border-left: 4px solid #F5B301; padding: 10px 14px; font-size: 12px; margin: 10px 0; }}
  .foot {{ margin-top: 22px; font-size: 10px; color: #64748B; text-align: center; border-top: 1px solid #E2E8F0; padding-top: 8px; }}
  @media print {{ body {{ margin: 10px; }} .cover, .kpi {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} }}
</style></head><body>
  <div class="cover">
    <div style="font-size:11px;font-weight:700;letter-spacing:1px;color:#F5B301;">INDEPENDENT PORTFOLIO CASE STUDY &bull; CRICTACTICS PRO</div>
    <h1>Mumbai Indians: Wankhede Match Strategy, Squad Gaps &amp; Auction Plan</h1>
    <p>Prepared from open Cricsheet ball-by-ball history &amp; dated 2027 roster snapshots &bull; Generated: {now_ts}</p>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="l">Wankhede Chase Win %</div><div class="v">{v_wankhede['chase_win_pct']}%</div><div style="font-size:10px;color:#475569;">95% CI [{v_wankhede['chase_ci_95'][0]}–{v_wankhede['chase_ci_95'][1]}%] (n={v_wankhede['total_matches']})</div></div>
    <div class="kpi"><div class="l">Wankhede 1st Inn Par</div><div class="v">{v_wankhede['avg_1st_score']} Runs</div><div style="font-size:10px;color:#475569;">2nd-Inn Spin Shift: {v_wankhede['inn2_spin_shift']:+.2f} rpo</div></div>
    <div class="kpi"><div class="l">WP Model Held-Out Brier</div><div class="v">{model_meta.get('val_brier', 'N/A')}</div><div style="font-size:10px;color:#475569;">{html.escape(str(model_meta.get('active_model_name', '')))}</div></div>
    <div class="kpi"><div class="l">Backtest XI Overlap</div><div class="v">{sq_sum.get('mean_overlap_pct', 'N/A')}%</div><div style="font-size:10px;color:#475569;">Auction Model: {auc_sum.get('model_val_per_cr', 'N/A')} val/₹Cr</div></div>
  </div>

  <h2>1. Wankhede Venue Patterns &amp; Toss Strategy</h2>
  <div class="box">
    Across <strong>{v_wankhede['total_matches']} historical matches</strong> at Wankhede Stadium, chasing teams win <strong>{v_wankhede['chase_win_pct']}%</strong> (1st innings par: <strong>{v_wankhede['avg_1st_score']}</strong>).
    Second-innings spin economy shifts by <strong>{v_wankhede['inn2_spin_shift']:+.2f} runs/over</strong> compared to 1st innings (observational innings effect; live humidity/dew sensors are not in Cricsheet).
    <strong>Tactical implication:</strong> Favor bowling first when winning the toss, pack high-pace/death-over control (Bumrah + Arshdeep), and prioritize boundary hitters who exploit true bounce.
  </div>

  <h2>2. Recommended Baseline Playing XII &amp; Selection Reasoning</h2>
  <table><thead><tr><th>#</th><th>Player</th><th>Role</th><th>Hand</th><th>Rating</th><th>Plain-English Reasoning</th></tr></thead><tbody>{xi_html}</tbody></table>

  <h2>3. Retained Squad Gap Audit (6 Tactical Buckets vs League Top-Quartile)</h2>
  <table><thead><tr><th>Tactical Bucket</th><th>MI Retained Core</th><th>League Top-Quartile</th><th>Deficit / Surplus</th></tr></thead><tbody>{gap_html}</tbody></table>

  <h2>4. Curated Auction Shortlist Targets Within Remaining Purse (Analyst Price Estimates)</h2>
  <p style="font-size:11px;color:#475569;">Note: Candidates below are drawn from a dated 62-player curated shortlist (verified 2026-11-20), NOT the complete official BCCI register. Price ranges are analyst estimates.</p>
  <table><thead><tr><th>Target</th><th>Pool Source</th><th>Role</th><th>Est. Price Range</th><th>Primary Strength</th><th>Closure Score</th></tr></thead><tbody>{auc_html}</tbody></table>

  <h2>5. Sample Opening-Fixture Opposition Notes (vs Chennai Super Kings)</h2>
  <table><thead><tr><th>CSK Batter</th><th>Exploitable Bowling Style</th><th>Historical Record</th><th>Bayesian Adj SR</th><th>Sample Tier</th></tr></thead><tbody>{vuln_html}</tbody></table>

  <h2>6. Model Validation, Backtests &amp; Explicit Data Limitations</h2>
  <ul style="font-size:11.5px;">
    <li><strong>Win-Probability Validation:</strong> Chronological match split ({model_meta.get('train_matches', 0)} train / {model_meta.get('val_matches', 0)} unseen). Active model: {html.escape(str(model_meta.get('parsimony_note', '')))}</li>
    <li><strong>Honest Limitations:</strong> Cricsheet does not contain ball-tracking (Hawk-Eye), pitch line-and-length coordinates, fielding runs saved, or live player medical/fitness records. All recommendations require coaching review.</li>
  </ul>

  <div class="foot">Independent project. Not affiliated with the IPL, BCCI or any franchise. Built on open Cricsheet data.</div>
</body></html>"""

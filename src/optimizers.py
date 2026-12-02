import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from src.stats_engine import (
    compute_batter_phase_stats,
    compute_bowler_phase_stats,
    compute_venue_intelligence,
)


def validate_custom_auction_csv(df: pd.DataFrame) -> tuple[bool, str]:
    required = [
        "player_full", "cricsheet_name", "auction_source", "role",
        "batting_hand", "bowling_group", "is_overseas", "base_price_cr", "est_price_mid_cr"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return False, f"Upload rejected: missing required columns {missing}."
    if df.empty:
        return False, "Upload rejected: CSV contains zero rows."
    if pd.to_numeric(df["est_price_mid_cr"], errors="coerce").isna().any():
        return False, "Upload rejected: `est_price_mid_cr` contains non-numeric values."
    return True, f"Validated {len(df)} candidate rows successfully."


def build_plain_english_reason(
    role: str,
    b_s: float,
    w_s: float,
    wkt_rate: float,
    total_balls: int,
    spin_fit: bool,
    venue_fam: float,
    is_locked: bool = False,
) -> str:
    """
    Generates clear, plain-English selection explanations understandable even by
    non-cricket executives, coaches, and recruiters (no cryptic abbreviations).
    """
    parts = []
    if is_locked:
        parts.append("Locked in by analyst/coach")

    if role in ("Batter", "WK-Batter"):
        if b_s >= 15.0:
            parts.append(f"Explosive scorer (scores ~{b_s:.0f} more runs per 100 balls than typical players here)")
        elif b_s >= 5.0:
            parts.append(f"Faster than average scorer (+{b_s:.0f} runs per 100 balls above match par)")
        elif b_s >= -3.0 and total_balls >= 80:
            parts.append("Steady, reliable batter who holds the innings together")
        if role == "WK-Batter":
            parts.append("covers the Wicketkeeper position")
    elif role == "Bowler":
        if w_s >= 0.80:
            parts.append(f"Elite run-stopper (saves ~{w_s:.1f} runs every over vs typical bowlers)")
        elif w_s >= 0.25:
            parts.append(f"Tight, economical bowler (saves ~{w_s:.1f} runs per over vs average)")
        if wkt_rate >= 1.25:
            parts.append("frequent wicket-taker")
        if spin_fit:
            parts.append("spin style suits this pitch")
    else:  # All-Rounder
        if b_s >= 6.0 and w_s >= 0.20:
            parts.append(f"High-impact two-way player (fast scorer and saves ~{w_s:.1f} runs/over)")
        elif b_s >= 8.0:
            parts.append(f"Strong hitter (+{b_s:.0f} runs/100 balls above par) who adds extra bowling overs")
        elif w_s >= 0.25:
            parts.append(f"Useful bowler (saves ~{w_s:.1f} runs/over) who lengthens the batting lineup")
        if spin_fit:
            parts.append("spin option fits this pitch")

    if venue_fam >= 4.5:
        parts.append("proven track record at this stadium")
    if total_balls < 40:
        parts.append("limited IPL match history so far (selected as squad depth)")

    if not parts:
        return "Balanced squad option selected for role coverage and proven IPL workload."

    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def score_full_squad_for_venue(
    df: pd.DataFrame,
    squads_2027_df: pd.DataFrame,
    team: str,
    venue: str,
    locked_players: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Computes role-aware impact scores (0-100 scale) and plain-English explanations
    for EVERY member of `team`'s registered 2027 squad.
    Fixes pure-bowler batting penalty: bowlers are judged on bowling, not #11 batting!
    """
    locked_set = set(locked_players or [])
    squad = squads_2027_df[squads_2027_df["team"] == team].copy().reset_index(drop=True)
    if squad.empty:
        return squad, {}

    bat_stats = compute_batter_phase_stats(df)
    bowl_stats = compute_bowler_phase_stats(df)
    v_info = compute_venue_intelligence(df, venue)

    ps = v_info["phase_split"]
    spin_econ = ps[ps["bowling_group"] == "Spin"]["econ"].mean() if not ps.empty else 8.0
    pace_econ = ps[ps["bowling_group"] == "Pace"]["econ"].mean() if not ps.empty else 8.5
    spin_friendly = bool(spin_econ < (pace_econ - 0.30))

    v_bat = df[df["venue"] == venue].groupby("striker")["runs_off_bat"].sum().to_dict()
    v_bowl = df[df["venue"] == venue].groupby("bowler")["is_bowler_wicket"].sum().to_dict()
    bat_vol = df.groupby("striker")["is_batter_ball"].sum().to_dict()
    bowl_vol = df.groupby("bowler")["is_legal_ball"].sum().to_dict()
    bowl_wkts = df.groupby("bowler")["is_bowler_wicket"].sum().to_dict()

    pp_balls = df[df["phase"] == "Powerplay"].groupby("striker")["is_batter_ball"].sum().to_dict()
    dth_balls = df[df["phase"] == "Death"].groupby("striker")["is_batter_ball"].sum().to_dict()

    scores, reasons, pp_ratios, dth_ratios, tot_balls_list, bat_sr_list, bowl_ec_list, conf_list = [], [], [], [], [], [], [], []
    for _, row in squad.iterrows():
        p = row["resolved_name"]
        role = row["role"]
        b_sub = bat_stats[bat_stats["striker"] == p]
        w_sub = bowl_stats[bowl_stats["bowler"] == p]

        b_s = float(b_sub["adj_true_sr"].mean()) if not b_sub.empty else 0.0
        w_s = float(w_sub["adj_true_econ"].mean()) if not w_sub.empty else 0.0

        t_bat = bat_vol.get(p, 0)
        t_bowl = bowl_vol.get(p, 0)
        total_balls = t_bat + t_bowl
        wkt_per_24 = (bowl_wkts.get(p, 0) / max(t_bowl, 1)) * 24.0 if t_bowl >= 36 else 0.9

        exp_bonus = min(np.log1p(total_balls) * 2.2, 15.0)
        fam = min(v_bat.get(p, 0) * 0.02 + v_bowl.get(p, 0) * 0.9, 7.5)
        spin_fit = bool(spin_friendly and row["bowling_group"] == "Spin")
        s_bon = 4.5 if spin_fit else 0.0

        # ROLE-AWARE COMPOSITE SCORING (fixes #11 bowler penalty!)
        if role in ("Batter", "WK-Batter"):
            raw_impact = 50.0 + exp_bonus + (b_s * 0.72) + fam + (2.0 if role == "WK-Batter" else 0.0)
        elif role == "Bowler":
            # Bowlers judged on bowling economy saved + wicket-taking threat (never penalized for #11 batting)
            wkt_bonus = (wkt_per_24 - 1.0) * 6.0
            bat_upside = max(0.0, b_s * 0.15)
            raw_impact = 50.0 + exp_bonus + (w_s * 16.0) + wkt_bonus + bat_upside + fam + s_bon
        else:  # All-Rounder
            wkt_bonus = (wkt_per_24 - 1.0) * 3.5 if t_bowl >= 36 else 0.0
            raw_impact = 50.0 + exp_bonus + (b_s * 0.48) + (w_s * 11.0) + wkt_bonus + fam + s_bon

        impact = round(float(np.clip(raw_impact, 25.0, 99.0)), 1)
        scores.append(impact)
        tot_balls_list.append(int(total_balls))
        bat_sr_list.append(round(b_s, 1))
        bowl_ec_list.append(round(w_s, 2))
        pp_ratios.append(pp_balls.get(p, 0) / max(t_bat, 1))
        dth_ratios.append(dth_balls.get(p, 0) / max(t_bat, 1))
        conf_list.append("High" if total_balls >= 200 else ("Moderate" if total_balls >= 60 else "Low Sample"))

        reasons.append(
            build_plain_english_reason(
                role=role, b_s=b_s, w_s=w_s, wkt_rate=wkt_per_24,
                total_balls=total_balls, spin_fit=spin_fit, venue_fam=fam,
                is_locked=(row["player_full"] in locked_set),
            )
        )

    squad["impact_score"] = scores
    squad["selection_reason"] = reasons
    squad["ipl_balls"] = tot_balls_list
    squad["true_sr_val"] = bat_sr_list
    squad["true_econ_val"] = bowl_ec_list
    squad["pp_ratio"] = pp_ratios
    squad["dth_ratio"] = dth_ratios
    squad["sample_confidence"] = conf_list

    return squad, {"spin_friendly": spin_friendly, "v_info": v_info, "bowl_stats": bowl_stats}


def explain_bench_players(full_squad: pd.DataFrame, selected_names: list[str], excluded_players: list[str] | None = None) -> pd.DataFrame:
    """
    Section 3 of v3.0 Roadmap: 'Why not this player?' plain-English explanation
    for every squad member not selected in the current XI/XII.
    """
    sel_set = set(selected_names)
    excl_set = set(excluded_players or [])
    sel_df = full_squad[full_squad["player_full"].isin(sel_set)]
    bench = full_squad[~full_squad["player_full"].isin(sel_set)].copy()
    if bench.empty:
        return bench

    os_full = int(sel_df["is_overseas"].sum()) >= 4
    why_not = []
    for _, r in bench.iterrows():
        p_name = r["player_full"]
        if p_name in excl_set:
            why_not.append("Manually excluded by analyst/coach (availability or tactical choice).")
            continue

        same_role = sel_df[sel_df["role"] == r["role"]]
        reasons = []
        if r["is_overseas"] and os_full:
            reasons.append("All 4 overseas player slots are filled by higher-rated foreign picks")
        if not same_role.empty:
            lowest_in_role = same_role.sort_values("impact_score").iloc[0]
            gap = lowest_in_role["impact_score"] - r["impact_score"]
            if gap > 0:
                reasons.append(f"Rated {gap:.1f} points below selected {r['role'].lower()} {lowest_in_role['player_full']}")
            else:
                reasons.append(f"Left out for team balance (overseas cap or bowling/keeper slot rules)")
        if r["ipl_balls"] < 40:
            reasons.append("limited IPL match data compared to established starters")

        msg = "; ".join(reasons) if reasons else "Narrowly missed out due to team role balance."
        why_not.append(msg[0].upper() + msg[1:] + ".")

    bench["why_not_selected"] = why_not
    return bench.sort_values("impact_score", ascending=False)


def order_batting_lineup(chosen: pd.DataFrame) -> pd.DataFrame:
    """Orders a selected XI/XII into a logical T20 batting lineup (#1 to #11/12)."""
    bat_core = chosen[chosen["role"].isin(["WK-Batter", "Batter"])].copy()
    ar_core = chosen[chosen["role"] == "All-Rounder"].copy()
    bowl_core = chosen[chosen["role"] == "Bowler"].copy()

    if not bat_core.empty:
        bat_core["order_key"] = bat_core["pp_ratio"] * 2.0 - bat_core["dth_ratio"] * 1.5
        bat_core = bat_core.sort_values(["order_key", "impact_score"], ascending=[False, False]).drop(columns=["order_key"])
    if not ar_core.empty:
        ar_core = ar_core.sort_values(["dth_ratio", "impact_score"], ascending=[True, False])
    if not bowl_core.empty:
        bowl_core = bowl_core.sort_values("impact_score", ascending=False)

    ordered = pd.concat([bat_core, ar_core, bowl_core], ignore_index=True)
    ordered["Bat #"] = np.arange(1, len(ordered) + 1)
    return ordered


def compute_xi_balance(ordered: pd.DataFrame, spin_friendly: bool) -> dict:
    if ordered.empty:
        return {}
    top6 = ordered.head(6)
    lhb_top6 = int((top6["batting_hand"] == "LHB").sum())
    rhb_top6 = int((top6["batting_hand"] == "RHB").sum())
    bat_depth = int(ordered["role"].isin(["Batter", "WK-Batter", "All-Rounder"]).sum())
    bowl_opts = int((ordered["role"].isin(["Bowler", "All-Rounder"]) & (ordered["bowling_group"] != "None")).sum())
    pace_cnt = int(((ordered["role"].isin(["Bowler", "All-Rounder"])) & (ordered["bowling_group"] == "Pace")).sum())
    spin_cnt = int(((ordered["role"].isin(["Bowler", "All-Rounder"])) & (ordered["bowling_group"] == "Spin")).sum())
    return {
        "squad_size": len(ordered),
        "overseas_count": int(ordered["is_overseas"].sum()),
        "wk_count": int((ordered["role"] == "WK-Batter").sum()),
        "bowling_options": bowl_opts,
        "pace_count": pace_cnt,
        "spin_count": spin_cnt,
        "top6_lhb": lhb_top6,
        "top6_rhb": rhb_top6,
        "top6_lr_mix": f"{rhb_top6} Right / {lhb_top6} Left",
        "batting_depth_index": f"{bat_depth} Batters & All-Rounders",
        "pace_spin_balance": f"{pace_cnt} Pace / {spin_cnt} Spin",
        "avg_impact": round(float(ordered["impact_score"].mean()), 1),
        "spin_friendly_venue": spin_friendly,
    }


def validate_manual_xi(
    selected_names: list[str],
    full_squad: pd.DataFrame,
    include_impact_sub: bool = True,
    spin_friendly: bool = False,
) -> dict:
    """
    Section 2.4 of v3.0 Roadmap:
    Separates HARD BLOCKING COMPETITION RULES from ADVISORY CRICKET WARNINGS.
    """
    k_target = 12 if include_impact_sub else 11
    blocking = []
    warnings = []

    # Check unregistered / duplicate names
    valid_names = set(full_squad["player_full"])
    unreg = [p for p in selected_names if p not in valid_names]
    if unreg:
        blocking.append(f"Unregistered player(s) not in this franchise's 2027 squad: {', '.join(unreg)}.")

    if len(selected_names) != len(set(selected_names)):
        blocking.append("Duplicate player detected in lineup. Each player can only be picked once.")

    if len(selected_names) != k_target:
        blocking.append(f"Squad has {len(selected_names)} players — competition rules require exactly {k_target} ({'11 + Impact Sub' if include_impact_sub else '11'}).")

    # Build ordered dataframe matching user's exact batting order
    lookup = full_squad.set_index("player_full")
    valid_ordered_names = [p for p in selected_names if p in valid_names]
    if valid_ordered_names:
        ordered = lookup.loc[valid_ordered_names].reset_index()
        ordered["Bat #"] = np.arange(1, len(ordered) + 1)
    else:
        ordered = pd.DataFrame()

    bal = compute_xi_balance(ordered, spin_friendly)

    if not ordered.empty:
        if bal["overseas_count"] > 4:
            blocking.append(f"Overseas limit exceeded: {bal['overseas_count']} foreign players selected (maximum allowed is 4).")
        if bal["wk_count"] < 1:
            blocking.append("No Wicketkeeper selected (at least 1 designated WK-Batter is required).")

        # Advisory cricket warnings (allowable if coach intentionally accepts the trade-off)
        if bal["bowling_options"] < 5:
            warnings.append(f"Only {bal['bowling_options']} specialist bowling options — risk if a bowler has an expensive day (recommended >= 5).")
        if spin_friendly and bal["spin_count"] < 2:
            warnings.append(f"Pitch historically favors spin, but only {bal['spin_count']} spinner(s) selected.")
        if bal["top6_lhb"] == 0:
            warnings.append("Top 6 batters are all right-handed (no left-right hand variation to disrupt bowlers).")
        low_sample_cnt = int((ordered["sample_confidence"] == "Low Sample").sum())
        if low_sample_cnt >= 2:
            warnings.append(f"{low_sample_cnt} selected players have limited IPL match history (<60 balls) — ratings carry higher uncertainty.")

    return {
        "can_finalize": len(blocking) == 0,
        "status_label": "VALID" if (len(blocking) == 0 and len(warnings) == 0) else ("VALID WITH WARNINGS" if len(blocking) == 0 else "BLOCKED (RULE VIOLATION)"),
        "blocking_errors": blocking,
        "advisory_warnings": warnings,
        "balance": bal,
        "ordered_df": ordered,
    }


def optimize_playing_xi_strict(
    df: pd.DataFrame,
    squads_2027_df: pd.DataFrame,
    team: str,
    venue: str,
    include_impact_sub: bool = True,
    locked_players: list[str] | None = None,
    excluded_players: list[str] | None = None,
    min_spinners_override: int | None = None,
) -> dict:
    """
    P0 STRICT MILP Playing XI / XII Optimizer with Human-in-the-Loop Locks & Exclusions.
    NEVER silently returns an invalid fallback lineup if hard constraints are infeasible!
    """
    full_squad, ctx = score_full_squad_for_venue(df, squads_2027_df, team, venue, locked_players=locked_players)
    k_target = 12 if include_impact_sub else 11
    if full_squad.empty or len(full_squad) < k_target:
        return {"status": "infeasible", "reason": f"{team} has only {len(full_squad)} players; cannot select {k_target}.", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}

    spin_friendly = ctx["spin_friendly"]
    bowl_stats = ctx["bowl_stats"]
    locked_set = set(locked_players or [])
    excluded_set = set(excluded_players or [])

    if locked_set.intersection(excluded_set):
        return {"status": "infeasible", "reason": f"Conflict: player(s) {locked_set.intersection(excluded_set)} cannot be both Locked and Excluded.", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}

    n = len(full_squad)
    is_os = full_squad["is_overseas"].astype(int).values
    is_wk = (full_squad["role"] == "WK-Batter").astype(int).values
    is_bowl = (full_squad["role"].isin(["Bowler", "All-Rounder"]) & (full_squad["bowling_group"] != "None")).astype(int).values
    is_spin = (full_squad["bowling_group"] == "Spin").astype(int).values

    # Variable bounds encode Locks (lb=1, ub=1) and Exclusions (lb=0, ub=0)
    var_lb = np.array([1.0 if p in locked_set else 0.0 for p in full_squad["player_full"]])
    var_ub = np.array([0.0 if p in excluded_set else 1.0 for p in full_squad["player_full"]])

    # Quick pre-checks for clear error messages
    if int(var_lb.sum()) > k_target:
        return {"status": "infeasible", "reason": f"Too many locked players ({int(var_lb.sum())}) for a {k_target}-player lineup.", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}
    if int((var_lb * is_os).sum()) > 4:
        return {"status": "infeasible", "reason": f"Locked selections already include {int((var_lb * is_os).sum())} overseas players (max allowed is 4).", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}

    req_wk = 1
    req_bowl = 6 if include_impact_sub else 5
    req_spin = min_spinners_override if min_spinners_override is not None else (2 if spin_friendly else 1)

    c = -full_squad["impact_score"].values
    A = np.vstack([np.ones(n), is_os, is_wk, is_bowl, is_spin])
    lb = np.array([k_target, 0, req_wk, req_bowl, req_spin])
    ub = np.array([k_target, 4, n, n, n])

    res = milp(c=c, integrality=np.ones(n), bounds=Bounds(var_lb, var_ub), constraints=LinearConstraint(A, lb, ub))
    if not res.success:
        return {
            "status": "infeasible",
            "reason": f"No valid {k_target}-player lineup exists under your locks/exclusions and IPL rules (OS <= 4, WK >= {req_wk}, Bowlers >= {req_bowl}, Spinners >= {req_spin}). Unlock or un-exclude a player and retry.",
            "xi_df": pd.DataFrame(),
            "full_squad": full_squad,
            "bench_df": pd.DataFrame(),
            "balance": {},
            "impact_plan": "",
            "bowling_plans": {},
        }

    chosen = full_squad[res.x > 0.5].copy()
    ordered = order_batting_lineup(chosen)
    bench = explain_bench_players(full_squad, ordered["player_full"].tolist(), excluded_players=excluded_players)
    balance = compute_xi_balance(ordered, spin_friendly)

    # Impact Player scenario explanation in plain English
    if include_impact_sub and len(ordered) == 12:
        bowlers_ord = ordered[ordered["role"] == "Bowler"]
        batters_ord = ordered[ordered["role"].isin(["Batter", "WK-Batter", "All-Rounder"])]
        sub_bowl = bowlers_ord.iloc[-1]["player_full"] if not bowlers_ord.empty else ordered.iloc[-1]["player_full"]
        sub_bat = batters_ord.iloc[-1]["player_full"] if not batters_ord.empty else ordered.iloc[6]["player_full"]
        impact_plan = f"Batting 1st: Start {sub_bat} to strengthen batting, then swap in {sub_bowl} to bowl in the 2nd innings. Chasing: Start {sub_bowl} to bowl first, then bring in {sub_bat} for the chase."
    else:
        impact_plan = "Standard 11-player lineup (Impact Player swap turned off)."

    bowling_plans = allocate_bowling_plans(ordered, bowl_stats)

    return {
        "status": "optimal",
        "reason": "All IPL competition rules satisfied.",
        "xi_df": ordered,
        "full_squad": full_squad,
        "bench_df": bench,
        "balance": balance,
        "impact_plan": impact_plan,
        "bowling_plans": bowling_plans,
        "spin_friendly": spin_friendly,
    }


def allocate_bowling_plans(xi_df: pd.DataFrame, bowl_stats: pd.DataFrame) -> dict:
    """
    Realistic T20 20-Over Bowling Plan Allocator (Fixes the 4-PP-overs bug!).
    Enforces:
      - Total == 20 overs (6 Powerplay, 9 Middle, 5 Death)
      - Per-bowler cap <= 4 overs
      - Realistic phase caps: max 2 Powerplay overs per bowler, max 2 Death overs per bowler
        so lead pacers like Bumrah bowl e.g. 2 PP + 2 Death rather than all 4 in PP!
    """
    bowlers = xi_df[xi_df["role"].isin(["Bowler", "All-Rounder"]) & (xi_df["bowling_group"] != "None")].copy()
    if len(bowlers) < 5:
        bowlers = xi_df.tail(5).copy()

    base_rows = []
    for _, brow in bowlers.sort_values("impact_score", ascending=False).head(6).iterrows():
        bp_res = brow["resolved_name"]
        pp_e = bowl_stats[(bowl_stats["bowler"] == bp_res) & (bowl_stats["phase"] == "Powerplay")]["adj_true_econ"]
        mid_e = bowl_stats[(bowl_stats["bowler"] == bp_res) & (bowl_stats["phase"] == "Middle")]["adj_true_econ"]
        dth_e = bowl_stats[(bowl_stats["bowler"] == bp_res) & (bowl_stats["phase"] == "Death")]["adj_true_econ"]
        base_rows.append({
            "Bowler": brow["player_full"],
            "resolved_name": bp_res,
            "Type": brow["bowling_group"],
            "Style": brow.get("bowling_style", brow["bowling_group"]),
            "PP Rating": round(float(pp_e.values[0]) if not pp_e.empty else 0.0, 2),
            "Middle Rating": round(float(mid_e.values[0]) if not mid_e.empty else 0.0, 2),
            "Death Rating": round(float(dth_e.values[0]) if not dth_e.empty else 0.0, 2),
        })

    plans = {}
    for mode in ["Defending (Attacking)", "Chasing / Containing"]:
        pdf = pd.DataFrame(base_rows)
        if pdf.empty:
            plans[mode] = pdf
            continue
        pdf["PP Overs"], pdf["Mid Overs"], pdf["Death Overs"] = 0, 0, 0

        # Allocate Death overs FIRST (cap 2/bowler), then Powerplay (cap 2/bowler), then Middle (cap 4/bowler)
        # This guarantees elite death pacers keep 2 overs for overs 16-20 AND bowl 2 overs in Powerplay!
        if mode == "Defending (Attacking)":
            phases_seq = [
                ("Death Overs", "Death Rating", 5, 2, "Pace"),
                ("PP Overs", "PP Rating", 6, 2, "Pace"),
                ("Mid Overs", "Middle Rating", 9, 4, "Spin"),
            ]
        else:
            phases_seq = [
                ("PP Overs", "PP Rating", 6, 2, "Pace"),
                ("Death Overs", "Death Rating", 5, 2, "Pace"),
                ("Mid Overs", "Middle Rating", 9, 4, "Spin"),
            ]

        for pcol, rcol, req_ov, phase_cap, pref_type in phases_seq:
            for _ in range(req_ov):
                tot_used = pdf["PP Overs"] + pdf["Mid Overs"] + pdf["Death Overs"]
                elig = pdf[(tot_used < 4) & (pdf[pcol] < phase_cap)]
                if elig.empty:
                    # Relax phase_cap only if squad lacks enough bowlers
                    elig = pdf[tot_used < 4]
                if elig.empty:
                    break
                nudge = np.where(elig["Type"] == pref_type, 0.35, 0.0)
                best_idx = (elig[rcol] + nudge).idxmax()
                pdf.loc[best_idx, pcol] += 1

        pdf["Total Overs"] = pdf["PP Overs"] + pdf["Mid Overs"] + pdf["Death Overs"]
        plans[mode] = pdf

    return plans


def validate_manual_bowling_plan(plan_df: pd.DataFrame) -> dict:
    """Section 4.2 of v3.0 Roadmap: Validates analyst-edited 20-over bowling allocations."""
    if plan_df.empty:
        return {"valid": False, "errors": ["No bowlers in bowling plan."], "warnings": []}

    df = plan_df.copy()
    for c in ["PP Overs", "Mid Overs", "Death Overs"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    df["Total Overs"] = df["PP Overs"] + df["Mid Overs"] + df["Death Overs"]

    errors, warnings = [], []
    if (df[["PP Overs", "Mid Overs", "Death Overs"]] < 0).any().any():
        errors.append("Negative overs are not allowed.")
    over_cap = df[df["Total Overs"] > 4]["Bowler"].tolist()
    if over_cap:
        errors.append(f"Per-bowler 4-over limit exceeded by: {', '.join(over_cap)}.")
    if int(df["PP Overs"].sum()) != 6:
        errors.append(f"Powerplay overs must equal 6 (currently {int(df['PP Overs'].sum())}).")
    if int(df["Mid Overs"].sum()) != 9:
        errors.append(f"Middle overs must equal 9 (currently {int(df['Mid Overs'].sum())}).")
    if int(df["Death Overs"].sum()) != 5:
        errors.append(f"Death overs must equal 5 (currently {int(df['Death Overs'].sum())}).")
    if int(df["Total Overs"].sum()) != 20:
        errors.append(f"Total match overs must equal 20 (currently {int(df['Total Overs'].sum())}).")

    # Cricket advisory warnings
    heavy_pp = df[df["PP Overs"] >= 3]["Bowler"].tolist()
    if heavy_pp:
        warnings.append(f"{', '.join(heavy_pp)} assigned 3+ Powerplay overs (leaves fewer overs for the Death phase).")
    heavy_death = df[df["Death Overs"] >= 3]["Bowler"].tolist()
    if heavy_death:
        warnings.append(f"{', '.join(heavy_death)} assigned 3+ Death overs (bowlers cannot bowl consecutive overs; verify over-rotation).")

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings, "validated_df": df}


def simulate_correlated_match_scenarios(
    v_info: dict,
    team_xi: pd.DataFrame,
    opp_xi: pd.DataFrame,
    scenario: str = "Standard Venue Baseline",
    n_sims: int = 1500,
) -> dict:
    """
    Calibrated, Correlated Phase-by-Phase Monte Carlo Simulator (Powerplay -> Middle -> Death).
    Calibrated tightly around venue 1st-innings par (~170-195) + reports convergence delta (500 vs 1500 runs).
    """
    rng = np.random.default_rng(42)
    base_par = float(np.clip(v_info.get("avg_1st_score", 172.0), 135.0, 215.0))
    par_scale = base_par / 172.0

    def strength_edges(xi: pd.DataFrame):
        if xi.empty:
            return 0.0, 0.0
        # Centered around 64 (typical strong IPL XI mean score under role-aware scoring)
        bat_e = (xi.head(7)["impact_score"].mean() - 64.0) * 0.0055
        bowl_e = (xi.tail(5)["impact_score"].mean() - 64.0) * 0.0050
        return float(np.clip(bat_e, -0.14, 0.14)), float(np.clip(bowl_e, -0.14, 0.14))

    t_bat, t_bowl = strength_edges(team_xi)
    o_bat, o_bowl = strength_edges(opp_xi)

    def sim_innings(bat_edge, opp_bowl_edge, apply_scenario: bool):
        edge_mult = 1.0 + bat_edge - opp_bowl_edge
        # Phase 1: Powerplay (6 overs -> ~49 runs baseline)
        if apply_scenario and scenario == "Early Collapse (22/3 after PP)":
            pp_runs = rng.normal(24.0, 4.5, n_sims).clip(10, 38)
            pp_wkts = np.full(n_sims, 3.0)
        elif apply_scenario and scenario == "Powerplay Blitz (65/0 after PP)":
            pp_runs = rng.normal(66.0, 6.5, n_sims).clip(52, 88)
            pp_wkts = rng.binomial(1, 0.20, n_sims).astype(float)
        else:
            pp_wkts = rng.binomial(6, np.clip(0.24 - bat_edge * 0.2 + opp_bowl_edge * 0.2, 0.10, 0.42), n_sims).astype(float)
            pp_runs = rng.normal(49.0 * par_scale * edge_mult - 3.5 * (pp_wkts - 1.44), 8.5, n_sims).clip(18, 86)

        # Phase 2: Middle Overs (9 overs -> ~73 runs baseline, penalized by PP wickets)
        mid_wkt_penalty = np.maximum(0.0, pp_wkts - 1.0) * 4.5
        mid_wkts = rng.binomial(9, np.clip(0.26 + 0.025 * pp_wkts - bat_edge * 0.15, 0.12, 0.50), n_sims).astype(float)
        cum_w_mid = np.minimum(10.0, pp_wkts + mid_wkts)
        mid_mean = 73.0 * par_scale * edge_mult - mid_wkt_penalty - 2.6 * (mid_wkts - 2.34)
        mid_runs = np.where(cum_w_mid >= 10, rng.normal(38.0, 9.0, n_sims), rng.normal(mid_mean, 10.5, n_sims)).clip(18, 118)

        # Phase 3: Death Overs (5 overs -> ~50 runs baseline, scaled by wickets in hand)
        wkts_left = np.maximum(0.0, 10.0 - cum_w_mid)
        death_mult = np.clip(wkts_left / 5.5, 0.0, 1.12)
        death_mean = 50.0 * par_scale * edge_mult * death_mult
        death_runs = np.where(wkts_left <= 0, 0.0, rng.normal(death_mean, 9.5 * np.sqrt(np.maximum(death_mult, 0.15)), n_sims).clip(4, 88))

        return pp_runs + mid_runs + death_runs

    team_scores = sim_innings(t_bat, o_bowl, apply_scenario=True)
    opp_scores = sim_innings(o_bat, t_bowl, apply_scenario=False)
    if scenario == "High-Pressure Chase (+15 Target)":
        opp_scores = opp_scores + 15.0

    win_rate = float(np.mean(team_scores > opp_scores))
    win_rate_500 = float(np.mean(team_scores[:500] > opp_scores[:500]))
    convergence_delta = round(abs(win_rate - win_rate_500) * 100.0, 2)
    mc_se_pct = round(float(np.sqrt(max(win_rate * (1 - win_rate), 1e-4) / n_sims) * 100.0), 2)

    return {
        "scenario": scenario,
        "n_sims": n_sims,
        "team_win_prob": round(win_rate * 100.0, 1),
        "mc_se_pct": mc_se_pct,
        "convergence_delta_pct": convergence_delta,
        "team_proj_score": round(float(np.mean(team_scores)), 1),
        "opp_proj_score": round(float(np.mean(opp_scores)), 1),
        "team_p10_p50_p90": (round(float(np.percentile(team_scores, 10)), 0), round(float(np.percentile(team_scores, 50)), 0), round(float(np.percentile(team_scores, 90)), 0)),
        "opp_p10_p50_p90": (round(float(np.percentile(opp_scores, 10)), 0), round(float(np.percentile(opp_scores, 50)), 0), round(float(np.percentile(opp_scores, 90)), 0)),
        "team_scores": team_scores,
        "opp_scores": opp_scores,
    }


def compare_ai_vs_edited_xi(
    ai_xi: pd.DataFrame,
    edited_xi: pd.DataFrame,
    ai_sim: dict,
    edited_sim: dict,
    ai_bal: dict,
    edited_bal: dict,
) -> dict:
    """Section 2.2 of v3.0 Roadmap: Structured AI XI vs Manually Edited XI impact comparison."""
    ai_list = ai_xi["player_full"].tolist() if not ai_xi.empty else []
    ed_list = edited_xi["player_full"].tolist() if not edited_xi.empty else []
    players_in = [p for p in ed_list if p not in set(ai_list)]
    players_out = [p for p in ai_list if p not in set(ed_list)]
    order_changed = (ai_list != ed_list) and (set(ai_list) == set(ed_list))

    wp_delta = round(edited_sim["team_win_prob"] - ai_sim["team_win_prob"], 1)
    score_delta = round(edited_sim["team_proj_score"] - ai_sim["team_proj_score"], 1)
    impact_delta = round(edited_bal.get("avg_impact", 0) - ai_bal.get("avg_impact", 0), 1)

    return {
        "has_changes": (ai_list != ed_list),
        "players_in": players_in,
        "players_out": players_out,
        "order_only_change": order_changed,
        "wp_delta_pct": wp_delta,
        "score_delta": score_delta,
        "avg_impact_delta": impact_delta,
        "ai_win_prob": ai_sim["team_win_prob"],
        "edited_win_prob": edited_sim["team_win_prob"],
        "ai_proj_score": ai_sim["team_proj_score"],
        "edited_proj_score": edited_sim["team_proj_score"],
    }


def optimize_auction_bundles(
    df: pd.DataFrame,
    squads_2027_df: pd.DataFrame,
    shortlist_df: pd.DataFrame,
    team: str,
    purse_cr: float,
    total_slots_avail: int,
    max_new_overseas: int,
    num_targets: int = 3,
    min_pacers: int = 0,
    min_spinners: int = 0,
    min_wks: int = 0,
    locked_candidates: list[str] | None = None,
    excluded_candidates: list[str] | None = None,
) -> dict:
    """
    Section 5 of v3.0 Roadmap:
    Supports manual Lock / Exclude ('Optimize around my shortlist') + Post-Signing Squad Review!
    """
    bat_p = compute_batter_phase_stats(df)
    bowl_p = compute_bowler_phase_stats(df)

    def get_m(tbl, pcol, p, ph, mcol):
        sub = tbl[(tbl[pcol] == p) & (tbl["phase"] == ph)]
        return float(sub[mcol].values[0]) if not sub.empty else 0.0

    buckets = [
        "PP Batting (tSR)", "Middle Spin-Hit (tSR)", "Death Finisher (tSR)",
        "PP Wicket-Taker (tEcon)", "Middle Control (tEcon)", "Death Bowler (tEcon)",
    ]

    ret_records = []
    for _, row in squads_2027_df.iterrows():
        p = row["resolved_name"]
        ret_records.append({
            "team": row["team"],
            "PP Batting (tSR)": get_m(bat_p, "striker", p, "Powerplay", "adj_true_sr"),
            "Middle Spin-Hit (tSR)": get_m(bat_p, "striker", p, "Middle", "adj_true_sr"),
            "Death Finisher (tSR)": get_m(bat_p, "striker", p, "Death", "adj_true_sr"),
            "PP Wicket-Taker (tEcon)": get_m(bowl_p, "bowler", p, "Powerplay", "adj_true_econ") * 12.0,
            "Middle Control (tEcon)": get_m(bowl_p, "bowler", p, "Middle", "adj_true_econ") * 12.0,
            "Death Bowler (tEcon)": get_m(bowl_p, "bowler", p, "Death", "adj_true_econ") * 12.0,
        })
    ret_prof = pd.DataFrame(ret_records)

    team_df = ret_prof[ret_prof["team"] == team]
    gap_rows, deficit_weights = [], {}
    for b in buckets:
        t_sc = float(team_df[b].nlargest(2).mean()) if not team_df.empty else 0.0
        l_p75 = float(ret_prof.groupby("team")[b].apply(lambda s: s.nlargest(2).mean()).quantile(0.75))
        gap = t_sc - l_p75
        gap_rows.append({"Tactical Bucket": b, "Retained Squad Score": round(t_sc, 2), "League Top-Quartile": round(l_p75, 2), "Gap": round(gap, 2)})
        deficit_weights[b] = max(0.25, -gap / 8.0) if gap < 0 else 0.12
    gap_df = pd.DataFrame(gap_rows).sort_values("Gap")

    retained_lower = set(squads_2027_df["player_full"].str.lower()) | set(squads_2027_df["resolved_name"].str.lower())
    clean_pool = shortlist_df[
        (~shortlist_df["player_full"].str.lower().isin(retained_lower))
        & (~shortlist_df["resolved_name"].str.lower().isin(retained_lower))
    ].copy().reset_index(drop=True)

    eff_targets = min(int(num_targets), int(total_slots_avail))
    if clean_pool.empty or eff_targets <= 0:
        return {"status": "infeasible", "reason": "No eligible shortlist candidates or 0 remaining squad slots.", "gap_df": gap_df, "bundles": {}, "pool_df": pd.DataFrame(), "post_signing": {}}

    locked_set = set(locked_candidates or [])
    excluded_set = set(excluded_candidates or [])

    cand_rows = []
    for _, row in clean_pool.iterrows():
        p = row["resolved_name"]
        b_vals = {
            "PP Batting (tSR)": get_m(bat_p, "striker", p, "Powerplay", "adj_true_sr"),
            "Middle Spin-Hit (tSR)": get_m(bat_p, "striker", p, "Middle", "adj_true_sr"),
            "Death Finisher (tSR)": get_m(bat_p, "striker", p, "Death", "adj_true_sr"),
            "PP Wicket-Taker (tEcon)": get_m(bowl_p, "bowler", p, "Powerplay", "adj_true_econ") * 12.0,
            "Middle Control (tEcon)": get_m(bowl_p, "bowler", p, "Middle", "adj_true_econ") * 12.0,
            "Death Bowler (tEcon)": get_m(bowl_p, "bowler", p, "Death", "adj_true_econ") * 12.0,
        }
        closure = sum(max(0.0, b_vals[b]) * deficit_weights[b] for b in buckets)
        best_bucket = max(buckets, key=lambda b: b_vals[b]) if max(b_vals.values()) > 0 else "Squad Depth"
        if closure <= 0:
            closure = 0.5

        p_low = float(row.get("est_price_low_cr", row.get("est_price_mid_cr", 2.0) * 0.8))
        p_mid = float(row.get("est_price_mid_cr", row.get("est_price_cr", 2.0)))
        p_high = float(row.get("est_price_high_cr", p_mid * 1.25))

        cand_rows.append({
            "Player": row["player_full"],
            "Source": row["auction_source"],
            "Role": row["role"],
            "bowling_group": row["bowling_group"],
            "is_overseas": bool(row["is_overseas"]),
            "Base (₹ Cr)": float(row["base_price_cr"]),
            "Est. Low": round(p_low, 2),
            "Est. Mid": round(p_mid, 2),
            "Est. High": round(p_high, 2),
            "Price Range (Est.)": f"₹{p_low:.1f}–{p_high:.1f} Cr",
            "Primary Strength": best_bucket,
            "Deficit Closure": round(float(closure), 2),
            "Value / ₹Cr": round(float(closure) / max(p_mid, 0.5), 2),
            "Verification Date": str(row.get("verification_date", "Unverified")),
        })

    pool_scored = pd.DataFrame(cand_rows)

    def solve_bundle(price_col: str, budget_cap: float, os_cap: int, targets_max: int, respect_locks: bool = True) -> tuple[str, pd.DataFrame]:
        m = len(pool_scored)
        c = -pool_scored["Deficit Closure"].values
        is_os = pool_scored["is_overseas"].astype(int).values
        is_pacer = (pool_scored["bowling_group"] == "Pace").astype(int).values
        is_spinner = (pool_scored["bowling_group"] == "Spin").astype(int).values
        is_wk = (pool_scored["Role"] == "WK-Batter").astype(int).values
        prices = pool_scored[price_col].values

        var_lb = np.array([1.0 if (respect_locks and p in locked_set) else 0.0 for p in pool_scored["Player"]])
        var_ub = np.array([0.0 if (p in excluded_set) else 1.0 for p in pool_scored["Player"]])

        A = np.vstack([np.ones(m), prices, is_os, is_pacer, is_spinner, is_wk])
        lb = np.array([max(1, min_pacers + min_spinners + min_wks, int(var_lb.sum())), 0.0, 0, min_pacers, min_spinners, min_wks])
        ub = np.array([targets_max, budget_cap, os_cap, m, m, m])

        res = milp(c=c, integrality=np.ones(m), bounds=Bounds(var_lb, var_ub), constraints=LinearConstraint(A, lb, ub))
        if not res.success:
            return f"Infeasible under {price_col} <= ₹{budget_cap:.1f}Cr, OS <= {os_cap}, locks & role minimums.", pd.DataFrame()
        chosen = pool_scored[res.x > 0.5].sort_values("Deficit Closure", ascending=False).copy()
        return "optimal", chosen

    st_primary, b_primary = solve_bundle("Est. Mid", purse_cr, max_new_overseas, eff_targets, respect_locks=True)
    st_inflated, b_inflated = solve_bundle("Est. High", purse_cr, max_new_overseas, eff_targets, respect_locks=True)
    st_indian, b_indian = solve_bundle("Est. Mid", purse_cr, 0, eff_targets, respect_locks=False)

    sensitivity_note = ""
    post_signing = {}
    if not b_primary.empty:
        mid_sum = b_primary["Est. Mid"].sum()
        high_sum = b_primary["Est. High"].sum()
        os_added = int(b_primary["is_overseas"].sum())
        if high_sum <= purse_cr:
            sensitivity_note = f"Resilient: Even at upper-bound (+28%) estimated bids (₹{high_sum:.2f} Cr), this bundle stays inside the ₹{purse_cr:.2f} Cr purse."
        else:
            sensitivity_note = f"Purse Risk: Mid-estimate spend is ₹{mid_sum:.2f} Cr, but upper-bound bids reach ₹{high_sum:.2f} Cr (₹{high_sum - purse_cr:.2f} Cr over budget). Check the Inflation-Proof bundle."

        cur_sq = squads_2027_df[squads_2027_df["team"] == team]
        post_signing = {
            "new_squad_size": len(cur_sq) + len(b_primary),
            "new_overseas_total": int(cur_sq["is_overseas"].sum()) + os_added,
            "purse_left_mid": round(purse_cr - mid_sum, 2),
            "slots_left": max(0, total_slots_avail - len(b_primary)),
            "added_roles": ", ".join(b_primary["Role"].value_counts().apply(lambda v: f"{v}").to_dict().keys()),
        }

    return {
        "status": "optimal" if st_primary == "optimal" else "infeasible",
        "reason": st_primary,
        "gap_df": gap_df,
        "bundles": {
            "Primary Optimal (Mid Est.)": {"status": st_primary, "df": b_primary},
            "Inflation-Proof (High Est.)": {"status": st_inflated, "df": b_inflated},
            "Indian-Core Only (0 OS)": {"status": st_indian, "df": b_indian},
        },
        "sensitivity_note": sensitivity_note,
        "post_signing": post_signing,
        "pool_df": pool_scored.sort_values("Deficit Closure", ascending=False),
    }


def order_batting_lineup_vs_opposition(
    chosen: pd.DataFrame,
    df: pd.DataFrame,
    opp_xi_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Priority D Upgrade: Opposition-aware Batting-Order Optimizer.
    Orders batters by Powerplay/Middle/Death role fit, AND adjusts middle-order ordering
    based on opposition bowling attack (e.g., elevates spin-hitters / LHB disruptors against spin-heavy attacks).
    """
    if chosen.empty:
        return chosen
    ordered = order_batting_lineup(chosen).copy()

    # Determine if opposition attack is spin-heavy (>= 3 spinners in their XI)
    opp_spin_heavy = False
    if opp_xi_df is not None and not opp_xi_df.empty:
        opp_bowlers = opp_xi_df[opp_xi_df["role"].isin(["Bowler", "All-Rounder"]) & (opp_xi_df["bowling_group"] != "None")]
        opp_spin_heavy = int((opp_bowlers["bowling_group"] == "Spin").sum()) >= 3

    # Compute spin strike rate for top-7 batters to promote best spin hitter into #3-#4 vs spin-heavy attacks
    if opp_spin_heavy and len(ordered) >= 6:
        spin_df = df[df["bowling_group"] == "Spin"]
        spin_sr = (
            spin_df.groupby("striker")
            .apply(lambda g: (g["runs_off_bat"].sum() / max(g["is_batter_ball"].sum(), 1)) * 100.0 if g["is_batter_ball"].sum() >= 20 else 125.0)
            .to_dict()
        )
        # Re-rank spots 3, 4, 5 (index 2, 3, 4) by spin-hitting tempo when opp is spin-heavy
        mid_block = ordered.iloc[2:5].copy()
        mid_block["spin_sr_tmp"] = mid_block["resolved_name"].map(spin_sr).fillna(125.0)
        mid_block = mid_block.sort_values(["spin_sr_tmp", "impact_score"], ascending=[False, False]).drop(columns=["spin_sr_tmp"])
        ordered = pd.concat([ordered.iloc[:2], mid_block, ordered.iloc[5:]], ignore_index=True)

    # Left-Right anti-clustering check in top 4: if #1,#2,#3 are all same hand and #4 is opposite hand, swap #3 & #4
    if len(ordered) >= 4:
        h = ordered["batting_hand"].tolist()
        if h[0] == h[1] == h[2] and h[3] != h[0]:
            idx_list = list(ordered.index)
            idx_list[2], idx_list[3] = idx_list[3], idx_list[2]
            ordered = ordered.loc[idx_list].reset_index(drop=True)

    ordered["Bat #"] = np.arange(1, len(ordered) + 1)
    ordered["order_strategy_note"] = (
        "Adjusted middle order for spin-heavy opposition & left-right balance"
        if opp_spin_heavy
        else "Optimized by phase entry profile & left-right hand balance"
    )
    return ordered


def optimize_squad_universal(
    df: pd.DataFrame,
    squads_df: pd.DataFrame,
    team: str,
    venue: str,
    include_impact_sub: bool = True,
    enforce_overseas_cap: bool = True,
    locked_players: list[str] | None = None,
    excluded_players: list[str] | None = None,
    opp_xi_df: pd.DataFrame | None = None,
) -> dict:
    """
    Universal Strict MILP Squad Selector supporting BOTH Franchise T20 (OS<=4, Impact 12)
    and International T20I Mode (no overseas cap, standard 11).
    """
    full_squad, ctx = score_full_squad_for_venue(df, squads_df, team, venue, locked_players=locked_players)
    k_target = 12 if include_impact_sub else 11
    if full_squad.empty or len(full_squad) < k_target:
        return {"status": "infeasible", "reason": f"{team} has only {len(full_squad)} players; cannot select {k_target}.", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}

    spin_friendly = ctx["spin_friendly"]
    bowl_stats = ctx["bowl_stats"]
    locked_set = set(locked_players or [])
    excluded_set = set(excluded_players or [])

    if locked_set.intersection(excluded_set):
        return {"status": "infeasible", "reason": f"Conflict: player(s) {locked_set.intersection(excluded_set)} cannot be both Locked and Excluded.", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}

    n = len(full_squad)
    is_os = full_squad["is_overseas"].astype(int).values
    is_wk = (full_squad["role"] == "WK-Batter").astype(int).values
    is_bowl = (full_squad["role"].isin(["Bowler", "All-Rounder"]) & (full_squad["bowling_group"] != "None")).astype(int).values
    is_spin = (full_squad["bowling_group"] == "Spin").astype(int).values

    var_lb = np.array([1.0 if p in locked_set else 0.0 for p in full_squad["player_full"]])
    var_ub = np.array([0.0 if p in excluded_set else 1.0 for p in full_squad["player_full"]])

    os_cap = 4 if enforce_overseas_cap else n
    if int(var_lb.sum()) > k_target:
        return {"status": "infeasible", "reason": f"Too many locked players ({int(var_lb.sum())}) for a {k_target}-player squad.", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}
    if enforce_overseas_cap and int((var_lb * is_os).sum()) > 4:
        return {"status": "infeasible", "reason": f"Locked selections exceed 4 overseas limit.", "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {}}

    req_wk = 1
    req_bowl = 6 if include_impact_sub else 5
    req_spin = 2 if spin_friendly else 1

    c = -full_squad["impact_score"].values
    A = np.vstack([np.ones(n), is_os, is_wk, is_bowl, is_spin])
    lb = np.array([k_target, 0, req_wk, req_bowl, req_spin])
    ub = np.array([k_target, os_cap, n, n, n])

    res = milp(c=c, integrality=np.ones(n), bounds=Bounds(var_lb, var_ub), constraints=LinearConstraint(A, lb, ub))
    if not res.success:
        return {
            "status": "infeasible",
            "reason": f"No valid {k_target}-player lineup exists under locks/exclusions and rules (OS <= {os_cap}, WK >= {req_wk}, Bowlers >= {req_bowl}, Spinners >= {req_spin}).",
            "xi_df": pd.DataFrame(), "full_squad": full_squad, "bench_df": pd.DataFrame(), "balance": {}, "impact_plan": "", "bowling_plans": {},
        }

    chosen = full_squad[res.x > 0.5].copy()
    ordered = order_batting_lineup_vs_opposition(chosen, df, opp_xi_df=opp_xi_df)
    bench = explain_bench_players(full_squad, ordered["player_full"].tolist(), excluded_players=excluded_players)
    balance = compute_xi_balance(ordered, spin_friendly)

    if include_impact_sub and len(ordered) == 12:
        bowlers_ord = ordered[ordered["role"] == "Bowler"]
        batters_ord = ordered[ordered["role"].isin(["Batter", "WK-Batter", "All-Rounder"])]
        sub_bowl = bowlers_ord.iloc[-1]["player_full"] if not bowlers_ord.empty else ordered.iloc[-1]["player_full"]
        sub_bat = batters_ord.iloc[-1]["player_full"] if not batters_ord.empty else ordered.iloc[6]["player_full"]
        impact_plan = f"Batting 1st: Start {sub_bat} for batting depth, swap in {sub_bowl} for the 2nd innings. Chasing: Start {sub_bowl} bowling, bring in {sub_bat} for the chase."
    else:
        impact_plan = "Standard 11-player match format (no Impact Player substitution)."

    bowling_plans = allocate_bowling_plans(ordered, bowl_stats)
    return {
        "status": "optimal",
        "reason": "All competition rules satisfied.",
        "xi_df": ordered,
        "full_squad": full_squad,
        "bench_df": bench,
        "balance": balance,
        "impact_plan": impact_plan,
        "bowling_plans": bowling_plans,
        "spin_friendly": spin_friendly,
    }


def evaluate_impact_player_scenarios(xi12_df: pd.DataFrame, bench_df: pd.DataFrame) -> pd.DataFrame:
    """
    Priority B Hero Feature: Dedicated Impact Player Decision Model.
    Evaluates concrete Batting-First vs. Chasing substitution scenarios under IPL Impact Player rules
    (Indian-for-Indian or <=4 overseas active rule), giving clear trade-offs and uncertainty.
    """
    if xi12_df.empty or len(xi12_df) < 11:
        return pd.DataFrame()

    pure_bats = xi12_df[xi12_df["role"].isin(["Batter", "WK-Batter"])].sort_values("impact_score")
    pure_bowls = xi12_df[xi12_df["role"] == "Bowler"].sort_values("impact_score")
    all_rounders = xi12_df[xi12_df["role"] == "All-Rounder"].sort_values("impact_score")

    sub_bat = pure_bats.iloc[0] if not pure_bats.empty else xi12_df.iloc[6]
    sub_bowl = pure_bowls.iloc[0] if not pure_bowls.empty else xi12_df.iloc[-1]
    extra_spin_bench = bench_df[bench_df["bowling_group"] == "Spin"].head(1) if not bench_df.empty else pd.DataFrame()
    extra_bat_bench = bench_df[bench_df["role"].isin(["Batter", "WK-Batter", "All-Rounder"])].head(1) if not bench_df.empty else pd.DataFrame()

    scenarios = [
        {
            "Match State / Toss": "Batting 1st — Standard Defend",
            "Start in XI": f"{sub_bat['player_full']} ({sub_bat['role']})",
            "Impact Sub IN": f"{sub_bowl['player_full']} ({sub_bowl['bowling_style']})",
            "Sub OUT": f"{sub_bat['player_full']}",
            "Tactical Gain": "Adds a 6th specialist bowling option in 2nd innings without sacrificing top-7 batting depth.",
            "Rule & Risk Note": f"Verify overseas count stays <= 4; sample confidence: {sub_bowl.get('sample_confidence', 'Moderate')}.",
        },
        {
            "Match State / Toss": "Bowling 1st — Chasing Target",
            "Start in XI": f"{sub_bowl['player_full']} ({sub_bowl['bowling_style']})",
            "Impact Sub IN": f"{sub_bat['player_full']} ({sub_bat['role']})",
            "Sub OUT": f"{sub_bowl['player_full']}",
            "Tactical Gain": "Maximizes wicket-taking options up front, then inserts an extra specialist batter for the chase.",
            "Rule & Risk Note": f"Strongest when chasing 180+; sample confidence: {sub_bat.get('sample_confidence', 'Moderate')}.",
        },
    ]

    if not extra_bat_bench.empty:
        eb = extra_bat_bench.iloc[0]
        scenarios.append({
            "Match State / Toss": "Emergency Batting Collapse (3+ Wickets in PP)",
            "Start in XI": f"Standard XI with {sub_bowl['player_full']}",
            "Impact Sub IN": f"{eb['player_full']} (Bench {eb['role']})",
            "Sub OUT": f"{sub_bowl['player_full']}",
            "Tactical Gain": f"Stabilizes middle overs immediately (Rating {eb['impact_score']:.1f}); shifts 4 overs onto part-timers/all-rounders.",
            "Rule & Risk Note": "Trade-off: Reduces bowling attack to 5 options if defending.",
        })

    if not extra_spin_bench.empty:
        es = extra_spin_bench.iloc[0]
        scenarios.append({
            "Match State / Toss": "Dry / Turning Pitch (Defending Sub-170)",
            "Start in XI": f"Standard XI with {sub_bat['player_full']}",
            "Impact Sub IN": f"{es['player_full']} (Bench {es['bowling_style']})",
            "Sub OUT": f"{sub_bat['player_full']}",
            "Tactical Gain": f"Adds extra middle-over spin choke (Rating {es['impact_score']:.1f}) if surface grips in 2nd innings.",
            "Rule & Risk Note": "Only trigger if pitch shows turn in 1st innings and overseas cap allows.",
        })

    return pd.DataFrame(scenarios)

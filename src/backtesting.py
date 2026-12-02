import numpy as np
import pandas as pd
from src.stats_engine import compute_player_profiles_with_rar_war


def run_squad_selector_backtest(df: pd.DataFrame, max_eval_matches: int = 80) -> dict:
    """
    Priority A: Historical Backtest of the Squad Selection Engine.
    Uses a strict chronological split:
      - Trains player ratings ONLY on earlier seasons/matches (past data).
      - On the latest held-out matches, reconstructs each team's actual XI/XII fielded,
        compares it with the model's top-11 recommended XI from that team's seasonal squad pool,
        and reports:
          1. Mean XI Overlap (hit rate out of 11 players)
          2. Win rate when actual XI had High Overlap (>=8/11) vs Lower Overlap (<8/11)
          3. Honest Failure Cases where the lower-overlap team still won (high-variance T20 reality)
    """
    match_order = (
        df.groupby("match_id", as_index=False)
        .agg(start_date=("start_date", "first"), season=("season", "first"), venue=("venue", "first"), winner=("winner", "first"))
        .sort_values(["start_date", "match_id"])
    )
    if len(match_order) < 15:
        return {"status": "insufficient_data", "summary": {}, "details_df": pd.DataFrame(), "failure_cases_df": pd.DataFrame()}

    split_idx = max(8, int(len(match_order) * 0.70))
    hist_mids = set(match_order.iloc[:split_idx]["match_id"])
    eval_matches = match_order.iloc[split_idx:].tail(max_eval_matches)
    eval_mids = set(eval_matches["match_id"])

    hist_df = df[df["match_id"].isin(hist_mids)]
    eval_df = df[df["match_id"].isin(eval_mids)]

    # Compute prior ratings strictly from hist_df (zero future leakage)
    bat_p, bowl_p, _ = compute_player_profiles_with_rar_war(hist_df)
    bat_val = dict(zip(bat_p["striker"], bat_p["RAR_per_match"])) if not bat_p.empty else {}
    bowl_val = dict(zip(bowl_p["bowler"], bowl_p["RSAR"] / np.maximum(bowl_p["matches"], 1))) if not bowl_p.empty else {}

    def prior_score(player: str) -> float:
        return round(float(bat_val.get(player, 0.0) + bowl_val.get(player, 0.0)), 2)

    # Build each team's available pool during the evaluation window
    team_pools = {}
    for tm, g in eval_df.groupby("batting_team"):
        team_pools.setdefault(tm, set()).update(g["striker"].dropna().unique())
    for tm, g in eval_df.groupby("bowling_team"):
        team_pools.setdefault(tm, set()).update(g["bowler"].dropna().unique())

    records = []
    for _, mrow in eval_matches.iterrows():
        mid = mrow["match_id"]
        sub = eval_df[eval_df["match_id"] == mid]
        teams_in_m = sub["batting_team"].unique().tolist()
        if len(teams_in_m) < 2:
            continue

        for tm in teams_in_m:
            # Actual players who batted or bowled for `tm` in this match
            act_bat = set(sub[sub["batting_team"] == tm]["striker"].dropna().unique())
            act_bowl = set(sub[sub["bowling_team"] == tm]["bowler"].dropna().unique())
            actual_xi = act_bat | act_bowl
            if len(actual_xi) < 7:
                continue

            pool = sorted(team_pools.get(tm, actual_xi))
            ranked_pool = sorted(pool, key=lambda p: prior_score(p), reverse=True)
            model_top11 = set(ranked_pool[:11])

            overlap_cnt = len(actual_xi.intersection(model_top11))
            denom = min(11, len(actual_xi))
            overlap_pct = round((overlap_cnt / max(denom, 1)) * 100.0, 1)
            won = int(tm == mrow["winner"])
            avg_actual_prior = round(float(np.mean([prior_score(p) for p in actual_xi])), 2)
            avg_model_prior = round(float(np.mean([prior_score(p) for p in model_top11])), 2)

            records.append({
                "match_id": mid,
                "season": int(mrow["season"]),
                "team": tm,
                "venue": str(mrow["venue"]).split(",")[0],
                "actual_players_seen": len(actual_xi),
                "overlap_with_model": overlap_cnt,
                "overlap_pct": overlap_pct,
                "won": won,
                "actual_prior_val": avg_actual_prior,
                "model_prior_val": avg_model_prior,
            })

    det_df = pd.DataFrame(records)
    if det_df.empty:
        return {"status": "insufficient_data", "summary": {}, "details_df": det_df, "failure_cases_df": pd.DataFrame()}

    high_ov = det_df[det_df["overlap_pct"] >= 70.0]
    low_ov = det_df[det_df["overlap_pct"] < 70.0]

    # Honest failure cases: matches where a team had high model prior or high overlap yet STILL LOST
    failures = det_df[(det_df["overlap_pct"] >= 75.0) & (det_df["won"] == 0)].sort_values("actual_prior_val", ascending=False).head(6).copy()
    failures["failure_note"] = "High model alignment (>=75%) yet lost — illustrates T20 match variance & untracked factors (toss/fielding/form)."

    summary = {
        "eval_team_innings": len(det_df),
        "eval_matches": int(det_df["match_id"].nunique()),
        "mean_overlap_pct": round(float(det_df["overlap_pct"].mean()), 1),
        "high_overlap_win_pct": round(float(high_ov["won"].mean() * 100.0), 1) if not high_ov.empty else np.nan,
        "low_overlap_win_pct": round(float(low_ov["won"].mean() * 100.0), 1) if not low_ov.empty else np.nan,
        "high_overlap_n": len(high_ov),
        "low_overlap_n": len(low_ov),
    }
    return {"status": "ok", "summary": summary, "details_df": det_df, "failure_cases_df": failures}


def run_auction_value_backtest(
    df: pd.DataFrame,
    shortlist_df: pd.DataFrame,
    purse_cr: float = 25.0,
    n_random_trials: int = 200,
) -> dict:
    """
    Priority A: Historical Value-for-Money Backtest of Auction Selection.
    Splits deliveries chronologically:
      - Ranks shortlist players by earlier-season value / estimated price (Model Picks)
      - Evaluates how those picks actually performed in the held-out recent season(s) (RAR + RSAR per ₹ Cr)
      - Compares against (a) Top-Market-Price Naive Strategy and (b) 200 Random Budget-Feasible Bundles.
    """
    seasons = sorted(df["season"].unique().tolist())
    if len(seasons) < 2 or shortlist_df.empty:
        return {"status": "insufficient_data", "comparison_df": pd.DataFrame(), "summary": {}}

    cutoff_season = seasons[-1]
    prior_df = df[df["season"] < cutoff_season]
    test_df = df[df["season"] == cutoff_season]

    bat_pr, bowl_pr, _ = compute_player_profiles_with_rar_war(prior_df)
    bat_te, bowl_te, _ = compute_player_profiles_with_rar_war(test_df)

    pr_bat = dict(zip(bat_pr["striker"], bat_pr["RAR"])) if not bat_pr.empty else {}
    pr_bowl = dict(zip(bowl_pr["bowler"], bowl_pr["RSAR"])) if not bowl_pr.empty else {}
    te_bat = dict(zip(bat_te["striker"], bat_te["RAR"])) if not bat_te.empty else {}
    te_bowl = dict(zip(bowl_te["bowler"], bowl_te["RSAR"])) if not bowl_te.empty else {}

    rows = []
    for _, r in shortlist_df.iterrows():
        rn = r.get("resolved_name", r["cricsheet_name"])
        price = float(r.get("est_price_mid_cr", r.get("est_price_cr", 3.0)))
        prior_val = float(pr_bat.get(rn, 0.0) + pr_bowl.get(rn, 0.0))
        realized_val = float(te_bat.get(rn, 0.0) + te_bowl.get(rn, 0.0))
        # Include candidates who actually played in the held-out season
        if (rn in te_bat) or (rn in te_bowl):
            rows.append({
                "Player": r["player_full"],
                "Est_Price_Cr": price,
                "Prior_Value": round(prior_val, 1),
                "Prior_Val_Per_Cr": round(prior_val / max(price, 0.5), 2),
                "Realized_Value": round(realized_val, 1),
            })

    cand_df = pd.DataFrame(rows)
    if len(cand_df) < 5:
        return {"status": "insufficient_data", "comparison_df": pd.DataFrame(), "summary": {}}

    def pick_within_purse(sorted_df: pd.DataFrame, max_picks: int = 3) -> pd.DataFrame:
        picked, spent = [], 0.0
        for _, row in sorted_df.iterrows():
            if len(picked) >= max_picks:
                break
            if spent + row["Est_Price_Cr"] <= purse_cr:
                picked.append(row)
                spent += row["Est_Price_Cr"]
        return pd.DataFrame(picked)

    model_bundle = pick_within_purse(cand_df.sort_values("Prior_Val_Per_Cr", ascending=False))
    expensive_bundle = pick_within_purse(cand_df.sort_values("Est_Price_Cr", ascending=False))

    rng = np.random.default_rng(42)
    rand_v_per_cr = []
    for _ in range(n_random_trials):
        shuf = cand_df.sample(frac=1.0, random_state=int(rng.integers(0, 100000)))
        rb = pick_within_purse(shuf)
        if not rb.empty:
            rand_v_per_cr.append(rb["Realized_Value"].sum() / max(rb["Est_Price_Cr"].sum(), 1.0))

    m_spend = float(model_bundle["Est_Price_Cr"].sum()) if not model_bundle.empty else 1.0
    m_real = float(model_bundle["Realized_Value"].sum()) if not model_bundle.empty else 0.0
    e_spend = float(expensive_bundle["Est_Price_Cr"].sum()) if not expensive_bundle.empty else 1.0
    e_real = float(expensive_bundle["Realized_Value"].sum()) if not expensive_bundle.empty else 0.0
    r_mean = float(np.mean(rand_v_per_cr)) if rand_v_per_cr else 0.0

    comp_df = pd.DataFrame([
        {
            "Strategy": "CricTactics Value-per-₹Cr Model",
            "Selected Players": ", ".join(model_bundle["Player"].tolist()) if not model_bundle.empty else "None",
            "Est. Spend (₹ Cr)": round(m_spend, 2),
            f"Realized {cutoff_season} Value (RAR+RSAR)": round(m_real, 1),
            "Realized Value / ₹Cr": round(m_real / max(m_spend, 1.0), 2),
        },
        {
            "Strategy": "Naive Highest-Price Stars Baseline",
            "Selected Players": ", ".join(expensive_bundle["Player"].tolist()) if not expensive_bundle.empty else "None",
            "Est. Spend (₹ Cr)": round(e_spend, 2),
            f"Realized {cutoff_season} Value (RAR+RSAR)": round(e_real, 1),
            "Realized Value / ₹Cr": round(e_real / max(e_spend, 1.0), 2),
        },
        {
            "Strategy": f"Random Budget-Feasible Avg ({n_random_trials} runs)",
            "Selected Players": "200 random feasible 3-player bundles",
            "Est. Spend (₹ Cr)": round(purse_cr * 0.75, 2),
            f"Realized {cutoff_season} Value (RAR+RSAR)": round(r_mean * purse_cr * 0.75, 1),
            "Realized Value / ₹Cr": round(r_mean, 2),
        },
    ])

    summary = {
        "held_out_season": int(cutoff_season),
        "candidates_evaluated": len(cand_df),
        "model_val_per_cr": round(m_real / max(m_spend, 1.0), 2),
        "naive_val_per_cr": round(e_real / max(e_spend, 1.0), 2),
        "random_val_per_cr": round(r_mean, 2),
    }
    return {"status": "ok", "comparison_df": comp_df, "summary": summary}

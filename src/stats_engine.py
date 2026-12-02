import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.ml_engine import cluster_player_archetypes

TEAM_BRANDS = {
    "Mumbai Indians": {"primary": "#004BA0", "accent": "#D1AB3E", "short": "MI"},
    "Chennai Super Kings": {"primary": "#F9CD05", "accent": "#1D418C", "short": "CSK"},
    "Royal Challengers Bengaluru": {"primary": "#DA1818", "accent": "#D4AF37", "short": "RCB"},
    "Kolkata Knight Riders": {"primary": "#3A225D", "accent": "#B3A123", "short": "KKR"},
    "Sunrisers Hyderabad": {"primary": "#F26522", "accent": "#0F172A", "short": "SRH"},
    "Rajasthan Royals": {"primary": "#EA1A85", "accent": "#254AA5", "short": "RR"},
    "Delhi Capitals": {"primary": "#0078BC", "accent": "#EF1B23", "short": "DC"},
    "Punjab Kings": {"primary": "#DD1F2D", "accent": "#D7B56D", "short": "PBKS"},
    "Gujarat Titans": {"primary": "#1B2133", "accent": "#DBBE6E", "short": "GT"},
    "Lucknow Super Giants": {"primary": "#0057E2", "accent": "#F26522", "short": "LSG"},
}


def get_team_brand(team: str) -> dict:
    return TEAM_BRANDS.get(team, {"primary": "#06B6D4", "accent": "#F59E0B", "short": team[:3].upper()})


def bayesian_shrink_with_ci(
    observed: pd.Series,
    sample_size: pd.Series,
    prior_mean: float,
    k: float = 36.0,
    obs_std: float = 45.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Normal-Normal conjugate shrinkage returning:
    (posterior_mean, ci_low_95, ci_high_95, confidence_tier)
    """
    n = sample_size.astype(float)
    post_mean = (n * observed + k * prior_mean) / (n + k)
    post_se = obs_std / np.sqrt(n + k)
    ci_low = post_mean - 1.96 * post_se
    ci_high = post_mean + 1.96 * post_se
    conf = np.where(n >= 60, "High", np.where(n >= 20, "Moderate", "Low Sample"))
    return post_mean, ci_low, ci_high, pd.Series(conf, index=observed.index)


def compute_team_dominance_and_form(d: pd.DataFrame) -> pd.DataFrame:
    """Computes Franchise Net Rating, recent 5-match win rate, and Batting vs Bowling above par."""
    bat = (
        d.groupby("batting_team", as_index=False)
        .agg(runs=("runs_off_bat", "sum"), balls=("is_batter_ball", "sum"), exp_r=("exp_runs_delivery", "sum"), matches=("match_id", "nunique"))
    )
    bat["team_true_sr"] = ((bat["runs"] - bat["exp_r"]) / np.maximum(bat["balls"], 1)) * 100.0

    d_tmp = d.copy()
    d_tmp["exp_bowl_r"] = (d_tmp["expected_econ"] / 6.0) * d_tmp["is_legal_ball"]
    bowl = (
        d_tmp.groupby("bowling_team", as_index=False)
        .agg(bowl_runs=("bowler_runs", "sum"), balls=("is_legal_ball", "sum"), exp_br=("exp_bowl_r", "sum"))
    )
    bowl["team_true_econ"] = ((bowl["exp_br"] - bowl["bowl_runs"]) / np.maximum(bowl["balls"], 1)) * 6.0

    # Recent 5-match form per franchise
    m_res = (
        d.groupby(["match_id", "batting_team"], as_index=False)
        .agg(start_date=("start_date", "first"), winner=("winner", "first"))
        .sort_values(["start_date", "match_id"])
    )
    m_res["won"] = (m_res["batting_team"] == m_res["winner"]).astype(int)
    recent_5 = (
        m_res.groupby("batting_team")
        .tail(5)
        .groupby("batting_team", as_index=False)
        .agg(recent_5_win_pct=("won", lambda s: round(s.mean() * 100.0, 1)), recent_5_wins=("won", "sum"))
    )

    m = bat.merge(bowl, left_on="batting_team", right_on="bowling_team", how="inner")
    m = m.merge(recent_5, on="batting_team", how="left")
    m = m[m["matches"] >= 5].copy()
    m["net_rating"] = np.round(m["team_true_sr"] * 0.4 + m["team_true_econ"] * 10.0, 2)
    m = m.rename(columns={"batting_team": "team"})
    return m[["team", "matches", "team_true_sr", "team_true_econ", "net_rating", "recent_5_win_pct", "recent_5_wins"]].sort_values("net_rating", ascending=False)


def compute_batter_phase_stats(df: pd.DataFrame, bowling_filter: str = "All", style_filter: str = "All") -> pd.DataFrame:
    sub = df.copy()
    if bowling_filter != "All":
        sub = sub[sub["bowling_group"] == bowling_filter]
    if style_filter != "All":
        sub = sub[sub["bowling_style"] == style_filter]

    sub["exp_runs_ball"] = (sub["expected_sr"] / 100.0) * sub["is_batter_ball"]
    grp = sub.groupby(["striker", "phase"], as_index=False).agg(
        runs=("runs_off_bat", "sum"),
        balls=("is_batter_ball", "sum"),
        dots=("is_dot", "sum"),
        boundaries=("is_boundary", "sum"),
        dismissals=("is_team_wicket", "sum"),
        exp_runs=("exp_runs_ball", "sum"),
    )
    grp = grp[grp["balls"] >= 10].copy()
    if grp.empty:
        return grp
    grp["sr"] = (grp["runs"] / grp["balls"]) * 100.0
    grp["exp_sr"] = (grp["exp_runs"] / grp["balls"]) * 100.0
    grp["true_sr"] = grp["sr"] - grp["exp_sr"]
    grp["boundary_pct"] = (grp["boundaries"] / grp["balls"]) * 100.0
    grp["dot_pct"] = (grp["dots"] / grp["balls"]) * 100.0

    post, lo, hi, conf = bayesian_shrink_with_ci(grp["true_sr"], grp["balls"], prior_mean=0.0, k=36.0, obs_std=55.0)
    grp["adj_true_sr"] = np.round(post, 2)
    grp["ci_low"] = np.round(lo, 2)
    grp["ci_high"] = np.round(hi, 2)
    grp["confidence"] = conf
    return grp


def compute_bowler_phase_stats(df: pd.DataFrame, hand_filter: str = "All") -> pd.DataFrame:
    """Strictly uses `bowler_runs` (excludes byes, legbyes, penalty) and `is_bowler_wicket` (excludes run-outs)."""
    sub = df if hand_filter == "All" else df[df["striker_hand"] == hand_filter]
    sub = sub.copy()
    sub["exp_runs_ball"] = (sub["expected_econ"] / 6.0) * sub["is_legal_ball"]

    grp = sub.groupby(["bowler", "phase"], as_index=False).agg(
        bowler_runs=("bowler_runs", "sum"),
        balls=("is_legal_ball", "sum"),
        dots=("is_bowler_dot", "sum"),
        boundaries=("is_boundary", "sum"),
        wickets=("is_bowler_wicket", "sum"),
        exp_runs=("exp_runs_ball", "sum"),
    )
    grp = grp[grp["balls"] >= 12].copy()
    if grp.empty:
        return grp
    grp["econ"] = (grp["bowler_runs"] / grp["balls"]) * 6.0
    grp["exp_econ"] = (grp["exp_runs"] / grp["balls"]) * 6.0
    grp["true_econ"] = grp["exp_econ"] - grp["econ"]
    grp["dot_pct"] = (grp["dots"] / grp["balls"]) * 100.0
    grp["bowl_sr"] = np.where(grp["wickets"] > 0, grp["balls"] / grp["wickets"], grp["balls"])

    post, lo, hi, conf = bayesian_shrink_with_ci(grp["true_econ"], grp["balls"], prior_mean=0.0, k=36.0, obs_std=3.8)
    grp["adj_true_econ"] = np.round(post, 2)
    grp["ci_low"] = np.round(lo, 2)
    grp["ci_high"] = np.round(hi, 2)
    grp["confidence"] = conf
    return grp


def compute_player_profiles_with_rar_war(d: pd.DataFrame, active_names: set = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Computes role-aware player profiles including:
      - Documented Runs Above Replacement (RAR) vs 25th-percentile IPL replacement baseline
      - Documented Wickets/Runs Saved Above Replacement (WAR proxy) vs 25th-percentile baseline
      - Pressure Performance Index (Death overs or 2nd innings RRR >= 10)
      - Peer percentiles, sample-size confidence, and K-Means silhouette validation
    """
    # Pressure delivery definition (transparent & documented)
    pressure_mask = (d["phase"] == "Death") | ((d["innings"] == 2) & (d.get("req_rr", 0) >= 10.0))

    # --- BATTERS ---
    bat_all = d.groupby("striker", as_index=False).agg(
        matches=("match_id", "nunique"),
        runs=("runs_off_bat", "sum"),
        balls=("is_batter_ball", "sum"),
        dots=("is_dot", "sum"),
        boundaries=("is_boundary", "sum"),
        dismissals=("is_team_wicket", "sum"),
        total_wpa=("wpa_bat", "sum"),
        total_rae=("rae_bat", "sum"),
    )
    bat_qual = bat_all[bat_all["balls"] >= 40].copy()
    # Replacement baseline: 25th percentile of RAE per 100 balls across ALL qualified batters in window
    bat_qual["rae_per_100"] = (bat_qual["total_rae"] / bat_qual["balls"]) * 100.0
    bat_rep_rae_per_100 = float(bat_qual["rae_per_100"].quantile(0.25)) if not bat_qual.empty else -8.0

    bat = bat_qual[bat_qual["striker"].isin(active_names)].copy() if active_names is not None else bat_qual.copy()
    if not bat.empty:
        bat["sr"] = (bat["runs"] / bat["balls"]) * 100.0
        bat["avg"] = np.where(bat["dismissals"] > 0, bat["runs"] / bat["dismissals"], bat["runs"])
        bat["wpa_per_match"] = (bat["total_wpa"] / bat["matches"]) * 100.0
        bat["boundary_pct"] = (bat["boundaries"] / bat["balls"]) * 100.0
        bat["dot_pct"] = (bat["dots"] / bat["balls"]) * 100.0
        # Runs Above Replacement (RAR) = balls * (player_rae_rate - replacement_rae_rate) / 100
        bat["RAR"] = np.round((bat["rae_per_100"] - bat_rep_rae_per_100) * (bat["balls"] / 100.0), 1)
        bat["RAR_per_match"] = np.round(bat["RAR"] / bat["matches"], 2)

        # Pressure SR
        p_bat = d[pressure_mask].groupby("striker", as_index=False).agg(p_runs=("runs_off_bat", "sum"), p_balls=("is_batter_ball", "sum"))
        p_bat["pressure_sr"] = np.where(p_bat["p_balls"] >= 15, (p_bat["p_runs"] / p_bat["p_balls"]) * 100.0, np.nan)
        bat = bat.merge(p_bat[["striker", "p_balls", "pressure_sr"]], on="striker", how="left")

        pp_b = d[d["phase"] == "Powerplay"].groupby("striker")["is_batter_ball"].sum()
        dth_b = d[d["phase"] == "Death"].groupby("striker")["is_batter_ball"].sum()
        bat["pp_share"] = bat["striker"].map(pp_b).fillna(0) / bat["balls"]
        bat["death_share"] = bat["striker"].map(dth_b).fillna(0) / bat["balls"]

        bat, bat_sil = cluster_player_archetypes(bat, ["sr", "dot_pct", "boundary_pct", "pp_share", "death_share"], is_batting=True)
        bat["pct_sr"] = (bat["sr"].rank(pct=True) * 99).round(0).astype(int)
        bat["pct_rae"] = (bat["rae_per_100"].rank(pct=True) * 99).round(0).astype(int)
        bat["pct_bnd"] = (bat["boundary_pct"].rank(pct=True) * 99).round(0).astype(int)
        bat["pct_rot"] = ((100 - bat["dot_pct"]).rank(pct=True) * 99).round(0).astype(int)
        bat["pct_wpa"] = (bat["wpa_per_match"].rank(pct=True) * 99).round(0).astype(int)
        bat["confidence"] = np.where(bat["balls"] >= 200, "High", np.where(bat["balls"] >= 80, "Moderate", "Low Sample"))
    else:
        bat_sil = 0.0

    # --- BOWLERS (Using strict bowler_runs & is_bowler_wicket!) ---
    bowl_all = d.groupby("bowler", as_index=False).agg(
        matches=("match_id", "nunique"),
        bowler_runs=("bowler_runs", "sum"),
        balls=("is_legal_ball", "sum"),
        dots=("is_bowler_dot", "sum"),
        wickets=("is_bowler_wicket", "sum"),
        total_wpa=("wpa_bowl", "sum"),
        total_rae=("rae_bowl", "sum"),
    )
    bowl_qual = bowl_all[bowl_all["balls"] >= 40].copy()
    bowl_qual["wkt_per_24"] = (bowl_qual["wickets"] / bowl_qual["balls"]) * 24.0
    bowl_qual["runs_saved_per_over"] = (bowl_qual["total_rae"] / bowl_qual["balls"]) * 6.0
    rep_wkt_per_24 = float(bowl_qual["wkt_per_24"].quantile(0.25)) if not bowl_qual.empty else 0.75
    rep_saved_rpo = float(bowl_qual["runs_saved_per_over"].quantile(0.25)) if not bowl_qual.empty else -0.60

    bowl = bowl_qual[bowl_qual["bowler"].isin(active_names)].copy() if active_names is not None else bowl_qual.copy()
    if not bowl.empty:
        bowl["econ"] = (bowl["bowler_runs"] / bowl["balls"]) * 6.0
        bowl["wpa_per_match"] = (bowl["total_wpa"] / bowl["matches"]) * 100.0
        bowl["dot_pct"] = (bowl["dots"] / bowl["balls"]) * 100.0
        bowl["bowl_sr"] = np.where(bowl["wickets"] > 0, bowl["balls"] / bowl["wickets"], bowl["balls"])
        # Wickets Above Replacement (WAR_wkts) & Runs Saved Above Replacement (RSAR)
        bowl["WAR_wkts"] = np.round((bowl["wkt_per_24"] - rep_wkt_per_24) * (bowl["balls"] / 24.0), 1)
        bowl["RSAR"] = np.round((bowl["runs_saved_per_over"] - rep_saved_rpo) * (bowl["balls"] / 6.0), 1)

        p_bowl = d[pressure_mask].groupby("bowler", as_index=False).agg(p_runs=("bowler_runs", "sum"), p_balls=("is_legal_ball", "sum"))
        p_bowl["pressure_econ"] = np.where(p_bowl["p_balls"] >= 18, (p_bowl["p_runs"] / p_bowl["p_balls"]) * 6.0, np.nan)
        bowl = bowl.merge(p_bowl[["bowler", "p_balls", "pressure_econ"]], on="bowler", how="left")

        pp_w = d[d["phase"] == "Powerplay"].groupby("bowler")["is_legal_ball"].sum()
        dth_w = d[d["phase"] == "Death"].groupby("bowler")["is_legal_ball"].sum()
        bowl["pp_share"] = bowl["bowler"].map(pp_w).fillna(0) / bowl["balls"]
        bowl["death_share"] = bowl["bowler"].map(dth_w).fillna(0) / bowl["balls"]

        bowl, bowl_sil = cluster_player_archetypes(bowl, ["econ", "dot_pct", "bowl_sr", "pp_share", "death_share"], is_batting=False)
        bowl["pct_econ"] = ((-bowl["econ"]).rank(pct=True) * 99).round(0).astype(int)
        bowl["pct_saved"] = (bowl["runs_saved_per_over"].rank(pct=True) * 99).round(0).astype(int)
        bowl["pct_dot"] = (bowl["dot_pct"].rank(pct=True) * 99).round(0).astype(int)
        bowl["pct_sr"] = ((-bowl["bowl_sr"]).rank(pct=True) * 99).round(0).astype(int)
        bowl["pct_wpa"] = (bowl["wpa_per_match"].rank(pct=True) * 99).round(0).astype(int)
        bowl["confidence"] = np.where(bowl["balls"] >= 200, "High", np.where(bowl["balls"] >= 80, "Moderate", "Low Sample"))
    else:
        bowl_sil = 0.0

    baselines = {
        "bat_rep_rae_per_100": round(bat_rep_rae_per_100, 2),
        "bowl_rep_wkt_per_24": round(rep_wkt_per_24, 2),
        "bowl_rep_saved_rpo": round(rep_saved_rpo, 2),
        "bat_kmeans_silhouette": bat_sil,
        "bowl_kmeans_silhouette": bowl_sil,
        "peer_group_def": "Active IPL 2027 Players (>=40 balls in window)" if active_names is not None else "All IPL Players (>=40 balls in window)",
    }
    return bat, bowl, baselines


def compute_player_form_tracker(d: pd.DataFrame, player: str, discipline: str = "Batting") -> dict:
    """
    Module 09: Rolling Last 5, 10, 20 innings/appearances form vs. career baseline,
    documented consistency score, and transparent trend classification:
    {'Improving', 'Stable', 'Declining', 'Insufficient Data'}.
    """
    if discipline == "Batting":
        sub = d[d["striker"] == player].copy()
        if sub.empty:
            return {"status": "Insufficient Data", "summary_df": pd.DataFrame(), "inns_df": pd.DataFrame(), "consistency": None}
        inns = (
            sub.groupby("match_id", as_index=False)
            .agg(
                start_date=("start_date", "first"),
                season=("season", "first"),
                venue=("venue", "first"),
                opp=("bowling_team", "first"),
                runs=("runs_off_bat", "sum"),
                balls=("is_batter_ball", "sum"),
                out=("is_team_wicket", "sum"),
                rae=("rae_bat", "sum"),
            )
            .sort_values(["start_date", "match_id"])
            .reset_index(drop=True)
        )
        inns["sr"] = np.where(inns["balls"] > 0, (inns["runs"] / inns["balls"]) * 100.0, 0.0)
        inns["rolling_5_sr"] = inns["runs"].rolling(5, min_periods=1).sum() / np.maximum(inns["balls"].rolling(5, min_periods=1).sum(), 1) * 100.0
        inns["inn_num"] = np.arange(1, len(inns) + 1)

        def window_row(lbl, frame):
            if frame.empty:
                return None
            tot_r, tot_b, tot_out = frame["runs"].sum(), frame["balls"].sum(), frame["out"].sum()
            return {
                "Window": lbl,
                "Innings": len(frame),
                "Runs": int(tot_r),
                "Avg": round(tot_r / max(tot_out, 1), 1),
                "SR": round((tot_r / max(tot_b, 1)) * 100.0, 1),
                "RAE / 100b": round((frame["rae"].sum() / max(tot_b, 1)) * 100.0, 1),
            }

        rows = [
            window_row("Last 5 Innings", inns.tail(5)),
            window_row("Last 10 Innings", inns.tail(10)),
            window_row("Last 20 Innings", inns.tail(20)),
            window_row("Full Window Baseline", inns),
        ]
        sum_df = pd.DataFrame([r for r in rows if r is not None])

        # Consistency: % of innings with either >= 25 runs OR positive RAE
        consistency = round(float(((inns["runs"] >= 25) | (inns["rae"] > 0)).mean() * 100.0), 1)
        if len(inns) < 8 or inns.tail(10)["balls"].sum() < 40:
            status = "Insufficient Data"
        else:
            delta_rae = sum_df.loc[sum_df["Window"] == "Last 10 Innings", "RAE / 100b"].values[0] - sum_df.loc[sum_df["Window"] == "Full Window Baseline", "RAE / 100b"].values[0]
            status = "Improving" if delta_rae >= 8.0 else ("Declining" if delta_rae <= -8.0 else "Stable")

        return {"status": status, "summary_df": sum_df, "inns_df": inns, "consistency": consistency}

    else:
        sub = d[d["bowler"] == player].copy()
        if sub.empty:
            return {"status": "Insufficient Data", "summary_df": pd.DataFrame(), "inns_df": pd.DataFrame(), "consistency": None}
        apps = (
            sub.groupby("match_id", as_index=False)
            .agg(
                start_date=("start_date", "first"),
                season=("season", "first"),
                venue=("venue", "first"),
                opp=("batting_team", "first"),
                bowler_runs=("bowler_runs", "sum"),
                balls=("is_legal_ball", "sum"),
                wickets=("is_bowler_wicket", "sum"),
                rae=("rae_bowl", "sum"),
            )
            .sort_values(["start_date", "match_id"])
            .reset_index(drop=True)
        )
        apps["econ"] = np.where(apps["balls"] > 0, (apps["bowler_runs"] / apps["balls"]) * 6.0, 0.0)
        apps["rolling_5_econ"] = apps["bowler_runs"].rolling(5, min_periods=1).sum() / np.maximum(apps["balls"].rolling(5, min_periods=1).sum(), 1) * 6.0
        apps["inn_num"] = np.arange(1, len(apps) + 1)

        def b_window_row(lbl, frame):
            if frame.empty:
                return None
            tr, tb, tw = frame["bowler_runs"].sum(), frame["balls"].sum(), frame["wickets"].sum()
            return {
                "Window": lbl,
                "Matches": len(frame),
                "Wickets": int(tw),
                "Wkts / Match": round(tw / max(len(frame), 1), 2),
                "Econ": round((tr / max(tb, 1)) * 6.0, 2),
                "Runs Saved / Ov": round((frame["rae"].sum() / max(tb, 1)) * 6.0, 2),
            }

        rows = [
            b_window_row("Last 5 Matches", apps.tail(5)),
            b_window_row("Last 10 Matches", apps.tail(10)),
            b_window_row("Last 20 Matches", apps.tail(20)),
            b_window_row("Full Window Baseline", apps),
        ]
        sum_df = pd.DataFrame([r for r in rows if r is not None])
        consistency = round(float(((apps["wickets"] >= 1) | (apps["rae"] > 0)).mean() * 100.0), 1)
        if len(apps) < 8 or apps.tail(10)["balls"].sum() < 60:
            status = "Insufficient Data"
        else:
            delta_rs = sum_df.loc[sum_df["Window"] == "Last 10 Matches", "Runs Saved / Ov"].values[0] - sum_df.loc[sum_df["Window"] == "Full Window Baseline", "Runs Saved / Ov"].values[0]
            status = "Improving" if delta_rs >= 0.6 else ("Declining" if delta_rs <= -0.6 else "Stable")

        return {"status": status, "summary_df": sum_df, "inns_df": apps, "consistency": consistency}


def compute_batter_acceleration_curve(d: pd.DataFrame, batters: list) -> pd.DataFrame:
    sub = d[d["striker"].isin(batters)].sort_values(["match_id", "innings", "over", "ball"]).copy()
    if sub.empty:
        return pd.DataFrame()
    sub["batter_ball_num"] = sub.groupby(["match_id", "innings", "striker"])["is_batter_ball"].cumsum()
    sub = sub[sub["is_batter_ball"] == 1].copy()
    sub["ball_bucket"] = pd.cut(sub["batter_ball_num"], bins=[0, 10, 20, 35, 200], labels=["Balls 1–10", "Balls 11–20", "Balls 21–35", "Balls 36+"])
    acc = sub.groupby(["striker", "ball_bucket"], observed=False, as_index=False).agg(runs=("runs_off_bat", "sum"), balls=("is_batter_ball", "sum"), wickets=("is_team_wicket", "sum"))
    acc["sr"] = np.where(acc["balls"] >= 5, (acc["runs"] / acc["balls"]) * 100.0, np.nan)
    return acc


def compute_matchup_matrix_bayesian(df: pd.DataFrame, batters: list, bowlers: list, phase_filter: str = "All") -> pd.DataFrame:
    """Module 03: Phase-aware H2H matchup matrix with 95% Bayesian uncertainty intervals & sample badges."""
    sub = df[(df["striker"].isin(batters)) & (df["bowler"].isin(bowlers))].copy()
    if phase_filter != "All":
        sub = sub[sub["phase"] == phase_filter]
    if sub.empty:
        return pd.DataFrame()

    h2h = sub.groupby(["striker", "bowler"], as_index=False).agg(
        runs=("runs_off_bat", "sum"),
        balls=("is_batter_ball", "sum"),
        dismissals=("is_bowler_wicket", "sum"),
        dots=("is_dot", "sum"),
        boundaries=("is_boundary", "sum"),
    )
    h2h["raw_sr"] = np.where(h2h["balls"] > 0, (h2h["runs"] / h2h["balls"]) * 100.0, 132.0)
    post, lo, hi, conf = bayesian_shrink_with_ci(h2h["raw_sr"], h2h["balls"], prior_mean=132.0, k=24.0, obs_std=60.0)
    h2h["adj_sr"] = np.round(post, 1)
    h2h["ci_low"] = np.round(lo, 1)
    h2h["ci_high"] = np.round(hi, 1)
    h2h["confidence"] = conf
    h2h["label"] = h2h.apply(lambda r: f"{int(r['runs'])}({int(r['balls'])}) | {int(r['dismissals'])}W", axis=1)
    h2h["stat_note"] = h2h.apply(
        lambda r: (
            "Low sample — shrunk strongly toward 132 par; treat cautiously"
            if r["balls"] < 15
            else ("Bowler statistical edge (CI below par)" if r["ci_high"] < 132 else ("Batter dominance (CI above par)" if r["ci_low"] > 132 else "Balanced / overlapping 95% CI"))
        ),
        axis=1,
    )
    return h2h


def build_opposition_intelligence(df: pd.DataFrame, squads_2027: pd.DataFrame, our_team: str, opp_team: str) -> dict:
    """
    Module 08 (NEW): Comprehensive Opposition Match Preparation Report.
    Analyses opposition batters & bowlers by phase, ranks threats via context-adjusted RAR/True SR,
    identifies pace/spin/bowling-style vulnerabilities, and recommends matchups with sample-size warnings.
    """
    opp_squad = squads_2027[squads_2027["team"] == opp_team].copy()
    our_squad = squads_2027[squads_2027["team"] == our_team].copy()

    opp_names = opp_squad["resolved_name"].tolist()
    our_bowlers = our_squad[our_squad["role"].isin(["Bowler", "All-Rounder"]) & (our_squad["bowling_group"] != "None")]["resolved_name"].tolist()

    bat_prof, bowl_prof, _ = compute_player_profiles_with_rar_war(df)
    opp_bat_threats = opp_squad.merge(bat_prof, left_on="resolved_name", right_on="striker", how="inner")
    if not opp_bat_threats.empty:
        opp_bat_threats = opp_bat_threats.sort_values("RAR", ascending=False)[
            ["player_full", "role", "batting_hand", "runs", "sr", "rae_per_100", "RAR", "Archetype", "confidence"]
        ].head(8)

    opp_bowl_threats = opp_squad.merge(bowl_prof, left_on="resolved_name", right_on="bowler", how="inner")
    if not opp_bowl_threats.empty:
        opp_bowl_threats = opp_bowl_threats.sort_values("RSAR", ascending=False)[
            ["player_full", "bowling_group", "bowling_style", "wickets", "econ", "runs_saved_per_over", "RSAR", "Archetype", "confidence"]
        ].head(7)

    # Opposition Batter Vulnerability by Bowling Style (Left-arm pace, Legbreak, Offbreak, etc.)
    opp_df = df[df["striker"].isin(opp_names)].copy()
    style_vuln = (
        opp_df.groupby(["striker", "bowling_style"], as_index=False)
        .agg(runs=("runs_off_bat", "sum"), balls=("is_batter_ball", "sum"), dismissals=("is_bowler_wicket", "sum"))
    )
    style_vuln = style_vuln[style_vuln["balls"] >= 15].copy()
    if not style_vuln.empty:
        style_vuln["sr"] = np.round((style_vuln["runs"] / style_vuln["balls"]) * 100.0, 1)
        style_vuln["bpd"] = np.where(style_vuln["dismissals"] > 0, np.round(style_vuln["balls"] / style_vuln["dismissals"], 1), style_vuln["balls"])
        post, lo, hi, conf = bayesian_shrink_with_ci(style_vuln["sr"], style_vuln["balls"], prior_mean=132.0, k=24.0, obs_std=55.0)
        style_vuln["adj_sr"] = np.round(post, 1)
        style_vuln["confidence"] = conf
        style_vuln = style_vuln.sort_values("adj_sr").head(12)

    # Phase Strength Profile of Opposition Batting & Bowling
    opp_bat_phase = compute_batter_phase_stats(opp_df)
    if not opp_bat_phase.empty:
        opp_phase_summary = opp_bat_phase.groupby("phase", as_index=False).agg(
            avg_true_sr=("adj_true_sr", "mean"), total_balls=("balls", "sum")
        )
    else:
        opp_phase_summary = pd.DataFrame()

    # Recommended Matchups (Our Bowlers vs Opposition Batters)
    h2h = compute_matchup_matrix_bayesian(df, opp_names, our_bowlers)
    rec_matchups = h2h.sort_values(["adj_sr", "dismissals"], ascending=[True, False]).head(10) if not h2h.empty else pd.DataFrame()

    return {
        "bat_threats": opp_bat_threats,
        "bowl_threats": opp_bowl_threats,
        "style_vulnerabilities": style_vuln,
        "phase_summary": opp_phase_summary,
        "recommended_matchups": rec_matchups,
    }


def compute_venue_intelligence(df: pd.DataFrame, venue: str, squads_2027: pd.DataFrame = None) -> dict:
    """
    Module 04 (UPGRADED):
    - Season-over-season venue trends
    - Explicit match counts & uncertainty intervals on chase win rate
    - Validated logistic chase-win probability curve by 1st-innings target
    - Separates observational 2nd-innings spin shift from unproven dew causation
    - Venue-specific player suitability rankings
    """
    vdf = df[df["venue"] == venue].copy()
    matches = vdf[["match_id", "season", "innings", "batting_team", "toss_winner", "toss_decision", "winner"]].drop_duplicates()
    inn1 = matches[matches["innings"] == 1].copy()
    total_matches = len(inn1)
    bat_first_wins = int((inn1["batting_team"] == inn1["winner"]).sum())
    chase_wins = total_matches - bat_first_wins

    chase_p = chase_wins / max(total_matches, 1)
    # Wilson / Wald 95% confidence margin for chase win rate
    se = np.sqrt(max(chase_p * (1 - chase_p), 1e-4) / max(total_matches, 1))
    chase_ci_low = round(max(0.0, (chase_p - 1.96 * se) * 100.0), 1)
    chase_ci_high = round(min(100.0, (chase_p + 1.96 * se) * 100.0), 1)

    inn_scores = vdf.groupby(["match_id", "season", "innings"], as_index=False)["total_runs"].sum()
    avg_1st = float(inn_scores[inn_scores["innings"] == 1]["total_runs"].mean()) if not inn_scores.empty else 170.0
    avg_2nd = float(inn_scores[inn_scores["innings"] == 2]["total_runs"].mean()) if not inn_scores.empty else 160.0

    # Season-by-season venue scoring trend
    season_trend = (
        inn_scores[inn_scores["innings"] == 1]
        .groupby("season", as_index=False)
        .agg(avg_1st_score=("total_runs", "mean"), matches=("match_id", "nunique"))
    )

    # Toss / Target Chase Probability Model (Logistic Regression on 1st-innings score)
    m_target = inn1[["match_id", "batting_team", "winner"]].merge(
        inn_scores[inn_scores["innings"] == 1][["match_id", "total_runs"]], on="match_id", how="inner"
    )
    m_target["chaser_won"] = (m_target["batting_team"] != m_target["winner"]).astype(int)
    target_curve_df = pd.DataFrame()
    if len(m_target) >= 12 and m_target["chaser_won"].nunique() == 2:
        lr = LogisticRegression()
        lr.fit(m_target[["total_runs"]], m_target["chaser_won"])
        grid = np.arange(130, 235, 5)
        probs = lr.predict_proba(pd.DataFrame({"total_runs": grid}))[:, 1] * 100.0
        target_curve_df = pd.DataFrame({"1st Innings Score": grid, "Chase Win Prob (%)": np.round(probs, 1)})

    # Pace vs Spin using proper bowler_runs
    ps = vdf.groupby(["phase", "bowling_group"], as_index=False).agg(
        bowler_runs=("bowler_runs", "sum"), balls=("is_legal_ball", "sum"), wickets=("is_bowler_wicket", "sum"), dots=("is_bowler_dot", "sum")
    )
    ps["econ"] = np.where(ps["balls"] > 0, (ps["bowler_runs"] / ps["balls"]) * 6.0, 0.0)
    ps["bowl_sr"] = np.where(ps["wickets"] > 0, ps["balls"] / ps["wickets"], 36.0)

    over_prof = vdf.groupby("over", as_index=False).agg(runs=("total_runs", "sum"), balls=("is_legal_ball", "sum"), wickets=("is_team_wicket", "sum"))
    over_prof["over_num"] = over_prof["over"] + 1
    over_prof["rpo"] = np.where(over_prof["balls"] > 0, (over_prof["runs"] / over_prof["balls"]) * 6.0, 0.0)
    over_prof["wkt_per_over"] = np.where(over_prof["balls"] > 0, (over_prof["wickets"] / over_prof["balls"]) * 6.0, 0.0)

    # Observational 2nd-Innings vs 1st-Innings Spin Economy Shift (NOT claimed as causal proof of dew without humidity data)
    spin_inn = vdf[vdf["bowling_group"] == "Spin"].groupby("innings", as_index=False).agg(bowler_runs=("bowler_runs", "sum"), balls=("is_legal_ball", "sum"))
    spin_inn["econ"] = np.where(spin_inn["balls"] > 0, (spin_inn["bowler_runs"] / spin_inn["balls"]) * 6.0, 7.8)
    e1 = spin_inn.loc[spin_inn["innings"] == 1, "econ"].values[0] if 1 in spin_inn["innings"].values else 7.8
    e2 = spin_inn.loc[spin_inn["innings"] == 2, "econ"].values[0] if 2 in spin_inn["innings"].values else 8.0

    # Venue-specific top player suitability (filtered to active 2027 if provided)
    v_bat_suit = vdf.groupby("striker", as_index=False).agg(runs=("runs_off_bat", "sum"), balls=("is_batter_ball", "sum"), rae=("rae_bat", "sum"))
    v_bat_suit = v_bat_suit[v_bat_suit["balls"] >= 30].copy()
    v_bat_suit["sr"] = np.round((v_bat_suit["runs"] / v_bat_suit["balls"]) * 100.0, 1)
    v_bat_suit["rae_100"] = np.round((v_bat_suit["rae"] / v_bat_suit["balls"]) * 100.0, 1)
    if squads_2027 is not None and not squads_2027.empty:
        v_bat_suit = v_bat_suit[v_bat_suit["striker"].isin(set(squads_2027["resolved_name"]))]
    v_bat_suit = v_bat_suit.sort_values("rae", ascending=False).head(8)

    return {
        "total_matches": total_matches,
        "bat_first_win_pct": round((bat_first_wins / max(total_matches, 1)) * 100.0, 1),
        "chase_win_pct": round(chase_p * 100.0, 1),
        "chase_ci_95": (chase_ci_low, chase_ci_high),
        "avg_1st_score": round(avg_1st, 1),
        "avg_2nd_score": round(avg_2nd, 1),
        "inn2_spin_shift": round(float(e2 - e1), 2),
        "phase_split": ps,
        "over_profile": over_prof,
        "season_trend": season_trend,
        "target_curve_df": target_curve_df,
        "venue_suitability_batters": v_bat_suit,
    }


def compute_match_partnerships(mdf: pd.DataFrame) -> pd.DataFrame:
    """Module 15: Partnership Intelligence — computes runs, balls, run rate, and wicket phase for every partnership."""
    rows = []
    for inn, g in mdf.groupby("innings"):
        g = g.sort_values(["over", "ball"]).copy()
        g["wicket_stand"] = g["is_team_wicket"].shift(1, fill_value=0).cumsum() + 1
        for stand_num, sg in g.groupby("wicket_stand"):
            batters = sorted(set(sg["striker"].dropna().unique()) | set(sg.get("non_striker", pd.Series(dtype=str)).dropna().unique()))
            pair_lbl = " & ".join(batters[:2]) if len(batters) >= 2 else (batters[0] if batters else "Unknown")
            runs = int(sg["total_runs"].sum())
            balls = int(sg["is_legal_ball"].sum())
            rr = round((runs / max(balls, 1)) * 6.0, 2)
            rows.append({
                "Innings": int(inn),
                "Team": sg["batting_team"].iloc[0],
                "Wicket #": int(stand_num),
                "Partnership": pair_lbl,
                "Runs": runs,
                "Balls": balls,
                "Run Rate": rr,
            })
    return pd.DataFrame(rows)


def compute_post_match_review(df_all: pd.DataFrame, match_id) -> dict:
    """
    Module 12 (NEW): Complete Post-Match Performance Review.
    Compares Expected vs. Actual batting & bowling, reviews phase execution, partnerships,
    WPA leaders, turning points, and generates evidence-backed improvement takeaways.
    """
    mdf = df_all[df_all["match_id"] == match_id].sort_values(["innings", "over", "ball"]).copy()
    if mdf.empty:
        return {}

    t1 = mdf[mdf["innings"] == 1]["batting_team"].iloc[0] if (mdf["innings"] == 1).any() else mdf["batting_team"].iloc[0]
    t2 = mdf[mdf["innings"] == 2]["batting_team"].iloc[0] if (mdf["innings"] == 2).any() else mdf["bowling_team"].iloc[0]
    winner = mdf["winner"].iloc[0] if "winner" in mdf.columns else "Unknown"
    venue = mdf["venue"].iloc[0]

    # Phase execution: Actual Runs vs Expected Runs per team & phase
    phase_exec = mdf.groupby(["innings", "batting_team", "phase"], as_index=False).agg(
        actual_runs=("total_runs", "sum"),
        exp_runs=("exp_runs_delivery", "sum"),
        wickets_lost=("is_team_wicket", "sum"),
        balls=("is_legal_ball", "sum"),
        wpa_swing=("wpa_bat", "sum"),
    )
    phase_exec["exp_runs"] = np.round(phase_exec["exp_runs"], 1)
    phase_exec["runs_vs_exp"] = np.round(phase_exec["actual_runs"] - phase_exec["exp_runs"], 1)
    phase_exec["wpa_swing_pct"] = np.round(phase_exec["wpa_swing"] * 100.0, 1)

    # Batter Expected vs Actual
    bat_rev = mdf.groupby(["batting_team", "striker"], as_index=False).agg(
        runs=("runs_off_bat", "sum"),
        balls=("is_batter_ball", "sum"),
        exp_runs=("exp_runs_delivery", "sum"),
        wpa=("wpa_bat", "sum"),
    )
    bat_rev["sr"] = np.round(np.where(bat_rev["balls"] > 0, (bat_rev["runs"] / bat_rev["balls"]) * 100.0, 0.0), 1)
    bat_rev["runs_above_exp"] = np.round(bat_rev["runs"] - bat_rev["exp_runs"], 1)
    bat_rev["wpa_pct"] = np.round(bat_rev["wpa"] * 100.0, 1)
    bat_rev = bat_rev.sort_values("wpa_pct", ascending=False)

    # Bowler Expected vs Actual (using bowler_runs!)
    mdf["exp_bowl_r"] = (mdf["expected_econ"] / 6.0) * mdf["is_legal_ball"]
    bowl_rev = mdf.groupby(["bowling_team", "bowler"], as_index=False).agg(
        bowler_runs=("bowler_runs", "sum"),
        balls=("is_legal_ball", "sum"),
        wickets=("is_bowler_wicket", "sum"),
        exp_runs=("exp_bowl_r", "sum"),
        wpa=("wpa_bowl", "sum"),
    )
    bowl_rev["econ"] = np.round(np.where(bowl_rev["balls"] > 0, (bowl_rev["bowler_runs"] / bowl_rev["balls"]) * 6.0, 0.0), 2)
    bowl_rev["runs_saved"] = np.round(bowl_rev["exp_runs"] - bowl_rev["bowler_runs"], 1)
    bowl_rev["wpa_pct"] = np.round(bowl_rev["wpa"] * 100.0, 1)
    bowl_rev = bowl_rev.sort_values("wpa_pct", ascending=False)

    partnerships = compute_match_partnerships(mdf)

    # Top Turning Points
    mdf["abs_swing"] = mdf["wpa_bat"].abs() * 100.0
    turning_points = mdf.sort_values("abs_swing", ascending=False).head(5)[
        ["innings", "over", "ball", "striker", "bowler", "runs_off_bat", "wicket_type", "wpa_bat"]
    ].copy()

    # Evidence-backed takeaways (derived strictly from phase_exec & bat/bowl residuals)
    takeaways = []
    worst_phase = phase_exec.sort_values("runs_vs_exp").iloc[0]
    best_phase = phase_exec.sort_values("runs_vs_exp", ascending=False).iloc[0]
    takeaways.append(
        f"**Biggest Execution Deficit:** {worst_phase['batting_team']} scored {int(worst_phase['actual_runs'])} vs {worst_phase['exp_runs']:.1f} expected "
        f"({worst_phase['runs_vs_exp']:+.1f} runs, {int(worst_phase['wickets_lost'])} wkts) in the {worst_phase['phase']}."
    )
    takeaways.append(
        f"**Decisive Phase Surge:** {best_phase['batting_team']} outperformed venue-phase par by {best_phase['runs_vs_exp']:+.1f} runs "
        f"({int(best_phase['actual_runs'])} runs in {best_phase['phase']}, {best_phase['wpa_swing_pct']:+.1f}% WP swing)."
    )
    if not bat_rev.empty:
        mvp_b = bat_rev.iloc[0]
        takeaways.append(f"**Top Batting Impact:** {mvp_b['striker']} ({mvp_b['batting_team']}) — {int(mvp_b['runs'])}({int(mvp_b['balls'])}), {mvp_b['runs_above_exp']:+.1f} RAE, {mvp_b['wpa_pct']:+.1f}% WPA.")
    if not bowl_rev.empty:
        mvp_w = bowl_rev.iloc[0]
        takeaways.append(f"**Top Bowling Impact:** {mvp_w['bowler']} ({mvp_w['bowling_team']}) — {int(mvp_w['wickets'])}/{int(mvp_w['bowler_runs'])} ({mvp_w['econ']} econ), {mvp_w['runs_saved']:+.1f} runs saved, {mvp_w['wpa_pct']:+.1f}% WPA.")

    return {
        "match_id": match_id,
        "team1": t1,
        "team2": t2,
        "winner": winner,
        "venue": venue,
        "deliveries": mdf,
        "phase_exec": phase_exec,
        "bat_review": bat_rev,
        "bowl_review": bowl_rev,
        "partnerships": partnerships,
        "turning_points": turning_points,
        "takeaways": takeaways,
    }


def recommend_death_over_bowler(
    df: pd.DataFrame,
    xi_df: pd.DataFrame,
    target_batter: str,
    target_over_num: int = 18,
    remaining_overs_map: dict | None = None,
) -> dict:
    """
    Priority B Hero Feature: Directly answers 'Who should bowl the 18th over against this batter?'
    Combines:
      1. Bowler's Death-phase Bayesian True Economy (runs saved/over vs venue par) + 95% CI
      2. Direct H2H Bayesian Matchup vs `target_batter` (with explicit low-sample warning)
      3. Bowler's style effectiveness vs `target_batter`'s handedness (LHB vs RHB)
      4. Available overs remaining for each bowler (respecting 4-over cap)
    """
    if xi_df.empty:
        return {"headline": "Select a valid squad first.", "ranked_df": pd.DataFrame(), "uncertainty_note": ""}

    bowlers = xi_df[xi_df["role"].isin(["Bowler", "All-Rounder"]) & (xi_df["bowling_group"] != "None")].copy()
    if bowlers.empty:
        bowlers = xi_df.tail(5).copy()

    # Determine target batter's batting hand from delivery data
    b_rows = df[df["striker"] == target_batter]
    batter_hand = str(b_rows["striker_hand"].mode().iloc[0]) if (not b_rows.empty and "striker_hand" in b_rows.columns) else "RHB"

    bowl_phase = compute_bowler_phase_stats(df, hand_filter="All")
    bowl_hand_death = compute_bowler_phase_stats(df, hand_filter=batter_hand)
    phase_label = "Powerplay" if target_over_num <= 6 else ("Middle" if target_over_num <= 15 else "Death")

    h2h = compute_matchup_matrix_bayesian(df, [target_batter], bowlers["resolved_name"].tolist())

    ranked = []
    for _, brow in bowlers.iterrows():
        bp_full = brow["player_full"]
        bp_res = brow["resolved_name"]
        overs_left = remaining_overs_map.get(bp_full, 2) if remaining_overs_map else 2
        if overs_left <= 0:
            continue

        # Phase economy & CI
        ph_sub = bowl_phase[(bowl_phase["bowler"] == bp_res) & (bowl_phase["phase"] == phase_label)]
        if not ph_sub.empty:
            ph_econ = float(ph_sub["econ"].iloc[0])
            ph_saved = float(ph_sub["adj_true_econ"].iloc[0])
            ph_lo = float(ph_sub["ci_low"].iloc[0])
            ph_hi = float(ph_sub["ci_high"].iloc[0])
            ph_balls = int(ph_sub["balls"].iloc[0])
            ph_conf = str(ph_sub["confidence"].iloc[0])
        else:
            ph_econ, ph_saved, ph_lo, ph_hi, ph_balls, ph_conf = 9.5, 0.0, -1.8, 1.8, 0, "Low Sample"

        # Handedness-specific split in target phase
        hd_sub = bowl_hand_death[(bowl_hand_death["bowler"] == bp_res) & (bowl_hand_death["phase"] == phase_label)]
        hd_saved = float(hd_sub["adj_true_econ"].iloc[0]) if not hd_sub.empty else ph_saved

        # H2H against this specific batter
        h_sub = h2h[h2h["bowler"] == bp_res] if not h2h.empty else pd.DataFrame()
        if not h_sub.empty:
            h2h_sr = float(h_sub["adj_sr"].iloc[0])
            h2h_lbl = str(h_sub["label"].iloc[0])
            h2h_balls = int(h_sub["balls"].iloc[0])
            h2h_edge = (132.0 - h2h_sr) / 15.0  # positive favors bowler
        else:
            h2h_sr, h2h_lbl, h2h_balls, h2h_edge = 132.0, "No H2H", 0, 0.0

        # Composite Matchup Suitability Score (higher = better choice for this over)
        suitability = round(50.0 + ph_saved * 14.0 + hd_saved * 7.0 + h2h_edge * 8.0 + (2.5 if (phase_label == "Death" and brow["bowling_group"] == "Pace") else 0.0), 1)

        # Plain-English "Why this pick?"
        why_bits = []
        if ph_saved >= 0.6:
            why_bits.append(f"Saves ~{ph_saved:.1f} runs/over in {phase_label.lower()} overs")
        elif ph_saved >= 0.0:
            why_bits.append(f"Steady {phase_label.lower()} bowler ({ph_econ:.2f} econ)")
        else:
            why_bits.append(f"Higher risk in {phase_label.lower()} overs ({ph_econ:.2f} econ)")

        if h2h_balls >= 10:
            why_bits.append(f"H2H vs {target_batter}: {h2h_lbl} (Adj SR {h2h_sr:.0f})")
        else:
            why_bits.append(f"Limited direct H2H ({h2h_balls}b) — lean on {phase_label.lower()} & vs-{batter_hand} track record")

        ranked.append({
            "Bowler": bp_full,
            "Style": brow.get("bowling_style", brow["bowling_group"]),
            "Suitability": suitability,
            f"{phase_label} Econ": round(ph_econ, 2),
            "Runs Saved / Ov": round(ph_saved, 2),
            "95% CI": f"[{ph_lo:+.2f}, {ph_hi:+.2f}]",
            "Sample": f"{ph_conf} ({ph_balls}b)",
            "H2H Record": h2h_lbl,
            "Workload": brow.get("workload_flag", "Normal"),
            "Why This Pick": "; ".join(why_bits) + ".",
        })

    ranked_df = pd.DataFrame(ranked).sort_values("Suitability", ascending=False).reset_index(drop=True) if ranked else pd.DataFrame()
    if ranked_df.empty:
        return {"headline": "No eligible bowlers with overs remaining.", "ranked_df": ranked_df, "uncertainty_note": ""}

    best = ranked_df.iloc[0]
    backup = ranked_df.iloc[1]["Bowler"] if len(ranked_df) > 1 else "None"
    headline = f"Recommended Over {target_over_num} Bowler vs {target_batter} ({batter_hand}): {best['Bowler']} ({best['Style']}) — Backup: {backup}"
    uncertainty_note = (
        f"Evidence & Uncertainty: {best['Bowler']} is backed by {best['Sample']} in {phase_label} overs "
        f"(Runs Saved 95% CI: {best['95% CI']}). Direct H2H ({best['H2H Record']}) is Bayesian-shrunk so small samples are not over-trusted. "
        "Note: Cricsheet does not include ball-tracking line/length or live grip/dew measurements."
    )
    return {"headline": headline, "best": best.to_dict(), "ranked_df": ranked_df, "uncertainty_note": uncertainty_note, "batter_hand": batter_hand, "phase_label": phase_label}

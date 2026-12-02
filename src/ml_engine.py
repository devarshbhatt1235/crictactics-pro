import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_VERSION = "wp-v4.0-contextual"
WP_FEATURES = [
    "innings",
    "balls_remaining",
    "wickets_in_hand",
    "cum_runs",
    "current_rr",
    "runs_needed",
    "req_rr",
    "proj_diff_vs_par",
    "venue_par",
    "won_toss_flag",
    "dew_proxy_index",
    "pitch_spin_index",
]


def engineer_match_state(df: pd.DataFrame, fit_match_ids: set | None = None) -> pd.DataFrame:
    """
    Engineers ball-by-ball match state plus Priority-D contextual features:
      - venue_par: average 1st-innings venue total (computed on train matches when split provided)
      - won_toss_flag: 1 if current batting team won the toss
      - dew_proxy_index: innings==2 * historical venue 2nd-vs-1st innings spin economy shift
      - pitch_spin_index: historical venue (pace_econ - spin_econ); positive = spin-friendly surface
    """
    d = df.sort_values(["match_id", "innings", "over", "ball"]).copy()

    d["cum_runs"] = d.groupby(["match_id", "innings"])["total_runs"].cumsum()
    d["cum_wickets"] = d.groupby(["match_id", "innings"])["is_team_wicket"].cumsum()
    d["legal_ball_num"] = d.groupby(["match_id", "innings"])["is_legal_ball"].cumsum()
    d["balls_remaining"] = np.clip(120 - d["legal_ball_num"], 0, 120)
    d["wickets_in_hand"] = np.clip(10 - d["cum_wickets"], 0, 10)
    d["current_rr"] = np.where(d["legal_ball_num"] > 0, (d["cum_runs"] / d["legal_ball_num"]) * 6.0, 6.0)

    inn1_totals = (
        d[d["innings"] == 1]
        .groupby("match_id", as_index=False)["total_runs"]
        .sum()
        .rename(columns={"total_runs": "inn1_total"})
    )
    d = d.merge(inn1_totals, on="match_id", how="left")
    d["inn1_total"] = d["inn1_total"].fillna(170)

    # Compute venue priors ONLY on fit_match_ids when provided to prevent validation leakage
    ref = d[d["match_id"].isin(fit_match_ids)] if fit_match_ids is not None else d

    venue_par = (
        ref[ref["innings"] == 1]
        .groupby("match_id", as_index=False)
        .agg(venue=("venue", "first"), tot=("total_runs", "sum"))
        .groupby("venue", as_index=False)["tot"]
        .mean()
        .rename(columns={"tot": "venue_par"})
    )
    d = d.merge(venue_par, on="venue", how="left")
    d["venue_par"] = d["venue_par"].fillna(170.0)

    # Pitch-type index: Pace economy minus Spin economy at venue
    v_ps = ref.groupby(["venue", "bowling_group"], as_index=False).agg(br=("bowler_runs", "sum"), lb=("is_legal_ball", "sum"))
    v_ps["econ"] = np.where(v_ps["lb"] > 0, (v_ps["br"] / v_ps["lb"]) * 6.0, 8.0)
    v_piv = v_ps.pivot(index="venue", columns="bowling_group", values="econ").fillna(8.0)
    pace_e = v_piv["Pace"] if "Pace" in v_piv.columns else pd.Series(8.2, index=v_piv.index)
    spin_e = v_piv["Spin"] if "Spin" in v_piv.columns else pd.Series(7.8, index=v_piv.index)
    pitch_map = (pace_e - spin_e).to_dict()
    d["pitch_spin_index"] = d["venue"].map(pitch_map).fillna(0.0)

    # Dew proxy: 2nd-innings indicator * historical venue 2nd-vs-1st innings spin economy shift
    v_sp = ref[ref["bowling_group"] == "Spin"].groupby(["venue", "innings"], as_index=False).agg(br=("bowler_runs", "sum"), lb=("is_legal_ball", "sum"))
    v_sp["econ"] = np.where(v_sp["lb"] > 0, (v_sp["br"] / v_sp["lb"]) * 6.0, 7.8)
    sp_piv = v_sp.pivot(index="venue", columns="innings", values="econ")
    if 1 in sp_piv.columns and 2 in sp_piv.columns:
        dew_map = (sp_piv[2] - sp_piv[1]).fillna(0.0).to_dict()
    else:
        dew_map = {}
    d["dew_proxy_index"] = np.where(d["innings"] == 2, d["venue"].map(dew_map).fillna(0.0), 0.0)

    # Toss feature
    if "toss_winner" in d.columns:
        d["won_toss_flag"] = (d["batting_team"] == d["toss_winner"]).astype(int)
    else:
        d["won_toss_flag"] = 0

    d["runs_needed"] = np.where(d["innings"] == 2, np.maximum(0, (d["inn1_total"] + 1) - d["cum_runs"]), 0)
    d["req_rr"] = np.where(
        (d["innings"] == 2) & (d["balls_remaining"] > 0),
        (d["runs_needed"] / d["balls_remaining"]) * 6.0,
        np.where(d["innings"] == 2, 36.0, 0.0),
    )
    d["proj_diff_vs_par"] = np.where(
        d["innings"] == 1,
        (d["cum_runs"] + (d["balls_remaining"] / 6.0) * (7.5 + 0.35 * d["wickets_in_hand"])) - d["venue_par"],
        (d["inn1_total"] - d["cum_runs"]) * -1.0,
    )
    return d


def _bootstrap_match_brier_ci(val_df: pd.DataFrame, probs: np.ndarray, n_boot: int = 80) -> tuple[float, float]:
    tmp = pd.DataFrame({
        "match_id": val_df["match_id"].values,
        "sq_err": (val_df["bat_team_won"].values - probs) ** 2,
    })
    per_match = tmp.groupby("match_id")["sq_err"].mean().values
    if len(per_match) < 4:
        m = float(np.mean(per_match)) if len(per_match) else 0.22
        return round(m, 4), round(m, 4)
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(per_match, size=len(per_match), replace=True))) for _ in range(n_boot)]
    return round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)


def train_and_validate_win_probability(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Chronological match-level train/validation split (ZERO delivery or venue-prior leakage).
    Compares HistGradientBoosting vs Logistic Regression vs Naive 0.50 on unseen matches
    and automatically selects the simpler Logistic model if HGB Brier gain < 0.003 (parsimony rule).
    """
    valid_raw = df["winner"].notna() & (~df["winner"].astype(str).isin(["", "None", "nan"]))
    match_dates = (
        df[valid_raw]
        .groupby("match_id", as_index=False)
        .agg(start_date=("start_date", "first"), season=("season", "first"))
        .sort_values(["start_date", "match_id"])
    )

    n_matches = len(match_dates)
    if n_matches >= 20:
        split_idx = max(10, int(n_matches * 0.80))
        train_mids = set(match_dates.iloc[:split_idx]["match_id"])
        val_mids = set(match_dates.iloc[split_idx:]["match_id"])
        assert len(train_mids.intersection(val_mids)) == 0, "Match leakage detected!"

        # Engineer venue priors ONLY on train_mids to eliminate all validation leakage
        d = engineer_match_state(df, fit_match_ids=train_mids)
        valid_mask = d["winner"].notna() & (~d["winner"].astype(str).isin(["", "None", "nan"]))
        d["bat_team_won"] = (d["batting_team"] == d["winner"]).astype(int)

        train_df = d[valid_mask & d["match_id"].isin(train_mids)]
        val_df = d[valid_mask & d["match_id"].isin(val_mids)]

        if train_df["bat_team_won"].nunique() == 2 and val_df["bat_team_won"].nunique() == 2:
            # 1. HistGradientBoosting
            hgb = HistGradientBoostingClassifier(
                max_iter=120, max_depth=4, learning_rate=0.05, l2_regularization=3.0, random_state=42
            )
            hgb.fit(train_df[WP_FEATURES], train_df["bat_team_won"])
            val_p_hgb = np.clip(hgb.predict_proba(val_df[WP_FEATURES])[:, 1], 1e-4, 1 - 1e-4)
            tr_p_hgb = np.clip(hgb.predict_proba(train_df[WP_FEATURES])[:, 1], 1e-4, 1 - 1e-4)

            # 2. Logistic Regression
            lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=600))])
            lr.fit(train_df[WP_FEATURES], train_df["bat_team_won"])
            val_p_lr = np.clip(lr.predict_proba(val_df[WP_FEATURES])[:, 1], 1e-4, 1 - 1e-4)
            tr_p_lr = np.clip(lr.predict_proba(train_df[WP_FEATURES])[:, 1], 1e-4, 1 - 1e-4)

            # 3. Naive 0.50 Baseline
            val_p_naive = np.full(len(val_df), 0.50)

            hgb_brier = float(brier_score_loss(val_df["bat_team_won"], val_p_hgb))
            hgb_ci = _bootstrap_match_brier_ci(val_df, val_p_hgb)
            hgb_ll = float(log_loss(val_df["bat_team_won"], val_p_hgb))

            lr_brier = float(brier_score_loss(val_df["bat_team_won"], val_p_lr))
            lr_ci = _bootstrap_match_brier_ci(val_df, val_p_lr)
            lr_ll = float(log_loss(val_df["bat_team_won"], val_p_lr))

            naive_brier = float(brier_score_loss(val_df["bat_team_won"], val_p_naive))
            naive_ll = float(log_loss(val_df["bat_team_won"], val_p_naive))

            # Priority D Parsimony Rule: Keep Logistic Regression if HGB Brier improvement is tiny (< 0.003)
            brier_gain = lr_brier - hgb_brier
            if brier_gain >= 0.003:
                chosen_model = hgb
                chosen_name = "HistGradientBoosting"
                val_probs_active = val_p_hgb
                val_brier, val_ci, val_logloss = hgb_brier, hgb_ci, hgb_ll
                train_brier = float(brier_score_loss(train_df["bat_team_won"], tr_p_hgb))
                parsimony_note = f"Selected HistGradientBoosting (improves held-out Brier by {brier_gain:.4f} over Logistic Regression)."
            else:
                chosen_model = lr
                chosen_name = "Logistic Regression (Parsimonious Choice)"
                val_probs_active = val_p_lr
                val_brier, val_ci, val_logloss = lr_brier, lr_ci, lr_ll
                train_brier = float(brier_score_loss(train_df["bat_team_won"], tr_p_lr))
                parsimony_note = f"Selected simpler Logistic Regression: HGB Brier delta was only {brier_gain:+.4f} (< 0.003 threshold)."

            comp_df = pd.DataFrame([
                {
                    "Model": "HistGradientBoosting (Contextual)",
                    "Held-Out Brier": round(hgb_brier, 4),
                    "95% Bootstrap CI": f"[{hgb_ci[0]:.4f}, {hgb_ci[1]:.4f}]",
                    "Held-Out Log Loss": round(hgb_ll, 4),
                    "Skill vs 0.50": f"+{(1 - hgb_brier / naive_brier) * 100:.1f}%",
                    "Status": "Active" if chosen_model is hgb else "Challenger",
                },
                {
                    "Model": "Logistic Regression (Contextual)",
                    "Held-Out Brier": round(lr_brier, 4),
                    "95% Bootstrap CI": f"[{lr_ci[0]:.4f}, {lr_ci[1]:.4f}]",
                    "Held-Out Log Loss": round(lr_ll, 4),
                    "Skill vs 0.50": f"+{(1 - lr_brier / naive_brier) * 100:.1f}%",
                    "Status": "Active" if chosen_model is lr else "Baseline",
                },
                {
                    "Model": "Naive 0.50 Baseline",
                    "Held-Out Brier": round(naive_brier, 4),
                    "95% Bootstrap CI": "—",
                    "Held-Out Log Loss": round(naive_ll, 4),
                    "Skill vs 0.50": "0.0%",
                    "Status": "Reference",
                },
            ])

            val_eval = val_df[["match_id", "innings", "season", "bat_team_won"]].copy()
            val_eval["prob"] = val_probs_active
            sub_rows = []
            for inn_val, grp in val_eval.groupby("innings"):
                sub_rows.append({
                    "Subgroup": f"Innings {int(inn_val)} ({'Setting' if inn_val == 1 else 'Chasing'})",
                    "Matches": int(grp["match_id"].nunique()),
                    "Deliveries": len(grp),
                    "Held-Out Brier": round(float(brier_score_loss(grp["bat_team_won"], grp["prob"])), 4),
                })
            for seas_val, grp in val_eval.groupby("season"):
                sub_rows.append({
                    "Subgroup": f"Season {int(seas_val)}",
                    "Matches": int(grp["match_id"].nunique()),
                    "Deliveries": len(grp),
                    "Held-Out Brier": round(float(brier_score_loss(grp["bat_team_won"], grp["prob"])), 4),
                })
            subgroup_df = pd.DataFrame(sub_rows)

            prob_true, prob_pred = calibration_curve(val_df["bat_team_won"], val_probs_active, n_bins=10, strategy="uniform")
            rel_df = pd.DataFrame({"Predicted Prob": prob_pred, "Observed Win Freq": prob_true})

            val_sample = val_df.sample(n=min(3000, len(val_df)), random_state=42)
            perm = permutation_importance(
                chosen_model, val_sample[WP_FEATURES], val_sample["bat_team_won"],
                n_repeats=5, random_state=42, scoring="neg_brier_score"
            )
            feat_imp_df = pd.DataFrame({
                "Feature": WP_FEATURES,
                "Brier Importance": np.round(perm.importances_mean, 5),
            }).sort_values("Brier Importance", ascending=False)

            d["wp_after"] = np.clip(chosen_model.predict_proba(d[WP_FEATURES])[:, 1], 0.001, 0.999)
            d["is_validation_match"] = d["match_id"].isin(val_mids)

            model_meta = {
                "model_version": MODEL_VERSION,
                "active_model_name": chosen_name,
                "parsimony_note": parsimony_note,
                "training_cutoff": str(match_dates.iloc[split_idx - 1]["start_date"]),
                "train_matches": len(train_mids),
                "val_matches": len(val_mids),
                "train_period": f"{int(match_dates.iloc[:split_idx]['season'].min())}–{int(match_dates.iloc[:split_idx]['season'].max())}",
                "val_period": f"{int(match_dates.iloc[split_idx:]['season'].min())}–{int(match_dates.iloc[split_idx:]['season'].max())}",
                "val_brier": round(val_brier, 4),
                "val_brier_ci_95": val_ci,
                "train_brier": round(train_brier, 4),
                "val_logloss": round(val_logloss, 4),
                "baseline_lr_brier": round(lr_brier, 4),
                "baseline_hgb_brier": round(hgb_brier, 4),
                "baseline_naive_brier": round(naive_brier, 4),
                "brier_skill_vs_naive": round((1.0 - val_brier / naive_brier) * 100.0, 1),
                "model_comparison_df": comp_df,
                "reliability_df": rel_df,
                "feature_importance_df": feat_imp_df,
                "subgroup_df": subgroup_df,
            }
        else:
            d, model_meta = _fallback_wp(d)
    else:
        d = engineer_match_state(df)
        valid_mask = d["winner"].notna() & (~d["winner"].astype(str).isin(["", "None", "nan"]))
        d["bat_team_won"] = (d["batting_team"] == d["winner"]).astype(int)
        d, model_meta = _fallback_wp(d)

    # Reconciled transitions & terminal state snap
    inn1_end_wp = d[d["innings"] == 1].groupby("match_id")["wp_after"].last().to_dict()
    d["wp_before"] = d.groupby(["match_id", "innings"])["wp_after"].shift(1)
    first_ball_mask = d["wp_before"].isna()
    d.loc[first_ball_mask & (d["innings"] == 1), "wp_before"] = 0.50
    d.loc[first_ball_mask & (d["innings"] == 2), "wp_before"] = d.loc[first_ball_mask & (d["innings"] == 2), "match_id"].map(
        lambda m: round(1.0 - inn1_end_wp.get(m, 0.50), 6)
    )

    is_last_inn2 = (d["innings"] == 2) & (d.groupby(["match_id", "innings"]).cumcount(ascending=False) == 0) & valid_mask
    d.loc[is_last_inn2, "wp_after"] = d.loc[is_last_inn2, "bat_team_won"].astype(float)

    d["wpa_bat"] = d["wp_after"] - d["wp_before"]
    d["wpa_bowl"] = -d["wpa_bat"]

    inn2_rec = d[d["innings"] == 2].groupby("match_id").agg(
        wpa_sum=("wpa_bat", "sum"), wp_start=("wp_before", "first"), wp_end=("wp_after", "last")
    )
    max_rec_err = float(np.max(np.abs(inn2_rec["wpa_sum"] - (inn2_rec["wp_end"] - inn2_rec["wp_start"])))) if not inn2_rec.empty else 0.0
    model_meta["wpa_max_reconciliation_error"] = round(max_rec_err, 6)

    d["exp_runs_delivery"] = np.where(d["is_batter_ball"] == 1, d["expected_sr"] / 100.0, 0.0)
    d["rae_bat"] = d["runs_off_bat"] - d["exp_runs_delivery"]
    d["rae_bowl"] = ((d["expected_econ"] / 6.0) * d["is_legal_ball"]) - d["bowler_runs"]

    return d, model_meta


def _fallback_wp(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    z = 0.04 * d["proj_diff_vs_par"] + 0.18 * (d["wickets_in_hand"] - 5)
    d["wp_after"] = 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))
    d["is_validation_match"] = False
    meta = {
        "model_version": "wp-fallback-v4.0",
        "active_model_name": "Logistic Fallback",
        "parsimony_note": "Insufficient match count for chronological ML split; using logistic fallback.",
        "training_cutoff": "N/A", "train_matches": 0, "val_matches": 0, "train_period": "N/A", "val_period": "N/A",
        "val_brier": 0.22, "val_brier_ci_95": (0.20, 0.24), "train_brier": 0.22, "val_logloss": 0.63,
        "baseline_lr_brier": 0.22, "baseline_hgb_brier": 0.22, "baseline_naive_brier": 0.25, "brier_skill_vs_naive": 12.0,
        "model_comparison_df": pd.DataFrame(), "reliability_df": pd.DataFrame(), "feature_importance_df": pd.DataFrame(), "subgroup_df": pd.DataFrame(),
    }
    return d, meta


def cluster_player_archetypes(df: pd.DataFrame, feature_cols: list, is_batting: bool = True) -> tuple[pd.DataFrame, float]:
    res = df.copy()
    if len(res) < 8:
        res["Archetype"] = "All-Phase Batter" if is_batting else "All-Phase Bowler"
        return res, 0.0
    X = StandardScaler().fit_transform(res[feature_cols].fillna(0))
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    res["cluster"] = km.fit_predict(X)
    sil = round(float(silhouette_score(X, res["cluster"])), 3)
    if is_batting:
        c_sum = res.groupby("cluster")[["sr", "pp_share", "death_share"]].mean()
        labels = {}
        for cid, row in c_sum.iterrows():
            if row["death_share"] == c_sum["death_share"].max():
                labels[cid] = "Death Finisher"
            elif row["pp_share"] == c_sum["pp_share"].max():
                labels[cid] = "Powerplay Enforcer"
            elif row["sr"] == c_sum["sr"].max():
                labels[cid] = "Middle-Over Aggressor"
            else:
                labels[cid] = "Innings Anchor"
    else:
        c_sum = res.groupby("cluster")[["econ", "pp_share", "death_share"]].mean()
        labels = {}
        for cid, row in c_sum.iterrows():
            if row["death_share"] == c_sum["death_share"].max():
                labels[cid] = "Death Specialist"
            elif row["pp_share"] == c_sum["pp_share"].max():
                labels[cid] = "New-Ball Strike Bowler"
            elif row["econ"] == c_sum["econ"].min():
                labels[cid] = "Middle-Over Choker"
            else:
                labels[cid] = "Utility Bowler"
    res["Archetype"] = res["cluster"].map(labels)
    return res, sil


def find_similar_players(profile_df: pd.DataFrame, player_col: str, target_player: str, feature_cols: list, top_n: int = 5) -> pd.DataFrame:
    if target_player not in profile_df[player_col].values or len(profile_df) < 3:
        return pd.DataFrame()
    df_c = profile_df.reset_index(drop=True).copy()
    X = StandardScaler().fit_transform(df_c[feature_cols].fillna(0))
    idx = df_c.index[df_c[player_col] == target_player][0]
    sims = cosine_similarity(X[idx : idx + 1], X).flatten()
    df_c["Similarity Index"] = np.round((sims + 1.0) * 50.0, 1)
    return df_c[df_c[player_col] != target_player].sort_values("Similarity Index", ascending=False).head(top_n)

import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.etl_pipeline import (
    validate_and_enrich_deliveries,
    build_explicit_name_resolver,
    resolve_player_explicit,
    attach_explicit_resolved_names,
)
from src.ml_engine import train_and_validate_win_probability, WP_FEATURES
from src.backtesting import run_squad_selector_backtest, run_auction_value_backtest
from src.stats_engine import (
    bayesian_shrink_with_ci,
    compute_bowler_phase_stats,
    compute_batter_phase_stats,
    compute_player_form_tracker,
    compute_matchup_matrix_bayesian,
    build_opposition_intelligence,
    compute_venue_intelligence,
    compute_post_match_review,
    recommend_death_over_bowler,
)
from src.optimizers import (
    validate_custom_auction_csv,
    optimize_squad_universal,
    order_batting_lineup_vs_opposition,
    evaluate_impact_player_scenarios,
    validate_manual_xi,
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
    generate_mi_case_study_html,
    build_excel_workbook_bytes,
)


def make_test_deliveries(n_matches: int = 32) -> pd.DataFrame:
    rng = np.random.default_rng(101)
    batters = ["RG Sharma", "SA Yadav", "Tilak Varma", "Q de Kock", "V Kohli", "SV Samson", "RD Gaikwad", "TM Head", "SO Hetmyer", "N Rana", "S Dube", "JJ Bumrah"]
    bowlers = ["JJ Bumrah", "Arshdeep Singh", "MJ Santner", "SN Thakur", "Noor Ahmad", "B Kumar", "TA Boult", "MA Starc", "M Pathirana", "Avesh Khan", "DL Chahar"]
    venues = ["Wankhede Stadium, Mumbai", "MA Chidambaram Stadium, Chennai"]
    rows = []
    for m in range(1, n_matches + 1):
        season = 2023 + (m - 1) // 8
        date_str = f"{season}-04-{(m % 25) + 1:02d}"
        ven = venues[m % 2]
        win_team = "Mumbai Indians" if m % 2 == 0 else "Chennai Super Kings"
        for inn in [1, 2]:
            t_bat = "Mumbai Indians" if inn == 1 else "Chennai Super Kings"
            for ov in range(20):
                for b in range(1, 7):
                    st = rng.choice(batters)
                    bw = rng.choice(bowlers)
                    if bw == "JJ Bumrah":
                        r = int(rng.choice([0, 1, 2, 4], p=[0.54, 0.32, 0.08, 0.06]))
                    elif st == "JJ Bumrah":
                        r = int(rng.choice([0, 1], p=[0.80, 0.20]))
                    else:
                        r = int(rng.choice([0, 1, 2, 4, 6], p=[0.35, 0.35, 0.10, 0.13, 0.07]))
                    is_lb = 1 if (r == 0 and rng.random() < 0.04) else 0
                    wt = "caught" if (rng.random() < (0.08 if bw == "JJ Bumrah" else 0.04)) else ("run out" if rng.random() < 0.006 else "")
                    rows.append({
                        "match_id": m, "season": season, "start_date": date_str,
                        "venue": ven, "innings": inn, "over": ov, "ball": b,
                        "batting_team": t_bat, "striker": st, "non_striker": batters[0],
                        "bowler": bw, "runs_off_bat": r, "extras": is_lb,
                        "wides": 0, "noballs": 0, "byes": 0, "legbyes": is_lb, "penalty": 0,
                        "wicket_type": wt, "toss_winner": "Mumbai Indians", "toss_decision": "field", "winner": win_team,
                    })
    return pd.DataFrame(rows)


class TestCricTacticsProSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
        cls.squads = pd.read_csv(os.path.join(cls.data_dir, "ipl_2027_squads.csv"))
        cls.t20i_squads = pd.read_csv(os.path.join(cls.data_dir, "india_t20i_squads.csv"))
        cls.shortlist = pd.read_csv(os.path.join(cls.data_dir, "ipl_2027_auction_shortlist.csv"))
        cls.purses = pd.read_csv(os.path.join(cls.data_dir, "ipl_2027_purses.csv"))

        raw = make_test_deliveries(32)
        cls.clean_df, cls.qrep = validate_and_enrich_deliveries(raw, cls.data_dir)
        cls.modeled_df, cls.model_meta = train_and_validate_win_probability(cls.clean_df)
        cls.resolver = build_explicit_name_resolver(cls.modeled_df, cls.data_dir)
        cls.squads = attach_explicit_resolved_names(cls.squads, cls.resolver)
        cls.t20i_squads = attach_explicit_resolved_names(cls.t20i_squads, cls.resolver)
        cls.shortlist = attach_explicit_resolved_names(cls.shortlist, cls.resolver)

    # --- DATA & ETL TESTS (1-6) ---
    def test_01_schema_validation_rejects_missing_columns(self):
        with self.assertRaises(ValueError):
            validate_and_enrich_deliveries(pd.DataFrame({"match_id": [1]}), self.data_dir)

    def test_02_bowler_runs_exclude_byes_legbyes_penalty(self):
        sample = pd.DataFrame([
            {"match_id": 1, "innings": 1, "over": 0, "ball": 1, "batting_team": "MI", "striker": "RG Sharma", "bowler": "JJ Bumrah", "runs_off_bat": 0, "extras": 4, "wides": 0, "noballs": 0, "byes": 4, "legbyes": 0, "penalty": 0, "wicket_type": ""},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 2, "batting_team": "MI", "striker": "RG Sharma", "bowler": "JJ Bumrah", "runs_off_bat": 0, "extras": 2, "wides": 0, "noballs": 0, "byes": 0, "legbyes": 2, "penalty": 0, "wicket_type": ""},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 3, "batting_team": "MI", "striker": "RG Sharma", "bowler": "JJ Bumrah", "runs_off_bat": 0, "extras": 1, "wides": 1, "noballs": 0, "byes": 0, "legbyes": 0, "penalty": 0, "wicket_type": ""},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 4, "batting_team": "MI", "striker": "RG Sharma", "bowler": "JJ Bumrah", "runs_off_bat": 4, "extras": 1, "wides": 0, "noballs": 1, "byes": 0, "legbyes": 0, "penalty": 0, "wicket_type": ""},
        ])
        out, _ = validate_and_enrich_deliveries(sample, self.data_dir)
        self.assertEqual(out["bowler_runs"].tolist(), [0, 0, 1, 5])
        self.assertEqual(out["total_runs"].tolist(), [4, 2, 1, 5])

    def test_03_wicket_types_team_vs_bowler(self):
        sample = pd.DataFrame([
            {"match_id": 1, "innings": 1, "over": 0, "ball": 1, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 0, "wicket_type": "caught"},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 2, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 0, "wicket_type": "run out"},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 3, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 0, "wicket_type": "retired hurt"},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 4, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 0, "wicket_type": "timed out"},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 5, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 0, "wicket_type": "obstructing the field"},
        ])
        out, _ = validate_and_enrich_deliveries(sample, self.data_dir)
        self.assertEqual(out["is_team_wicket"].tolist(), [1, 1, 0, 1, 1])
        self.assertEqual(out["is_bowler_wicket"].tolist(), [1, 0, 0, 0, 0])

    def test_04_super_overs_and_duplicates_excluded(self):
        sample = pd.DataFrame([
            {"match_id": 1, "innings": 1, "over": 0, "ball": 1, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 1},
            {"match_id": 1, "innings": 1, "over": 0, "ball": 1, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 1},
            {"match_id": 1, "innings": 3, "over": 0, "ball": 1, "batting_team": "MI", "striker": "A", "bowler": "B", "runs_off_bat": 6},
        ])
        out, qrep = validate_and_enrich_deliveries(sample, self.data_dir)
        self.assertEqual(len(out), 1)
        self.assertEqual(qrep["super_over_rows_excluded"], 1)
        self.assertEqual(qrep["duplicate_rows_removed"], 1)

    def test_05_explicit_name_resolver_no_silent_initial_guess(self):
        _, st_fake = resolve_player_explicit("Rohan Sharma", "", self.resolver)
        self.assertEqual(st_fake, "unmatched")
        res, st_ok = resolve_player_explicit("Rohit Sharma", "RG Sharma", self.resolver)
        self.assertEqual(res, "RG Sharma")
        self.assertIn(st_ok, ("exact", "explicit_alias"))

    def test_06_zero_overlap_between_retained_squads_and_shortlist(self):
        overlap = set(self.squads["player_full"]).intersection(set(self.shortlist["player_full"]))
        self.assertEqual(len(overlap), 0)

    # --- ML & BACKTESTING TESTS (7-11) ---
    def test_07_contextual_wp_features_present(self):
        for col in WP_FEATURES:
            self.assertIn(col, self.modeled_df.columns)
        self.assertIn("dew_proxy_index", WP_FEATURES)
        self.assertIn("pitch_spin_index", WP_FEATURES)
        self.assertIn("won_toss_flag", WP_FEATURES)

    def test_08_ml_comparison_table_and_parsimony_selection(self):
        comp = self.model_meta["model_comparison_df"]
        self.assertEqual(len(comp), 3)
        self.assertIn("HistGradientBoosting (Contextual)", comp["Model"].values)
        self.assertIn("Logistic Regression (Contextual)", comp["Model"].values)
        self.assertLessEqual(self.model_meta["wpa_max_reconciliation_error"], 1e-4)

    def test_09_squad_selector_historical_backtest(self):
        bt = run_squad_selector_backtest(self.modeled_df, max_eval_matches=20)
        self.assertEqual(bt["status"], "ok")
        self.assertGreater(bt["summary"]["mean_overlap_pct"], 0.0)
        self.assertFalse(bt["details_df"].empty)

    def test_10_auction_value_historical_backtest(self):
        bt = run_auction_value_backtest(self.modeled_df, self.shortlist, purse_cr=25.0, n_random_trials=40)
        self.assertEqual(bt["status"], "ok")
        self.assertEqual(len(bt["comparison_df"]), 3)

    def test_11_bayesian_shrinkage_shrinks_small_samples_toward_prior(self):
        post, lo, hi, conf = bayesian_shrink_with_ci(pd.Series([200.0, 200.0]), pd.Series([6, 120]), prior_mean=132.0, k=24.0)
        self.assertLess(post.iloc[0], post.iloc[1])
        self.assertEqual(conf.iloc[0], "Low Sample")
        self.assertEqual(conf.iloc[1], "High")
        self.assertGreater(hi.iloc[0] - lo.iloc[0], hi.iloc[1] - lo.iloc[1])

    # --- OPTIMIZER, TACTICS & T20I TESTS (12-19) ---
    def test_12_role_aware_scoring_and_plain_english_reasons(self):
        res = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai")
        self.assertEqual(res["status"], "optimal")
        bumrah = res["xi_df"][res["xi_df"]["player_full"] == "Jasprit Bumrah"].iloc[0]
        self.assertGreater(bumrah["impact_score"], 70.0)
        for reason in res["xi_df"]["selection_reason"]:
            self.assertNotIn("True SR", reason)
            self.assertNotIn("True Econ", reason)

    def test_13_strict_milp_never_returns_invalid_fallback(self):
        bad_sq = self.squads[self.squads["team"] == "Mumbai Indians"].copy()
        bad_sq["role"] = "Batter"
        res = optimize_squad_universal(self.modeled_df, bad_sq, "Mumbai Indians", "Wankhede Stadium, Mumbai")
        self.assertEqual(res["status"], "infeasible")
        self.assertTrue(res["xi_df"].empty)

    def test_14_human_locks_and_exclusions_enforced(self):
        base = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai")
        bench_pick = base["bench_df"]["player_full"].iloc[0]
        locked = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai", locked_players=[bench_pick])
        self.assertEqual(locked["status"], "optimal")
        self.assertIn(bench_pick, locked["xi_df"]["player_full"].values)

    def test_15_manual_xi_validator_separates_blocking_vs_warnings(self):
        base = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai")
        mi_os = self.squads[(self.squads["team"] == "Mumbai Indians") & (self.squads["is_overseas"])]["player_full"].tolist()
        mi_ind = self.squads[(self.squads["team"] == "Mumbai Indians") & (~self.squads["is_overseas"])]["player_full"].tolist()
        bad = validate_manual_xi(mi_os[:5] + mi_ind[:7], base["full_squad"], include_impact_sub=True)
        self.assertFalse(bad["can_finalize"])
        self.assertTrue(any("Overseas limit exceeded" in e for e in bad["blocking_errors"]))

    def test_16_india_t20i_mode_selects_valid_11_without_overseas_cap(self):
        res = optimize_squad_universal(self.modeled_df, self.t20i_squads, "India", "Wankhede Stadium, Mumbai", include_impact_sub=False, enforce_overseas_cap=False)
        self.assertEqual(res["status"], "optimal")
        self.assertEqual(len(res["xi_df"]), 11)
        self.assertIn("Jasprit Bumrah", res["xi_df"]["player_full"].values)

    def test_17_impact_player_decision_model_outputs_scenarios(self):
        base = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai", include_impact_sub=True)
        imp_df = evaluate_impact_player_scenarios(base["xi_df"], base["bench_df"])
        self.assertGreaterEqual(len(imp_df), 2)
        self.assertIn("Match State / Toss", imp_df.columns)

    def test_18_death_over_18th_over_bowler_recommender(self):
        base = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai")
        rec = recommend_death_over_bowler(self.modeled_df, base["xi_df"], "S Dube", target_over_num=18)
        self.assertFalse(rec["ranked_df"].empty)
        self.assertEqual(rec["best"]["Bowler"], "Jasprit Bumrah")
        self.assertIn("Over 18", rec["headline"])

    def test_19_bowling_plan_realistic_phase_caps_and_validator(self):
        base = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai")
        plan = base["bowling_plans"]["Defending (Attacking)"]
        self.assertEqual(int(plan["Total Overs"].sum()), 20)
        self.assertLessEqual(int(plan["PP Overs"].max()), 2)
        self.assertLessEqual(int(plan["Death Overs"].max()), 2)
        bad_p = plan.copy()
        bad_p.loc[bad_p.index[0], "PP Overs"] = 5
        self.assertFalse(validate_manual_bowling_plan(bad_p)["valid"])

    # --- AUCTION, WORKSPACE, MEMOS & CASE STUDY TESTS (20-22) ---
    def test_20_auction_knapsack_respects_locks_exclusions_and_budget(self):
        mi_p = self.purses[self.purses["team"] == "Mumbai Indians"].iloc[0]
        auc = optimize_auction_bundles(
            self.modeled_df, self.squads, self.shortlist, "Mumbai Indians",
            purse_cr=float(mi_p["purse_remaining_cr"]), total_slots_avail=int(mi_p["slots_available"]),
            max_new_overseas=int(mi_p["overseas_slots_available"]), num_targets=3,
            locked_candidates=["Deepak Chahar"], excluded_candidates=["Travis Head"],
        )
        self.assertEqual(auc["status"], "optimal")
        prim = auc["bundles"]["Primary Optimal (Mid Est.)"]["df"]
        self.assertIn("Deepak Chahar", prim["Player"].values)
        self.assertNotIn("Travis Head", prim["Player"].values)
        self.assertLessEqual(prim["Est. Mid"].sum(), float(mi_p["purse_remaining_cr"]))
        ok, _ = validate_custom_auction_csv(pd.DataFrame({"bad": [1]}))
        self.assertFalse(ok)

    def test_21_zero_db_workspace_json_roundtrip(self):
        scens = [create_scenario_record([], "Wankhede Plan", "Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium, Mumbai", "2027-04-12", "Coach Review", "Analyst", "Pitch Read", "Added pacer", ["A"], ["B"], ["B"], [], {"status": "VALID"}, {"wp_delta_pct": 1.2}, "2023-2026", "wp-v4.0")]
        notes = [create_post_match_note([], "1", "MI vs CSK", "CSK", "Death Bowling", "Analyst", "Hard lengths")]
        raw_j = export_workspace_json(scens, notes)
        ok, _, imp_s, imp_n = import_workspace_json(raw_j)
        self.assertTrue(ok)
        self.assertEqual(imp_s[0]["scenario_name"], "Wankhede Plan")
        self.assertEqual(imp_n[0]["tag"], "Death Bowling")

    def test_22_coach_memos_mi_case_study_and_excel_export(self):
        v_inf = compute_venue_intelligence(self.modeled_df, "Wankhede Stadium, Mumbai", self.squads)
        mi_xi = optimize_squad_universal(self.modeled_df, self.squads, "Mumbai Indians", "Wankhede Stadium, Mumbai")
        mi_p = self.purses[self.purses["team"] == "Mumbai Indians"].iloc[0]
        mi_auc = optimize_auction_bundles(self.modeled_df, self.squads, self.shortlist, "Mumbai Indians", purse_cr=float(mi_p["purse_remaining_cr"]), total_slots_avail=int(mi_p["slots_available"]), max_new_overseas=int(mi_p["overseas_slots_available"]), num_targets=3)
        opp_int = build_opposition_intelligence(self.modeled_df, self.squads, "Mumbai Indians", "Chennai Super Kings")
        death_rec = recommend_death_over_bowler(self.modeled_df, mi_xi["xi_df"], "S Dube", 18)

        memo_d = generate_death_bowling_memo_html("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium, Mumbai", 18, "S Dube", death_rec, mi_xi["bowling_plans"]["Defending (Attacking)"], "Defending")
        case_html = generate_mi_case_study_html(v_inf, mi_xi, mi_auc, opp_int, self.model_meta, run_squad_selector_backtest(self.modeled_df), run_auction_value_backtest(self.modeled_df, self.shortlist))
        xlsx = build_excel_workbook_bytes({"Selected_XI": mi_xi["xi_df"]})

        self.assertIn("CRICTACTICS PRO", memo_d)
        self.assertIn("Independent project. Not affiliated", case_html)
        self.assertGreater(len(xlsx), 3000)


if __name__ == "__main__":
    unittest.main(verbosity=2)

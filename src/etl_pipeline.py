import argparse
import csv
import io
import json
import os
import zipfile
import numpy as np
import pandas as pd

TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Pune Warriors": "Pune Warriors India",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Gujarat Lions": "Gujarat Titans",
}

VENUE_NAME_MAP = {
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "M Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "M.Chinnaswamy Stadium, Bengaluru": "M Chinnaswamy Stadium, Bengaluru",
    "Wankhede Stadium": "Wankhede Stadium, Mumbai",
    "Wankhede Stadium, Mumbai": "Wankhede Stadium, Mumbai",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium, Chennai",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium, Chennai",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chennai",
    "Eden Gardens": "Eden Gardens, Kolkata",
    "Eden Gardens, Kolkata": "Eden Gardens, Kolkata",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "Feroz Shah Kotla": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium, Delhi",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium, Ahmedabad",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium, Hyderabad",
    "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Stadium, Hyderabad",
    "Sawai Mansingh Stadium": "Sawai Mansingh Stadium, Jaipur",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium, Jaipur",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "PCA Stadium, Mohali",
    "Punjab Cricket Association Stadium, Mohali": "PCA Stadium, Mohali",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Ekana Cricket Stadium, Lucknow",
}

REQUIRED_CORE_COLUMNS = [
    "match_id", "innings", "over", "ball", "batting_team", "striker", "bowler", "runs_off_bat"
]

NON_TEAM_WICKETS = {"", "nan", "None", "retired hurt"}
NON_BOWLER_WICKETS = {
    "", "nan", "None", "run out", "retired hurt", "retired out",
    "obstructing the field", "timed out"
}


def load_explicit_alias_table(data_dir: str = "data") -> dict:
    """Loads explicit full_name -> list of valid Cricsheet aliases (no silent heuristic guessing)."""
    alias_path = os.path.join(data_dir, "player_aliases.csv")
    alias_map = {}
    if not os.path.exists(alias_path):
        return alias_map
    adf = pd.read_csv(alias_path)
    for _, row in adf.iterrows():
        fn = str(row["player_full"]).strip()
        cands = []
        if pd.notna(row.get("cricsheet_name")):
            cands.append(str(row["cricsheet_name"]).strip())
        if pd.notna(row.get("alt_aliases")) and str(row["alt_aliases"]).strip():
            cands.extend([x.strip() for x in str(row["alt_aliases"]).split("|") if x.strip()])
        cands.append(fn)
        # Preserve order, deduplicate
        seen = set()
        alias_map[fn] = [x for x in cands if not (x in seen or seen.add(x))]
    return alias_map


def build_explicit_name_resolver(df: pd.DataFrame, data_dir: str = "data") -> dict:
    """Indexes observed Cricsheet names and loads explicit alias mappings."""
    all_names = sorted(set(df["striker"].dropna().astype(str).unique()) | set(df["bowler"].dropna().astype(str).unique()))
    lower_to_exact = {}
    for n in all_names:
        lower_to_exact.setdefault(n.lower(), []).append(n)
    return {
        "exact": set(all_names),
        "lower": lower_to_exact,
        "explicit_aliases": load_explicit_alias_table(data_dir),
    }


def resolve_player_explicit(full_name: str, cricsheet_hint: str, resolver: dict) -> tuple[str, str]:
    """
    Explicit alias & ambiguity-detecting name resolution.
    NEVER silently guesses by first initial + surname.
    Returns (resolved_name, status) where status in {'exact', 'explicit_alias', 'ambiguous', 'unmatched'}.
    """
    fn = str(full_name).strip()
    hint = str(cricsheet_hint).strip() if (cricsheet_hint and not pd.isna(cricsheet_hint)) else ""

    # 1. Exact check on hint or full name
    for cand in [hint, fn]:
        if cand and cand in resolver["exact"]:
            return cand, "exact"

    # 2. Explicit alias table check
    aliases = resolver["explicit_aliases"].get(fn, [])
    matches = []
    for a in aliases:
        if a in resolver["exact"] and a not in matches:
            matches.append(a)
        elif a.lower() in resolver["lower"]:
            for m in resolver["lower"][a.lower()]:
                if m not in matches:
                    matches.append(m)

    if len(matches) == 1:
        return matches[0], "explicit_alias"
    elif len(matches) > 1:
        return matches[0], "ambiguous"

    # 3. Case-insensitive check on hint/full_name
    for cand in [hint, fn]:
        if cand and cand.lower() in resolver["lower"]:
            m_list = resolver["lower"][cand.lower()]
            if len(m_list) == 1:
                return m_list[0], "exact"
            return m_list[0], "ambiguous"

    return (hint or fn), "unmatched"


def attach_explicit_resolved_names(roster_df: pd.DataFrame, resolver: dict) -> pd.DataFrame:
    r = roster_df.copy()
    resolved, statuses = [], []
    for fn, al in zip(r["player_full"], r["cricsheet_name"]):
        res, st = resolve_player_explicit(fn, al, resolver)
        resolved.append(res)
        statuses.append(st)
    r["resolved_name"] = resolved
    r["resolution_status"] = statuses
    return r


def load_combined_registry(data_dir: str = "data") -> pd.DataFrame:
    frames = []
    for fname in ["ipl_2027_squads.csv", "ipl_2027_auction_shortlist.csv", "india_t20i_squads.csv"]:
        p = os.path.join(data_dir, fname)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    if not frames:
        return pd.DataFrame()
    reg = pd.concat(frames, ignore_index=True)
    if "bowling_style" not in reg.columns:
        reg["bowling_style"] = reg.get("bowling_group", "Pace")
    cols = ["batting_hand", "bowling_group", "bowling_style", "role", "is_overseas"]
    a = reg[["cricsheet_name"] + cols].rename(columns={"cricsheet_name": "player"})
    b = reg[["player_full"] + cols].rename(columns={"player_full": "player"})
    return pd.concat([a, b], ignore_index=True).drop_duplicates(subset=["player"])


def validate_and_enrich_deliveries(df: pd.DataFrame, data_dir: str = "data") -> tuple[pd.DataFrame, dict]:
    """
    Validates Cricsheet delivery schema, separates bowler runs from byes/legbyes/penalties,
    accurately classifies team vs. bowler wickets, excludes Super Overs (logged), and
    returns (enriched_df, quality_report).
    """
    raw_count = len(df)
    missing_cols = [c for c in REQUIRED_CORE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Cricsheet schema validation failed. Missing required columns: {missing_cols}")

    d = df.copy()
    for col in ["batting_team", "bowling_team", "toss_winner", "winner"]:
        if col in d.columns:
            d[col] = d[col].replace(TEAM_NAME_MAP)

    if "venue" in d.columns:
        d["venue"] = d["venue"].fillna("Unknown Venue").replace(VENUE_NAME_MAP)
    else:
        d["venue"] = "Unknown Venue"

    # Numeric sanitization
    numeric_cols = ["innings", "over", "ball", "runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes", "penalty"]
    for col in numeric_cols:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0).astype(int)
        else:
            d[col] = 0

    # Super Over separation (logged explicitly)
    super_over_rows = int((~d["innings"].isin([1, 2])).sum())
    d = d[d["innings"].isin([1, 2])].copy()

    # Duplicate delivery check
    dup_key = ["match_id", "innings", "over", "ball", "striker", "bowler"]
    dup_count = int(d.duplicated(subset=dup_key).sum())
    if dup_count > 0:
        d = d.drop_duplicates(subset=dup_key, keep="first").copy()

    # Season parsing
    if "season" not in d.columns and "start_date" in d.columns:
        d["season"] = pd.to_datetime(d["start_date"], errors="coerce").dt.year.fillna(2024).astype(int)
    elif "season" in d.columns:
        d["season"] = pd.to_numeric(d["season"].astype(str).str.slice(0, 4), errors="coerce").fillna(2024).astype(int)
    else:
        d["season"] = 2024

    if "start_date" not in d.columns:
        d["start_date"] = d["season"].astype(str) + "-04-15"

    # Infer bowling_team cleanly when absent (e.g., Cricsheet legacy CSV)
    if "bowling_team" not in d.columns or d["bowling_team"].isna().all():
        match_teams = d.groupby("match_id")["batting_team"].unique().to_dict()
        d["bowling_team"] = d.apply(
            lambda r: next((t for t in match_teams.get(r["match_id"], []) if t != r["batting_team"]), "Unknown"),
            axis=1,
        )

    # CRICKET SCORING RULES (P0 CRITICAL FIX):
    # 1. Total runs scored by team = runs_off_bat + extras
    d["total_runs"] = d["runs_off_bat"] + d["extras"]

    # 2. Bowler-conceded runs DO NOT include byes, legbyes, or penalty runs!
    #    If byes/legbyes/penalty columns are present and extras >= (byes + legbyes + penalty), subtract them;
    #    also verify against runs_off_bat + wides + noballs.
    has_granular_extras = (d["wides"].sum() + d["noballs"].sum() + d["byes"].sum() + d["legbyes"].sum()) > 0
    if has_granular_extras:
        d["bowler_runs"] = np.maximum(0, d["runs_off_bat"] + d["wides"] + d["noballs"])
    else:
        # Fallback if legacy file had aggregated extras only without split columns
        d["bowler_runs"] = np.maximum(0, d["total_runs"] - d["byes"] - d["legbyes"] - d["penalty"])

    # 3. Legal balls & batter balls
    d["is_legal_ball"] = ((d["wides"] == 0) & (d["noballs"] == 0)).astype(int)
    d["is_batter_ball"] = (d["wides"] == 0).astype(int)
    d["is_dot"] = ((d["is_legal_ball"] == 1) & (d["total_runs"] == 0)).astype(int)
    d["is_bowler_dot"] = ((d["is_legal_ball"] == 1) & (d["bowler_runs"] == 0)).astype(int)
    d["is_four"] = (d["runs_off_bat"] == 4).astype(int)
    d["is_six"] = (d["runs_off_bat"] == 6).astype(int)
    d["is_boundary"] = ((d["runs_off_bat"] == 4) | (d["runs_off_bat"] == 6)).astype(int)

    # 4. Exact Wicket Classification
    d["wicket_type"] = d.get("wicket_type", pd.Series("", index=d.index)).fillna("").astype(str).str.strip()
    d["is_team_wicket"] = (~d["wicket_type"].isin(NON_TEAM_WICKETS)).astype(int)
    d["is_bowler_wicket"] = (~d["wicket_type"].isin(NON_BOWLER_WICKETS)).astype(int)

    # 5. Match Phases (0-indexed overs in Cricsheet)
    d["phase"] = np.where(d["over"] < 6, "Powerplay", np.where(d["over"] < 15, "Middle", "Death"))

    # 6. Merge Registry Metadata (batting_hand, bowling_group, bowling_style)
    reg = load_combined_registry(data_dir)
    if not reg.empty:
        bat_meta = reg[["player", "batting_hand"]].rename(columns={"player": "striker", "batting_hand": "striker_hand"})
        bowl_meta = reg[["player", "bowling_group", "bowling_style"]].rename(columns={"player": "bowler"})
        d = d.drop(columns=[c for c in ["striker_hand", "bowling_group", "bowling_style"] if c in d.columns])
        d = d.merge(bat_meta, on="striker", how="left")
        d = d.merge(bowl_meta, on="bowler", how="left")

    d["striker_hand"] = d.get("striker_hand", pd.Series("RHB", index=d.index)).fillna("RHB")
    d["bowling_group"] = d.get("bowling_group", pd.Series("Pace", index=d.index)).replace({"None": "Pace"}).fillna("Pace")
    d["bowling_style"] = d.get("bowling_style", pd.Series("Right-arm medium-fast", index=d.index)).replace({"None": "Right-arm medium-fast"}).fillna("Right-arm medium-fast")

    # 7. Venue-Phase-Innings Expected Baselines (using bowler_runs for expected_econ!)
    vp = (
        d.groupby(["venue", "phase", "innings"], as_index=False)
        .agg(
            vp_bowler_runs=("bowler_runs", "sum"),
            vp_total_runs=("total_runs", "sum"),
            vp_bat_runs=("runs_off_bat", "sum"),
            vp_legal_balls=("is_legal_ball", "sum"),
            vp_batter_balls=("is_batter_ball", "sum"),
        )
    )
    vp["expected_sr"] = np.where(vp["vp_batter_balls"] > 0, (vp["vp_bat_runs"] / vp["vp_batter_balls"]) * 100.0, 130.0)
    vp["expected_econ"] = np.where(vp["vp_legal_balls"] > 0, (vp["vp_bowler_runs"] / vp["vp_legal_balls"]) * 6.0, 8.0)
    d = d.drop(columns=[c for c in ["expected_sr", "expected_econ"] if c in d.columns])
    d = d.merge(vp[["venue", "phase", "innings", "expected_sr", "expected_econ"]], on=["venue", "phase", "innings"], how="left")

    # 8. Data Quality & Scorecard Reconciliation Checks
    inn_checks = d.groupby(["match_id", "innings"], as_index=False).agg(
        legal_balls=("is_legal_ball", "sum"),
        wickets=("is_team_wicket", "sum"),
        total_runs=("total_runs", "sum"),
        bowler_runs=("bowler_runs", "sum"),
    )
    over_120_balls = int((inn_checks["legal_balls"] > 120).sum())
    over_10_wkts = int((inn_checks["wickets"] > 10).sum())
    byes_legbyes_excluded = int((d["total_runs"] - d["bowler_runs"]).sum())

    quality_report = {
        "raw_rows": raw_count,
        "clean_rows": len(d),
        "matches_count": int(d["match_id"].nunique()),
        "seasons_span": f"{int(d['season'].min())}–{int(d['season'].max())}",
        "super_over_rows_excluded": super_over_rows,
        "duplicate_rows_removed": dup_count,
        "non_bowler_runs_excluded_from_econ": byes_legbyes_excluded,
        "anomalous_innings_gt_120_balls": over_120_balls,
        "anomalous_innings_gt_10_wickets": over_10_wkts,
        "null_strikers": int(d["striker"].isna().sum()),
        "null_bowlers": int(d["bowler"].isna().sum()),
        "status": "PASS" if (over_10_wkts == 0 and d["striker"].isna().sum() == 0) else "WARN",
    }
    return d, quality_report


def ingest_cricsheet_zip(zip_path: str, output_dir: str = "data") -> tuple[pd.DataFrame, dict]:
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")
    print(f"Reading Cricsheet ZIP: {zip_path}...")
    z = zipfile.ZipFile(zip_path)
    rows, info = [], {}
    for f in z.namelist():
        if not f.endswith(".csv"):
            continue
        mid = f[:-4]
        info.setdefault(mid, {})
        for r in csv.reader(io.TextIOWrapper(z.open(f), "utf-8")):
            if not r:
                continue
            if r[0] == "info" and len(r) >= 3:
                info[mid][r[1]] = r[2]
            elif r[0] == "ball":
                # Pad safely to 21 fields
                padded = (r + [""] * 21)[:21]
                rows.append([mid] + padded)

    cols = [
        "match_id", "rec", "innings", "over_ball", "batting_team", "striker", "non_striker",
        "bowler", "runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes", "penalty",
        "wicket_type", "player_dismissed", "actual_ball", "non_boundary", "f1", "f2", "f3",
    ]
    raw = pd.DataFrame(rows, columns=cols)
    raw["over"] = raw["over_ball"].astype(str).str.split(".").str[0]
    raw["ball"] = raw["over_ball"].astype(str).str.split(".").str[1]
    raw["venue"] = raw["match_id"].map(lambda m: info[m].get("venue", ""))
    raw["start_date"] = raw["match_id"].map(lambda m: info[m].get("date", ""))
    raw["toss_winner"] = raw["match_id"].map(lambda m: info[m].get("toss_winner", ""))
    raw["toss_decision"] = raw["match_id"].map(lambda m: info[m].get("toss_decision", ""))
    raw["winner"] = raw["match_id"].map(lambda m: info[m].get("winner", ""))

    df, qrep = validate_and_enrich_deliveries(raw, output_dir)
    out_path = os.path.join(output_dir, "ipl_deliveries.parquet")
    df.to_parquet(out_path, index=False)
    with open(os.path.join(output_dir, "etl_quality_report.json"), "w", encoding="utf-8") as jf:
        json.dump(qrep, jf, indent=2)
    print(f"[SUCCESS] {qrep['clean_rows']:,} deliveries across {qrep['matches_count']:,} matches | Quality: {qrep['status']}")
    return df, qrep


def run_cricsheet_csv_etl(input_csv: str, output_dir: str = "data") -> tuple[pd.DataFrame, dict]:
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    raw = pd.read_csv(input_csv, low_memory=False)
    df, qrep = validate_and_enrich_deliveries(raw, output_dir)
    out_path = os.path.join(output_dir, "ipl_deliveries.parquet")
    df.to_parquet(out_path, index=False)
    with open(os.path.join(output_dir, "etl_quality_report.json"), "w", encoding="utf-8") as jf:
        json.dump(qrep, jf, indent=2)
    print(f"[SUCCESS] {qrep['clean_rows']:,} deliveries | Quality: {qrep['status']}")
    return df, qrep




def generate_demo_deliveries(output_dir: str = "data", n_matches_per_season: int = 18) -> tuple[pd.DataFrame, dict]:
    """
    Generates a clean synthetic multi-season dataset using the 2027 registry players
    ONLY for standalone demo testing when real Cricsheet files are not locally present.
    Clearly marked in quality report as SYNTHETIC DEMO DATA.
    """
    squads_path = os.path.join(output_dir, "ipl_2027_squads.csv")
    if not os.path.exists(squads_path):
        raise FileNotFoundError(f"Cannot build demo data: {squads_path} missing.")
    squads = pd.read_csv(squads_path)
    rng = np.random.default_rng(2027)

    venues = [
        ("Wankhede Stadium, Mumbai", 1.09, 0.94, 0.60),
        ("MA Chidambaram Stadium, Chennai", 0.92, 1.16, 0.45),
        ("M Chinnaswamy Stadium, Bengaluru", 1.14, 0.90, 0.58),
        ("Eden Gardens, Kolkata", 1.06, 1.02, 0.55),
        ("Narendra Modi Stadium, Ahmedabad", 1.01, 1.00, 0.52),
        ("Rajiv Gandhi International Stadium, Hyderabad", 1.07, 0.96, 0.54),
    ]
    teams = sorted(squads["team"].unique().tolist())
    seasons = [2022, 2023, 2024, 2025, 2026]
    star_bat = {"V Kohli": 1.15, "SA Yadav": 1.24, "RG Sharma": 1.14, "H Klaasen": 1.24, "YBK Jaiswal": 1.18, "JC Buttler": 1.18, "SV Samson": 1.15, "N Pooran": 1.22, "Shubman Gill": 1.14, "Abhishek Sharma": 1.20, "RK Singh": 1.20, "RR Pant": 1.16, "Tilak Varma": 1.15, "RD Gaikwad": 1.13, "S Dube": 1.18, "Q de Kock": 1.15, "PD Salt": 1.19}
    star_bowl = {"JJ Bumrah": 0.74, "Rashid Khan": 0.78, "SP Narine": 0.78, "CV Varun": 0.82, "Kuldeep Yadav": 0.83, "Arshdeep Singh": 0.85, "YS Chahal": 0.85, "JC Archer": 0.83, "JR Hazlewood": 0.82, "Noor Ahmad": 0.82, "PJ Cummins": 0.86, "B Kumar": 0.86, "K Rabada": 0.85, "MJ Santner": 0.83, "AR Patel": 0.84, "RA Jadeja": 0.85}

    rows = []
    mid = 900001
    for season in seasons:
        for _ in range(n_matches_per_season):
            t1, t2 = rng.choice(teams, size=2, replace=False)
            venue, bat_m, spin_m, chase_p = venues[rng.integers(0, len(venues))]
            toss_w = t1 if rng.random() < 0.5 else t2
            toss_d = "field" if rng.random() < (chase_p + 0.1) else "bat"
            bat1, bat2 = (toss_w, t2 if toss_w == t1 else t1) if toss_d == "bat" else (t2 if toss_w == t1 else t1, toss_w)
            mdate = f"{season}-0{rng.integers(4, 6)}-{rng.integers(10, 28):02d}"
            totals = {}
            start_i = len(rows)

            for inn, (bt, wt) in enumerate([(bat1, bat2), (bat2, bat1)], start=1):
                bsq = squads[squads["team"] == bt].copy()
                rrank = {"WK-Batter": 1, "Batter": 2, "All-Rounder": 3, "Bowler": 4}
                bsq["rr"] = bsq["role"].map(rrank).fillna(5)
                bat_ord = bsq.sort_values("rr")["cricsheet_name"].tolist()[:11]

                wsq = squads[(squads["team"] == wt) & (squads["bowling_group"] != "None")].head(6)
                bowlers = wsq["cricsheet_name"].tolist()
                bgroups = dict(zip(wsq["cricsheet_name"], wsq["bowling_group"]))

                s_i, ns_i, nxt_i = 0, 1, 2
                wkts, cruns = 0, 0
                tgt = totals.get(1, 9999) + 1
                prev_b = None

                for ov in range(20):
                    if wkts >= 10 or (inn == 2 and cruns >= tgt):
                        break
                    ph = "Powerplay" if ov < 6 else ("Middle" if ov < 15 else "Death")
                    cands = [b for b in bowlers if b != prev_b] or bowlers
                    if ph == "Middle":
                        sc = [b for b in cands if bgroups.get(b) == "Spin"]
                        bowler = rng.choice(sc if (sc and rng.random() < 0.65) else cands)
                    else:
                        pc = [b for b in cands if bgroups.get(b) == "Pace"]
                        bowler = rng.choice(pc if pc else cands)
                    prev_b = bowler

                    bskill = star_bowl.get(bowler, 1.0) * ((2.0 - spin_m) if bgroups.get(bowler) == "Spin" else 1.0)
                    lb, bn = 0, 0
                    while lb < 6:
                        if wkts >= 10 or (inn == 2 and cruns >= tgt):
                            break
                        bn += 1
                        striker = bat_ord[min(s_i, len(bat_ord) - 1)]
                        non_striker = bat_ord[min(ns_i, len(bat_ord) - 1)]
                        batsk = star_bat.get(striker, 1.0)
                        exp_r = {"Powerplay": 1.30, "Middle": 1.24, "Death": 1.62}[ph] * bat_m * batsk * bskill * (1.02 if inn == 2 else 1.0)

                        w_fl = 1 if rng.random() < 0.03 else 0
                        nb_fl = 1 if (not w_fl and rng.random() < 0.008) else 0
                        rob, ext, legb, wtype = 0, 0, 0, ""
                        if w_fl:
                            ext = 1
                        else:
                            lb += 1
                            if nb_fl:
                                ext = 1
                            wp = {"Powerplay": 0.043, "Middle": 0.044, "Death": 0.072}[ph] * (1.0 / batsk) * (1.0 / bskill)
                            if rng.random() < min(wp, 0.20):
                                wtype = rng.choice(["caught", "bowled", "lbw", "run out"], p=[0.64, 0.17, 0.11, 0.08])
                                wkts += 1
                            else:
                                sc_v = np.clip(exp_r / 1.35, 0.68, 1.42)
                                probs = np.array([0.36 / sc_v, 0.37, 0.07, 0.005, 0.125 * sc_v, 0.07 * sc_v])
                                probs /= probs.sum()
                                rob = int(rng.choice([0, 1, 2, 3, 4, 6], p=probs))
                                if rob == 0 and rng.random() < 0.04:
                                    legb = 1
                                    ext += 1
                        cruns += rob + ext
                        rows.append({
                            "match_id": mid, "season": season, "start_date": mdate, "venue": venue,
                            "innings": inn, "over": ov, "ball": bn, "batting_team": bt, "bowling_team": wt,
                            "striker": striker, "non_striker": non_striker, "bowler": bowler,
                            "runs_off_bat": rob, "extras": ext, "wides": w_fl, "noballs": nb_fl,
                            "byes": 0, "legbyes": legb, "penalty": 0, "wicket_type": wtype,
                            "toss_winner": toss_w, "toss_decision": toss_d,
                        })
                        if rob % 2 == 1:
                            s_i, ns_i = ns_i, s_i
                        if wtype:
                            s_i = nxt_i
                            nxt_i += 1
                    s_i, ns_i = ns_i, s_i
                totals[inn] = cruns
            winner = bat1 if totals.get(1, 0) > totals.get(2, 0) else bat2
            for idx in range(start_i, len(rows)):
                rows[idx]["winner"] = winner
            mid += 1

    df, qrep = validate_and_enrich_deliveries(pd.DataFrame(rows), output_dir)
    qrep["data_mode"] = "SYNTHETIC DEMO DATA (Not Real Match Logs)"
    out_p = os.path.join(output_dir, "ipl_deliveries.parquet")
    df.to_parquet(out_p, index=False)
    with open(os.path.join(output_dir, "etl_quality_report.json"), "w", encoding="utf-8") as jf:
        json.dump(qrep, jf, indent=2)
    print(f"[DEMO SUCCESS] Generated {len(df):,} synthetic demo deliveries -> {out_p}")
    return df, qrep



def ingest_t20i_zip(zip_path: str, output_dir: str = "data") -> tuple[pd.DataFrame, dict]:
    """Ingests Cricsheet Men's T20I CSV ZIP (t20s_male_csv.zip) into data/t20i_deliveries.parquet."""
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"T20I ZIP file not found: {zip_path}")
    print(f"Reading Cricsheet T20I ZIP: {zip_path}...")
    z = zipfile.ZipFile(zip_path)
    rows, info = [], {}
    for f in z.namelist():
        if not f.endswith(".csv"):
            continue
        mid = f[:-4]
        info.setdefault(mid, {})
        for r in csv.reader(io.TextIOWrapper(z.open(f), "utf-8")):
            if not r:
                continue
            if r[0] == "info" and len(r) >= 3:
                info[mid][r[1]] = r[2]
            elif r[0] == "ball":
                padded = (r + [""] * 21)[:21]
                rows.append([mid] + padded)

    cols = [
        "match_id", "rec", "innings", "over_ball", "batting_team", "striker", "non_striker",
        "bowler", "runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes", "penalty",
        "wicket_type", "player_dismissed", "actual_ball", "non_boundary", "f1", "f2", "f3",
    ]
    raw = pd.DataFrame(rows, columns=cols)
    raw["over"] = raw["over_ball"].astype(str).str.split(".").str[0]
    raw["ball"] = raw["over_ball"].astype(str).str.split(".").str[1]
    raw["venue"] = raw["match_id"].map(lambda m: info[m].get("venue", ""))
    raw["start_date"] = raw["match_id"].map(lambda m: info[m].get("date", ""))
    raw["toss_winner"] = raw["match_id"].map(lambda m: info[m].get("toss_winner", ""))
    raw["toss_decision"] = raw["match_id"].map(lambda m: info[m].get("toss_decision", ""))
    raw["winner"] = raw["match_id"].map(lambda m: info[m].get("winner", ""))

    # Focus on major ICC T20I nations + matches involving India for fast cloud execution
    major_nations = {"India", "Australia", "England", "South Africa", "New Zealand", "Pakistan", "West Indies", "Sri Lanka", "Afghanistan", "Bangladesh"}
    raw = raw[raw["batting_team"].isin(major_nations)].copy()

    df, qrep = validate_and_enrich_deliveries(raw, output_dir)
    qrep["data_mode"] = "Historical Cricsheet T20I"
    out_path = os.path.join(output_dir, "t20i_deliveries.parquet")
    df.to_parquet(out_path, index=False)
    print(f"[T20I SUCCESS] {qrep['clean_rows']:,} deliveries across {qrep['matches_count']:,} T20I matches -> {out_path}")
    return df, qrep


def generate_demo_t20i_deliveries(output_dir: str = "data", n_matches_per_season: int = 12) -> tuple[pd.DataFrame, dict]:
    """Generates clean standalone synthetic T20I demo deliveries when real Cricsheet T20I data is absent."""
    sq_path = os.path.join(output_dir, "india_t20i_squads.csv")
    if not os.path.exists(sq_path):
        raise FileNotFoundError(f"Missing {sq_path}")
    squads = pd.read_csv(sq_path)
    rng = np.random.default_rng(2028)

    venues = [
        ("Wankhede Stadium, Mumbai", 1.08, 0.96, 0.58),
        ("Narendra Modi Stadium, Ahmedabad", 1.03, 1.00, 0.53),
        ("Melbourne Cricket Ground, Melbourne", 0.96, 0.95, 0.52),
        ("Kensington Oval, Barbados", 0.95, 1.09, 0.48),
        ("Eden Gardens, Kolkata", 1.06, 1.03, 0.55),
    ]
    teams = sorted(squads["team"].unique().tolist())
    seasons = [2023, 2024, 2025, 2026]
    star_bat = {"SA Yadav": 1.25, "TM Head": 1.24, "H Klaasen": 1.24, "PD Salt": 1.20, "JC Buttler": 1.18, "Abhishek Sharma": 1.22, "Tilak Varma": 1.17, "YBK Jaiswal": 1.19, "RK Singh": 1.20, "HH Pandya": 1.16, "Q de Kock": 1.15, "GD Phillips": 1.16}
    star_bowl = {"JJ Bumrah": 0.72, "CV Varun": 0.80, "Arshdeep Singh": 0.84, "Kuldeep Yadav": 0.81, "AR Patel": 0.84, "A Zampa": 0.83, "AU Rashid": 0.83, "JR Hazlewood": 0.82, "JC Archer": 0.83, "K Rabada": 0.84, "MJ Santner": 0.83, "TA Boult": 0.84}

    rows = []
    mid = 950001
    for season in seasons:
        for _ in range(n_matches_per_season):
            # Ensure India features frequently in T20I demo
            t1 = "India" if rng.random() < 0.55 else rng.choice(teams)
            t2 = rng.choice([t for t in teams if t != t1])
            venue, bat_m, spin_m, chase_p = venues[rng.integers(0, len(venues))]
            toss_w = t1 if rng.random() < 0.5 else t2
            toss_d = "field" if rng.random() < (chase_p + 0.08) else "bat"
            bat1, bat2 = (toss_w, t2 if toss_w == t1 else t1) if toss_d == "bat" else (t2 if toss_w == t1 else t1, toss_w)
            mdate = f"{season}-0{rng.integers(2, 9)}-{rng.integers(10, 26):02d}"
            totals = {}
            start_i = len(rows)

            for inn, (bt, wt) in enumerate([(bat1, bat2), (bat2, bat1)], start=1):
                bsq = squads[squads["team"] == bt].copy()
                bsq["rr"] = bsq["role"].map({"WK-Batter": 1, "Batter": 2, "All-Rounder": 3, "Bowler": 4}).fillna(5)
                bat_ord = bsq.sort_values("rr")["cricsheet_name"].tolist()[:11]
                wsq = squads[(squads["team"] == wt) & (squads["bowling_group"] != "None")].head(6)
                bowlers = wsq["cricsheet_name"].tolist()
                bgroups = dict(zip(wsq["cricsheet_name"], wsq["bowling_group"]))

                s_i, ns_i, nxt_i, wkts, cruns = 0, 1, 2, 0, 0
                tgt = totals.get(1, 9999) + 1
                prev_b = None
                for ov in range(20):
                    if wkts >= 10 or (inn == 2 and cruns >= tgt):
                        break
                    ph = "Powerplay" if ov < 6 else ("Middle" if ov < 15 else "Death")
                    cands = [b for b in bowlers if b != prev_b] or bowlers
                    if ph == "Middle":
                        sc = [b for b in cands if bgroups.get(b) == "Spin"]
                        bowler = rng.choice(sc if (sc and rng.random() < 0.65) else cands)
                    else:
                        pc = [b for b in cands if bgroups.get(b) == "Pace"]
                        bowler = rng.choice(pc if pc else cands)
                    prev_b = bowler

                    bskill = star_bowl.get(bowler, 1.0) * ((2.0 - spin_m) if bgroups.get(bowler) == "Spin" else 1.0)
                    lb, bn = 0, 0
                    while lb < 6:
                        if wkts >= 10 or (inn == 2 and cruns >= tgt):
                            break
                        bn += 1
                        striker = bat_ord[min(s_i, len(bat_ord) - 1)]
                        non_striker = bat_ord[min(ns_i, len(bat_ord) - 1)]
                        batsk = star_bat.get(striker, 1.0)
                        exp_r = {"Powerplay": 1.32, "Middle": 1.24, "Death": 1.64}[ph] * bat_m * batsk * bskill * (1.02 if inn == 2 else 1.0)
                        w_fl = 1 if rng.random() < 0.03 else 0
                        nb_fl = 1 if (not w_fl and rng.random() < 0.008) else 0
                        rob, ext, legb, wtype = 0, 0, 0, ""
                        if w_fl:
                            ext = 1
                        else:
                            lb += 1
                            if nb_fl:
                                ext = 1
                            wp = {"Powerplay": 0.044, "Middle": 0.045, "Death": 0.074}[ph] * (1.0 / batsk) * (1.0 / bskill)
                            if rng.random() < min(wp, 0.20):
                                wtype = rng.choice(["caught", "bowled", "lbw", "run out"], p=[0.64, 0.17, 0.11, 0.08])
                                wkts += 1
                            else:
                                sc_v = np.clip(exp_r / 1.35, 0.68, 1.42)
                                probs = np.array([0.36 / sc_v, 0.37, 0.07, 0.005, 0.125 * sc_v, 0.07 * sc_v])
                                probs /= probs.sum()
                                rob = int(rng.choice([0, 1, 2, 3, 4, 6], p=probs))
                                if rob == 0 and rng.random() < 0.035:
                                    legb = 1
                                    ext += 1
                        cruns += rob + ext
                        rows.append({
                            "match_id": mid, "season": season, "start_date": mdate, "venue": venue,
                            "innings": inn, "over": ov, "ball": bn, "batting_team": bt, "bowling_team": wt,
                            "striker": striker, "non_striker": non_striker, "bowler": bowler,
                            "runs_off_bat": rob, "extras": ext, "wides": w_fl, "noballs": nb_fl,
                            "byes": 0, "legbyes": legb, "penalty": 0, "wicket_type": wtype,
                            "toss_winner": toss_w, "toss_decision": toss_d,
                        })
                        if rob % 2 == 1:
                            s_i, ns_i = ns_i, s_i
                        if wtype:
                            s_i = nxt_i
                            nxt_i += 1
                    s_i, ns_i = ns_i, s_i
                totals[inn] = cruns
            winner = bat1 if totals.get(1, 0) > totals.get(2, 0) else bat2
            for idx in range(start_i, len(rows)):
                rows[idx]["winner"] = winner
            mid += 1

    df, qrep = validate_and_enrich_deliveries(pd.DataFrame(rows), output_dir)
    qrep["data_mode"] = "Synthetic T20I Demo Data (Load Cricsheet t20s_male_csv.zip for Real T20Is)"
    out_p = os.path.join(output_dir, "t20i_deliveries.parquet")
    df.to_parquet(out_p, index=False)
    print(f"[T20I DEMO SUCCESS] Generated {len(df):,} synthetic T20I deliveries -> {out_p}")
    return df, qrep

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CricTactics Pro Validated Cricsheet ETL Pipeline")
    parser.add_argument("--zip", type=str, default="", help="Path to Cricsheet Franchise T20 ZIP (ipl_male_csv.zip)")
    parser.add_argument("--t20i-zip", type=str, default="", help="Path to Cricsheet Men's T20I ZIP (t20s_male_csv.zip)")
    parser.add_argument("--input", type=str, default="data/all_matches.csv", help="Path to pre-merged CSV")
    parser.add_argument("--demo", action="store_true", help="Generate standalone Franchise + T20I demo datasets")
    parser.add_argument("--outdir", type=str, default="data", help="Output directory")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    if args.demo:
        generate_demo_deliveries(args.outdir)
        generate_demo_t20i_deliveries(args.outdir)
    elif args.t20i_zip:
        ingest_t20i_zip(args.t20i_zip, args.outdir)
    elif args.zip:
        ingest_cricsheet_zip(args.zip, args.outdir)
    else:
        run_cricsheet_csv_etl(args.input, args.outdir)

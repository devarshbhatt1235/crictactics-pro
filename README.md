# End-to-End T20 Cricket Decision-Support System (`CricTactics Pro`)

[![CI Tests](https://img.shields.io/badge/tests-22%20passing-22C55E?style=flat-square)](#automated-tests)
[![Python](https://img.shields.io/badge/Python-3.11-1F6FEB?style=flat-square)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/App-CricTactics%20Pro-F5B301?style=flat-square)](app.py)

> An independent decision-support tool that recommends playing XIs, bowling plans and opposition matchups from ball-by-ball data, while the coach keeps the final call.

*Independent project. Not affiliated with the IPL, BCCI or any franchise. Built on open Cricsheet data.*

---

## 1. The Problem
Most public cricket dashboards stop at raw career averages and static charts. During actual match preparation or auction meetings, coaches and analysts need answers to four concrete operational questions:
1. **Opposition & Matchups:** Which bowling styles and matchups genuinely exploit the next opponent once small-sample luck is filtered out?
2. **Impact XI & Squad Selection:** Who should play, in what batting order, who is the best Impact Player swap, and what happens when the coach overrides the recommendation?
3. **Phase & Death Bowling Plan:** Who should bowl the 18th over against a specific batter, and how do we allocate all 20 overs under the 4-over bowler cap?
4. **Auction Recruitment:** Which realistic, budget-feasible signing bundle closes our biggest squad gaps?

**CricTactics Pro** answers these questions directly, explains every pick and bench omission in plain English, validates manual overrides against competition rules, and exports 1-page printable **Coach Memos**.

---

## 2. Three Key Validation & Backtest Results
All models are evaluated chronologically on **unseen future matches** (zero delivery-level or venue-prior leakage). Run the **Backtests & Model Audit** page on your Cricsheet archive to inspect live metrics for your exact season window:

| Evaluation Check | Method | What It Verifies |
| :--- | :--- | :--- |
| **Win-Probability Calibration** | Chronological 80/20 match split comparing **HistGradientBoosting** vs. **Logistic Regression** vs. **Naive 0.50** (with venue par, toss, dew proxy & pitch-spin index) | Reports held-out Brier score, 95% match-clustered bootstrap CI, Log Loss, reliability diagram, and automatically keeps simpler Logistic Regression if HGB Brier gain < 0.003. |
| **Squad Selector Backtest** | Scores players strictly on prior seasons, recommends top-11 XIs on unseen matches, and compares overlap against actual XIs fielded | Reports mean XI overlap %, win rate of high-overlap vs. low-overlap lineups, and surfaces honest failure cases where high-alignment teams lost. |
| **Auction Value Backtest** | Ranks candidates by prior-season Value-per-₹Cr and evaluates realized next-season `RAR + RSAR` | Compares model bundles against naive highest-price stars and 200 random budget-feasible bundles. |

---

## 3. Core Architecture
* **3 Focused Hero Pages (`app.py`):** (1) **Opposition & Matchups**, (2) **Impact XI & Squad Studio** (human-in-the-loop swaps, batting-order editor, locks/exclusions, workload flags, Impact Player scenarios), and (3) **Phase & Death Bowling Plan** (over-specific bowler recommender + manual 20-over editor), each with a **Print Coach Memo** button.
* **Dual Competition Modes:** Switch between **Franchise T20 (2027 Snapshot)** and **India T20I / ICC Scouting Mode** (supports Cricsheet `t20s_male_csv.zip`).
* **Advanced Modules:** Backtests & Model Audit, Player 360° & Rolling Form (`5/10/20` innings), Venue & Toss Lab, Auction Knapsack (with 3 alternative bundles & shortlist locks), Post-Match Review, and 1-click **Mumbai Indians Wankhede Case Study** export.
* **Zero-Database Cloud Design:** Saved scenarios and post-match notes run in `st.session_state` with portable `.json` export/import—ready for 1-click deployment on Streamlit Community Cloud.

---

## 4. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ingest real Cricsheet data (Franchise T20 and/or Men's T20I)
python -m src.etl_pipeline --zip "C:\path\to\ipl_male_csv.zip"
python -m src.etl_pipeline --t20i-zip "C:\path\to\t20s_male_csv.zip"

# (Or generate clean standalone demo data without downloading Cricsheet first)
python -m src.etl_pipeline --demo

# 3. Run all 22 automated tests
pytest -v
# or: python -m unittest discover -s tests -v

# 4. Launch CricTactics Pro
streamlit run app.py
```

---

## 5. Data Sources, Citations & Dates
* **Ball-by-Ball Match Logs:** [Cricsheet](https://cricsheet.org/) open cricket datasets (Franchise T20 & Men's T20I). Bowler-conceded runs exclude byes, leg-byes, and penalty runs; run-outs and retired-hurt dismissals are separated from bowler wickets; Super Overs are excluded and logged.
* **2027 Franchise Squads & Purses (`data/ipl_2027_squads.csv`, `data/ipl_2027_purses.csv`):** Dated retention/trade snapshot (verified `2026-11-18`; verify against official releases before operational use).
* **Curated 62-Player Auction Shortlist (`data/ipl_2027_auction_shortlist.csv`):** Dated analyst shortlist of notable released/registered candidates (verified `2026-11-20`) — **not** the complete official auction register. All `Low / Mid / High` price ranges are **analyst estimates**, not official bids.
* **India & ICC T20I Core Registry (`data/india_t20i_squads.csv`):** Curated T20I player pool (verified `2026-11-20`).

---

## 6. Known Limitations
Naming what the data cannot measure is essential for trustworthy cricket analysis:
1. **No ball-tracking or line-and-length data:** Cricsheet does not include Hawk-Eye pitch maps, bowling release speeds, seam movement, or turn degrees.
2. **No fielding metrics:** Dropped catches, misfields, and boundary runs saved are absent from delivery logs.
3. **No medical or GPS fitness feeds:** Workload and availability flags (`Monitor Workload`, `International Clash`, `Doubtful`) are manual staff inputs, not injury predictions.
4. **Observational dew proxy:** Second-innings spin economy shifts reflect historical venue patterns, not live stadium humidity or ground moisture readings.

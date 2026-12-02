import json
from datetime import datetime, timezone
import pandas as pd


def create_scenario_record(
    existing_scenarios: list[dict],
    scenario_name: str,
    team: str,
    opponent: str,
    venue: str,
    match_date: str,
    status: str,
    actor: str,
    override_reason: str,
    override_notes: str,
    ai_xi: list[str],
    edited_xi: list[str],
    locked_players: list[str],
    bowling_plan: list[dict],
    validation_summary: dict,
    metrics_diff: dict,
    data_version: str,
    model_version: str,
) -> dict:
    """Creates a structured, versioned scenario decision record (zero database required)."""
    next_id = max([int(s.get("id", 0)) for s in existing_scenarios], default=0) + 1
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return {
        "id": next_id,
        "scenario_name": scenario_name.strip() or f"{team} vs {opponent} Plan",
        "team": team,
        "opponent": opponent,
        "venue": venue,
        "match_date": str(match_date),
        "status": status,
        "actor": actor.strip() or "Analyst",
        "override_reason": override_reason,
        "override_notes": override_notes.strip(),
        "ai_xi": list(ai_xi),
        "edited_xi": list(edited_xi),
        "locked_players": list(locked_players),
        "bowling_plan": list(bowling_plan),
        "validation": dict(validation_summary),
        "metrics_diff": dict(metrics_diff),
        "data_version": data_version,
        "model_version": model_version,
        "created_at": now_iso,
    }


def scenarios_to_dataframe(scenarios: list[dict]) -> pd.DataFrame:
    if not scenarios:
        return pd.DataFrame()
    rows = []
    for s in reversed(scenarios):
        diff = s.get("metrics_diff", {})
        rows.append({
            "ID": s["id"],
            "Scenario Name": s["scenario_name"],
            "Franchise": s["team"],
            "Opponent": s["opponent"],
            "Venue": s["venue"].split(",")[0],
            "Status": s["status"],
            "Actor": s["actor"],
            "Override Reason": s["override_reason"],
            "Win Prob Shift": f"{diff.get('wp_delta_pct', 0):+.1f}%",
            "Saved At": s["created_at"],
        })
    return pd.DataFrame(rows)


def create_post_match_note(
    existing_notes: list[dict],
    match_id: str,
    match_label: str,
    opponent: str,
    tag: str,
    actor: str,
    note_text: str,
) -> dict:
    next_id = max([int(n.get("id", 0)) for n in existing_notes], default=0) + 1
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return {
        "id": next_id,
        "match_id": str(match_id),
        "match_label": match_label,
        "opponent": opponent,
        "tag": tag,
        "actor": actor.strip() or "Analyst",
        "note_text": note_text.strip(),
        "created_at": now_iso,
    }


def export_workspace_json(scenarios: list[dict], notes: list[dict]) -> str:
    """Exports all saved scenarios and post-match learnings to a single portable JSON file."""
    payload = {
        "schema": "ipl_war_room_workspace_v3",
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "scenarios": scenarios,
        "post_match_notes": notes,
    }
    return json.dumps(payload, indent=2)


def import_workspace_json(raw_json_str: str) -> tuple[bool, str, list[dict], list[dict]]:
    """Validates and parses a previously exported workspace JSON snapshot."""
    try:
        data = json.loads(raw_json_str)
        if not isinstance(data, dict) or "scenarios" not in data:
            return False, "Invalid workspace file: missing `scenarios` key.", [], []
        scenarios = data.get("scenarios", [])
        notes = data.get("post_match_notes", [])
        if not isinstance(scenarios, list) or not isinstance(notes, list):
            return False, "Invalid workspace file: `scenarios` and `post_match_notes` must be lists.", [], []
        return True, f"Imported {len(scenarios)} scenario(s) and {len(notes)} post-match learning(s).", scenarios, notes
    except Exception as exc:
        return False, f"Failed to parse JSON workspace: {exc}", [], []

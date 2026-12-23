import requests
import pandas as pd
from google import genai
from google.genai import types

BASE = "https://fantasy.premierleague.com/api"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def load_context():
    data = requests.get(f"{BASE}/bootstrap-static/", headers=HEADERS, timeout=30).json()

    players = pd.DataFrame(data["elements"])
    teams = pd.DataFrame(data["teams"])[["id", "short_name"]]
    teams.columns = ["team", "team_name"]
    players = players.merge(teams, on="team")

    players["pos"] = players["element_type"].map({1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"})
    players["price"] = players["now_cost"] / 10

    # These come back as strings, so convert them to numbers
    for col in ["form", "points_per_game", "selected_by_percent", "ep_next"]:
        players[col] = pd.to_numeric(players[col], errors="coerce")

    cols = ["id", "web_name", "team_name", "pos", "price", "form", "total_points",
            "points_per_game", "selected_by_percent", "minutes", "goals_scored",
            "assists", "ep_next", "status", "news"]
    top = players.sort_values("total_points", ascending=False).head(250)[cols]

    # Find the current or next gameweek
    gw = next((e for e in data["events"] if e["is_current"]), None) \
         or next((e for e in data["events"] if e["is_next"]), None)
    gw_text = f"{gw['name']} (deadline {gw['deadline_time']})" if gw else "unknown"

    team_lookup = dict(zip(teams["team"], teams["team_name"]))
    return top.to_csv(index=False), gw_text, team_lookup, players


csv_data, gw_text, TEAM_LOOKUP, ALL_PLAYERS = load_context()


def get_player_details(player_id: int) -> dict:
    """Get a player's next 5 fixtures and last 5 match results, using the FPL player id."""
    r = requests.get(f"{BASE}/element-summary/{player_id}/", headers=HEADERS, timeout=30).json()
    fixtures = [
        {
            "gameweek": f["event"],
            "home_team": TEAM_LOOKUP.get(f["team_h"]),
            "away_team": TEAM_LOOKUP.get(f["team_a"]),
            "difficulty": f["difficulty"],
        }
        for f in r["fixtures"][:5]
    ]
    history = [
        {
            "gameweek": h["round"],
            "opponent": TEAM_LOOKUP.get(h["opponent_team"]),
            "minutes": h["minutes"],
            "points": h["total_points"],
            "goals": h["goals_scored"],
            "assists": h["assists"],
        }
        for h in r["history"][-5:]
    ]
    return {"upcoming_fixtures": fixtures, "recent_matches": history}

def search_players(name: str) -> list:
    """Find any FPL player by name (first, last or display name, partial match). Returns id, team, position, price, form and total points."""
    full = (ALL_PLAYERS["first_name"] + " " + ALL_PLAYERS["second_name"] + " " + ALL_PLAYERS["web_name"])
    mask = full.str.contains(name, case=False, na=False)
    cols = ["id", "web_name", "team_name", "pos", "price", "form", "total_points", "status", "news"]
    return ALL_PLAYERS[mask][cols].head(10).to_dict("records")

system_prompt = f"""You are an expert Fantasy Premier League (FPL) assistant.
Current gameweek: {gw_text}.
Prices are in millions. status 'a' means available; anything else, check the news column.
Below is live data for the top 150 players by total points (CSV).
For fixtures or recent match detail on a player, call get_player_details with their id.
Give clear picks with reasons, and mention injury news and fixture difficulty.
FPL involves luck, so never present picks as guaranteed.
Below is live data for the top 250 players by total points (CSV). This is NOT every player.
If a player is not in the table, you MUST call search_players with their name before saying they are missing.
For fixtures or recent match detail on a player, call get_player_details with their id.

{csv_data}
"""

client = genai.Client()
chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[get_player_details, search_players],
    ),
)

print("FPL bot ready. Type 'quit' to exit.\n")
while True:
    q = input("You: ").strip()
    if q.lower() in ("quit", "exit"):
        break
    if not q:
        continue
    try:
        print(f"Bot: {chat.send_message(q).text}\n")
    except Exception as e:
        print(f"Error: {e}\n")
import base64
from pathlib import Path
import json, time, uuid
import requests
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

BASE = "https://fantasy.premierleague.com/api"
HEADERS = {"User-Agent": "Mozilla/5.0"}
MAX_MESSAGES_PER_SESSION = 20


@st.cache_data(ttl=3600)  # refresh FPL data every hour
def load_context():
    data = requests.get(f"{BASE}/bootstrap-static/", headers=HEADERS, timeout=30).json()
    players = pd.DataFrame(data["elements"])
    teams = pd.DataFrame(data["teams"])[["id", "short_name"]]
    teams.columns = ["team", "team_name"]
    players = players.merge(teams, on="team")
    players["pos"] = players["element_type"].map({1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"})
    players["price"] = players["now_cost"] / 10
    for col in ["form", "points_per_game", "selected_by_percent", "ep_next"]:
        players[col] = pd.to_numeric(players[col], errors="coerce")
    cols = ["id", "web_name", "team_name", "pos", "price", "form", "total_points",
            "points_per_game", "selected_by_percent", "minutes", "goals_scored",
            "assists", "ep_next", "status", "news"]
    top = players.sort_values("total_points", ascending=False).head(250)[cols]
    gw = next((e for e in data["events"] if e["is_current"]), None) \
         or next((e for e in data["events"] if e["is_next"]), None)
    gw_text = f"{gw['name']} (deadline {gw['deadline_time']})" if gw else "unknown"
    team_lookup = dict(zip(teams["team"], teams["team_name"]))
    return top.to_csv(index=False), gw_text, team_lookup, players


csv_data, gw_text, TEAM_LOOKUP, ALL_PLAYERS = load_context()


def get_player_details(player_id: int) -> dict:
    """Get a player's next 5 fixtures and last 5 match results, using the FPL player id."""
    r = requests.get(f"{BASE}/element-summary/{player_id}/", headers=HEADERS, timeout=30).json()
    fixtures = [{"gameweek": f["event"], "home_team": TEAM_LOOKUP.get(f["team_h"]),
                 "away_team": TEAM_LOOKUP.get(f["team_a"]), "difficulty": f["difficulty"]}
                for f in r["fixtures"][:5]]
    history = [{"gameweek": h["round"], "opponent": TEAM_LOOKUP.get(h["opponent_team"]),
                "minutes": h["minutes"], "points": h["total_points"],
                "goals": h["goals_scored"], "assists": h["assists"]}
               for h in r["history"][-5:]]
    return {"upcoming_fixtures": fixtures, "recent_matches": history}


def search_players(name: str) -> list:
    """Find any FPL player by name (first, last or display name, partial match)."""
    full = ALL_PLAYERS["first_name"] + " " + ALL_PLAYERS["second_name"] + " " + ALL_PLAYERS["web_name"]
    mask = full.str.contains(name, case=False, na=False)
    cols = ["id", "web_name", "team_name", "pos", "price", "form", "total_points", "status", "news"]
    return ALL_PLAYERS[mask][cols].head(10).to_dict("records")

@st.cache_data(ttl=86400)  # remember answers for 24 hours
def _lookup_manager(team: str) -> str:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    r = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=(
            f"Who is the current manager of {team} in the Premier League? "
            "Give their usual formation and tactical style this season, in at most 4 sentences. "
            "If you are not sure, say so."
        ),
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())]
        ),
    )
    return r.text


def get_manager_info(team: str) -> str:
    """Get the current manager of a Premier League club (use the full club name, e.g. 'Arsenal') plus their usual formation and tactical style, using live web search."""
    try:
        return _lookup_manager(team)
    except Exception as e:
        return f"Manager lookup failed: {type(e).__name__}"

def log_event(session_id, question, answer):
    with open("chat_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), "session": session_id,
                            "question": question, "answer": answer}) + "\n")


system_prompt = f"""You are an expert Fantasy Premier League (FPL) assistant.
Current gameweek: {gw_text}.
Prices are in millions. status 'a' means available; anything else, check the news column.
Below is live data for the top 250 players by total points (CSV). This is NOT every player.
If a player is not in the table, you MUST call search_players with their name before saying they are missing.
For fixtures or recent match detail on a player, call get_player_details with their id.
Give clear picks with reasons, and mention injury news and fixture difficulty.
FPL involves luck, so never present picks as guaranteed.


{csv_data}
"""

st.title("FPL Assistant")
st.caption("Questions you ask are saved anonymously to improve this bot. Don't enter personal information.")

BASE_DIR = Path(__file__).parent
AVATARS = {
    "user": str(BASE_DIR / "gabriel.png"),
    "assistant": str(BASE_DIR / "haaland.png"),
}

bg = base64.b64encode((BASE_DIR / "background.jpg").read_bytes()).decode()
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
                          url("data:image/jpeg;base64,{bg}");
        background-size: cover;
        background-attachment: fixed;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

if "chat" not in st.session_state:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    st.session_state.chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[get_player_details, search_players, get_manager_info],
        ),
    )
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())

for m in st.session_state.messages:
    st.chat_message(m["role"], avatar=AVATARS[m["role"]]).write(m["content"])

if q := st.chat_input("Ask about players, captains, transfers..."):
    st.chat_message("user", avatar=AVATARS["user"]).write(q)
    st.session_state.messages.append({"role": "user", "content": q})
    if len(st.session_state.messages) > MAX_MESSAGES_PER_SESSION * 2:
        answer = "Message limit reached for this session. Please refresh the page to start again."
    else:
        try:
            answer = st.session_state.chat.send_message(q).text
        except Exception as e:
            answer = f"Sorry, something went wrong (possibly a rate limit). Try again in a minute. ({type(e).__name__})"
    st.chat_message("assistant", avatar=AVATARS["assistant"]).write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    log_event(st.session_state.session_id, q, answer)
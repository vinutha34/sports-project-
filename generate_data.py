"""
generate_data.py
================
Generates a realistic synthetic IPL dataset (matches.csv + deliveries.csv)
modelled on the Kaggle IPL dataset schema (Manas Dattatray / Rohan Rao).

Run once before anything else:
    python generate_data.py
"""

import random
import pandas as pd
import numpy as np
from pathlib import Path

random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TEAMS = [
    "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore",
    "Kolkata Knight Riders", "Delhi Capitals", "Punjab Kings",
    "Rajasthan Royals", "Sunrisers Hyderabad", "Lucknow Super Giants",
    "Gujarat Titans",
]

VENUES = [
    "Wankhede Stadium, Mumbai",
    "M. A. Chidambaram Stadium, Chennai",
    "M. Chinnaswamy Stadium, Bangalore",
    "Eden Gardens, Kolkata",
    "Arun Jaitley Stadium, Delhi",
    "Punjab Cricket Association Stadium, Mohali",
    "Sawai Mansingh Stadium, Jaipur",
    "Rajiv Gandhi International Stadium, Hyderabad",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
    "Narendra Modi Stadium, Ahmedabad",
    "DY Patil Stadium, Navi Mumbai",
    "Brabourne Stadium, Mumbai",
]

TOSS_DECISIONS = ["bat", "field"]
RESULT_TYPES   = ["runs", "wickets", "tie", "no result"]

BATSMEN = [
    "V Kohli", "R Sharma", "S Dhawan", "DA Warner", "KL Rahul",
    "AB de Villiers", "MS Dhoni", "SK Raina", "RG Sharma", "F du Plessis",
    "JC Buttler", "KA Pollard", "Hardik Pandya", "RR Pant", "SR Watson",
    "GJ Maxwell", "CH Gayle", "DR Smith", "AT Rayudu", "Q de Kock",
    "SS Iyer", "RV Uthappa", "SA Yadav", "PBB Rajapaksa", "SW Billings",
    "MM Ali", "KD Karthik", "SN Thakur", "NT Broom", "DJ Hooda",
]

BOWLERS = [
    "JJ Bumrah", "DJ Bravo", "SP Narine", "RA Jadeja", "YS Chahal",
    "B Kumar", "MM Sharma", "A Nehra", "R Ashwin", "PP Chawla",
    "Rashid Khan", "K Rabada", "T Natarajan", "MA Starc", "P Krishna",
    "HV Patel", "Mohammed Siraj", "Arshdeep Singh", "AJ Tye", "SW Tait",
]

DISMISSAL_KINDS = [
    "caught", "bowled", "lbw", "run out", "stumped",
    "caught and bowled", "hit wicket", None, None, None,   # extra Nones → more dot balls
]

SEASONS = list(range(2008, 2024))

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def toss_winner(t1: str, t2: str) -> str:
    return random.choice([t1, t2])


def pick_winner(t1: str, t2: str, toss: str, decision: str) -> tuple[str, str, int]:
    """Return (winner, result_type, margin)."""
    r = random.random()
    if r < 0.04:
        return "tie", "tie", 0
    if r < 0.05:
        return "no result", "no result", 0
    winner = random.choice([t1, t2])
    result = random.choice(["runs", "wickets"])
    margin = random.randint(1, 50) if result == "runs" else random.randint(1, 10)
    return winner, result, margin


def player_of_match() -> str:
    return random.choice(BATSMEN + BOWLERS)


def umpire() -> str:
    umpires = [
        "Aleem Dar", "Kumar Dharmasena", "Marais Erasmus", "Rod Tucker",
        "Paul Reiffel", "Ian Gould", "Bruce Oxenford", "S Ravi",
        "Nitin Menon", "CK Nandan", "Anil Chaudhary", "VK Sharma",
    ]
    return random.choice(umpires)


# ---------------------------------------------------------------------------
# Build matches.csv
# ---------------------------------------------------------------------------

def build_matches(n_per_season: int = 60) -> pd.DataFrame:
    rows = []
    match_id = 1
    for season in SEASONS:
        teams_this_season = TEAMS[:]
        for _ in range(n_per_season):
            t1, t2 = random.sample(teams_this_season, 2)
            toss = toss_winner(t1, t2)
            decision = random.choice(TOSS_DECISIONS)
            winner, result, margin = pick_winner(t1, t2, toss, decision)
            city = random.choice(VENUES).split(",")[-1].strip()
            venue = random.choice(VENUES)
            date = pd.Timestamp(f"{season}-04-{random.randint(1, 28):02d}")
            rows.append({
                "id": match_id,
                "season": season,
                "city": city,
                "date": date.strftime("%Y-%m-%d"),
                "team1": t1,
                "team2": t2,
                "toss_winner": toss,
                "toss_decision": decision,
                "result": result,
                "dl_applied": random.choice([0, 0, 0, 1]),
                "winner": winner if winner not in ("tie", "no result") else np.nan,
                "win_by_runs": margin if result == "runs" else 0,
                "win_by_wickets": margin if result == "wickets" else 0,
                "player_of_match": player_of_match() if winner not in ("tie", "no result") else np.nan,
                "venue": venue,
                "umpire1": umpire(),
                "umpire2": umpire(),
            })
            match_id += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Build deliveries.csv
# ---------------------------------------------------------------------------

def simulate_innings(match_id: int, batting_team: str, bowling_team: str,
                     innings: int, target: int | None = None) -> list[dict]:
    """Simulate a T20 innings ball-by-ball."""
    rows = []
    total_runs = 0
    wickets = 0
    over_num = 0
    batting_order = random.sample(BATSMEN, 11)
    batting_idx = 0
    striker = batting_order[batting_idx]; batting_idx += 1
    non_striker = batting_order[batting_idx]; batting_idx += 1

    for over in range(20):
        bowler = random.choice(BOWLERS)
        ball_in_over = 0
        legal_balls = 0
        while legal_balls < 6:
            over_num = over + 1
            # Decide delivery outcome
            wide  = random.random() < 0.04
            noball = (not wide) and random.random() < 0.02
            extra_runs = 0
            batsman_runs = 0
            wicket = False
            dismissal = None
            fielder = None

            if wide:
                extra_runs = 1
            elif noball:
                extra_runs = 1
                batsman_runs = random.choices([0,1,2,4,6], weights=[30,20,10,10,5])[0]
            else:
                legal_balls += 1
                batsman_runs = random.choices([0,1,2,3,4,6], weights=[40,22,8,1,15,6])[0]
                # wicket probability increases with over depth
                wicket_prob = 0.055 + (over / 20) * 0.02
                if random.random() < wicket_prob and wickets < 10:
                    wicket = True
                    dismissal = random.choice([k for k in DISMISSAL_KINDS if k is not None])
                    fielder = random.choice(BATSMEN) if dismissal in ("caught", "run out", "stumped", "caught and bowled") else np.nan

            total_delivery_runs = batsman_runs + extra_runs
            total_runs += total_delivery_runs

            rows.append({
                "match_id": match_id,
                "inning": innings,
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "over": over,
                "ball": ball_in_over + 1,
                "batsman": striker,
                "non_striker": non_striker,
                "bowler": bowler,
                "is_super_over": 0,
                "wide_runs": extra_runs if wide else 0,
                "bye_runs": 0,
                "legbye_runs": 0,
                "noball_runs": extra_runs if noball else 0,
                "penalty_runs": 0,
                "batsman_runs": batsman_runs,
                "extra_runs": extra_runs,
                "total_runs": total_delivery_runs,
                "player_dismissed": striker if wicket else np.nan,
                "dismissal_kind": dismissal if wicket else np.nan,
                "fielder": fielder if wicket else np.nan,
            })

            ball_in_over += 1

            if wicket:
                wickets += 1
                if batting_idx < 11:
                    striker = batting_order[batting_idx]; batting_idx += 1
                else:
                    break  # all out

            # rotate strike on odd runs
            if batsman_runs % 2 == 1:
                striker, non_striker = non_striker, striker

            # second innings: check if target achieved
            if target and total_runs >= target:
                return rows

        if wickets >= 10:
            break

    return rows


def build_deliveries(matches_df: pd.DataFrame) -> pd.DataFrame:
    all_rows = []
    for _, row in matches_df.iterrows():
        mid = row["id"]
        t1, t2 = row["team1"], row["team2"]
        # Decide which team bats first based on toss
        if row["toss_decision"] == "bat":
            bat1, bowl1 = row["toss_winner"], (t2 if row["toss_winner"] == t1 else t1)
        else:
            bowl1 = row["toss_winner"]
            bat1  = t2 if row["toss_winner"] == t1 else t1

        inn1 = simulate_innings(mid, bat1, bowl1, 1)
        inn1_total = sum(d["total_runs"] for d in inn1)
        inn2 = simulate_innings(mid, bowl1, bat1, 2, target=inn1_total + 1)
        all_rows.extend(inn1)
        all_rows.extend(inn2)

        if mid % 100 == 0:
            print(f"  Generated deliveries for match {mid} …")

    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    out = Path("data")
    out.mkdir(exist_ok=True)

    print("Building matches …")
    matches = build_matches(n_per_season=60)
    matches.to_csv(out / "matches.csv", index=False)
    print(f"  Saved {len(matches)} matches → data/matches.csv")

    print("Building deliveries (this takes ~30 s) …")
    deliveries = build_deliveries(matches)
    deliveries.to_csv(out / "deliveries.csv", index=False)
    print(f"  Saved {len(deliveries)} deliveries → data/deliveries.csv")

    print("\nDone! Sample matches:")
    print(matches.head(3).to_string())

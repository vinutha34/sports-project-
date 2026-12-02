"""
analysis.py
===========
Full exploratory data analysis of the IPL dataset.

Produces 15+ publication-quality plots saved to plots/
and prints a detailed statistical summary to the console.

Run:
    python analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
sns.set_theme(style="darkgrid", palette="husl")
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.labelcolor": "#c9d1d9",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#c9d1d9",
    "grid.color": "#30363d",
    "axes.titlecolor": "#58a6ff",
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "legend.facecolor": "#21262d",
    "legend.edgecolor": "#30363d",
})

ACCENT = "#58a6ff"
GOLD   = "#ffd700"
RED    = "#f85149"
GREEN  = "#3fb950"


def savefig(name: str):
    path = PLOT_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor=plt.rcParams["figure.facecolor"])
    plt.close()
    print(f"  Saved -> plots/{name}.png")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv("data/matches.csv", parse_dates=["date"])
    d = pd.read_csv("data/deliveries.csv")
    return m, d


# ---------------------------------------------------------------------------
# 1. Matches per season
# ---------------------------------------------------------------------------

def plot_matches_per_season(m: pd.DataFrame):
    counts = m.groupby("season").size().reset_index(name="matches")
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(counts["season"], counts["matches"], color=ACCENT, edgecolor="#30363d")
    ax.bar_label(bars, padding=3, color="#c9d1d9", fontsize=9)
    ax.set_title("IPL Matches Per Season (2008–2023)")
    ax.set_xlabel("Season"); ax.set_ylabel("Number of Matches")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    savefig("01_matches_per_season")


# ---------------------------------------------------------------------------
# 2. Title wins per team
# ---------------------------------------------------------------------------

def plot_title_wins(m: pd.DataFrame):
    # Approximate 'title winner' = team with most wins each season
    season_winners = (
        m[m["winner"].notna()]
        .groupby(["season", "winner"])
        .size()
        .reset_index(name="wins")
        .sort_values(["season", "wins"], ascending=[True, False])
        .groupby("season")
        .first()
        .reset_index()
    )
    title_counts = season_winners["winner"].value_counts()

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = sns.color_palette("husl", len(title_counts))
    ax.barh(title_counts.index[::-1], title_counts.values[::-1], color=colors[::-1])
    ax.set_title("Season Title Counts by Team")
    ax.set_xlabel("Titles")
    for i, v in enumerate(title_counts.values[::-1]):
        ax.text(v + 0.1, i, str(v), va="center", color="#c9d1d9", fontsize=10)
    savefig("02_title_wins")


# ---------------------------------------------------------------------------
# 3. Total match wins (all matches) per team
# ---------------------------------------------------------------------------

def plot_total_wins(m: pd.DataFrame):
    wins = m["winner"].value_counts().dropna()
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = sns.color_palette("husl", len(wins))
    bars = ax.bar(wins.index, wins.values, color=colors, edgecolor="#30363d")
    ax.bar_label(bars, padding=3, color="#c9d1d9", fontsize=9)
    ax.set_title("Total Match Wins Per Team (All Seasons)")
    ax.set_xlabel("Team"); ax.set_ylabel("Wins")
    plt.xticks(rotation=30, ha="right")
    savefig("03_total_wins_per_team")


# ---------------------------------------------------------------------------
# 4. Toss decision impact
# ---------------------------------------------------------------------------

def plot_toss_impact(m: pd.DataFrame):
    toss_win_match = (m["toss_winner"] == m["winner"]).value_counts()
    labels = ["Toss winner\nalso won match", "Toss winner\nlost match"]
    colors = [GREEN, RED]
    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        toss_win_match.values, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        textprops={"color": "#c9d1d9", "fontsize": 11},
        wedgeprops={"edgecolor": "#0d1117", "linewidth": 2},
    )
    for at in autotexts:
        at.set_color("#0d1117"); at.set_fontweight("bold")
    ax.set_title("Toss Winner -> Match Winner Rate")
    savefig("04_toss_impact")


# ---------------------------------------------------------------------------
# 5. Toss decision preference
# ---------------------------------------------------------------------------

def plot_toss_decision(m: pd.DataFrame):
    pref = m["toss_decision"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(pref.index, pref.values, color=[ACCENT, GOLD], edgecolor="#30363d", width=0.5)
    ax.set_title("Toss Decision Preference")
    ax.set_ylabel("Frequency")
    for i, v in enumerate(pref.values):
        ax.text(i, v + 5, str(v), ha="center", color="#c9d1d9")
    savefig("05_toss_decision")


# ---------------------------------------------------------------------------
# 6. Win margin distribution
# ---------------------------------------------------------------------------

def plot_win_margins(m: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    runs_wins = m[m["win_by_runs"] > 0]["win_by_runs"]
    wkt_wins  = m[m["win_by_wickets"] > 0]["win_by_wickets"]
    ax1.hist(runs_wins, bins=25, color=ACCENT, edgecolor="#0d1117")
    ax1.set_title("Win Margin by Runs"); ax1.set_xlabel("Runs"); ax1.set_ylabel("Count")
    ax2.hist(wkt_wins, bins=10, color=GOLD, edgecolor="#0d1117")
    ax2.set_title("Win Margin by Wickets"); ax2.set_xlabel("Wickets"); ax2.set_ylabel("Count")
    savefig("06_win_margins")


# ---------------------------------------------------------------------------
# 7. Top batsmen (career runs)
# ---------------------------------------------------------------------------

def plot_top_batsmen(d: pd.DataFrame):
    runs = (
        d.groupby("batsman")["batsman_runs"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("flare", len(runs))
    ax.barh(runs.index[::-1], runs.values[::-1], color=colors)
    ax.set_title("Top 15 Batsmen – Career IPL Runs")
    ax.set_xlabel("Total Runs")
    for i, v in enumerate(runs.values[::-1]):
        ax.text(v + 50, i, f"{v:,}", va="center", color="#c9d1d9", fontsize=9)
    savefig("07_top_batsmen")


# ---------------------------------------------------------------------------
# 8. Top bowlers (career wickets)
# ---------------------------------------------------------------------------

def plot_top_bowlers(d: pd.DataFrame):
    wickets = (
        d[d["player_dismissed"].notna()]
        .groupby("bowler")
        .size()
        .sort_values(ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("crest", len(wickets))
    ax.barh(wickets.index[::-1], wickets.values[::-1], color=colors)
    ax.set_title("Top 15 Bowlers – Career IPL Wickets")
    ax.set_xlabel("Total Wickets")
    for i, v in enumerate(wickets.values[::-1]):
        ax.text(v + 1, i, str(v), va="center", color="#c9d1d9", fontsize=9)
    savefig("08_top_bowlers")


# ---------------------------------------------------------------------------
# 9. Average team score per season
# ---------------------------------------------------------------------------

def plot_avg_score_per_season(d: pd.DataFrame, m: pd.DataFrame):
    inn_totals = (
        d.groupby(["match_id", "inning", "batting_team"])["total_runs"]
        .sum()
        .reset_index()
    )
    inn_totals = inn_totals.merge(m[["id", "season"]], left_on="match_id", right_on="id")
    avg = inn_totals.groupby("season")["total_runs"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(avg["season"], avg["total_runs"], marker="o", color=ACCENT, linewidth=2.5)
    ax.fill_between(avg["season"], avg["total_runs"], alpha=0.15, color=ACCENT)
    ax.set_title("Average Team Score Per Season")
    ax.set_xlabel("Season"); ax.set_ylabel("Avg Runs Per Innings")
    savefig("09_avg_score_per_season")


# ---------------------------------------------------------------------------
# 10. Run rate by over (powerplay / middle / death)
# ---------------------------------------------------------------------------

def plot_run_rate_by_over(d: pd.DataFrame):
    rr = d.groupby("over")["total_runs"].mean().reset_index()
    colors = [GREEN if o < 6 else (GOLD if o < 15 else RED) for o in rr["over"]]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(rr["over"] + 1, rr["total_runs"], color=colors, edgecolor="#0d1117")
    ax.set_title("Average Runs Per Over (All Innings)")
    ax.set_xlabel("Over"); ax.set_ylabel("Avg Runs")
    ax.axvline(6.5,  color="#c9d1d9", linestyle="--", alpha=0.4, label="Powerplay end")
    ax.axvline(15.5, color="#c9d1d9", linestyle=":",  alpha=0.4, label="Death overs start")
    ax.legend()
    savefig("10_run_rate_by_over")


# ---------------------------------------------------------------------------
# 11. Dismissal type breakdown
# ---------------------------------------------------------------------------

def plot_dismissal_types(d: pd.DataFrame):
    dis = d[d["dismissal_kind"].notna()]["dismissal_kind"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("Set2", len(dis))
    ax.bar(dis.index, dis.values, color=colors, edgecolor="#0d1117")
    ax.set_title("Dismissal Type Distribution")
    ax.set_xlabel("Dismissal Kind"); ax.set_ylabel("Count")
    plt.xticks(rotation=20, ha="right")
    savefig("11_dismissal_types")


# ---------------------------------------------------------------------------
# 12. Boundary (4s & 6s) percentage per over
# ---------------------------------------------------------------------------

def plot_boundaries_by_over(d: pd.DataFrame):
    d2 = d.copy()
    d2["is_four"] = (d2["batsman_runs"] == 4).astype(int)
    d2["is_six"]  = (d2["batsman_runs"] == 6).astype(int)
    grp = d2.groupby("over")[["is_four", "is_six"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(grp["over"] + 1, grp["is_four"] * 100, marker="o", label="4s %", color=ACCENT)
    ax.plot(grp["over"] + 1, grp["is_six"]  * 100, marker="s", label="6s %", color=GOLD)
    ax.set_title("Boundary Frequency Per Over")
    ax.set_xlabel("Over"); ax.set_ylabel("% of Deliveries")
    ax.legend()
    savefig("12_boundaries_by_over")


# ---------------------------------------------------------------------------
# 13. Head-to-head win matrix (top 6 teams)
# ---------------------------------------------------------------------------

def plot_h2h_matrix(m: pd.DataFrame):
    top6 = m["winner"].value_counts().head(6).index.tolist()
    matrix = pd.DataFrame(0, index=top6, columns=top6)
    for _, row in m[m["winner"].isin(top6)].iterrows():
        w = row["winner"]
        opp = row["team2"] if row["team1"] == w else row["team1"]
        if opp in top6:
            matrix.loc[w, opp] += 1
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="YlOrRd",
                linewidths=0.5, linecolor="#0d1117", ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Head-to-Head Wins Matrix (Top 6 Teams)")
    savefig("13_h2h_matrix")


# ---------------------------------------------------------------------------
# 14. Player of the match frequency
# ---------------------------------------------------------------------------

def plot_potm(m: pd.DataFrame):
    potm = m["player_of_match"].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = sns.color_palette("rocket", len(potm))
    ax.barh(potm.index[::-1], potm.values[::-1], color=colors)
    ax.set_title("Player of the Match – Top 12 Award Winners")
    ax.set_xlabel("Awards")
    for i, v in enumerate(potm.values[::-1]):
        ax.text(v + 0.2, i, str(v), va="center", color="#c9d1d9", fontsize=10)
    savefig("14_player_of_match")


# ---------------------------------------------------------------------------
# 15. Venue win-rate for team batting first
# ---------------------------------------------------------------------------

def plot_venue_first_bat_wins(m: pd.DataFrame):
    m2 = m[m["result"].isin(["runs", "wickets"])].copy()
    m2["first_bat_won"] = (
        (m2["toss_decision"] == "bat") & (m2["toss_winner"] == m2["winner"]) |
        (m2["toss_decision"] == "field") & (m2["toss_winner"] != m2["winner"])
    )
    venue_rate = (
        m2.groupby("venue")["first_bat_won"]
        .mean()
        .sort_values()
        .tail(10) * 100
    )
    # shorten long venue names
    venue_rate.index = [v.split(",")[0][:30] for v in venue_rate.index]
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [GREEN if v > 50 else RED for v in venue_rate.values]
    ax.barh(venue_rate.index, venue_rate.values, color=colors)
    ax.axvline(50, color="#c9d1d9", linestyle="--", alpha=0.6, label="50% line")
    ax.set_title("Batting-First Win % (Top 10 Venues)")
    ax.set_xlabel("Win % when batting first")
    ax.legend()
    savefig("15_venue_first_bat")


# ---------------------------------------------------------------------------
# 16. Correlation heatmap of match-level stats
# ---------------------------------------------------------------------------

def plot_correlation(m: pd.DataFrame):
    num_cols = ["win_by_runs", "win_by_wickets", "dl_applied"]
    corr = m[num_cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, linecolor="#0d1117", ax=ax,
                vmin=-1, vmax=1)
    ax.set_title("Match Stats Correlation")
    savefig("16_correlation")


# ---------------------------------------------------------------------------
# Statistical summary
# ---------------------------------------------------------------------------

def print_summary(m: pd.DataFrame, d: pd.DataFrame):
    print("\n" + "=" * 60)
    print("  IPL DATASET — STATISTICAL SUMMARY")
    print("=" * 60)
    print(f"  Seasons covered       : {m['season'].min()} – {m['season'].max()}")
    print(f"  Total matches         : {len(m):,}")
    print(f"  Total deliveries      : {len(d):,}")
    print(f"  Total runs scored     : {d['batsman_runs'].sum():,}")
    print(f"  Total wickets         : {d['player_dismissed'].notna().sum():,}")
    print(f"  Average inning score  : {d.groupby(['match_id','inning'])['total_runs'].sum().mean():.1f}")
    print(f"  Most successful team  : {m['winner'].value_counts().idxmax()} "
          f"({m['winner'].value_counts().max()} wins)")
    print(f"  Highest run scorer    : {d.groupby('batsman')['batsman_runs'].sum().idxmax()} "
          f"({d.groupby('batsman')['batsman_runs'].sum().max():,} runs)")
    print(f"  Highest wicket-taker  : "
          f"{d[d['player_dismissed'].notna()].groupby('bowler').size().idxmax()} "
          f"({d[d['player_dismissed'].notna()].groupby('bowler').size().max()} wkts)")
    print(f"  Toss-win match-win %  : "
          f"{(m['toss_winner'] == m['winner']).mean() * 100:.1f}%")
    print(f"  Most 'bat' decisions  : {(m['toss_decision'] == 'bat').sum():,} "
          f"({(m['toss_decision'] == 'bat').mean() * 100:.1f}%)")
    print(f"  No-result matches     : {(m['result'] == 'no result').sum()}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading data …")
    m, d = load()

    print("Running analysis …")
    plot_matches_per_season(m)
    plot_title_wins(m)
    plot_total_wins(m)
    plot_toss_impact(m)
    plot_toss_decision(m)
    plot_win_margins(m)
    plot_top_batsmen(d)
    plot_top_bowlers(d)
    plot_avg_score_per_season(d, m)
    plot_run_rate_by_over(d)
    plot_dismissal_types(d)
    plot_boundaries_by_over(d)
    plot_h2h_matrix(m)
    plot_potm(m)
    plot_venue_first_bat_wins(m)
    plot_correlation(m)

    print_summary(m, d)
    print("All plots saved to plots/")

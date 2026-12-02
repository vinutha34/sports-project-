"""
Cricket Live Dashboard  -  Streamlit App
Clean light theme, simple real-world scoreboard style.

Pages: Home | Scoreboard | Batting | Bowling | Predictions

Run:
    streamlit run dashboard.py
"""

import random, json, time
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cricket Dashboard",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Light theme CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
/* White background everywhere */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main,
.block-container { background-color: #ffffff !important; color: #111111 !important; }

/* Sidebar - light grey */
[data-testid="stSidebar"] {
    background-color: #f4f4f4 !important;
}
[data-testid="stSidebar"] * { color: #111111 !important; }

/* All text */
p, span, label, div, h1, h2, h3, h4, li { color: #111111 !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #f0f7ff;
    border: 1px solid #c8dff7;
    border-radius: 10px;
    padding: 12px 16px;
}
[data-testid="metric-container"] label { color: #444 !important; font-size: 0.8rem; }
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #1a56db !important; font-size: 1.8rem; font-weight: 700;
}

/* Scoreboard card */
.score-card {
    background: #1a56db;
    color: white !important;
    border-radius: 12px;
    padding: 20px 28px;
    margin-bottom: 12px;
    text-align: center;
}
.score-card .team  { font-size: 1rem;  font-weight: 600; color: #c8dff7 !important; }
.score-card .score { font-size: 2.4rem; font-weight: 800; color: #ffffff !important; letter-spacing: 2px; }
.score-card .meta  { font-size: 0.85rem; color: #c8dff7 !important; margin-top: 4px; }

/* Match result row */
.match-row {
    display: flex; align-items: center; justify-content: space-between;
    background: #f8f9fb;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 0.9rem;
}
.match-row .teams  { font-weight: 600; color: #1a1a1a !important; }
.match-row .winner { color: #1a56db !important; font-weight: 700; }
.match-row .detail { color: #666 !important; font-size: 0.8rem; }

/* Ball circle */
.ball {
    display: inline-flex; align-items: center; justify-content: center;
    width: 34px; height: 34px; border-radius: 50%;
    font-weight: 700; font-size: 0.85rem; margin: 3px;
    color: white !important;
}

/* Table headers */
thead th { background-color: #1a56db !important; color: white !important; }

/* Tabs */
[data-baseweb="tab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR  = Path("data")
MODEL_DIR = Path("models")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    m = pd.read_csv(DATA_DIR / "matches.csv", parse_dates=["date"])
    d = pd.read_csv(DATA_DIR / "deliveries.csv")
    return m, d

@st.cache_resource(show_spinner=False)
def load_models():
    out = {}
    for name in ["match_winner_rf", "match_winner_gb",
                 "score_predictor", "win_probability_gb",
                 "label_encoder_teams"]:
        p = MODEL_DIR / f"{name}.pkl"
        if p.exists():
            out[name] = joblib.load(p)
    for mf in ["match_winner_meta", "score_predictor_meta", "win_probability_meta"]:
        p = MODEL_DIR / f"{mf}.json"
        if p.exists():
            with open(p) as f:
                out[mf] = json.load(f)
    wr = MODEL_DIR / "team_win_rates.pkl"
    if wr.exists():
        out["team_win_rates"] = joblib.load(wr)
    return out

if not (DATA_DIR / "matches.csv").exists():
    st.error("No data found. Run  python generate_data.py  first.")
    st.stop()

m, d       = load_data()
models     = load_models()
all_teams  = sorted(m["team1"].unique().tolist())
all_seasons = sorted(m["season"].unique().tolist())

# ── Plotly light theme helper ─────────────────────────────────────────────────
def light_fig(fig):
    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8f9fb",
        font_color="#111111",
        margin=dict(t=30, b=20, l=10, r=10),
    )
    fig.update_xaxes(tickfont_color="#333", title_font_color="#333", gridcolor="#e8e8e8", linecolor="#ccc")
    fig.update_yaxes(tickfont_color="#333", title_font_color="#333", gridcolor="#e8e8e8", linecolor="#ccc")
    return fig

BLUE   = "#1a56db"
GREEN  = "#1c8a3b"
RED    = "#d32f2f"
YELLOW = "#e6a817"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/8/88/Indian_Premier_League_Logo.svg", width=120)
    st.markdown("## Cricket Dashboard")
    st.markdown("---")
    page = st.radio(
        "Go to",
        ["Home", "Scoreboard", "Batting Stats", "Bowling Stats", "Predictions"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    sel_season = st.selectbox("Season", all_seasons, index=len(all_seasons) - 1)
    st.caption("IPL 2008 - 2023  |  Synthetic dataset")

mf = m[m["season"] == sel_season]   # matches for selected season

# =============================================================================
# PAGE 1 — HOME
# =============================================================================
if page == "Home":
    st.title("🏏 IPL Cricket Dashboard")
    st.markdown(f"**Season {sel_season}** overview  —  {len(mf)} matches played")
    st.markdown("---")

    # ── KPI row ──
    total_runs   = d[d["match_id"].isin(mf["id"])]["batsman_runs"].sum()
    total_wkts   = d[d["match_id"].isin(mf["id"])]["player_dismissed"].notna().sum()
    top_team     = mf["winner"].value_counts().idxmax() if mf["winner"].notna().any() else "N/A"
    top_wins     = int(mf["winner"].value_counts().max()) if mf["winner"].notna().any() else 0
    inn_avg      = (d[d["match_id"].isin(mf["id"])]
                    .groupby(["match_id", "inning"])["total_runs"].sum().mean())
    toss_pct     = (mf["toss_winner"] == mf["winner"]).mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Matches",        f"{len(mf)}")
    c2.metric("Runs Scored",    f"{total_runs:,}")
    c3.metric("Wickets Fallen", f"{total_wkts:,}")
    c4.metric("Avg Team Score", f"{inn_avg:.0f}")
    c5.metric("Toss Wins Match",f"{toss_pct:.0f}%")

    st.markdown("---")

    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.subheader("Team Wins")
        wins = mf["winner"].value_counts().reset_index()
        wins.columns = ["Team", "Wins"]
        fig = px.bar(wins, x="Team", y="Wins",
                     color="Wins", color_continuous_scale="Blues",
                     text="Wins")
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, coloraxis_showscale=False,
                          xaxis_tickangle=-30)
        st.plotly_chart(light_fig(fig), use_container_width=True)

    with col_r:
        st.subheader("Toss Decision")
        td = mf["toss_decision"].value_counts().reset_index()
        td.columns = ["Decision", "Count"]
        fig2 = px.pie(td, names="Decision", values="Count", hole=0.4,
                      color_discrete_sequence=[BLUE, YELLOW])
        fig2.update_traces(textinfo="percent+label", textfont_size=14)
        st.plotly_chart(light_fig(fig2), use_container_width=True)

    st.markdown("---")
    st.subheader("Recent Results")

    recent = mf.sort_values("date", ascending=False).head(10)
    for _, row in recent.iterrows():
        winner = row["winner"] if pd.notna(row["winner"]) else "No Result"
        if row["win_by_runs"] > 0:
            margin_txt = f"won by {int(row['win_by_runs'])} runs"
        elif row["win_by_wickets"] > 0:
            margin_txt = f"won by {int(row['win_by_wickets'])} wickets"
        else:
            margin_txt = row["result"]

        st.markdown(f"""
        <div class="match-row">
            <span class="teams">{row['team1']}  vs  {row['team2']}</span>
            <span class="winner">🏆 {winner} {margin_txt}</span>
            <span class="detail">{row['date'].strftime('%d %b %Y')}</span>
        </div>""", unsafe_allow_html=True)

# =============================================================================
# PAGE 2 — SCOREBOARD
# =============================================================================
elif page == "Scoreboard":
    st.title("📋 Live Scoreboard")
    st.markdown("Pick any match from the season to see a full scorecard.")
    st.markdown("---")

    match_options = mf.apply(
        lambda r: f"{r['team1']} vs {r['team2']}  ({r['date'].strftime('%d %b')})", axis=1
    ).tolist()
    sel_match_label = st.selectbox("Select Match", match_options)
    sel_idx = match_options.index(sel_match_label)
    sel_match = mf.iloc[sel_idx]
    mid = sel_match["id"]

    # Innings summaries
    inn_data = (d[d["match_id"] == mid]
                .groupby(["inning", "batting_team"])
                .agg(runs=("total_runs", "sum"),
                     wickets=("player_dismissed", lambda x: x.notna().sum()),
                     balls=("total_runs", "count"))
                .reset_index())

    st.markdown("### Match Summary")
    winner_name = sel_match["winner"] if pd.notna(sel_match["winner"]) else "No Result"
    if sel_match["win_by_runs"] > 0:
        result_line = f"{winner_name} won by {int(sel_match['win_by_runs'])} runs"
    elif sel_match["win_by_wickets"] > 0:
        result_line = f"{winner_name} won by {int(sel_match['win_by_wickets'])} wickets"
    else:
        result_line = sel_match["result"]

    mc1, mc2, mc3 = st.columns(3)
    mc1.info(f"**Venue:** {sel_match['venue'].split(',')[0]}")
    mc2.info(f"**Toss:** {sel_match['toss_winner']} chose to {sel_match['toss_decision']}")
    mc3.success(f"**Result:** {result_line}")

    st.markdown("### Innings Scores")
    sc1, sc2 = st.columns(2)
    for i, (col, inn_row) in enumerate(zip([sc1, sc2], inn_data.itertuples())):
        overs = f"{inn_row.balls // 6}.{inn_row.balls % 6}"
        col.markdown(f"""
        <div class="score-card">
            <div class="team">{inn_row.batting_team}</div>
            <div class="score">{inn_row.runs}/{inn_row.wickets}</div>
            <div class="meta">({overs} overs)  &nbsp;|&nbsp;  {'1st Innings' if inn_row.inning == 1 else '2nd Innings'}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    tab_bat, tab_bowl = st.tabs(["Batting", "Bowling"])

    match_d = d[d["match_id"] == mid]

    with tab_bat:
        for inn_num in [1, 2]:
            inn_d = match_d[match_d["inning"] == inn_num]
            if inn_d.empty:
                continue
            team_name = inn_d["batting_team"].iloc[0]
            st.markdown(f"**{team_name}**")
            bat = (inn_d.groupby("batsman")
                   .agg(runs=("batsman_runs", "sum"),
                        balls=("batsman_runs", "count"),
                        fours=("batsman_runs", lambda x: (x == 4).sum()),
                        sixes=("batsman_runs", lambda x: (x == 6).sum()))
                   .reset_index())
            bat["SR"] = (bat["runs"] / bat["balls"] * 100).round(1)
            # dismissal
            dis_map = (inn_d[inn_d["player_dismissed"].notna()]
                       .groupby("player_dismissed")["dismissal_kind"].first())
            bat["How Out"] = bat["batsman"].map(dis_map).fillna("not out")
            bat = bat.sort_values("runs", ascending=False)
            bat.columns = ["Batsman", "Runs", "Balls", "4s", "6s", "SR", "How Out"]
            st.dataframe(bat.reset_index(drop=True), use_container_width=True, hide_index=True)
            st.markdown("")

    with tab_bowl:
        for inn_num in [1, 2]:
            inn_d = match_d[match_d["inning"] == inn_num]
            if inn_d.empty:
                continue
            team_name = inn_d["bowling_team"].iloc[0]
            st.markdown(f"**{team_name} bowling**")
            bowl = (inn_d.groupby("bowler")
                    .agg(balls=("total_runs", "count"),
                         runs=("total_runs", "sum"),
                         wickets=("player_dismissed", lambda x: x.notna().sum()),
                         wides=("wide_runs", lambda x: (x > 0).sum()),
                         noballs=("noball_runs", lambda x: (x > 0).sum()))
                    .reset_index())
            bowl["Overs"] = (bowl["balls"] // 6).astype(str) + "." + (bowl["balls"] % 6).astype(str)
            bowl["Econ"]  = (bowl["runs"] / (bowl["balls"] / 6)).round(2)
            bowl = bowl.drop(columns=["balls"]).sort_values("wickets", ascending=False)
            bowl.columns = ["Bowler", "Runs", "Wickets", "Wides", "No Balls", "Overs", "Economy"]
            bowl = bowl[["Bowler", "Overs", "Runs", "Wickets", "Economy", "Wides", "No Balls"]]
            st.dataframe(bowl.reset_index(drop=True), use_container_width=True, hide_index=True)
            st.markdown("")

    # Over-by-over run flow
    st.markdown("---")
    st.markdown("### Run Flow")
    run_flow = (match_d.groupby(["inning", "over"])["total_runs"]
                .sum().reset_index())
    run_flow["over"] = run_flow["over"] + 1
    run_flow["inning"] = run_flow["inning"].map({1: "1st Innings", 2: "2nd Innings"})

    fig = px.line(run_flow, x="over", y="total_runs", color="inning",
                  color_discrete_sequence=[BLUE, RED],
                  markers=True, labels={"over": "Over", "total_runs": "Runs"})
    st.plotly_chart(light_fig(fig), use_container_width=True)

# =============================================================================
# PAGE 3 — BATTING STATS
# =============================================================================
elif page == "Batting Stats":
    st.title("🏏 Batting Statistics")
    st.markdown(f"All seasons combined across {len(m):,} matches.")
    st.markdown("---")

    bat_stats = (
        d.groupby("batsman")
        .agg(matches=("match_id", "nunique"),
             runs=("batsman_runs", "sum"),
             balls=("batsman_runs", "count"),
             fours=("batsman_runs", lambda x: (x == 4).sum()),
             sixes=("batsman_runs", lambda x: (x == 6).sum()),
             dismissals=("player_dismissed", lambda x: x.notna().sum()))
        .reset_index()
    )
    bat_stats["avg"] = (bat_stats["runs"] / bat_stats["dismissals"].replace(0, 1)).round(2)
    bat_stats["sr"]  = (bat_stats["runs"] / bat_stats["balls"] * 100).round(2)
    bat_stats = bat_stats.sort_values("runs", ascending=False)

    col1, col2 = st.columns([1, 3])
    with col1:
        sort_by = st.selectbox("Rank by", ["runs", "avg", "sr", "sixes", "fours"])
        top_n   = st.slider("Top N players", 5, 25, 10)
    with col2:
        top = bat_stats.sort_values(sort_by, ascending=False).head(top_n)
        fig = px.bar(top, x="batsman", y=sort_by, text=sort_by,
                     color=sort_by, color_continuous_scale="Blues",
                     labels={"batsman": "Player", sort_by: sort_by.upper()})
        fig.update_traces(texttemplate="%{text}", textposition="outside")
        fig.update_layout(showlegend=False, coloraxis_showscale=False, xaxis_tickangle=-30)
        st.plotly_chart(light_fig(fig), use_container_width=True)

    st.markdown("### Leaderboard")
    display = bat_stats[["batsman", "matches", "runs", "balls", "avg", "sr", "fours", "sixes"]].head(50)
    display.columns = ["Player", "Matches", "Runs", "Balls", "Avg", "SR", "4s", "6s"]
    st.dataframe(display.reset_index(drop=True), use_container_width=True, hide_index=True)

# =============================================================================
# PAGE 4 — BOWLING STATS
# =============================================================================
elif page == "Bowling Stats":
    st.title("🎳 Bowling Statistics")
    st.markdown(f"All seasons combined across {len(m):,} matches.")
    st.markdown("---")

    bowl_stats = (
        d.groupby("bowler")
        .agg(matches=("match_id", "nunique"),
             wickets=("player_dismissed", lambda x: x.notna().sum()),
             runs=("total_runs", "sum"),
             balls=("total_runs", "count"),
             wides=("wide_runs", lambda x: (x > 0).sum()),
             noballs=("noball_runs", lambda x: (x > 0).sum()))
        .reset_index()
    )
    bowl_stats["overs"]   = (bowl_stats["balls"] / 6).round(1)
    bowl_stats["economy"] = (bowl_stats["runs"] / bowl_stats["overs"].replace(0, 0.1)).round(2)
    bowl_stats["avg"]     = (bowl_stats["runs"] / bowl_stats["wickets"].replace(0, 1)).round(2)
    bowl_stats = bowl_stats.sort_values("wickets", ascending=False)

    col1, col2 = st.columns([1, 3])
    with col1:
        bsort = st.selectbox("Rank by", ["wickets", "economy", "avg"])
        btop  = st.slider("Top N bowlers", 5, 25, 10)
    with col2:
        topb = bowl_stats.sort_values(bsort, ascending=(bsort != "wickets")).head(btop)
        fig = px.bar(topb, x="bowler", y=bsort, text=bsort,
                     color=bsort, color_continuous_scale="Reds",
                     labels={"bowler": "Player", bsort: bsort.upper()})
        fig.update_traces(texttemplate="%{text}", textposition="outside")
        fig.update_layout(showlegend=False, coloraxis_showscale=False, xaxis_tickangle=-30)
        st.plotly_chart(light_fig(fig), use_container_width=True)

    st.markdown("### Leaderboard")
    display = bowl_stats[["bowler", "matches", "wickets", "overs", "runs", "economy", "avg"]].head(50)
    display.columns = ["Player", "Matches", "Wickets", "Overs", "Runs", "Economy", "Avg"]
    st.dataframe(display.reset_index(drop=True), use_container_width=True, hide_index=True)

# =============================================================================
# PAGE 5 — PREDICTIONS
# =============================================================================
elif page == "Predictions":
    st.title("🔮 Match Predictions")
    st.markdown("ML-powered win probability — Random Forest + Gradient Boosting ensemble.")
    st.markdown("---")

    if not models:
        st.error("Models not found. Run  python prediction.py  first.")
        st.stop()

    tab1, tab2 = st.tabs(["Match Winner", "Score Predictor"])

    # ── Match Winner ──────────────────────────────────────────────────────────
    with tab1:
        st.subheader("Predict Who Wins")
        c1, c2 = st.columns(2)
        with c1:
            t1 = st.selectbox("Team 1", all_teams, index=0)
        with c2:
            t2 = st.selectbox("Team 2", [t for t in all_teams if t != t1], index=0)

        c3, c4 = st.columns(2)
        with c3:
            toss_w   = st.selectbox("Toss Winner", [t1, t2])
        with c4:
            toss_d   = st.selectbox("Toss Decision", ["bat", "field"])

        if st.button("Predict", type="primary"):
            le = models.get("label_encoder_teams")
            rf = models.get("match_winner_rf")
            gb = models.get("match_winner_gb")
            wr = models.get("team_win_rates", {})

            if le and rf:
                classes = list(le.classes_)
                ta = t1 if t1 in classes else classes[0]
                tb = t2 if t2 in classes else classes[1]

                X = pd.DataFrame([{
                    "t1_enc":      le.transform([ta])[0],
                    "t2_enc":      le.transform([tb])[0],
                    "toss_bat":    int(toss_d == "bat"),
                    "t1_toss":     int(ta == toss_w),
                    "season_norm": 1.0,
                    "t1_winrate":  wr.get(ta, 0.5),
                    "t2_winrate":  wr.get(tb, 0.5),
                }])

                p_rf = rf.predict_proba(X)[0]
                p_gb = gb.predict_proba(X)[0] if gb else p_rf
                p1   = round((p_rf[1] + p_gb[1]) / 2 * 100, 1)
                p2   = round(100 - p1, 1)

                st.markdown("---")
                r1, r2 = st.columns(2)

                # Team 1 card
                r1.markdown(f"""
                <div style="background:#e8f0fe;border:2px solid #1a56db;border-radius:12px;
                            padding:24px;text-align:center;">
                    <div style="font-size:1rem;color:#555;font-weight:600;">{t1}</div>
                    <div style="font-size:3rem;font-weight:800;color:#1a56db;">{p1}%</div>
                    <div style="font-size:0.85rem;color:#777;">Win Probability</div>
                </div>""", unsafe_allow_html=True)

                # Team 2 card
                r2.markdown(f"""
                <div style="background:#fdecea;border:2px solid #d32f2f;border-radius:12px;
                            padding:24px;text-align:center;">
                    <div style="font-size:1rem;color:#555;font-weight:600;">{t2}</div>
                    <div style="font-size:3rem;font-weight:800;color:#d32f2f;">{p2}%</div>
                    <div style="font-size:0.85rem;color:#777;">Win Probability</div>
                </div>""", unsafe_allow_html=True)

                # Progress bar comparison
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"**{t1}** vs **{t2}**")
                st.progress(p1 / 100)

                predicted_winner = t1 if p1 >= p2 else t2
                st.success(f"Predicted winner: **{predicted_winner}** ({max(p1,p2):.1f}%)")

    # ── Score Predictor ───────────────────────────────────────────────────────
    with tab2:
        st.subheader("Project Final Score")
        st.markdown("Enter the current innings state to get a projected total.")

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            curr_runs  = st.number_input("Current Runs", 0, 300, 90)
            curr_overs = st.slider("Overs Bowled", 1.0, 20.0, 10.0, 0.5)
        with sc2:
            curr_wkts  = st.slider("Wickets Down", 0, 10, 3)
            boundaries = st.number_input("Boundaries (4s+6s)", 0, 60, 12)
        with sc3:
            sixes      = st.number_input("Sixes", 0, 30, 4)
            wides      = st.number_input("Wides", 0, 30, 5)

        sc_model = models.get("score_predictor")
        if sc_model:
            balls  = int(curr_overs * 6)
            rr     = curr_runs / max(curr_overs, 0.1)
            bp_pct = boundaries / max(balls, 1)

            Xs = pd.DataFrame([{
                "total_balls":   balls,
                "run_rate":      rr,
                "boundaries":    boundaries,
                "sixes":         sixes,
                "wickets":       curr_wkts,
                "wides":         wides,
                "noballs":       0,
                "boundary_pct":  bp_pct,
                "season_norm":   1.0,
            }])
            proj = int(sc_model.predict(Xs)[0])

            st.markdown("---")
            p1, p2, p3 = st.columns(3)
            p1.metric("Projected Total", f"{proj}")
            p2.metric("Still to Score",  f"{max(proj - curr_runs, 0)}")
            p3.metric("Current Run Rate",f"{rr:.2f}")

            # Gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proj,
                gauge={
                    "axis":  {"range": [0, 250], "tickcolor": "#333"},
                    "bar":   {"color": BLUE},
                    "steps": [
                        {"range": [0,   130], "color": "#e8f5e9"},
                        {"range": [130, 180], "color": "#fff9c4"},
                        {"range": [180, 250], "color": "#fce4ec"},
                    ],
                    "threshold": {"line": {"color": RED, "width": 3}, "value": proj},
                },
                title={"text": "Projected Final Score", "font": {"color": "#111", "size": 16}},
                number={"font": {"color": BLUE, "size": 48}},
            ))
            fig_g.update_layout(paper_bgcolor="#ffffff", height=320,
                                margin=dict(t=40, b=10))
            st.plotly_chart(fig_g, use_container_width=True)

"""
prediction.py
=============
Three ML models for IPL cricket:

1. Match Winner Predictor       – who wins given pre-match features
2. First-Innings Score Predictor – final score from mid-innings state
3. Win Probability Tracker       – live win% at every over (2nd innings)

Saves trained models to models/ and plots ROC / feature importance curves.

Run:
    python prediction.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, json
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    roc_curve, mean_absolute_error, r2_score,
)
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PLOT_DIR  = Path("plots")
MODEL_DIR = Path("models")
PLOT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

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
GREEN  = "#3fb950"
RED    = "#f85149"


def savefig(name: str):
    path = PLOT_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor=plt.rcParams["figure.facecolor"])
    plt.close()
    print(f"  Saved -> plots/{name}.png")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load():
    m = pd.read_csv("data/matches.csv")
    d = pd.read_csv("data/deliveries.csv")
    return m, d


# ===========================================================================
# MODEL 1 – Match Winner Predictor
# ===========================================================================

def build_match_winner(m: pd.DataFrame):
    print("\n-- MODEL 1: Match Winner Predictor --")

    df = m[m["result"].isin(["runs", "wickets"])].copy()
    df = df[df["winner"].notna()].copy()

    # Feature: did toss winner choose to bat?
    df["toss_bat"] = (df["toss_decision"] == "bat").astype(int)
    # Feature: is team1 the toss winner?
    df["t1_toss"]  = (df["team1"] == df["toss_winner"]).astype(int)

    le_team = LabelEncoder()
    all_teams = pd.concat([df["team1"], df["team2"], df["winner"]]).unique()
    le_team.fit(all_teams)

    df["t1_enc"]  = le_team.transform(df["team1"])
    df["t2_enc"]  = le_team.transform(df["team2"])
    df["win_enc"] = le_team.transform(df["winner"])
    df["t1_won"]  = (df["winner"] == df["team1"]).astype(int)

    # Season trend feature
    df["season_norm"] = (df["season"] - df["season"].min()) / (df["season"].max() - df["season"].min())

    # Historical win-rate features
    win_rate = {}
    for team in le_team.classes_:
        played = len(df[(df["team1"] == team) | (df["team2"] == team)])
        won    = len(df[df["winner"] == team])
        win_rate[team] = won / played if played else 0.5

    df["t1_winrate"] = df["team1"].map(win_rate)
    df["t2_winrate"] = df["team2"].map(win_rate)

    features = ["t1_enc", "t2_enc", "toss_bat", "t1_toss",
                "season_norm", "t1_winrate", "t2_winrate"]
    X = df[features]
    y = df["t1_won"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred  = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_acc   = accuracy_score(y_test, rf_pred)
    rf_auc   = roc_auc_score(y_test, rf_proba)

    # --- Gradient Boosting ---
    gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42)
    gb.fit(X_train, y_train)
    gb_pred  = gb.predict(X_test)
    gb_proba = gb.predict_proba(X_test)[:, 1]
    gb_acc   = accuracy_score(y_test, gb_pred)
    gb_auc   = roc_auc_score(y_test, gb_proba)

    # --- Logistic Regression ---
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_sc, y_train)
    lr_pred  = lr.predict(X_te_sc)
    lr_proba = lr.predict_proba(X_te_sc)[:, 1]
    lr_acc   = accuracy_score(y_test, lr_pred)
    lr_auc   = roc_auc_score(y_test, lr_proba)

    print(f"  RF  -> Accuracy: {rf_acc:.3f}  AUC: {rf_auc:.3f}")
    print(f"  GB  -> Accuracy: {gb_acc:.3f}  AUC: {gb_auc:.3f}")
    print(f"  LR  -> Accuracy: {lr_acc:.3f}  AUC: {lr_auc:.3f}")
    print("\n  Best model classification report (RF):")
    print(classification_report(y_test, rf_pred, target_names=["Team2 wins", "Team1 wins"]))

    # --- ROC curves ---
    fig, ax = plt.subplots(figsize=(8, 6))
    for proba, label, color in [
        (rf_proba, f"Random Forest (AUC={rf_auc:.3f})", ACCENT),
        (gb_proba, f"Gradient Boosting (AUC={gb_auc:.3f})", GREEN),
        (lr_proba, f"Logistic Regression (AUC={lr_auc:.3f})", RED),
    ]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=label, linewidth=2, color=color)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("Match Winner – ROC Curves")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    savefig("17_winner_roc")

    # --- Feature importance ---
    imp = pd.Series(rf.feature_importances_, index=features).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", ax=ax, color=ACCENT)
    ax.set_title("Match Winner – Feature Importance (RF)")
    ax.set_xlabel("Importance")
    savefig("18_winner_feature_importance")

    # Save
    joblib.dump(rf, MODEL_DIR / "match_winner_rf.pkl")
    joblib.dump(gb, MODEL_DIR / "match_winner_gb.pkl")
    joblib.dump(le_team, MODEL_DIR / "label_encoder_teams.pkl")
    joblib.dump(win_rate, MODEL_DIR / "team_win_rates.pkl")
    meta = {
        "features": features,
        "rf_accuracy": round(rf_acc, 4),
        "rf_auc": round(rf_auc, 4),
        "gb_accuracy": round(gb_acc, 4),
        "gb_auc": round(gb_auc, 4),
        "lr_accuracy": round(lr_acc, 4),
        "lr_auc": round(lr_auc, 4),
    }
    with open(MODEL_DIR / "match_winner_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("  Models saved to models/")
    return rf, le_team, win_rate, features


# ===========================================================================
# MODEL 2 – First-Innings Score Predictor
# ===========================================================================

def build_score_predictor(d: pd.DataFrame, m: pd.DataFrame):
    print("\n-- MODEL 2: First-Innings Score Predictor --")

    inn1 = d[d["inning"] == 1].copy()
    inn1 = inn1.merge(m[["id", "season"]], left_on="match_id", right_on="id", how="left")

    # Aggregate to match level
    agg = inn1.groupby("match_id").agg(
        total_runs=("total_runs", "sum"),
        total_balls=("total_runs", "count"),
        boundaries=("batsman_runs", lambda x: (x >= 4).sum()),
        sixes=("batsman_runs", lambda x: (x == 6).sum()),
        wickets=("player_dismissed", lambda x: x.notna().sum()),
        wides=("wide_runs", "sum"),
        noballs=("noball_runs", "sum"),
        season=("season", "first"),
    ).reset_index()

    agg["run_rate"]     = agg["total_runs"] / (agg["total_balls"] / 6)
    agg["boundary_pct"] = agg["boundaries"] / agg["total_balls"]
    agg["season_norm"]  = (agg["season"] - agg["season"].min()) / (agg["season"].max() - agg["season"].min())

    features = ["total_balls", "run_rate", "boundaries", "sixes",
                "wickets", "wides", "noballs", "boundary_pct", "season_norm"]
    X = agg[features]
    y = agg["total_runs"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rfr = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    rfr.fit(X_train, y_train)
    preds = rfr.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2  = r2_score(y_test, preds)

    print(f"  Random Forest Regressor -> MAE: {mae:.2f} runs  R²: {r2:.4f}")

    # Actual vs predicted scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, preds, alpha=0.4, color=ACCENT, s=20)
    mn, mx = min(y_test.min(), preds.min()), max(y_test.max(), preds.max())
    ax.plot([mn, mx], [mn, mx], color=RED, linestyle="--", linewidth=1.5)
    ax.set_title(f"Score Predictor – Actual vs Predicted (MAE={mae:.1f})")
    ax.set_xlabel("Actual Score"); ax.set_ylabel("Predicted Score")
    savefig("19_score_actual_vs_pred")

    # Feature importance
    imp = pd.Series(rfr.feature_importances_, index=features).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", ax=ax, color=GREEN)
    ax.set_title("Score Predictor – Feature Importance")
    savefig("20_score_feature_importance")

    joblib.dump(rfr, MODEL_DIR / "score_predictor.pkl")
    meta2 = {"features": features, "mae": round(mae, 2), "r2": round(r2, 4)}
    with open(MODEL_DIR / "score_predictor_meta.json", "w") as f:
        json.dump(meta2, f, indent=2)
    print("  Model saved to models/score_predictor.pkl")
    return rfr


# ===========================================================================
# MODEL 3 – Live Win Probability Tracker (over-by-over)
# ===========================================================================

def build_win_probability(d: pd.DataFrame, m: pd.DataFrame):
    print("\n-- MODEL 3: Live Win Probability Tracker --")

    valid = m[m["result"].isin(["runs", "wickets"])][["id", "team1", "team2", "winner"]].copy()

    inn2 = d[d["inning"] == 2].copy()
    inn2 = inn2.merge(valid, left_on="match_id", right_on="id", how="inner")

    # Build cumulative state at each over boundary
    rows = []
    for (mid, inning_grp), grp in inn2.groupby(["match_id", "inning"]):
        grp = grp.sort_values(["over", "ball"])
        target_runs = grp["total_runs"].sum()   # won't use directly; we need 1st inns
        batting_team = grp["batting_team"].iloc[0]
        team1 = grp["team1"].iloc[0]
        won   = int(grp["winner"].iloc[0] == batting_team)

        cum_runs = 0
        cum_wkts = 0
        for over in range(20):
            over_data = grp[grp["over"] == over]
            if over_data.empty:
                continue
            cum_runs += over_data["total_runs"].sum()
            cum_wkts += over_data["player_dismissed"].notna().sum()
            balls_done = (over + 1) * 6
            balls_left = max(120 - balls_done, 1)
            rrr = max((target_runs + 1 - cum_runs) / (balls_left / 6), 0)
            rows.append({
                "cum_runs": cum_runs,
                "cum_wickets": cum_wkts,
                "over": over + 1,
                "balls_left": balls_left,
                "req_run_rate": rrr,
                "current_rr": cum_runs / max((balls_done / 6), 0.1),
                "won": won,
            })

    win_df = pd.DataFrame(rows)
    features = ["cum_runs", "cum_wickets", "over", "balls_left", "req_run_rate", "current_rr"]
    X = win_df[features]
    y = win_df["won"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
    gb.fit(X_train, y_train)
    preds  = gb.predict(X_test)
    probas = gb.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, preds)
    auc    = roc_auc_score(y_test, probas)

    print(f"  Gradient Boosting -> Accuracy: {acc:.3f}  AUC: {auc:.3f}")

    # Win probability by over (average across all matches)
    win_df["pred_prob"] = gb.predict_proba(X)[:, 1]
    over_probs = win_df.groupby(["over", "won"])["pred_prob"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))
    for label, color, lbl in [(1, GREEN, "Batting team won"), (0, RED, "Batting team lost")]:
        sub = over_probs[over_probs["won"] == label]
        ax.plot(sub["over"], sub["pred_prob"] * 100, marker="o", color=color, label=lbl, linewidth=2)
    ax.axhline(50, color="#c9d1d9", linestyle="--", alpha=0.4)
    ax.set_title("Average Predicted Win % by Over (2nd Innings)")
    ax.set_xlabel("Over"); ax.set_ylabel("Win Probability (%)")
    ax.set_ylim(0, 100); ax.legend()
    savefig("21_win_prob_by_over")

    joblib.dump(gb, MODEL_DIR / "win_probability_gb.pkl")
    meta3 = {"features": features, "accuracy": round(acc, 4), "auc": round(auc, 4)}
    with open(MODEL_DIR / "win_probability_meta.json", "w") as f:
        json.dump(meta3, f, indent=2)
    print("  Model saved to models/win_probability_gb.pkl")
    return gb


# ===========================================================================
# Convenience: predict a single match winner
# ===========================================================================

def predict_winner(team1: str, team2: str, toss_winner: str,
                   toss_decision: str, season: int = 2023) -> dict:
    """Return win probabilities for team1 and team2."""
    rf      = joblib.load(MODEL_DIR / "match_winner_rf.pkl")
    le      = joblib.load(MODEL_DIR / "label_encoder_teams.pkl")
    wr      = joblib.load(MODEL_DIR / "team_win_rates.pkl")

    all_teams = list(le.classes_)
    if team1 not in all_teams: team1 = all_teams[0]
    if team2 not in all_teams: team2 = all_teams[1]

    toss_bat = int(toss_decision == "bat")
    t1_toss  = int(team1 == toss_winner)
    season_norm = (season - 2008) / (2023 - 2008)
    t1_wr = wr.get(team1, 0.5)
    t2_wr = wr.get(team2, 0.5)

    X = pd.DataFrame([{
        "t1_enc": le.transform([team1])[0],
        "t2_enc": le.transform([team2])[0],
        "toss_bat": toss_bat,
        "t1_toss": t1_toss,
        "season_norm": season_norm,
        "t1_winrate": t1_wr,
        "t2_winrate": t2_wr,
    }])
    prob = rf.predict_proba(X)[0]
    return {team1: round(prob[1] * 100, 1), team2: round(prob[0] * 100, 1)}


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":
    print("Loading data …")
    m, d = load()

    rf, le, wr, feats = build_match_winner(m)
    rfr = build_score_predictor(d, m)
    gb  = build_win_probability(d, m)

    # Demo prediction
    print("\n-- Demo Prediction --")
    result = predict_winner(
        team1="Mumbai Indians", team2="Chennai Super Kings",
        toss_winner="Mumbai Indians", toss_decision="bat", season=2023
    )
    print(f"  Mumbai Indians vs Chennai Super Kings:")
    for team, prob in result.items():
        print(f"    {team}: {prob}%")

    print("\nAll models saved to models/")
    print("All plots saved to plots/")

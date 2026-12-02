# 🏏 IPL Cricket Live Dashboard

A complete Python cricket analytics project — dataset generation, exploratory data analysis,
machine-learning predictions, and an interactive Streamlit dashboard.

---

## 📁 Project Structure

```
sports/
├── data/
│   ├── matches.csv          ← Synthetic IPL matches (2008–2023, 960 matches)
│   └── deliveries.csv       ← Ball-by-ball deliveries (~230 k rows)
├── models/
│   ├── match_winner_rf.pkl  ← Random Forest match-winner classifier
│   ├── match_winner_gb.pkl  ← Gradient Boosting classifier
│   ├── score_predictor.pkl  ← RF regressor for first-innings score
│   ├── win_probability_gb.pkl ← GB live win-probability tracker
│   ├── label_encoder_teams.pkl
│   ├── team_win_rates.pkl
│   └── *.json               ← Model performance metadata
├── plots/                   ← 21 saved PNG plots
├── generate_data.py         ← Synthetic dataset builder
├── analysis.py              ← EDA (16 plots + console summary)
├── prediction.py            ← 3 ML models + demo
├── dashboard.py             ← Streamlit multi-page dashboard
├── run.py                   ← One-shot setup + launch
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Option A – One command (recommended)
```bash
cd "C:\Users\LIKITH V\Desktop\sports"
python run.py
```
This installs packages, generates data, trains models, and launches the dashboard.

### Option B – Step by step
```bash
# 1. Install packages
pip install -r requirements.txt

# 2. Generate the synthetic IPL dataset
python generate_data.py

# 3. Run EDA (saves 16 plots to plots/)
python analysis.py

# 4. Train ML models (saves 3 models + 5 extra plots)
python prediction.py

# 5. Launch the dashboard
streamlit run dashboard.py
```

---

## 📊 Dataset Schema (Kaggle IPL format)

### matches.csv
| Column | Description |
|---|---|
| id | Unique match ID |
| season | IPL season year |
| city | Host city |
| date | Match date |
| team1, team2 | Competing teams |
| toss_winner, toss_decision | Toss result |
| result | runs / wickets / tie / no result |
| winner | Winning team |
| win_by_runs, win_by_wickets | Win margin |
| player_of_match | Award winner |
| venue | Stadium |
| umpire1, umpire2 | Match officials |

### deliveries.csv
| Column | Description |
|---|---|
| match_id | Links to matches.csv id |
| inning | 1 or 2 |
| batting_team, bowling_team | Teams |
| over, ball | Over number (0-indexed), ball in over |
| batsman, non_striker, bowler | Players |
| batsman_runs | Runs off bat |
| extra_runs, wide_runs, noball_runs | Extras |
| total_runs | Runs for this delivery |
| player_dismissed, dismissal_kind, fielder | Wicket info |

---

## 🤖 ML Models

### 1. Match Winner Predictor
- **Algorithm:** Random Forest + Gradient Boosting + Logistic Regression (ensemble)
- **Features:** team encodings, toss details, historical win rates, season
- **Target:** did team1 win? (binary classification)
- **Metric:** Accuracy + ROC-AUC

### 2. First-Innings Score Predictor
- **Algorithm:** Random Forest Regressor
- **Features:** current run rate, balls faced, boundaries, wickets, extras
- **Target:** final innings total (regression)
- **Metric:** MAE (runs) + R²

### 3. Live Win Probability Tracker
- **Algorithm:** Gradient Boosting Classifier
- **Features:** cumulative runs, wickets, balls remaining, required run rate
- **Target:** does batting team win? (binary)
- **Updates every over for real-time probability**

---

## 🖥️ Dashboard Pages

| Page | Contents |
|---|---|
| 🏠 Home | KPI cards, team wins bar, toss pie, recent results |
| 📊 Analysis | Season trends, score distributions, venue stats, over-by-over RR |
| 🏏 Batting | Batting leaderboard, sortable metrics, runs-vs-SR scatter |
| 🎳 Bowling | Bowling leaderboard, economy vs wickets chart |
| 🏆 Teams | Win %, head-to-head, season wins trend |
| 🔮 Predictions | Match winner predictor, score gauge, model performance |
| 📺 Live Simulator | Ball-by-ball T20 simulation with live win-probability chart |

---

## 🏟️ Teams Covered
Mumbai Indians, Chennai Super Kings, Royal Challengers Bangalore,
Kolkata Knight Riders, Delhi Capitals, Punjab Kings, Rajasthan Royals,
Sunrisers Hyderabad, Lucknow Super Giants, Gujarat Titans

---

## 📦 Dependencies
```
streamlit, pandas, numpy, matplotlib, seaborn, scikit-learn, plotly, joblib
```

---

*Dataset modelled on the [Kaggle IPL dataset](https://www.kaggle.com/datasets/manas1407/ipl-dataset) schema by Manas Dattatray.*

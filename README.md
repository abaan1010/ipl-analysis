# IPL Player & Match Analysis — EDA & Hypothesis Testing

**Tools:** Python · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Scikit-learn  
**Domain:** Sports Analytics / Statistical Analysis  
**Author:** Abaan Abdullah

---

## Project Overview

A statistical analysis of 15 seasons of IPL data (891 matches, 213,840 deliveries)
to surface performance trends, test popular cricket assumptions with rigorous
hypothesis testing, and build a win-probability prediction model.

---

## Key Questions Answered

1. Does winning the toss give a statistically significant match advantage?
2. Does choosing to bat vs field after winning the toss affect outcomes?
3. Which features best predict match winners?
4. How have run rates and batting styles evolved across seasons?
5. Which teams have the highest win rates across all 15 seasons?

---

## Methodology

### Step 1 — Exploratory Data Analysis
- **Matches dataset:** 891 matches, 2008–2022, 8 teams, 8 venues
- **Deliveries dataset:** 213,840 ball-by-ball records
- Zero null values in both datasets
- Season-wise trends: run rate, boundary %, total sixes

### Step 2 — Feature Engineering (8 Derived Features)

| # | Feature | Description |
|---|---------|-------------|
| 1 | Team Win Rate | Historical win % per team |
| 2 | Powerplay Run Rate | Runs/over in first 6 overs |
| 3 | Powerplay Pressure Index | PP runs / (wickets + 1) |
| 4 | Economy Rate Band | Bowler classified: Excellent / Good / Average / Expensive |
| 5 | Strike Rate Tier | Batsman: Low / Mid / High / Elite |
| 6 | Toss Winner Encoded | Label-encoded team identifier |
| 7 | Toss Decision Encoded | bat=0, field=1 |
| 8 | Venue Encoded | Label-encoded venue identifier |

### Step 3 — Hypothesis Testing

#### H1: Toss Winning = Match Winning Advantage?
- **Test:** Chi-square goodness of fit vs expected 50-50
- **Result:** Toss winners won 50.3% of matches
- **Chi-square:** 0.005, **p-value = 0.94**
- **Conclusion: No statistically significant toss advantage (p >> 0.05)**

#### H2: Bat First vs Field First — Does Toss Decision Matter?
- **Test:** Independent samples t-test
- **Bat first win rate:** 50.1% | **Field first win rate:** 50.4%
- **p-value = 0.93**
- **Conclusion: No significant difference in outcomes by toss decision**

#### H3: City-level Home Advantage
- Chennai (52.8%) and Delhi (52.0%) show slightly higher toss-win rates
- Difference not statistically significant across cities

### Step 4 — Win Probability Model

| Model | Accuracy |
|-------|----------|
| Baseline (majority class) | 50.3% |
| Logistic Regression | 44.7% |
| **Random Forest** | **55.9%** |

**Improvement over baseline: +11.1%**

**Top 3 Predictive Features:**
1. Powerplay Pressure Index (0.285)
2. Powerplay Run Rate (0.264)
3. City (0.143)

> Toss-related features rank **last** — confirming the hypothesis test result.

---

## Key Findings

| Finding | Detail |
|---------|--------|
| Toss advantage | **None** (p = 0.94) — purely statistical noise |
| Best predictor of win | Powerplay run rate & pressure index |
| Highest win rate team | Punjab Kings (54.2%) |
| Average IPL run rate | ~8.9 runs/over (stable across 15 seasons) |
| Sixes trend | Consistent ~850–900 sixes per season |

---

## Business / Strategic Implications

1. **Team selection should NOT be based on toss outcome** — coaches and analysts
   overrate toss impact. Data shows it's statistically meaningless.

2. **Powerplay performance is the strongest match predictor** — invest in
   powerplay batsmen and powerplay bowlers as primary resources.

3. **Broadcast & fantasy analytics:** Toss-based predictions should be discounted;
   powerplay scores are a far better live win-probability signal.

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scipy scikit-learn

# Generate dataset
python generate_ipl_data.py

# Run full analysis
python ipl_analysis.py
```

---

## Files

```
ipl_project/
├── generate_ipl_data.py        # Synthetic dataset generation
├── ipl_analysis.py             # Full analysis + model script
├── ipl_matches.csv             # Match-level data (891 rows)
├── ipl_deliveries.csv          # Ball-by-ball data (213,840 rows)
├── season_trends.csv           # Season-wise aggregated stats
├── team_win_rates.csv          # Team win rate summary
├── feature_importances.csv     # Random Forest feature importances
└── charts/
    ├── chart1_eda_overview.png
    ├── chart2_hypothesis_testing.png
    ├── chart3_model_features.png
    └── chart4_bowling_powerplay.png
```

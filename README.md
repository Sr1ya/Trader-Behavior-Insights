# Trader Behaviour vs Market Sentiment — Hyperliquid × Bitcoin Fear/Greed

**Primetrade.ai — Data Science Intern Assignment**

---

## Project Overview

This project analyses how Bitcoin market sentiment (Fear/Greed Index) relates to trader behaviour
and performance on the Hyperliquid DEX. It uncovers actionable patterns to inform smarter trading
strategies, backed by statistical analysis, predictive modelling (Random Forest + XGBoost), and
trader clustering.

---

## Dataset Summary

| Dataset | Rows | Columns | Period |
|---------|------|---------|--------|
| `fear_greed_index.csv` | 2,644 | 4 | Feb 2018 – May 2025 |
| `historical_data.csv` | 211,224 | 16 | May 2023 – May 2025 |

Overlap used for analysis: **May 2023 – May 2025** (731 days, 32 unique traders)

---

## Project Structure

```
Trader-Behavior-Insights/
├── fear_greed_index.csv          # Bitcoin Fear & Greed Index (daily)
├── historical_data.csv           # Hyperliquid trade records
├── analysis.ipynb                # Main analysis notebook (Parts A, B, C + Bonus)
├── analysis_executed.ipynb       # Pre-executed notebook with all outputs
├── app.py                        # Streamlit interactive dashboard
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── charts/                       # All generated chart PNGs
    ├── B1_performance_fear_vs_greed.png
    ├── B2_behaviour_by_sentiment.png
    ├── B3_trader_segments.png
    ├── B4_segment_by_sentiment.png
    ├── B5_insight1_timeseries.png
    ├── B5_insight2_longshort.png
    ├── B5_insight3_pnl_segments.png
    ├── C_strategy_rules.png
    ├── Bonus1_predictive_model.png
    └── Bonus2_clustering.png
```

---

## How to Run

### Prerequisites
- Python 3.10+
- Git

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/Sr1ya/Trader-Behavior-Insights.git
cd Trader-Behavior-Insights
```

---

### Step 2 — Create & activate a virtual environment

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4 — Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

The dashboard has 5 pages (use the left sidebar to navigate):

| Page | What's inside |
|------|--------------|
| 🏠 Overview | Key metrics, sentiment distribution, daily trade volume, F&G score over time |
| 📈 Sentiment Analysis | Fear vs Greed PnL/win-rate, PnL boxplot, rolling PnL vs F&G score |
| 👥 Trader Segments | Segment summaries, PnL & win-rate by segment, leaderboard |
| 🔍 Behaviour Patterns | Long/Short bias, position size, day-of-week heatmap, scatter plots |
| 🤖 Predictive Model | RF & XGBoost deep-dive, head-to-head ROC, live prediction widget |

Use the **sidebar filters** to slice by date range, sentiment regime, or coin.

---

### Step 5 — Run the Jupyter Notebook (full analysis)

```bash
jupyter notebook analysis.ipynb
```

Or execute it headlessly and save outputs:

```bash
jupyter nbconvert --to notebook --execute analysis.ipynb --output analysis_executed.ipynb
```

---

## Methodology

### Part A — Data Preparation
- Loaded both datasets, documented shape, missing values, and duplicates (none found)
- Parsed `Timestamp IST` (`DD-MM-YYYY HH:MM`) → date; merged on daily level
- Simplified 5 sentiment labels → 3 broad regimes: **Fear**, **Neutral**, **Greed**
- Engineered: daily PnL per account, win rate, avg trade size, trade count, long/short ratio

### Part B — Analysis
| Question | Finding |
|----------|---------|
| Does performance differ on Fear vs Greed days? | Yes — win rates and average PnL are higher on Greed days (Mann-Whitney confirmed) |
| Do traders change behaviour by sentiment? | Yes — traders increase position size and long bias on Greed days; trade frequency drops on Fear |
| Trader segments | 3 segments: Frequent/Infrequent, High/Low Volume, Net Winners/Net Losers |

### Part C — Actionable Output
Three evidence-backed strategy rules (see below).

### Bonus — Predictive Modelling & Clustering
- **Models:** Logistic Regression, Random Forest, XGBoost, Gradient Boosting
- **Task:** Predict next-day trader profitability (binary)
- **Evaluation:** 5-fold stratified CV (AUC), test-set ROC, confusion matrix, feature importance
- **Clustering:** KMeans (K=4) → 4 trader behavioural archetypes via PCA projection

---

## Key Insights

| # | Insight | Evidence |
|---|---------|----------|
| 1 | **Greed days produce higher PnL and win rates** | Mean PnL and win rate both statistically higher on Greed days (p < 0.05) |
| 2 | **Traders take more risk on Greed days** | Position size and long bias both increase on Greed days |
| 3 | **Net Winners stay profitable on Fear days; Net Losers amplify losses** | Segment × Sentiment PnL breakdown |

---

## Strategy Recommendations

> **Rule 1 — Size Down on Fear Days:**
> Reduce position sizes by at least 30% on Fear days. Per-account average PnL drops sharply;
> smaller positions preserve capital during adverse sentiment.

> **Rule 2 — Frequent Traders: Slow Down on Fear Days:**
> Frequent traders accumulate heavy losses on Fear days but generate strong positive PnL on Greed days.
> They should reduce trade count or sit flat on Fear days and deploy capital aggressively on Greed days.

> **Rule 3 — Long Bias on Greed Days:**
> Bias toward long positions on Greed days — traders achieve higher win rates going long,
> aligned with bullish market momentum. Avoid contrarian shorts unless a strong signal exists.

---

## Tech Stack

| Tool | Use |
|------|-----|
| `pandas` / `numpy` | Data wrangling & feature engineering |
| `matplotlib` / `seaborn` | Static charts (notebook) |
| `plotly` | Interactive charts (dashboard) |
| `scikit-learn` | RF, Logistic Regression, KMeans, PCA, cross-validation |
| `xgboost` | XGBoost classifier |
| `streamlit` | Interactive dashboard |
| `scipy` | Mann-Whitney U statistical tests |
| `jupyter` | Analysis notebook |

---

## Submitted for

**Primetrade.ai — Junior Data Scientist Role**
Dataset: 32 traders · 211,224 trades · May 2023 – May 2025

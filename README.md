# ⚡ Predictive Paradox — Electricity Demand Forecasting
**IITG.ai Recruitment Task**

> *"Unravel the Predictive Paradox."*

**By: Sannidhi Paul**

---

## 📌 About This Project

This project is my submission for the IITG.ai recruitment task. The goal was to build a machine learning pipeline that predicts the next hour's electricity demand on Bangladesh's national grid — using only classical ML models (no deep learning, no ARIMA/Prophet allowed).

The most interesting part for me was comparing three completely different models — XGBoost, Random Forest, and Ridge Regression — and seeing how each one approached the same problem differently. Random Forest ended up surprising me with the best results!

---

## 📂 Dataset Used

| File | Description |
|---|---|
| `PGCB_date_power_demand.xlsx` | Hourly electricity demand & generation data (target variable) |
| `weather_data.xlsx` | Hourly temperature, humidity, precipitation data |
| `economic_full_1.csv` | Annual macroeconomic indicators from World Bank |

---

## 🧠 My Approach

### 1. Data Cleaning
- Parsed and sorted datetime index, resampled to strict hourly frequency
- Found and resolved **432 duplicate timestamps** by taking their mean
- Detected **8 major spikes** (values up to 120,000 MW — clearly wrong for Bangladesh's ~15,000 MW grid) using **IQR method** (3× IQR fence)
- Applied **1st–99th percentile capping** as a secondary guard
- Filled missing values using **time-aware linear interpolation**

### 2. Feature Engineering
- **Calendar features:** hour, day of week, month, quarter, week of year
- **Cyclical encoding:** sin/cos for hour, month, day of week (so model knows hour 23 is close to hour 0)
- **Bangladesh seasons:** Winter / Summer / Monsoon / Post-Monsoon
- **Public holidays:** 8 Bangladesh national holidays marked as `is_holiday`
- **Lag features:** lag_1, lag_24, lag_168, lag_336 (1hr, 1day, 1week, 2week lookback)
- **Rolling windows:** 12h and 48h mean, std, max, min (computed on shifted values to prevent leakage)
- **Economic indicators:** Access to electricity, energy imports, GDP growth, population — joined by year

### 3. Train/Test Split
- **Train:** 2015 – 2022 (67,200 rows)
- **Test:** All of 2023 (8,760 rows = 365 days × 24 hours)
- Strict chronological split — zero data leakage verified

---

## 📊 Model Comparison

This was the part I found most interesting — seeing how three different models performed on the same features:

| Model | Test MAPE (%) |
|---|---|
| 🥇 **Random Forest** | **3.199** |
| 🥈 Ridge Regression | 4.890% |
| 🥉 XGBoost | 4.003% |

Random Forest gave the best results with just **3.199% MAPE** — meaning on average, predictions were within 3.199% of actual demand. For national grid forecasting, under 5% is considered excellent.

---

## 🔑 Key Findings from Feature Importance

- **`lag_1` (~59% importance)** — Previous hour's demand is by far the strongest predictor. Electricity demand has very strong short-term inertia.
- **`lag_24` (~21%)** — Same hour yesterday captures the daily seasonal pattern.
- **`roll_mean_24h`, `hour_sin/cos`** — Define the within-day load curve shape.
- **`temperature`** — Visible effect, especially during summer months (AC load).
- Economic features contributed at the margin — they explain slow multi-year structural growth.

---

## 🚀 How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl
```

1. Place the 3 dataset files in the same folder as the notebook
2. Open `predictive_paradox.ipynb` in Jupyter
3. Run all cells top to bottom

---

## 📁 Repository Structure

```
predictive-paradox/
├── predictive_paradox.ipynb       # Main notebook (end-to-end pipeline)
├── README.md                      # This file
├── actual_vs_predicted.png        # Actual vs predicted plot
└── feature_importance.png         # Feature importance chart
```

---

*IITG.ai Recruitment Task | Sannidhi Paul*

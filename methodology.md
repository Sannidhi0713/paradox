# Methodology — Predictive Paradox
**Electricity Demand Forecasting | Sannidhi Paul**

---

## 1. Problem Understanding

The goal was to forecast next hour's electricity demand (`demand_mw` at t+1) on Bangladesh's national grid using three datasets — hourly demand, hourly weather, and annual economic indicators. The constraint was strict: only classical ML models allowed (no LSTMs, no ARIMA, no Prophet).

The core challenge was that classical ML models treat every row independently — they have no built-in sense of time. So the responsibility of giving the model a "memory" of past demand fell entirely on feature engineering.

---

## 2. Data Preparation

### 2.1 Demand Data (PGCB)
The raw demand file had **92,650 rows** with irregular timestamps — some entries were recorded at 30-minute intervals instead of hourly. After parsing the datetime column and sorting chronologically, I handled this by **resampling to strict hourly frequency** using `resample('h').mean()`. This also resolved **432 duplicate timestamps** in one step by averaging values within the same hour.

**Outlier Detection — IQR Method:**
Plotting the raw series revealed **8 massive spikes** reaching up to 120,000 MW — physically impossible for Bangladesh's grid (actual capacity ~15,000 MW). I used the IQR method with a 3× multiplier to set conservative fences:

```
Lower fence = Q1 − 3.0 × IQR
Upper fence = Q3 + 3.0 × IQR
```

A multiplier of 3 (instead of the standard 1.5) was chosen deliberately to avoid flagging legitimate demand peaks during heat waves. Detected anomalies were replaced with NaN. As a secondary guard, I applied **1st–99th percentile capping** to handle any residual extremes.

**Missing Value Imputation:**
All NaN values were filled using **time-aware linear interpolation** (`method='time'`, limit=24 hours), which respects temporal ordering and produces smooth transitions. Boundary gaps were handled with forward/backward fill.

### 2.2 Weather Data
The weather Excel file had metadata rows at the top — actual column headers were in row 2. After correctly re-reading with `header=2` and promoting row 0 as column names, I selected 6 relevant features: temperature, relative humidity, apparent temperature, precipitation, dew point, and cloud cover. The data was resampled to hourly frequency and had **zero missing values** after cleaning.

### 2.3 Economic Data (World Bank)
The economic CSV was in **wide format** — each row was one indicator, and years were columns. I filtered 4 relevant indicators:
- Access to electricity (% of population)
- Energy imports, net (% of energy use)
- GDP growth (annual %)
- Population, total

These were reshaped into **long format** using `melt()`, then pivoted back to a clean yearly table. This annual data was joined to the hourly demand series **by calendar year** — each hourly row inherits that year's economic values. Missing years were forward-filled using the last known value.

---

## 3. Feature Engineering

Since classical ML models have no sequential memory, I engineered features to encode the concept of time explicitly.

### 3.1 Calendar Features
Basic time indicators: hour of day, day of week, month, quarter, week of year, and year. Two binary flags were added — `is_weekend` (lower industrial demand) and `is_holiday` (8 Bangladesh national public holidays).

### 3.2 Cyclical Encoding
Raw integers like hour=23 and hour=0 are numerically far apart but temporally adjacent. Sine/cosine encoding fixes this discontinuity:

```
hour_sin = sin(2π × hour / 24)
hour_cos = cos(2π × hour / 24)
```

Applied to hour (period=24), month (period=12), and day of week (period=7).

### 3.3 Season Feature
Bangladesh has 4 distinct climate phases that significantly affect electricity demand:

| Season | Months | Demand Effect |
|---|---|---|
| Winter | Dec, Jan, Feb | Moderate demand |
| Summer / Pre-Monsoon | Mar, Apr, May | Peak demand (highest AC load) |
| Monsoon | Jun–Sep | Lower demand (cooler temperatures) |
| Post-Monsoon | Oct, Nov | Transitional |

### 3.4 Lag Features
Lag features give the model a "lookback window" into past demand:

| Lag | Captures |
|---|---|
| `lag_1` | 1-hour inertia — strongest short-term signal |
| `lag_24` | Same hour yesterday — daily seasonality |
| `lag_168` | Same hour last week — weekly pattern |
| `lag_336` | Same hour 2 weeks ago — bi-weekly stability |

Two difference features were also added — `lag_1_24_diff` and `lag_24_168_diff` — to capture demand momentum and week-over-week trend direction.

### 3.5 Rolling Window Features
Rolling statistics over 12-hour and 48-hour windows capture local trend and volatility. All rolling computations were applied to `shift(1)` values to **guarantee zero data leakage** — no future information ever enters a training row.

Features computed: mean, standard deviation, max, min for each window, plus a standalone 24-hour rolling mean.

---

## 4. Train / Test Strategy

All rows were sorted chronologically. The **entire year 2023** was held out as the test set — never seen during training or hyperparameter tuning.

- **Train:** May 2015 – December 2022 → 67,200 rows
- **Test:** January 2023 – December 2023 → 8,760 rows

A programmatic assertion verified that no training timestamp was on or after 2023-01-01. For XGBoost's early stopping, the last 10% of the training set (chronological) was used as a validation slice — no shuffling, no leakage.

---

## 5. Models & Results

Three classical regression models were trained and compared:

| Model | Key Settings | Test MAPE |
|---|---|---|
| **Random Forest** | 300 trees, max_depth=12, max_features=0.6 | **3.199%** |
| Ridge Regression | α=10.0, StandardScaler | 4.890% |
| XGBoost | 800 estimators, lr=0.05, early stopping | 4.003% |

**Random Forest achieved the best MAPE of 3.199%** — meaning predictions deviated from actual demand by just 3.199% on average. For national grid forecasting, below 5% is considered excellent performance.

---

## 6. Key Insights from Feature Importance

| Feature | Importance | Insight |
|---|---|---|
| `lag_1` | ~59% | Electricity demand has very strong 1-hour autocorrelation |
| `lag_24` | ~21% | Daily seasonality dominates grid behavior |
| `roll_mean_24h` | ~6% | Yesterday's daily average is a strong baseline |
| `hour_sin/cos` | ~4% | Within-day load curve shape |
| `temperature` | Small but visible | AC load effect, especially in summer months |
| Economic features | Marginal | Explain slow multi-year structural demand growth |

The dominance of `lag_1` and `lag_24` confirms that electricity demand is highly autocorrelated — what happened in the last hour and yesterday at the same time are the best predictors of what will happen next.

---

*Sannidhi Paul | IITG.ai Recruitment Task — Predictive Paradox*

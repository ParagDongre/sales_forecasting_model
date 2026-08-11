# Sales Forecasting Report

Analysis based on **730 days** of historical sales data. Forecast horizon: **30 days**.

## Model Performance (hold-out test window)

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Linear Regression **(selected)** | 93.2 | 111.0 | 21.0% | 0.012 |
| Random Forest | 101.1 | 125.3 | 20.3% | -0.259 |

**Linear Regression** was selected for forecasting because it produced the lower RMSE on unseen data (111.0 vs 125.3).

> ⚠️ **Signal strength caveat:** R² is only 0.01 on the test window, meaning calendar/trend/promotion features explain very little of the day-to-day variation in this dataset — most of the movement looks like noise rather than a predictable pattern. Treat the point forecast as a rough central estimate and rely on the confidence interval, not the exact number, for planning. If the real business process is more predictable than this, the model would benefit from more explanatory data (e.g. marketing spend, pricing, holidays, weather, inventory/stockouts).

## Seasonality & Drivers

- Strongest day of week: **Sunday** (414 avg sales). Weakest: **Thursday** (387 avg sales).
- Strongest month: **November** (455 avg sales).
- Promotions lift average daily sales by **+2.7%** (399 → 410).
- Year-over-year average daily sales changed by **+28.1%** from 2022 to 2023.

## Forecast Summary

- Forecasted average daily sales over the next 30 days: **501**
- Forecast range (90% confidence): **0 – 1501**
- See `forecast.csv` for day-by-day predictions and `chart_trend_forecast.png` for the visual.

## Recommended Actions

1. Schedule inventory / staffing around **Sunday** peaks and scale down on **Thursday**.
2. Promotions show a measurable positive lift — consider testing increased promotional frequency during historically weak periods.
3. Re-run this tool monthly as new data arrives to keep the forecast current; accuracy will degrade the further past the training window you forecast.
4. Treat the confidence band as a planning range, not a guarantee — use it to set safety stock or best/worst-case revenue scenarios.
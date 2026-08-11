"""
Sales Forecasting & Analytics Tool
==================================

A complete rebuild of a simple linear-regression forecast script into a
production-style forecasting tool with:

  - Robust data loading & validation (real dates, not row index)
  - Exploratory analytics: trend, weekly seasonality, monthly seasonality,
    promotion impact, year-over-year growth
  - Feature engineering: calendar features, lag features, rolling averages
  - Two competing models (Linear Regression baseline vs. Random Forest),
    evaluated on a held-out time-based test window and auto-selected
  - Recursive multi-step forecasting with 90% confidence bands
  - A full set of charts + a written markdown report with business insights
  - A clean CLI so it can be re-run on new data / different horizons

Usage
-----
    python sales_forecasting.py --data sales_data.csv --horizon 30

Outputs (written to --output-dir, default "outputs/"):
    forecast.csv                  future predictions + confidence interval
    report.md                     written summary of findings & metrics
    chart_trend_forecast.png      historical sales + forecast w/ CI band
    chart_seasonality.png         day-of-week & monthly seasonality
    chart_promotion_effect.png    sales with vs without promotion
    chart_model_comparison.png    actual vs predicted, both models
    chart_feature_importance.png  what drives the winning model
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110


# --------------------------------------------------------------------------
# 1. DATA LOADING & VALIDATION
# --------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Load and validate the sales CSV. Requires at minimum Date + Sales."""
    df = pd.read_csv(path)

    required = {"Date", "Sales"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required column(s): {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        n_bad = df["Date"].isna().sum()
        warnings.warn(f"{n_bad} row(s) had unparseable dates and were dropped.")
        df = df.dropna(subset=["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    # Fill small gaps in Sales rather than silently propagating NaNs into a model
    if df["Sales"].isna().any():
        n_missing = df["Sales"].isna().sum()
        warnings.warn(f"{n_missing} missing Sales value(s) filled via interpolation.")
        df["Sales"] = df["Sales"].interpolate(limit_direction="both")

    if "Promotion" not in df.columns:
        df["Promotion"] = 0

    return df


# --------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# --------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, lag, and rolling-window features."""
    df = df.copy()
    df["DayIndex"] = np.arange(len(df))          # linear trend term
    df["DayOfWeek"] = df["Date"].dt.dayofweek     # 0=Mon
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

    # cyclical encodings so the model understands Dec -> Jan wraps around
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["DOW_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
    df["DOW_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)

    # lag / rolling features (help capture short-term momentum)
    df["Lag_1"] = df["Sales"].shift(1)
    df["Lag_7"] = df["Sales"].shift(7)
    df["RollingMean_7"] = df["Sales"].shift(1).rolling(7).mean()
    df["RollingMean_30"] = df["Sales"].shift(1).rolling(30).mean()

    return df


FEATURE_COLS = [
    "DayIndex", "Promotion", "IsWeekend",
    "Month_sin", "Month_cos", "DOW_sin", "DOW_cos",
    "Lag_1", "Lag_7", "RollingMean_7", "RollingMean_30",
]


# --------------------------------------------------------------------------
# 3. EXPLORATORY ANALYTICS
# --------------------------------------------------------------------------

def analyze_seasonality(df: pd.DataFrame) -> dict:
    dow_avg = df.groupby(df["Date"].dt.day_name())["Sales"].mean()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_avg = dow_avg.reindex(dow_order)

    month_avg = df.groupby(df["Date"].dt.month_name())["Sales"].mean()
    month_order = ["January", "February", "March", "April", "May", "June", "July",
                   "August", "September", "October", "November", "December"]
    month_avg = month_avg.reindex([m for m in month_order if m in month_avg.index])

    promo_effect = df.groupby("Promotion")["Sales"].mean()
    promo_lift_pct = None
    if 0 in promo_effect.index and 1 in promo_effect.index and promo_effect[0] != 0:
        promo_lift_pct = (promo_effect[1] - promo_effect[0]) / promo_effect[0] * 100

    yoy = df.groupby(df["Date"].dt.year)["Sales"].mean()

    return {
        "dow_avg": dow_avg,
        "month_avg": month_avg,
        "promo_effect": promo_effect,
        "promo_lift_pct": promo_lift_pct,
        "yoy": yoy,
    }


# --------------------------------------------------------------------------
# 4. MODELING
# --------------------------------------------------------------------------

def evaluate(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def train_and_select_model(feat_df: pd.DataFrame, test_size: int):
    """Time-based train/test split; train two models; pick the better one."""
    modeling_df = feat_df.dropna(subset=FEATURE_COLS + ["Sales"]).reset_index(drop=True)

    if len(modeling_df) <= test_size + 30:
        test_size = max(7, len(modeling_df) // 5)

    train_df = modeling_df.iloc[:-test_size]
    test_df = modeling_df.iloc[-test_size:]

    X_train, y_train = train_df[FEATURE_COLS], train_df["Sales"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["Sales"]

    linreg = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(
        n_estimators=400, max_depth=8, min_samples_leaf=3,
        random_state=42, n_jobs=-1,
    ).fit(X_train, y_train)

    results = {
        "Linear Regression": {
            "model": linreg,
            "pred_test": linreg.predict(X_test),
            "metrics": evaluate(y_test.values, linreg.predict(X_test)),
        },
        "Random Forest": {
            "model": rf,
            "pred_test": rf.predict(X_test),
            "metrics": evaluate(y_test.values, rf.predict(X_test)),
        },
    }

    best_name = min(results, key=lambda k: results[k]["metrics"]["RMSE"])
    return results, best_name, train_df, test_df, modeling_df


# --------------------------------------------------------------------------
# 5. RECURSIVE FUTURE FORECASTING WITH CONFIDENCE INTERVAL
# --------------------------------------------------------------------------

def forecast_future(model, model_name, full_feat_df: pd.DataFrame, horizon: int,
                     residual_std: float, future_promotions=None):
    """
    Recursively forecast `horizon` days ahead. Because lag/rolling features
    depend on prior sales, each new day's prediction is fed back in before
    predicting the next one.
    """
    history = full_feat_df.copy()
    last_date = history["Date"].max()
    future_rows = []

    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        promo = 0
        if future_promotions is not None and next_date in future_promotions:
            promo = 1

        day_index = history["DayIndex"].max() + 1
        dow = next_date.dayofweek
        month = next_date.month

        recent_sales = pd.concat([history["Sales"], pd.Series([r["Sales"] for r in future_rows])])

        row = {
            "Date": next_date,
            "DayIndex": day_index,
            "Promotion": promo,
            "IsWeekend": int(dow >= 5),
            "Month_sin": np.sin(2 * np.pi * month / 12),
            "Month_cos": np.cos(2 * np.pi * month / 12),
            "DOW_sin": np.sin(2 * np.pi * dow / 7),
            "DOW_cos": np.cos(2 * np.pi * dow / 7),
            "Lag_1": recent_sales.iloc[-1],
            "Lag_7": recent_sales.iloc[-7] if len(recent_sales) >= 7 else recent_sales.mean(),
            "RollingMean_7": recent_sales.tail(7).mean(),
            "RollingMean_30": recent_sales.tail(30).mean(),
        }

        X_next = pd.DataFrame([row])[FEATURE_COLS]
        pred = float(model.predict(X_next)[0])
        row["Sales"] = pred
        future_rows.append(row)

    future_df = pd.DataFrame(future_rows)

    # Widen the confidence interval the further out we forecast, since
    # recursive errors compound over the horizon.
    step_idx = np.arange(1, horizon + 1)
    ci_width = 1.645 * residual_std * np.sqrt(step_idx)  # ~90% interval
    future_df["Lower_90"] = (future_df["Sales"] - ci_width).clip(lower=0)  # sales can't be negative
    future_df["Upper_90"] = future_df["Sales"] + ci_width

    return future_df[["Date", "Sales", "Lower_90", "Upper_90"]].rename(
        columns={"Sales": "Predicted_Sales"}
    )


# --------------------------------------------------------------------------
# 6. CHARTS
# --------------------------------------------------------------------------

def chart_trend_forecast(hist_df, future_df, out_path):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(hist_df["Date"], hist_df["Sales"], color="#4C72B0", linewidth=1, alpha=0.6, label="Actual Sales")
    ax.plot(hist_df["Date"], hist_df["Sales"].rolling(14).mean(), color="#1f3d63",
            linewidth=2, label="14-day Moving Average")
    ax.plot(future_df["Date"], future_df["Predicted_Sales"], color="#DD8452",
            linewidth=2, marker="o", markersize=3, label="Forecast")
    ax.fill_between(future_df["Date"], future_df["Lower_90"], future_df["Upper_90"],
                     color="#DD8452", alpha=0.2, label="90% Confidence Interval")
    ax.axvline(hist_df["Date"].max(), color="gray", linestyle="--", linewidth=1)
    ax.set_title("Sales History & Forecast", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def chart_seasonality(seas: dict, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].bar(seas["dow_avg"].index, seas["dow_avg"].values, color="#4C72B0")
    axes[0].set_title("Average Sales by Day of Week")
    axes[0].set_ylabel("Avg Sales")
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].bar(seas["month_avg"].index, seas["month_avg"].values, color="#55A868")
    axes[1].set_title("Average Sales by Month")
    axes[1].tick_params(axis="x", rotation=60)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def chart_promotion_effect(df, seas, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = ["No Promotion", "Promotion"]
    values = [seas["promo_effect"].get(0, 0), seas["promo_effect"].get(1, 0)]
    bars = ax.bar(labels, values, color=["#8C8C8C", "#C44E52"])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}", ha="center", fontweight="bold")
    ax.set_title("Promotion Impact on Average Daily Sales")
    ax.set_ylabel("Avg Sales")
    if seas["promo_lift_pct"] is not None:
        ax.text(0.5, 0.95, f"Lift: {seas['promo_lift_pct']:+.1f}%",
                transform=ax.transAxes, ha="center", fontsize=11,
                fontweight="bold", color="#C44E52")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def chart_model_comparison(test_df, results, out_path):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(test_df["Date"], test_df["Sales"], color="black", linewidth=1.5, label="Actual")
    colors = {"Linear Regression": "#4C72B0", "Random Forest": "#DD8452"}
    for name, res in results.items():
        rmse = res["metrics"]["RMSE"]
        ax.plot(test_df["Date"], res["pred_test"], linewidth=1.5, linestyle="--",
                color=colors.get(name), label=f"{name} (RMSE={rmse:.1f})")
    ax.set_title("Hold-out Test Window: Actual vs. Predicted")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    fig.autofmt_xdate()
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def chart_feature_importance(model, model_name, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    if model_name == "Random Forest":
        importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()
        ax.barh(importances.index, importances.values, color="#55A868")
        ax.set_title("Feature Importance (Random Forest)")
        ax.set_xlabel("Relative Importance")
    else:
        coefs = pd.Series(model.coef_, index=FEATURE_COLS).sort_values()
        ax.barh(coefs.index, coefs.values, color="#4C72B0")
        ax.set_title("Feature Coefficients (Linear Regression)")
        ax.set_xlabel("Coefficient (impact per unit)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------
# 7. REPORT
# --------------------------------------------------------------------------

def write_report(path, seas, results, best_name, future_df, horizon, n_history):
    best = results[best_name]["metrics"]
    other_name = [k for k in results if k != best_name][0]
    other = results[other_name]["metrics"]

    lines = []
    lines.append("# Sales Forecasting Report\n")
    lines.append(f"Analysis based on **{n_history} days** of historical sales data. "
                 f"Forecast horizon: **{horizon} days**.\n")

    lines.append("## Model Performance (hold-out test window)\n")
    lines.append("| Model | MAE | RMSE | MAPE | R² |")
    lines.append("|---|---|---|---|---|")
    for name, res in results.items():
        m = res["metrics"]
        marker = " **(selected)**" if name == best_name else ""
        lines.append(f"| {name}{marker} | {m['MAE']:.1f} | {m['RMSE']:.1f} | {m['MAPE']:.1f}% | {m['R2']:.3f} |")
    lines.append(f"\n**{best_name}** was selected for forecasting because it produced the lower "
                 f"RMSE on unseen data ({best['RMSE']:.1f} vs {other['RMSE']:.1f}).\n")

    if best["R2"] < 0.15:
        lines.append(
            f"> ⚠️ **Signal strength caveat:** R² is only {best['R2']:.2f} on the test window, meaning "
            "calendar/trend/promotion features explain very little of the day-to-day variation in this "
            "dataset — most of the movement looks like noise rather than a predictable pattern. Treat the "
            "point forecast as a rough central estimate and rely on the confidence interval, not the exact "
            "number, for planning. If the real business process is more predictable than this, the model "
            "would benefit from more explanatory data (e.g. marketing spend, pricing, holidays, weather, "
            "inventory/stockouts).\n"
        )

    lines.append("## Seasonality & Drivers\n")
    dow_best = seas["dow_avg"].idxmax()
    dow_worst = seas["dow_avg"].idxmin()
    lines.append(f"- Strongest day of week: **{dow_best}** ({seas['dow_avg'].max():.0f} avg sales). "
                 f"Weakest: **{dow_worst}** ({seas['dow_avg'].min():.0f} avg sales).")
    month_best = seas["month_avg"].idxmax()
    lines.append(f"- Strongest month: **{month_best}** ({seas['month_avg'].max():.0f} avg sales).")
    if seas["promo_lift_pct"] is not None:
        lines.append(f"- Promotions lift average daily sales by **{seas['promo_lift_pct']:+.1f}%** "
                     f"({seas['promo_effect'][0]:.0f} → {seas['promo_effect'][1]:.0f}).")
    if len(seas["yoy"]) > 1:
        years = list(seas["yoy"].index)
        growth = (seas["yoy"].iloc[-1] - seas["yoy"].iloc[0]) / seas["yoy"].iloc[0] * 100
        lines.append(f"- Year-over-year average daily sales changed by **{growth:+.1f}%** "
                     f"from {years[0]} to {years[-1]}.")

    lines.append("\n## Forecast Summary\n")
    lines.append(f"- Forecasted average daily sales over the next {horizon} days: "
                 f"**{future_df['Predicted_Sales'].mean():.0f}**")
    lines.append(f"- Forecast range (90% confidence): "
                 f"**{future_df['Lower_90'].min():.0f} – {future_df['Upper_90'].max():.0f}**")
    lines.append(f"- See `forecast.csv` for day-by-day predictions and `chart_trend_forecast.png` for the visual.\n")

    lines.append("## Recommended Actions\n")
    lines.append(f"1. Schedule inventory / staffing around **{dow_best}** peaks and scale down on **{dow_worst}**.")
    if seas["promo_lift_pct"] is not None and seas["promo_lift_pct"] > 0:
        lines.append("2. Promotions show a measurable positive lift — consider testing increased promotional "
                     "frequency during historically weak periods.")
    lines.append("3. Re-run this tool monthly as new data arrives to keep the forecast current; "
                 "accuracy will degrade the further past the training window you forecast.")
    lines.append("4. Treat the confidence band as a planning range, not a guarantee — use it to set "
                 "safety stock or best/worst-case revenue scenarios.")

    Path(path).write_text("\n".join(lines))


# --------------------------------------------------------------------------
# 8. MAIN PIPELINE
# --------------------------------------------------------------------------

def run(data_path: str, horizon: int, output_dir: str, test_size: int):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {data_path} ...")
    df = load_data(data_path)
    print(f"  {len(df)} rows, {df['Date'].min().date()} to {df['Date'].max().date()}")

    print("Engineering features ...")
    feat_df = engineer_features(df)

    print("Running exploratory seasonality analysis ...")
    seas = analyze_seasonality(df)

    print("Training models (Linear Regression vs Random Forest) ...")
    results, best_name, train_df, test_df, modeling_df = train_and_select_model(feat_df, test_size)
    print(f"  Selected model: {best_name}")
    for name, res in results.items():
        m = res["metrics"]
        print(f"    {name}: MAE={m['MAE']:.1f} RMSE={m['RMSE']:.1f} MAPE={m['MAPE']:.1f}% R2={m['R2']:.3f}")

    residual_std = float(np.std(test_df["Sales"].values - results[best_name]["pred_test"]))
    best_model = results[best_name]["model"]

    print(f"Forecasting {horizon} days ahead ...")
    future_df = forecast_future(best_model, best_name, feat_df, horizon, residual_std)
    future_df.to_csv(out / "forecast.csv", index=False)

    print("Generating charts ...")
    chart_trend_forecast(df, future_df, out / "chart_trend_forecast.png")
    chart_seasonality(seas, out / "chart_seasonality.png")
    chart_promotion_effect(df, seas, out / "chart_promotion_effect.png")
    chart_model_comparison(test_df, results, out / "chart_model_comparison.png")
    chart_feature_importance(best_model, best_name, out / "chart_feature_importance.png")

    print("Writing report ...")
    write_report(out / "report.md", seas, results, best_name, future_df, horizon, len(df))

    print(f"\nDone. Outputs written to: {out.resolve()}")
    return {
        "results": results,
        "best_name": best_name,
        "future_df": future_df,
        "seasonality": seas,
    }


def main():
    parser = argparse.ArgumentParser(description="Sales Forecasting & Analytics Tool")
    parser.add_argument("--data", default="sales_data.csv", help="Path to historical sales CSV (needs Date, Sales columns)")
    parser.add_argument("--horizon", type=int, default=30, help="Number of days to forecast into the future")
    parser.add_argument("--output-dir", default="outputs", help="Directory to write forecast, charts, and report")
    parser.add_argument("--test-size", type=int, default=60, help="Days held out for model evaluation")
    args = parser.parse_args()

    run(args.data, args.horizon, args.output_dir, args.test_size)


if __name__ == "__main__":
    main()

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "sales_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_and_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")

    # Fill missing sales with time-aware interpolation for continuity.
    df["sales"] = df["sales"].interpolate(method="linear").ffill().bfill()
    df["is_promo"] = df["is_promo"].fillna(0).astype(int)
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Cyclical encodings for seasonality
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)

    # Lag and rolling features
    out["lag_1"] = out["sales"].shift(1)
    out["lag_7"] = out["sales"].shift(7)
    out["rolling_7"] = out["sales"].rolling(7).mean()
    out["rolling_30"] = out["sales"].rolling(30).mean()

    out = out.dropna().reset_index(drop=True)
    return out


def train_test_split_time(df: pd.DataFrame, test_days: int = 90):
    train = df.iloc[:-test_days].copy()
    test = df.iloc[-test_days:].copy()
    return train, test


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, a_min=1e-9, a_max=None))) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def create_future_frame(df: pd.DataFrame, horizon: int = 60) -> pd.DataFrame:
    """Recursive forecast using model inputs that depend on previous predictions."""
    history = df.copy()
    future_dates = pd.date_range(df["date"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    future_rows = []

    for dt in future_dates:
        row = {"date": dt, "is_promo": 0}
        temp = pd.DataFrame([row])
        enriched = create_features(pd.concat([history[["date", "sales", "is_promo"]], temp], ignore_index=True))
        latest = enriched.iloc[-1]
        future_rows.append(latest)

        # Placeholder sales value, replaced later by model prediction in loop below.
        history = pd.concat(
            [
                history,
                pd.DataFrame({"date": [dt], "sales": [history["sales"].iloc[-1]], "is_promo": [0]}),
            ],
            ignore_index=True,
        )

    return pd.DataFrame(future_rows).reset_index(drop=True)


def plot_actual_vs_pred(test_df: pd.DataFrame, preds: np.ndarray):
    plt.figure(figsize=(12, 5))
    plt.plot(test_df["date"], test_df["sales"], label="Actual", linewidth=2)
    plt.plot(test_df["date"], preds, label="Predicted", linewidth=2)
    plt.title("Actual vs Predicted Sales (Test Period)")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()


def plot_future_forecast(history_df: pd.DataFrame, future_df: pd.DataFrame):
    plt.figure(figsize=(12, 5))
    plt.plot(history_df["date"].tail(180), history_df["sales"].tail(180), label="Historical (last 180 days)")
    plt.plot(future_df["date"], future_df["predicted_sales"], label="Forecast (next 60 days)", linewidth=2)
    plt.title("Sales Forecast for Next 60 Days")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "future_forecast.png", dpi=150)
    plt.close()


def main():
    base_df = load_and_clean_data(DATA_PATH)
    feat_df = create_features(base_df)

    feature_cols = [
        "is_promo",
        "year",
        "month",
        "quarter",
        "day_of_week",
        "day_of_year",
        "week_of_year",
        "is_weekend",
        "month_sin",
        "month_cos",
        "dow_sin",
        "dow_cos",
        "lag_1",
        "lag_7",
        "rolling_7",
        "rolling_30",
    ]

    train_df, test_df = train_test_split_time(feat_df, test_days=90)
    X_train, y_train = train_df[feature_cols], train_df["sales"]
    X_test, y_test = test_df[feature_cols], test_df["sales"]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    test_preds = model.predict(X_test)

    metrics = evaluate(y_test.values, test_preds)
    metrics_df = pd.DataFrame([metrics]).round(3)
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    # Build recursive future forecast frame.
    working = base_df.copy()
    future_records = []
    horizon = 60
    for dt in pd.date_range(base_df["date"].max() + pd.Timedelta(days=1), periods=horizon, freq="D"):
        temp = pd.concat(
            [working, pd.DataFrame({"date": [dt], "sales": [np.nan], "is_promo": [0]})],
            ignore_index=True,
        )
        temp_feat = create_features(temp.ffill())
        latest = temp_feat.iloc[-1]
        x_next = latest[feature_cols].to_frame().T
        pred = float(model.predict(x_next)[0])
        future_records.append({"date": dt, "predicted_sales": pred})
        working = pd.concat(
            [working, pd.DataFrame({"date": [dt], "sales": [pred], "is_promo": [0]})],
            ignore_index=True,
        )

    future_df = pd.DataFrame(future_records)
    future_df.to_csv(OUTPUT_DIR / "future_forecast.csv", index=False)

    plot_actual_vs_pred(test_df, test_preds)
    plot_future_forecast(base_df, future_df)

    total_60_day = future_df["predicted_sales"].sum()
    avg_daily_60_day = future_df["predicted_sales"].mean()

    report_text = f"""Sales Forecasting Business Summary
=================================
Data range: {base_df['date'].min().date()} to {base_df['date'].max().date()}
Forecast horizon: 60 days

Model performance (holdout test):
- MAE: {metrics['MAE']:.2f}
- RMSE: {metrics['RMSE']:.2f}
- MAPE: {metrics['MAPE']:.2f}%

Forecast highlights:
- Total projected sales over next 60 days: {total_60_day:.2f}
- Average projected daily sales: {avg_daily_60_day:.2f}

Business use:
- Inventory: use the daily forecast to set reorder points and avoid stockouts.
- Staffing: align labor hours with expected demand peaks.
- Cash flow: estimate near-term revenue for budgeting and vendor payments.
"""
    (OUTPUT_DIR / "business_summary.txt").write_text(report_text, encoding="utf-8")

    print("Pipeline complete. Outputs saved in /outputs:")
    print("- metrics.csv")
    print("- future_forecast.csv")
    print("- actual_vs_predicted.png")
    print("- future_forecast.png")
    print("- business_summary.txt")


if __name__ == "__main__":
    main()

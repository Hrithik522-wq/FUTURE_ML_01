import numpy as np
import pandas as pd


def generate_sales_data(
    start_date: str = "2022-01-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic daily sales data with trend, seasonality, and promotions."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)

    # Long-term growth trend
    trend = np.linspace(220, 320, n)

    # Weekly seasonality (weekend boosts)
    weekday = dates.weekday
    weekly = np.where(weekday >= 5, 45, -10)

    # Yearly seasonality
    day_of_year = dates.dayofyear.values
    yearly = 35 * np.sin(2 * np.pi * day_of_year / 365.25)

    # Occasional promotion days
    promo = rng.choice([0, 1], size=n, p=[0.9, 0.1])
    promo_boost = promo * rng.integers(30, 90, size=n)

    # Random noise
    noise = rng.normal(0, 18, size=n)

    sales = trend + weekly + yearly + promo_boost + noise
    sales = np.maximum(sales, 5).round(2)

    df = pd.DataFrame(
        {
            "date": dates,
            "sales": sales,
            "is_promo": promo,
        }
    )

    # Inject a few missing values to simulate raw business data
    missing_idx = rng.choice(df.index, size=max(1, n // 80), replace=False)
    df.loc[missing_idx, "sales"] = np.nan

    return df


if __name__ == "__main__":
    out_path = "data/sales_data.csv"
    dataset = generate_sales_data()
    dataset.to_csv(out_path, index=False)
    print(f"Sample dataset saved to {out_path} with shape: {dataset.shape}")

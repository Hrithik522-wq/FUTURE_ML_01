# Sales and Demand Forecasting for Businesses

This project builds a practical demand forecasting workflow using historical daily sales data.

## What this includes
- Data cleaning and missing value handling
- Time-based feature engineering (trend and seasonality)
- Forecasting model using `RandomForestRegressor`
- Error metrics: MAE, RMSE, MAPE
- Business-friendly visualizations and summary

## Project structure
- `generate_sample_data.py`: creates realistic daily sales data
- `forecasting_pipeline.py`: trains model, evaluates performance, generates 60-day forecast
- `data/sales_data.csv`: dataset used for forecasting
- `outputs/`: metrics, forecast CSV, charts, and business summary

## How to run
1. Open terminal in the project folder:
   ```bash
   cd "C:\Users\HP\Documents\sales-demand-forecasting"
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate sample business sales dataset:
   ```bash
   python generate_sample_data.py
   ```
4. Run forecasting pipeline:
   ```bash
   python forecasting_pipeline.py
   ```

## Output files
After running, check:
- `outputs/metrics.csv`
- `outputs/future_forecast.csv`
- `outputs/actual_vs_predicted.png`
- `outputs/future_forecast.png`
- `outputs/business_summary.txt`

## Business interpretation
The forecast helps a business:
- plan inventory for expected demand
- align staffing with demand peaks and troughs
- estimate short-term cash flow for budgeting

This is the type of output that can be presented to a store manager or founder for planning decisions.

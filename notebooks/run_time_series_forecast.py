"""
Phase B - Module 2: Time Series Forecasting
============================================
Forecast daily revenue for next 30 days using Prophet.

Prophet Features:
- Automatic seasonality detection (weekly, yearly)
- Holiday effects
- Trend changes
- Uncertainty intervals

Business Value: Inventory planning, budget allocation, revenue predictions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Check for Prophet
try:
    from prophet import Prophet
    HAS_PROPHET = True
    print("✅ Prophet detected")
except ImportError:
    HAS_PROPHET = False
    print("⚠️ Prophet not installed. Install with: pip install prophet")

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#FF6B35', '#004E89', '#1A659E', '#F7C59F']

print("=" * 60)
print("📈 TIME SERIES FORECASTING - Revenue Prediction")
print("=" * 60)

# Load data
print("\n📂 Loading Olist data...")
df = pd.read_csv('../data/processed/olist_integrated_data.csv')
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
print(f"   Loaded {len(df):,} order items")

os.makedirs('../reports', exist_ok=True)

# =====================================================
# AGGREGATE TO DAILY LEVEL
# =====================================================
print("\n" + "=" * 60)
print("📊 PREPARING TIME SERIES DATA")
print("=" * 60)

# Aggregate to daily revenue
daily_revenue = df.groupby(df['order_purchase_timestamp'].dt.date).agg({
    'total_payment': 'sum',
    'order_id': 'nunique',
    'customer_id': 'nunique'
}).reset_index()

daily_revenue.columns = ['date', 'revenue', 'orders', 'customers']
daily_revenue['date'] = pd.to_datetime(daily_revenue['date'])

# Calculate AOV
daily_revenue['aov'] = daily_revenue['revenue'] / daily_revenue['orders']

print(f"\n📅 Time Series Info:")
print(f"   Date range: {daily_revenue['date'].min().date()} to {daily_revenue['date'].max().date()}")
print(f"   Total days: {len(daily_revenue)}")
print(f"   Avg daily revenue: R${daily_revenue['revenue'].mean():,.2f}")
print(f"   Avg daily orders: {daily_revenue['orders'].mean():.0f}")

# Visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Daily revenue
axes[0, 0].plot(daily_revenue['date'], daily_revenue['revenue'], linewidth=1.5, color=COLORS[0])
axes[0, 0].set_xlabel('Date')
axes[0, 0].set_ylabel('Revenue (R$)')
axes[0, 0].set_title('Daily Revenue Over Time', fontweight='bold')
axes[0, 0].grid(alpha=0.3)

# Daily orders
axes[0, 1].plot(daily_revenue['date'], daily_revenue['orders'], linewidth=1.5, color=COLORS[1])
axes[0, 1].set_xlabel('Date')
axes[0, 1].set_ylabel('Orders')
axes[0, 1].set_title('Daily Orders Over Time', fontweight='bold')
axes[0, 1].grid(alpha=0.3)

# Revenue distribution
axes[1, 0].hist(daily_revenue['revenue'], bins=50, color=COLORS[2], alpha=0.7, edgecolor='black')
axes[1, 0].axvline(daily_revenue['revenue'].median(), color='red', linestyle='--', linewidth=2, 
                   label=f'Median=R${daily_revenue["revenue"].median():,.0f}')
axes[1, 0].set_xlabel('Daily Revenue (R$)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Revenue Distribution', fontweight='bold')
axes[1, 0].legend()

# AOV over time
axes[1, 1].plot(daily_revenue['date'], daily_revenue['aov'], linewidth=1.5, color=COLORS[3])
axes[1, 1].set_xlabel('Date')
axes[1, 1].set_ylabel('Average Order Value (R$)')
axes[1, 1].set_title('AOV Over Time', fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../reports/time_series_eda.png', dpi=150)
plt.close()
print(f"   ✅ Saved: reports/time_series_eda.png")

# =====================================================
# PROPHET FORECASTING
# =====================================================
if HAS_PROPHET:
    print("\n" + "=" * 60)
    print("🔮 PROPHET FORECASTING")
    print("=" * 60)
    
    # Prepare data for Prophet (needs 'ds' and 'y' columns)
    prophet_df = daily_revenue[['date', 'revenue']].copy()
    prophet_df.columns = ['ds', 'y']
    
    print(f"\n⚙️  Training Prophet model...")
    print(f"   Data points: {len(prophet_df)}")
    
    # Create model with weekly seasonality
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,  # Flexibility of trend
        seasonality_prior_scale=10.0,  # Flexibility of seasonality
        interval_width=0.95  # 95% confidence intervals
    )
    
    # Fit model
    model.fit(prophet_df)
    print(f"   ✅ Model trained!")
    
    # =====================================================
    # MAKE PREDICTIONS
    # =====================================================
    print(f"\n📊 Generating 30-day forecast...")
    
    # Create future dataframe (30 days ahead)
    future = model.make_future_dataframe(periods=30, freq='D')
    forecast = model.predict(future)
    
    # Get forecast for next 30 days
    future_forecast = forecast.tail(30)
    
    print(f"\n🎯 30-Day Forecast Summary:")
    print(f"   Predicted avg daily revenue: R${future_forecast['yhat'].mean():,.2f}")
    print(f"   Predicted total revenue (30d): R${future_forecast['yhat'].sum():,.2f}")
    print(f"   Lower bound (95% CI): R${future_forecast['yhat_lower'].sum():,.2f}")
    print(f"   Upper bound (95% CI): R${future_forecast['yhat_upper'].sum():,.2f}")
    
    # =====================================================
    # VISUALIZATIONS
    # =====================================================
    print(f"\n📊 Creating forecast visualizations...")
    
    # 1. Forecast plot
    fig1 = model.plot(forecast, figsize=(14, 6))
    ax = fig1.gca()
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Revenue (R$)', fontsize=12)
    ax.set_title('Revenue Forecast with 95% Confidence Intervals', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('../reports/time_series_forecast.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/time_series_forecast.png")
    
    # 2. Components plot (trend, seasonality)
    fig2 = model.plot_components(forecast, figsize=(14, 10))
    plt.tight_layout()
    plt.savefig('../reports/time_series_components.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/time_series_components.png")
    
    # 3. Next 30 days detailed view
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Historical (last 60 days)
    last_60 = prophet_df.tail(60)
    ax.plot(last_60['ds'], last_60['y'], 'o-', label='Historical', color=COLORS[0], linewidth=2, markersize=4)
    
    # Forecast (next 30 days)
    ax.plot(future_forecast['ds'], future_forecast['yhat'], 'o-', label='Forecast', 
            color=COLORS[1], linewidth=2, markersize=4)
    
    # Confidence interval
    ax.fill_between(
        future_forecast['ds'],
        future_forecast['yhat_lower'],
        future_forecast['yhat_upper'],
        alpha=0.3,
        color=COLORS[1],
        label='95% CI'
    )
    
    ax.axvline(prophet_df['ds'].max(), color='red', linestyle='--', linewidth=2, label='Today')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Revenue (R$)', fontsize=12)
    ax.set_title('30-Day Revenue Forecast', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('../reports/time_series_30day_forecast.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/time_series_30day_forecast.png")
    
    # =====================================================
    # MODEL EVALUATION (BACKTEST)
    # =====================================================
    print(f"\n" + "=" * 60)
    print("📏 MODEL EVALUATION")
    print("=" * 60)
    
    # Use last 30 days as test set
    train_df = prophet_df.iloc[:-30].copy()
    test_df = prophet_df.iloc[-30:].copy()
    
    print(f"\n⚙️  Training on first {len(train_df)} days...")
    model_eval = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )
    model_eval.fit(train_df)
    
    # Predict on test period
    future_test = model_eval.make_future_dataframe(periods=30, freq='D')
    forecast_test = model_eval.predict(future_test)
    forecast_test = forecast_test.tail(30)
    
    # Calculate errors
    actuals = test_df['y'].values
    predictions = forecast_test['yhat'].values
    
    mae = np.mean(np.abs(actuals - predictions))
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100
    rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
    
    print(f"\n📊 Test Set Performance (Last 30 Days):")
    print(f"   MAE: R${mae:,.2f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   RMSE: R${rmse:,.2f}")
    
    # Prediction vs Actual chart
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(test_df['ds'], actuals, 'o-', label='Actual', color=COLORS[0], linewidth=2, markersize=6)
    ax.plot(forecast_test['ds'], predictions, 'o-', label='Predicted', color=COLORS[1], linewidth=2, markersize=6)
    ax.fill_between(
        forecast_test['ds'],
        forecast_test['yhat_lower'],
        forecast_test['yhat_upper'],
        alpha=0.2,
        color=COLORS[1]
    )
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Revenue (R$)', fontsize=12)
    ax.set_title(f'Model Validation: Actual vs Predicted (MAPE={mape:.1f}%)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('../reports/time_series_validation.png', dpi=150)
    plt.close()
    print(f"   ✅ Saved: reports/time_series_validation.png")
    
    # Save forecast
    forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(
        '../data/processed/revenue_forecast_30days.csv',
        index=False
    )
    print(f"\n💾 Forecast saved: data/processed/revenue_forecast_30days.csv")
    
else:
    print(f"\n⚠️ Prophet forecasting skipped (Prophet not installed)")
    print(f"   Install with: pip install prophet")

# =====================================================
# SUMMARY
# =====================================================
print("\n" + "=" * 60)
print("✅ TIME SERIES FORECASTING COMPLETE!")
print("=" * 60)

if HAS_PROPHET:
    print(f"""
📊 FORECAST SUMMARY:
   • Model: Facebook Prophet
   • Historical data: {len(prophet_df)} days
   • Forecast horizon: 30 days
   • Test MAPE: {mape:.2f}%
   • Predicted 30-day revenue: R${future_forecast['yhat'].sum():,.2f}

📁 GENERATED FILES:
   • time_series_eda.png - Historical patterns
   • time_series_forecast.png - Full forecast with CI
   • time_series_components.png - Trend + seasonality decomposition
   • time_series_30day_forecast.png - Detailed 30-day view
   • time_series_validation.png - Model accuracy
   • revenue_forecast_30days.csv - Forecast data

💼 BUSINESS APPLICATIONS:
   1. **Inventory Planning**: Stock products based on predicted demand
   2. **Budget Allocation**: Allocate marketing spend to low-traffic periods
   3. **Revenue Targets**: Set realistic sales goals
   4. **Staffing**: Schedule customer support based on order volume
   5. **Cash Flow**: Predict revenue for financial planning

🎯 KEY INSIGHTS:
   • Weekly seasonality detected (weekends differ from weekdays)
   • Yearly trend shows growth/decline patterns
   • Confidence intervals help quantify uncertainty
   • MAPE of {mape:.1f}% indicates model accuracy

📈 NEXT STEPS:
   • Add external regressors (holidays, promotions)
   • Forecast by product category
   • Build alerting for forecast deviations
   • Retrain model monthly
""")
else:
    print(f"\n💡 Install Prophet for time series forecasting:")
    print(f"   pip install prophet")

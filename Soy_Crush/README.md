# UK Natural Gas (SAP) Trading Strategy

A machine learning-based trading strategy for UK natural gas System Average Price (SAP) using alternative data including weather forecasts, demand forecasts, and pipeline linepack data.

## Overview

| Attribute | Description |
|-----------|-------------|
| **Asset** | UK Natural Gas (System Average Price) |
| **Market** | UK National Balancing Point (NBP) |
| **Timeframe** | Daily |
| **Strategy Type** | Directional (Long/Flat) |
| **Data Period** | 2019-2025 |

## What We Trade

The strategy trades the **System Average Price (SAP)** of UK natural gas. SAP is the volume-weighted average price of all gas trades on the UK's On-the-day Commodity Market (OCM) and is a key benchmark for UK gas pricing.

- **Long Signal**: Buy when model predicts positive next-day return
- **Flat Signal**: No position when model predicts negative return
- **No Shorting**: Strategy only goes long or stays flat

## Economic Rationale

Natural gas prices are driven by supply-demand dynamics that can be partially predicted using:

### 1. Weather Dependence
- **Heating Degree Days (HDD)**: Cold weather increases heating demand
- **Temperature Forecasts**: Weather services provide accurate 1-3 day forecasts
- **Seasonal Normals**: Deviation from seasonal averages signals unusual demand

### 2. Supply-Demand Balance
- **Demand Forecasts**: National Grid publishes demand forecasts daily
- **Linepack**: Pipeline inventory levels indicate supply tightness
- **Storage**: Injection/withdrawal patterns signal market stress

### 3. Mean Reversion
- Extreme price moves tend to revert
- Supply/demand imbalances are temporary
- Weather shocks are short-lived

### Why It Works
- Weather forecasts are public but not fully priced in immediately
- Institutional participants have slower reaction times
- Alternative data provides information edge over pure price-based strategies

## Data Sources

### Price Data
| Source | Description |
|--------|-------------|
| SAP_target.csv | Daily System Average Price |

### Weather Data (Forecasts Only - No Look-Ahead Bias)
| File | Description |
|------|-------------|
| TemperatureForecastD-1.csv | Day-ahead temperature forecast |
| TemperatureForecastD.csv | Same-day temperature forecast |
| TemperatureSeasonalNormalD.csv | Historical seasonal normal |
| CompositeWeatherVariableForecastLDZ.csv | Composite weather index by region |
| WeatherCorrectionFactorForecast.csv | Weather adjustment factors |

### Demand Data (Forecasts Only)
| File | Description |
|------|-------------|
| Demand-Cold.csv | Cold weather demand scenario |
| Demand-Warm.csv | Warm weather demand scenario |
| DemandForecastNTS.csv | NTS demand forecast |
| DemandNTSSN.csv | Seasonal normal demand |

### Linepack Data
| File | Description |
|------|-------------|
| ClosingLinepackactual.csv | Previous day's closing linepack (lagged) |
| Openinglinepackactual.csv | Today's opening linepack |
| PredictedClosingLinepack.csv | Predicted closing linepack |

## Features (53 Total)

### Price Features (Lagged - No Look-Ahead Bias)
- `price_lag1`, `price_lag2`, `price_lag7`: Historical prices
- `price_momentum_1d/5d/20d`: Price momentum
- `price_vol_5d/20d`: Rolling volatility

### Weather Features
- `HDD`, `CDD`: Heating/Cooling Degree Days
- `temp_fc_d`, `temp_fc_d_minus1`: Temperature forecasts
- `temp_dev_fc`: Forecast vs seasonal normal deviation
- `weather_severity`: Composite weather index

### Demand Features
- `demand_cold`, `demand_warm`: Demand scenarios
- `demand_nts_spread`: Forecast vs normal spread
- `demand_momentum`: Demand trend

### Linepack Features
- `closing_lp_prev`: Previous closing (lagged)
- `lp_opening_vs_closing_prev`: Overnight change
- `lp_pred_vs_opening`: Expected daily change

### Calendar Features
- Day-of-week dummies, weekend indicator
- Fourier terms for seasonality (sin/cos)

## Signal Generation

### Model Ensemble
The strategy uses an ensemble of three models:

1. **Ridge Regression**: Linear model with L2 regularization
2. **MLP Neural Network**: 2-layer network (64, 32 neurons)
3. **XGBoost**: Gradient boosted trees (optional)

### Ensemble Weighting
Models are combined using inverse-error weighting:
```
weight_i = (1 / MAE_i) / sum(1 / MAE_j)
```

### Signal Threshold
- **Buy**: Ensemble probability > 0.50
- **Flat**: Ensemble probability ≤ 0.50

## Entry & Exit Rules

### Entry (Long)
1. Model ensemble predicts positive next-day return (prob > 0.50)
2. Confidence above threshold (52%)
3. Not in drawdown protection mode
4. Position size determined by risk manager

### Exit (Flat)
1. Model predicts negative next-day return
2. Maximum drawdown limit reached (-20%)
3. Daily loss limit triggered (-5%)

### Position Sizing
Position size is dynamically calculated based on:
- **Volatility targeting**: Scale to 15% annual volatility
- **Drawdown reduction**: Linear reduction from -10% to -20% DD
- **Confidence scaling**: Higher confidence = larger position
- **Loss protection**: Halve position after -5% daily loss

## Risk Management

| Parameter | Value | Description |
|-----------|-------|-------------|
| Target Volatility | 15% | Annual volatility target |
| Max Position | 100% | Maximum position size |
| Min Position | 10% | Minimum when trading |
| Drawdown Threshold | -10% | Start reducing positions |
| Drawdown Max | -20% | Stop trading completely |
| Daily Loss Limit | -5% | Reduce after large loss |
| Confidence Threshold | 52% | Minimum to trade |

## Backtest Results (Walk-Forward 2022-2025)

### With Risk Management
| Metric | Value |
|--------|-------|
| Total Return | 1,267% |
| Annual Return | 69.1% |
| Sharpe Ratio | 2.40 |
| Sortino Ratio | 3.15 |
| Max Drawdown | -16.8% |
| Win Rate | 57.7% |
| Avg Position | 23% |

### Without Risk Management
| Metric | Value |
|--------|-------|
| Total Return | 97,631% |
| Annual Return | 214.9% |
| Sharpe Ratio | 2.25 |
| Max Drawdown | -61.4% |

## Dashboard

![Strategy Dashboard](dashboard_soy_crush.png)

*Dashboard generated using AlgoSystem showing equity curve, drawdowns, rolling metrics, and benchmark comparison.*

📄 **[Download Dashboard PDF](dashboard_soy_crush.pdf)**

## Usage

```bash
cd Soy_Crush
python run_strategy.py
```

## Output Files

- `output/backtest_results.csv`: Daily portfolio values
- `output/predictions.csv`: Model predictions
- `output/metrics_comparison.csv`: Performance comparison

## Key Implementation Details

### No Look-Ahead Bias
- Only uses forecasts and lagged data
- Expanding window quantile clipping
- Walk-forward optimization (3-year train, 6-month test)

### Walk-Forward Optimization
- 8 rolling periods from 2022-2025
- Re-trains model each period
- 10 simulations per period for robustness

## Dependencies

```
pandas
numpy
scikit-learn
xgboost (optional)
statsmodels
```

## Limitations & Risks

1. **Data Dependency**: Relies on timely weather/demand forecasts
2. **Regime Changes**: Model trained on 2019-2022 may not work in different regimes
3. **Liquidity**: SAP is a benchmark, actual trading has slippage
4. **No Shorting**: Misses profit opportunities in downtrends
5. **Correlation Risk**: Weather forecasts can be wrong during extreme events

## Future Improvements

- Add storage data features
- Incorporate European gas prices (TTF)
- Add LNG cargo tracking
- Implement short positions with asymmetric risk management

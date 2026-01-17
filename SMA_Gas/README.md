# UK Natural Gas SAP Strategy (MLR + ANN Ensemble)

A hybrid machine learning strategy combining Multiple Linear Regression (Ridge) and Artificial Neural Networks (MLP) to trade UK natural gas System Average Price using weather, demand, and linepack alternative data.

## Overview

| Attribute | Description |
|-----------|-------------|
| **Asset** | UK Natural Gas (System Average Price) |
| **Market** | UK National Balancing Point (NBP) |
| **Timeframe** | Daily |
| **Strategy Type** | Directional (Long/Flat) |
| **Models** | Ridge Regression + MLP Neural Network |
| **Data Period** | 2019-2025 |

## What We Trade

The strategy trades the **System Average Price (SAP)** - the volume-weighted average price of UK natural gas on the On-the-day Commodity Market (OCM).

- **Long Signal**: Combined model predicts positive next-day return
- **Flat Signal**: Combined model predicts negative return
- **No Shorting**: Long-only strategy

## Economic Rationale

### Supply-Demand Fundamentals
UK natural gas prices are driven by predictable supply-demand dynamics:

1. **Weather-Driven Demand**
   - Gas demand is highly correlated with temperature
   - Cold weather = more heating = higher demand = higher prices
   - Weather forecasts (1-3 days) are reasonably accurate

2. **Pipeline Constraints (Linepack)**
   - Linepack = gas stored in pipelines
   - Low linepack indicates supply tightness
   - National Grid publishes opening/closing linepack daily

3. **Predictable Seasonality**
   - Winter = high demand, summer = low demand
   - Day-of-week effects (lower weekend demand)
   - Holiday effects (industrial shutdown)

### Why Machine Learning?
- Non-linear relationships between weather and prices
- Complex interactions between multiple data sources
- Pattern recognition across seasonal cycles
- Ensemble methods reduce model-specific errors

## Data Sources

### Price Data
| File | Description |
|------|-------------|
| SAP_target.csv | Daily System Average Price |

### Weather Data (Forecasts Only - No Look-Ahead Bias)
| File | Description |
|------|-------------|
| TemperatureForecastD-1.csv | Day-ahead temperature forecast |
| TemperatureForecastD.csv | Same-day temperature forecast |
| TemperatureSeasonalNormalD-1.csv | Seasonal normal (D-1) |
| TemperatureSeasonalNormalD.csv | Seasonal normal (D) |
| TemperatureSeasonalNormalD+1.csv | Seasonal normal (D+1) |
| CompositeWeatherVariableForecastLDZ(NW/SC/SE).csv | Regional weather indices |
| WeatherCorrectionFactorForecast(NW/SC/SE).csv | Weather adjustment factors |

### Demand Data (Forecasts Only)
| File | Description |
|------|-------------|
| Demand-Cold.csv | Cold weather demand scenario |
| Demand-Warm.csv | Warm weather demand scenario |
| DemandForecastNTS.csv | NTS demand forecast |
| DemandForecastConfidenceInterval.csv | Forecast confidence |
| DemandNTSSN.csv | Seasonal normal demand |

### Linepack Data
| File | Description |
|------|-------------|
| ClosingLinepackactual.csv | Yesterday's closing (lagged 1 day) |
| Openinglinepackactual.csv | Today's opening linepack |
| PredictedClosingLinepack(PCLP1).csv | Predicted closing linepack |

## Features (48 Total)

### Temperature Features
- `HDD`, `CDD`: Heating/Cooling Degree Days (from forecast)
- `temp_fc_d`, `temp_fc_d_minus1`: Temperature forecasts
- `temp_sn_d`, `temp_sn_d_minus1`, `temp_sn_d_plus1`: Seasonal normals
- `temp_dev_fc`, `temp_dev_fc_minus1`: Forecast vs normal deviation

### Price Features (All Lagged)
- `price_lag1`, `price_lag2`, `price_lag7`: Historical prices
- `price_momentum_1d/5d/20d`: Price momentum
- `price_volatility_5d/20d`: Rolling volatility

### Linepack Features
- `closing_linepack_prev`: Yesterday's closing (properly lagged)
- `opening_linepack_actual`: Today's opening
- `predicted_closing_linepack`: Forecast
- `lp_opening_vs_closing_prev`: Overnight change
- `lp_pred_vs_opening`: Expected daily change

### Demand Features
- `demand_cold`, `demand_warm`: Scenario forecasts
- `demand_forecast_nts`, `demand_ntssn`: NTS forecasts
- `demand_diff`, `demand_avg`: Derived demand metrics
- `demand_nts_spread`, `demand_forecast_ratio`: Relative measures
- `demand_forecast_lag1/lag7`, `demand_momentum`: Lagged features

### Weather Composite Features
- `CompositeWeatherVariableForecastLDZ(NW/SC/SE)`: Regional indices
- `WeatherCorrectionFactorForecast(NW/SC/SE)`: Adjustment factors

### Calendar Features
- `dow_0` through `dow_6`: Day-of-week dummies
- `is_weekend`, `is_holiday`, `friday_startup`
- `sin7`, `cos7`, `sin365`, `cos365`: Fourier seasonality

## Signal Generation

### Model Architecture

#### 1. Ridge Regression (MLR)
```python
Ridge(alpha=1.0)
```
- Linear model with L2 regularization
- Captures linear relationships
- Robust to multicollinearity

#### 2. MLP Neural Network (ANN)
```python
MLPRegressor(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    learning_rate_init=0.01,
    alpha=0.01,
    max_iter=500,
    early_stopping=True
)
```
- Captures non-linear patterns
- Two hidden layers (100, 50 neurons)
- Early stopping prevents overfitting

### Ensemble Method
Models are combined using **inverse-error weighting**:

```
weight_MLR = 1 / MSE_MLR
weight_ANN = 1 / MSE_ANN
combined = (weight_MLR * pred_MLR + weight_ANN * pred_ANN) / (weight_MLR + weight_ANN)
```

### Signal Generation
1. Ensemble outputs probability of positive return
2. **Buy Signal**: probability > 0.50
3. **Flat Signal**: probability ≤ 0.50

## Entry & Exit Rules

### Entry (Long)
1. Combined model predicts positive next-day return
2. Signal generated at end of day
3. Position taken at next day's open

### Exit (Flat)
1. Combined model predicts negative return
2. Close position at next day's open

### Position Sizing
- Full position (100%) when signal is active
- No position when signal is inactive

## Risk Management

### Built-in Protections
| Feature | Implementation |
|---------|----------------|
| Time-Series CV | 5-fold TimeSeriesSplit prevents overfitting |
| Regularization | Ridge (L2) and MLP (alpha) regularization |
| Early Stopping | MLP stops when validation loss plateaus |
| Feature Selection | Uses pre-selected best features |

### Backtest Metrics Tracked
- Sharpe Ratio (risk-adjusted return)
- Sortino Ratio (downside risk)
- Calmar Ratio (return vs drawdown)
- Maximum Drawdown
- R-squared (trend consistency)

## Backtest Results (20 Simulations, 95% CI)

| Metric | Mean | 95% CI |
|--------|------|--------|
| Sharpe Ratio | 1.93 | [1.84, 2.02] |
| Sortino Ratio | 3.76 | [3.60, 3.91] |
| Calmar Ratio | 4.25 | [4.06, 4.43] |
| Max Drawdown | -21.7% | [-22.7%, -20.7%] |
| R-squared | 0.92 | [0.91, 0.93] |
| Final Value | 4.75x | [4.30x, 5.20x] |

## Dashboard

![Strategy Dashboard](dashboard_sma_gas.png)

*Dashboard generated using AlgoSystem showing equity curve, drawdowns, rolling metrics, and benchmark comparison.*

📄 **[Download Dashboard PDF](dashboard_sma_gas.pdf)**

## Usage

```bash
cd SMA_Gas
python main.py
```

## Output

Results are printed to console including:
- Model accuracy, F1-score, ROC-AUC
- Correlation coefficients (R²)
- Portfolio metrics (Sharpe, Sortino, Calmar)
- 95% confidence intervals across simulations

## Key Implementation Details

### Look-Ahead Bias Prevention
The following were **removed** to prevent look-ahead bias:
- `temp_ac_d_plus1`: Next-day actual temperature
- `demand_actual_ntsd_plus1`: Next-day actual demand
- `linepack_hourly_agg_d_plus1`: Next-day actual linepack
- `demand_forecast_error`: Used actual data in calculation

### Expanding Window Quantile Clipping
Target variable clipping uses expanding windows:
```python
expanding_q01 = df["target"].expanding(min_periods=50).quantile(0.01)
expanding_q99 = df["target"].expanding(min_periods=50).quantile(0.99)
```
This ensures we only use historical data for outlier detection.

## Dependencies

```
pandas
numpy
scikit-learn
statsmodels
scipy
matplotlib
```

## Limitations & Risks

1. **Forecast Accuracy**: Strategy depends on weather/demand forecast quality
2. **Regime Changes**: 2022 energy crisis may not repeat
3. **Model Decay**: Performance may degrade over time
4. **Execution**: No transaction costs or slippage modeled
5. **Liquidity**: SAP is a benchmark; actual trading has friction

## Comparison with Soy_Crush Strategy

| Aspect | SMA_Gas | Soy_Crush |
|--------|---------|-----------|
| Models | Ridge + MLP | Ridge + MLP + XGBoost |
| Risk Mgmt | None (full position) | Volatility targeting, DD limits |
| Walk-Forward | Multiple simulations | Rolling windows |
| Position Sizing | Binary (0/1) | Dynamic (0-100%) |

## Future Improvements

- Add volatility-based position sizing
- Implement drawdown-based position reduction
- Add XGBoost to ensemble
- Incorporate storage injection/withdrawal data
- Add European gas prices (TTF) correlation

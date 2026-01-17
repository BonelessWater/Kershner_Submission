# Building Permits Growth Strategy

A quantitative equity strategy that uses US building permit data to predict returns of housing-related stocks. The strategy employs XGBoost and Ridge regression ensemble with walk-forward optimization.

## Overview

| Attribute | Description |
|-----------|-------------|
| **Asset Class** | US Equities (Housing Sector) |
| **Universe** | Homebuilders, Materials, Housing ETFs, REITs |
| **Timeframe** | Monthly (rebalance) |
| **Strategy Type** | Long-only, factor-based |
| **Signal Source** | US Census Bureau Building Permits |
| **Data Period** | 2000-2024 |

## What We Trade

The strategy trades a diversified basket of housing-related equities:

### Universe
| Category | Tickers | Description |
|----------|---------|-------------|
| **Homebuilders** | DHI, PHM, LEN, NVR, KBH, TOL | Major US homebuilding companies |
| **Materials** | MAS, MLM, VMC | Building materials suppliers |
| **ETFs** | XHB, ITB | SPDR Homebuilders, iShares Home Construction |
| **REITs** | EQR, AVB, ESS | Residential REITs |
| **Benchmark** | SPY | S&P 500 for comparison |

### Position Types
- **Long**: When building permits signal positive outlook
- **Flat/Reduced**: When building permits signal weakness
- **No Shorting**: Long-only strategy

## Economic Rationale

### Why Building Permits?

Building permits are a **leading economic indicator** that predicts housing market activity 6-12 months ahead:

1. **Construction Pipeline**
   - Permits precede housing starts by 1-2 months
   - Housing starts precede completions by 6-9 months
   - Creates predictable revenue visibility for homebuilders

2. **Economic Multiplier**
   - Each new home creates $90,000+ in economic activity
   - Supports materials, labor, appliances, financing
   - Ripple effects through local economies

3. **Interest Rate Sensitivity**
   - Permits respond quickly to mortgage rate changes
   - Captures early signals of housing demand shifts
   - Leading indicator for Federal Reserve policy impact

### Academic Foundation
- Building permits included in Conference Board Leading Economic Index
- Strong correlation with homebuilder earnings (R² ≈ 0.6)
- 3-6 month lead time on housing market turns

### Why It Works
- Permits data is public but not immediately priced in
- Monthly data provides actionable trading frequency
- Institutional analysts focus on quarterly earnings, not permits
- Small investor edge in alternative data interpretation

## Data Sources

### Primary Signal
| Source | Frequency | Description |
|--------|-----------|-------------|
| building_permits_max.csv | Monthly | US Census Bureau permit issuances |

### Price Data
| Source | Description |
|--------|-------------|
| Yahoo Finance | Daily OHLCV for all universe tickers |
| Cached to parquet | prices.parquet, returns.parquet |

### Macro Data (Optional Enhancements)
| Source | Description |
|--------|-------------|
| Treasury 10Y (^TNX) | Interest rate proxy |
| VIX (^VIX) | Market volatility regime |

## Features (68 Total)

### Building Permits Features

#### Growth Metrics
- `bpg`: Month-over-month permit growth
- `bpg_yoy`: Year-over-year growth
- `bpg_qoq`: Quarter-over-quarter growth
- `bpg_lag1/2/3/6/12`: Lagged growth values

#### Momentum Features
- `momentum_3m/6m/12m`: Multi-horizon momentum
- `bpg_ma_3m/6m/12m`: Moving average of growth
- `bpg_acceleration`: Second derivative of growth

#### Trend Features
- `trend_3m/6m/12m`: Count of positive months
- `trend_strength`: Trend consistency (0-1)
- `permits_vs_ma_6m/12m/24m`: Deviation from moving averages

#### Volatility & Z-Scores
- `bpg_vol_3m/6m/12m`: Rolling volatility
- `permits_zscore_12m/24m`: Standardized deviation

#### Regime Indicators
- `high_permit_regime`: Above 36-month median
- `growth_regime`: Positive 6-month average
- `accel_regime`: Accelerating growth
- `permits_bullish/bearish/neutral`: Composite signals

### Technical Features (Per Ticker)
- Moving averages: MA20, MA50, MA200
- Price vs MAs: `above_ma20/50/200`
- RSI (14-day)
- Momentum: 1m, 3m, 6m returns
- Volatility: 20-day realized vol
- Trend strength: Composite MA signal

### Macro Features
- `treasury_10y`: Interest rate level
- `vix`: Volatility index
- Changes and moving averages of above

### Seasonal Features
- `month`, `quarter`
- `is_spring`: March-May indicator (peak permit season)

## Signal Generation

### Model Architecture

#### 1. XGBoost Regressor
```python
XGBRegressor(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0
)
```
- Gradient boosted trees
- Captures non-linear permit/return relationships
- L1 and L2 regularization

#### 2. Ridge Regression (Blending)
```python
Ridge(alpha=10.0)
```
- Linear model for stability
- Reduces overfitting
- Ensemble stabilizer

### Model Blending
```python
class BlendedPredictor:
    xgb_weight = 0.7
    ridge_weight = 0.3

    prediction = (xgb_weight * xgb_pred + ridge_weight * ridge_pred)
```

### Feature Selection
Lasso-based feature selection (top 30 features):
```python
Lasso(alpha=0.001)
# Select features with highest absolute coefficients
```

### Signal Threshold
- **Long Signal**: Predicted return > 0
- **Position Size**: Confidence-weighted (scaled by prediction magnitude)

## Entry & Exit Rules

### Entry (Long)
1. Model predicts positive next-month return
2. Universe filtered by correlation to permits (>15%)
3. Position sized by inverse volatility
4. Rebalance at month-end

### Exit
1. Model predicts negative return → reduce/exit
2. Monthly rebalance updates all positions
3. Maximum position cap: 15% per ticker

### Position Sizing
```python
# Inverse volatility weighting
weight_i = (1 / volatility_i) / sum(1 / volatility_j)

# Confidence scaling
position_i = weight_i * confidence_i * TARGET_EXPOSURE
position_i = min(position_i, MAX_POSITION)  # Cap at 15%
```

### Dynamic Universe Selection
Tickers are selected based on rolling correlation to permit growth:
```python
correlation = returns.rolling(36).corr(permit_growth)
selected = tickers where correlation > 0.15
```

## Risk Management

### Portfolio Level
| Parameter | Value | Description |
|-----------|-------|-------------|
| Target Exposure | 80% | Maximum gross exposure |
| Max Position | 15% | Per-ticker limit |
| Min Correlation | 15% | Universe inclusion threshold |

### Signal Level
| Feature | Implementation |
|---------|----------------|
| Confidence Weighting | Position scaled by prediction magnitude |
| Inverse Volatility | Lower weight to volatile stocks |
| Walk-Forward | 10-year train, 12-month test windows |

### Model Validation
- Time-series cross-validation (no future data leakage)
- Walk-forward optimization with expanding windows
- Feature selection within each training period

## Backtest Results (Walk-Forward 2010-2024)

| Metric | Value |
|--------|-------|
| Total Return | 155.27% |
| Annual Return | 3.70% |
| Sharpe Ratio | 0.36 |
| Max Drawdown | -35.9% |
| Alpha (vs SPY) | +4.33% |
| Win Rate | 54.2% |

### Period-by-Period Performance
| Period | Train | Test | Return |
|--------|-------|------|--------|
| 1 | 2000-2010 | 2010-2011 | +8.2% |
| 2 | 2000-2011 | 2011-2012 | -3.4% |
| ... | ... | ... | ... |

## Dashboard

![Strategy Dashboard](dashboard_bpg.png)

*Dashboard generated using AlgoSystem showing equity curve, drawdowns, rolling metrics, and benchmark comparison.*

📄 **[Download Dashboard PDF](dashboard_bpg.pdf)**

## Usage

### Basic Run
```bash
cd Building_Permit_Growth
python enhanced_strategy.py
```

### Files Generated
```
output/
├── backtest_results.csv    # Daily portfolio values
├── monthly_returns.csv     # Monthly return series
├── predictions.csv         # Model predictions
└── feature_importance.csv  # XGBoost feature rankings
```

## Project Structure

```
Building_Permit_Growth/
├── enhanced_strategy.py     # Main strategy (XGBoost + Ridge)
├── building_permits_strategy.py  # Original implementation
├── run_backtest_algosystem.py    # Backtest engine
├── risk_management.py       # Position sizing
├── generate_signals.py      # Signal generation
├── data/
│   ├── building_permits_max.csv
│   ├── prices.parquet       # Cached price data
│   ├── returns.parquet      # Cached returns
│   └── macro.parquet        # Macro data cache
└── output/                  # Generated results
```

## Dependencies

```
pandas
numpy
yfinance
xgboost
scikit-learn
matplotlib
```

## Limitations & Risks

1. **Data Lag**: Census Bureau releases permits with 2-week delay
2. **Revision Risk**: Initial estimates are revised
3. **Sector Concentration**: High correlation within universe
4. **Interest Rate Sensitivity**: Strategy exposed to rate shocks
5. **Economic Cycles**: Underperforms in housing downturns
6. **Backtesting Bias**: Walk-forward helps but doesn't eliminate

## Economic Scenarios

### Bullish Scenarios
- Falling interest rates
- Strong employment growth
- Millennials entering prime home-buying age
- Low housing inventory

### Bearish Scenarios
- Rising mortgage rates
- Recession/job losses
- Housing affordability crisis
- Overbuilding leading to inventory glut

## Future Improvements

1. **Additional Data**
   - Housing starts (construction activity)
   - Mortgage applications
   - Home sales (new & existing)
   - Lumber/materials prices

2. **Model Enhancements**
   - Add LSTM for sequence modeling
   - Incorporate sentiment from earnings calls
   - Regional permit data (state-level)

3. **Risk Management**
   - Implement stop-losses
   - Add VIX-based position scaling
   - Sector hedging with short positions

## References

1. US Census Bureau - Building Permits Survey
2. Conference Board Leading Economic Index methodology
3. "Housing's Contribution to GDP" - NAHB Economics

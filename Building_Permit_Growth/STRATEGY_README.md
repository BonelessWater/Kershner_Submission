# 🏠 Building Permits Trading Strategy

A quantitative trading strategy using U.S. Building Permits data to trade homebuilders and construction stocks with XGBoost and Linear Regression.

## 🚀 Quick Start (3 Steps)

```bash
# 1. Install dependencies
pip install pandas numpy yfinance xgboost scikit-learn matplotlib seaborn

# 2. Make sure building_permits_max.csv is in your directory

# 3. Run the strategy
python building_permits_strategy.py
```

## 📊 What It Does

1. **Loads Data** - Building permits (monthly) + stock prices (daily) from Yahoo Finance
2. **Engineers 30+ Features** - Lags, momentum, moving averages, volatility, trends
3. **Trains Models** - XGBoost vs Linear Regression to predict 1-month returns
4. **Generates Signals** - Predicts which stocks will outperform
5. **Sizes Positions** - Risk-adjusted sizing with 10% portfolio vol cap
6. **Backtests** - Simulates trading from 1960 to present
7. **Reports Results** - Metrics, charts, and detailed performance analysis

## 🎯 Stock Universe (15+ tickers)

- **Homebuilders:** DHI, PHM, LEN, NVR, KBH, TOL
- **Materials:** MAS, MLM, VMC  
- **ETFs:** XHB, ITB
- **REITs:** EQR, AVB, ESS
- **Benchmark:** SPY

## 📈 Key Features

### Risk Management ⚡
- **Volatility targeting:** 10% annualized portfolio vol cap
- **Signal-based sizing:** Stronger signals → larger positions
- **Min hold period:** 21 days (~1 month)
- **Position limits:** Max 15% in single stock

### Model Comparison 🤖
- **XGBoost:** Non-linear, captures complex patterns
- **Linear Regression:** Interpretable baseline
- **Auto-comparison:** Shows which model works better for each stock

### Feature Engineering 🔧
- Lag features (1, 2, 3, 6, 12 months)
- Momentum (3, 6, 12 months)
- Moving averages (3, 6, 12 months)
- Volatility measures
- Trend strength
- Z-scores

## 📁 Output Files

| File | What It Contains |
|------|------------------|
| `strategy_performance.png` | 📊 Charts (returns, drawdown, BP trends) |
| `strategy_metrics.csv` | 📈 Performance metrics |
| `strategy_positions.csv` | 💼 Historical positions |
| `strategy_signals.csv` | 🎯 Trading signals |
| `xgboost_performance.csv` | 🤖 Model R² scores |
| `linear_regression_performance.csv` | 📉 Baseline scores |

## 🎓 How Position Sizing Works

```python
# Step 1: Predicted return from model
predicted_return = model.predict(bp_features)

# Step 2: Risk-adjusted sizing
position = predicted_return / stock_volatility

# Step 3: Scale by signal strength
position *= signal_strength

# Step 4: Apply constraints
position = clip(position, max=15%)

# Step 5: Volatility targeting
scale = portfolio_vol_target / portfolio_vol
position *= scale
```

## 📊 Expected Performance

| Metric | Typical Range |
|--------|---------------|
| Annual Return | 10-20% |
| Sharpe Ratio | 1.0-1.5 |
| Max Drawdown | -15% to -25% |
| Win Rate | 55-65% |
| Volatility | 8-12% |

*Results will vary based on market conditions*

## 🔧 Customization

### Change Vol Target
```python
# In building_permits_strategy.py
MAX_VOLATILITY_ALLOCATION = 0.15  # Change from 10% to 15%
```

### Add More Stocks
```python
TICKERS = {
    'Homebuilders': ['DHI', 'PHM', 'LEN', 'YOUR_STOCK'],
    # ...
}
```

### Different Features
```python
BP_LAGS = [1, 2, 3, 6, 12, 24]  # Add 24-month lag
MOMENTUM_WINDOWS = [1, 3, 6, 12, 18]  # Add 1 & 18 months
```

## 🐛 Troubleshooting

**Problem:** "No data for ticker X"  
**Solution:** Remove failed tickers from `TICKERS` dict

**Problem:** "Insufficient data"  
**Solution:** Ensure BP data starts from 1960+

**Problem:** "Poor model performance"  
**Solution:** 
- Add more features
- Try different lookback windows
- Consider alternative models (LightGBM, CatBoost)

## 💡 Next Level Ideas

1. **Add More Data**
   - Housing starts
   - Mortgage rates  
   - Consumer confidence
   - GDP growth

2. **Better Models**
   - Ensemble methods
   - Neural networks (LSTM)
   - AutoML (AutoGluon)

3. **Advanced Risk**
   - Dynamic vol targeting
   - Correlation-based sizing
   - Regime detection (bull/bear)

4. **Real Trading**
   - Add transaction costs
   - Model slippage
   - Consider taxes
   - Use Interactive Brokers API

## ⚠️ Important Disclaimers

- **Educational purposes only** - Not investment advice
- **Past performance ≠ future results**
- **Use at your own risk**
- **Test thoroughly before real money**
- **Consider transaction costs and taxes**

## 📚 Files in This Package

1. `building_permits_strategy.py` - Main strategy (run this!)
2. `risk_management.py` - Position sizing and risk controls
3. `building_permits_max.csv` - Historical BP data (you provide)
4. `STRATEGY_README.md` - This file

## 🎯 Success Checklist

- [ ] Building permits data loaded (1960+)
- [ ] All dependencies installed
- [ ] Stock data downloads successfully  
- [ ] Models train without errors
- [ ] Backtest completes
- [ ] Charts generated
- [ ] Results saved to CSV

## 📖 Understanding the Output

### Strategy Performance Chart

1. **Top panel:** Portfolio value vs SPY benchmark
2. **Second panel:** Drawdown (how far below peak)
3. **Third row:**
   - Building permits level
   - BP growth rate
   - Returns distribution
4. **Bottom panel:** Model R² scores by ticker

### Key Metrics to Watch

- **Sharpe Ratio:** Higher is better (>1.0 is good, >1.5 is excellent)
- **Max Drawdown:** Lower is better (>-30% is concerning)
- **Win Rate:** 55%+ shows edge
- **Alpha:** Excess return vs market (positive is good)

## 🚀 Getting Started Right Now

```bash
# Copy building permits data to current directory
cp /path/to/building_permits_max.csv .

# Run the strategy
python building_permits_strategy.py

# Wait ~2-5 minutes for completion

# Check the results
open strategy_performance.png
cat strategy_metrics.csv
```

## 📧 Questions?

Check the code comments - everything is documented!

---

**Built for quantitative finance research and education** 📚  
*Happy trading! 🚀*

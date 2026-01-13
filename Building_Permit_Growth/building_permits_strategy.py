"""
Building Permits Trading Strategy
Uses monthly building permits data to trade homebuilders, materials, and REITs
Models: XGBoost vs Linear Regression
Risk Management: 10% volatility cap, signal-based position sizing
"""

from pathlib import Path
import pandas as pd
import numpy as np
import yfinance as yf
from time import sleep
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML imports
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Plotting
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('darkgrid')

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

PRICES_FILE = DATA_DIR / "prices.parquet"
RETURNS_FILE = DATA_DIR / "returns.parquet"

# ============================================================================
# CONFIGURATION
# ============================================================================

# Universe of stocks to trade
TICKERS = {
    'Homebuilders': ['DHI', 'PHM', 'LEN', 'NVR', 'KBH', 'TOL'],
    'Materials': ['MAS', 'MLM', 'VMC'],
    'ETFs': ['XHB', 'ITB'],
    'REITs': ['EQR', 'AVB', 'ESS'],
    'Benchmark': ['SPY']  # S&P 500 for comparison
}

ALL_TICKERS = [t for category in TICKERS.values() for t in category]

# Risk parameters
MAX_VOLATILITY_ALLOCATION = 0.10  # 10% of portfolio vol
MIN_HOLD_PERIOD = 21  # Trading days (~1 month)
LOOKBACK_PERIOD = 252  # 1 year for volatility calculation

# Feature engineering parameters
BP_LAGS = [1, 2, 3, 6, 12]  # Lag building permits by these months
MOMENTUM_WINDOWS = [3, 6, 12]  # Momentum windows in months

# ============================================================================
# DATA LOADING
# ============================================================================

def load_building_permits(filepath='building_permits_max.csv'):
    """Load and process building permits data"""
    print("📊 Loading building permits data...")
    
    bp = pd.read_csv(filepath)
    bp['date'] = pd.to_datetime(bp['date'])
    bp = bp.sort_values('date').set_index('date')
    bp.columns = ['permits']
    
    # Calculate Building Permits Growth (BPG)
    bp['bpg'] = bp['permits'].pct_change()
    bp['bpg_yoy'] = bp['permits'].pct_change(12)  # Year-over-year
    
    # Remove outliers (likely data errors)
    bp['bpg'] = bp['bpg'].clip(lower=-0.5, upper=0.5)
    
    print(f"   ✅ Loaded {len(bp)} months of data")
    print(f"   📅 Date range: {bp.index.min()} to {bp.index.max()}")
    print(f"   📈 Mean permits: {bp['permits'].mean():.0f} thousand")
    
    return bp

def load_stock_data(tickers, start_date, end_date, cache_only=False):
    """
    Loads stock prices and returns.
    If cache_only=True, NEVER attempts download.
    """

    if PRICES_FILE.exists() and RETURNS_FILE.exists():
        print("📦 Loading stock data from parquet cache")
        prices = pd.read_parquet(PRICES_FILE)
        returns = pd.read_parquet(RETURNS_FILE)
        return prices, returns

    if cache_only:
        raise RuntimeError("❌ Stock data cache not found. Run full strategy first.")

    # ------------------------------
    # DOWNLOAD BLOCK (TRAINING ONLY)
    # ------------------------------
    print("⬇️ Downloading stock data from Yahoo Finance")

    price_dict = {}

    for t in tickers:
        print(f"Downloading {t}")
        try:
            df = yf.Ticker(t).history(
                start=start_date,
                end=end_date,
                auto_adjust=False
            )

            if df.empty:
                print(f"⚠️ No data for {t}")
                continue

            price_dict[t] = df["Adj Close"]

            sleep(0.5)  # 🔑 prevents Yahoo blocking

        except Exception as e:
            print(f"❌ Failed {t}: {e}")

    if not price_dict:
        raise RuntimeError("No stock data downloaded — aborting.")

    # ------------------------------
    # 3. CLEAN + ALIGN
    # ------------------------------
    prices = pd.DataFrame(price_dict).sort_index()
    returns = prices.pct_change().dropna(how="all")

    # ------------------------------
    # 4. SAVE TO PARQUET
    # ------------------------------
    prices.to_parquet(PRICES_FILE)
    returns.to_parquet(RETURNS_FILE)

    print("✅ Stock data cached to parquet")

    return prices, returns

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def create_features(bp_data):
    """
    Create features from building permits data for ML models
    """
    print("\n🔧 Engineering features...")
    
    df = bp_data.copy()
    
    # 1. Lagged values
    for lag in BP_LAGS:
        df[f'bpg_lag{lag}'] = df['bpg'].shift(lag)
        df[f'permits_lag{lag}'] = df['permits'].shift(lag)
    
    # 2. Momentum features (rate of change)
    for window in MOMENTUM_WINDOWS:
        df[f'momentum_{window}m'] = (df['permits'] / df['permits'].shift(window) - 1)
    
    # 3. Moving averages
    for window in [3, 6, 12]:
        df[f'ma_{window}m'] = df['permits'].rolling(window).mean()
        df[f'permits_vs_ma_{window}m'] = df['permits'] / df[f'ma_{window}m'] - 1
    
    # 4. Volatility features
    for window in [3, 6, 12]:
        df[f'volatility_{window}m'] = df['bpg'].rolling(window).std()
    
    # 5. Trend features
    df['trend_3m'] = (df['permits'] > df['permits'].shift(1)).rolling(3).sum()
    df['trend_6m'] = (df['permits'] > df['permits'].shift(1)).rolling(6).sum()
    
    # 6. Acceleration (second derivative)
    df['acceleration'] = df['bpg'].diff()
    
    # 7. Z-scores (standardized values)
    df['permits_zscore'] = (df['permits'] - df['permits'].rolling(24).mean()) / df['permits'].rolling(24).std()
    df['bpg_zscore'] = (df['bpg'] - df['bpg'].rolling(12).mean()) / df['bpg'].rolling(12).std()
    
    # 8. Seasonal indicators
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    
    # Drop rows with NaN (from rolling windows and lags)
    initial_len = len(df)
    df = df.dropna()
    print(f"   ✅ Created {len(df.columns)} features")
    print(f"   📉 Dropped {initial_len - len(df)} rows with NaN")
    
    return df

def align_data_monthly(bp_features, stock_returns):
    """
    Align building permits (monthly) with stock returns (daily)
    Calculate forward returns for each BP observation
    """
    print("\n🔗 Aligning building permits with stock returns...")
    
    aligned_data = []
    
    for date in bp_features.index:
        # Get BP features for this month
        bp_row = bp_features.loc[date]
        
        # Calculate 1-month forward return for each stock
        # From current date to ~30 days ahead
        start_date = date
        end_date = date + pd.DateOffset(months=1)
        
        # Filter stock returns in this period
        period_returns = stock_returns[(stock_returns.index >= start_date) & 
                                       (stock_returns.index < end_date)]
        
        if len(period_returns) > 0:
            # Cumulative return over the period
            forward_returns = (1 + period_returns).prod() - 1
            
            # Create row with BP features + forward returns
            row_data = bp_row.to_dict()
            row_data['date'] = date
            
            for ticker in forward_returns.index:
                row_data[f'fwd_ret_{ticker}'] = forward_returns[ticker]
            
            aligned_data.append(row_data)
    
    df_aligned = pd.DataFrame(aligned_data).set_index('date')
    
    print(f"   ✅ Aligned {len(df_aligned)} months of data")
    print(f"   📊 Features: {len([c for c in df_aligned.columns if not c.startswith('fwd_ret_')])}")
    print(f"   📈 Tickers: {len([c for c in df_aligned.columns if c.startswith('fwd_ret_')])}")
    
    return df_aligned

# ============================================================================
# MODEL TRAINING
# ============================================================================

class BuildingPermitsPredictor:
    """
    Trains models to predict stock returns from building permits data
    """
    
    def __init__(self, model_type='xgboost'):
        self.model_type = model_type
        self.models = {}  # One model per ticker
        self.scalers = {}
        self.feature_importance = {}
        
    def prepare_data(self, df, ticker, train_pct=0.7):
        """Prepare train/test split for a single ticker"""
        
        # Feature columns (exclude forward returns)
        feature_cols = [c for c in df.columns if not c.startswith('fwd_ret_')]
        target_col = f'fwd_ret_{ticker}'
        
        if target_col not in df.columns:
            return None, None, None, None
        
        # Remove rows with missing target
        df_clean = df[feature_cols + [target_col]].dropna()
        
        if len(df_clean) < 50:  # Need minimum data
            return None, None, None, None
        
        # Train/test split (time-series, no shuffle)
        split_idx = int(len(df_clean) * train_pct)
        
        train_df = df_clean.iloc[:split_idx]
        test_df = df_clean.iloc[split_idx:]
        
        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]
        
        return X_train, X_test, y_train, y_test
    
    def train(self, df, ticker):
        """Train model for a specific ticker"""
        
        X_train, X_test, y_train, y_test = self.prepare_data(df, ticker)
        
        if X_train is None:
            print(f"   ❌ {ticker}: Insufficient data")
            return None
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        if self.model_type == 'xgboost':
            model = XGBRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
        else:  # linear regression
            model = LinearRegression()
        
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)
        
        # Metrics
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        # Store
        self.models[ticker] = model
        self.scalers[ticker] = scaler
        
        # Feature importance (XGBoost only)
        if self.model_type == 'xgboost':
            importance = pd.Series(
                model.feature_importances_,
                index=X_train.columns
            ).sort_values(ascending=False)
            self.feature_importance[ticker] = importance
        
        results = {
            'ticker': ticker,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_size': len(y_train),
            'test_size': len(y_test)
        }
        
        print(f"   ✅ {ticker}: Test R²={test_r2:.3f}, RMSE={test_rmse:.4f}")
        
        return results
    
    def train_all(self, df, tickers):
        """Train models for all tickers"""
        print(f"\n🤖 Training {self.model_type.upper()} models...")
        
        results = []
        for ticker in tickers:
            if f'fwd_ret_{ticker}' in df.columns:
                result = self.train(df, ticker)
                if result:
                    results.append(result)
        
        results_df = pd.DataFrame(results)
        
        print(f"\n📊 Model Performance Summary:")
        print(f"   Mean Test R²: {results_df['test_r2'].mean():.3f}")
        print(f"   Median Test R²: {results_df['test_r2'].median():.3f}")
        print(f"   Best: {results_df.loc[results_df['test_r2'].idxmax(), 'ticker']} (R²={results_df['test_r2'].max():.3f})")
        
        return results_df
    
    def predict(self, df, ticker):
        """Generate prediction for a ticker"""
        if ticker not in self.models:
            return None
        
        feature_cols = [c for c in df.columns if not c.startswith('fwd_ret_')]
        X = df[feature_cols].values.reshape(1, -1)
        X_scaled = self.scalers[ticker].transform(X)
        
        prediction = self.models[ticker].predict(X_scaled)[0]
        return prediction
    
    def predict_all(self, df):
        """Generate predictions for all trained tickers"""
        predictions = {}
        for ticker in self.models.keys():
            pred = self.predict(df, ticker)
            if pred is not None:
                predictions[ticker] = pred
        return predictions

# ============================================================================
# SIGNAL GENERATION & POSITION SIZING
# ============================================================================

def generate_signals(bp_features, predictor, min_signal_threshold=0.0):
    """
    Generate trading signals from model predictions
    """
    print("\n📡 Generating trading signals...")
    
    signals = []
    
    for date in bp_features.index:
        bp_row = bp_features.loc[date:date]
        
        # Get predictions for all tickers
        predictions = predictor.predict_all(bp_row)
        
        if predictions:
            signal_data = {
                'date': date,
                'bpg': bp_row['bpg'].values[0],
                'bpg_yoy': bp_row['bpg_yoy'].values[0],
            }
            
            # Add predictions
            for ticker, pred in predictions.items():
                signal_data[f'pred_{ticker}'] = pred
                
                # Binary signal (long if positive prediction above threshold)
                signal_data[f'signal_{ticker}'] = 1 if pred > min_signal_threshold else 0
            
            signals.append(signal_data)
    
    signals_df = pd.DataFrame(signals).set_index('date')
    
    # Calculate signal strength (average of all predictions)
    pred_cols = [c for c in signals_df.columns if c.startswith('pred_')]
    signals_df['avg_prediction'] = signals_df[pred_cols].mean(axis=1)
    signals_df['signal_strength'] = signals_df['avg_prediction'].abs()
    
    print(f"   ✅ Generated signals for {len(signals_df)} periods")
    print(f"   📊 Average prediction: {signals_df['avg_prediction'].mean():.4f}")
    print(f"   📈 Positive signals: {(signals_df['avg_prediction'] > 0).sum()} ({(signals_df['avg_prediction'] > 0).mean()*100:.1f}%)")
    
    return signals_df

def calculate_position_sizes(signals_df, returns_df, max_vol_allocation=0.10, 
                            target_annual_vol=0.15):
    """
    Calculate position sizes based on:
    1. Signal strength (predicted return)
    2. Volatility targeting (10% cap)
    3. Historical volatility of each stock
    """
    print("\n💰 Calculating position sizes...")
    
    positions = pd.DataFrame(index=signals_df.index)
    
    for ticker in [c.replace('pred_', '') for c in signals_df.columns if c.startswith('pred_')]:
        pred_col = f'pred_{ticker}'
        
        if pred_col not in signals_df.columns or ticker not in returns_df.columns:
            continue
        
        # Get signal for each date
        signal = signals_df[pred_col].copy()
        
        # Calculate rolling volatility for this stock
        vol = returns_df[ticker].rolling(LOOKBACK_PERIOD, min_periods=60).std() * np.sqrt(252)
        
        # Align volatility with signals (forward fill)
        vol_aligned = vol.reindex(signal.index, method='ffill')
        
        # Position size = signal_strength / volatility, capped at max allocation
        raw_position = signal / vol_aligned
        
        # Cap at max volatility allocation
        position = raw_position.clip(lower=-max_vol_allocation, upper=max_vol_allocation)
        
        # Scale by signal strength
        position = position * signals_df['signal_strength']
        
        positions[ticker] = position
    
    # Normalize so total absolute exposure <= 1.0
    total_abs_exposure = positions.abs().sum(axis=1)
    positions = positions.div(total_abs_exposure, axis=0).fillna(0)
    
    print(f"   ✅ Calculated positions for {len(positions.columns)} stocks")
    print(f"   📊 Mean absolute exposure: {positions.abs().sum(axis=1).mean():.2%}")
    print(f"   📈 Max absolute exposure: {positions.abs().sum(axis=1).max():.2%}")
    
    return positions

# ============================================================================
# BACKTESTING
# ============================================================================

def backtest_strategy(positions, returns_df, initial_capital=100000, 
                     transaction_cost=0.001):
    """
    Backtest the trading strategy
    """
    print("\n📊 Running backtest...")
    
    # Align positions with returns (positions are monthly, returns are daily)
    # Forward fill positions to daily frequency
    daily_positions = positions.reindex(returns_df.index, method='ffill').fillna(0)
    
    # Ensure we only trade stocks we have returns for
    common_tickers = daily_positions.columns.intersection(returns_df.columns)
    daily_positions = daily_positions[common_tickers]
    daily_returns = returns_df[common_tickers]
    
    # Calculate strategy returns
    # Position * return for each stock, sum across stocks
    strategy_returns = (daily_positions.shift(1) * daily_returns).sum(axis=1)
    
    # Apply transaction costs (when positions change)
    position_changes = daily_positions.diff().abs().sum(axis=1)
    transaction_costs = position_changes * transaction_cost
    strategy_returns = strategy_returns - transaction_costs
    
    # Calculate cumulative returns
    cumulative_returns = (1 + strategy_returns).cumprod()
    portfolio_value = initial_capital * cumulative_returns
    
    # Calculate drawdowns
    running_max = portfolio_value.expanding().max()
    drawdown = (portfolio_value - running_max) / running_max
    
    # Performance metrics
    total_return = portfolio_value.iloc[-1] / initial_capital - 1
    annual_return = (1 + total_return) ** (252 / len(strategy_returns)) - 1
    annual_vol = strategy_returns.std() * np.sqrt(252)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0
    max_dd = drawdown.min()
    
    # Benchmark (SPY if available)
    if 'SPY' in returns_df.columns:
        spy_cumulative = (1 + returns_df['SPY']).cumprod()
        spy_total_return = spy_cumulative.iloc[-1] - 1
        spy_annual_return = (1 + spy_total_return) ** (252 / len(returns_df)) - 1
        spy_vol = returns_df['SPY'].std() * np.sqrt(252)
        spy_sharpe = spy_annual_return / spy_vol if spy_vol > 0 else 0
        
        # Calculate alpha and beta
        covariance = np.cov(strategy_returns.dropna(), returns_df['SPY'].dropna())[0, 1]
        variance_spy = returns_df['SPY'].var()
        beta = covariance / variance_spy if variance_spy > 0 else 0
        alpha = annual_return - (spy_annual_return * beta)
    else:
        spy_annual_return = spy_sharpe = beta = alpha = None
    
    results = {
        'total_return': total_return,
        'annual_return': annual_return,
        'annual_volatility': annual_vol,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'spy_annual_return': spy_annual_return,
        'spy_sharpe': spy_sharpe,
        'alpha': alpha,
        'beta': beta,
        'num_trades': position_changes.sum(),
        'avg_daily_return': strategy_returns.mean(),
        'win_rate': (strategy_returns > 0).mean()
    }
    
    backtest_data = pd.DataFrame({
        'returns': strategy_returns,
        'cumulative': cumulative_returns,
        'portfolio_value': portfolio_value,
        'drawdown': drawdown
    })
    
    print(f"\n📊 Backtest Results:")
    print(f"   Total Return: {total_return:.2%}")
    print(f"   Annual Return: {annual_return:.2%}")
    print(f"   Annual Volatility: {annual_vol:.2%}")
    print(f"   Sharpe Ratio: {sharpe:.2f}")
    print(f"   Max Drawdown: {max_dd:.2%}")
    print(f"   Number of Trades: {results['num_trades']:.0f}")
    print(f"   Win Rate: {results['win_rate']:.2%}")
    
    if spy_annual_return:
        print(f"\n📈 vs SPY:")
        print(f"   SPY Annual Return: {spy_annual_return:.2%}")
        print(f"   Alpha: {alpha:.2%}")
        print(f"   Beta: {beta:.2f}")
    
    return results, backtest_data

# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_results(backtest_data, returns_df, bp_data, model_results):
    """Create comprehensive visualization of results"""
    print("\n📊 Creating visualizations...")
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
    
    # 1. Portfolio value over time
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(backtest_data.index, backtest_data['portfolio_value'], 
             label='Strategy', linewidth=2)
    if 'SPY' in returns_df.columns:
        spy_value = 100000 * (1 + returns_df['SPY']).cumprod()
        ax1.plot(spy_value.index, spy_value, 
                label='SPY (Benchmark)', linewidth=2, alpha=0.7)
    ax1.set_title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Drawdown
    ax2 = fig.add_subplot(gs[1, :])
    ax2.fill_between(backtest_data.index, backtest_data['drawdown'] * 100, 0, 
                     alpha=0.3, color='red')
    ax2.plot(backtest_data.index, backtest_data['drawdown'] * 100, 
            color='darkred', linewidth=1)
    ax2.set_title('Drawdown (%)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Drawdown (%)')
    ax2.grid(True, alpha=0.3)
    
    # 3. Building Permits over time
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(bp_data.index, bp_data['permits'], linewidth=2)
    ax3.set_title('Building Permits (Thousands)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Permits')
    ax3.grid(True, alpha=0.3)
    
    # 4. Building Permits Growth
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.plot(bp_data.index, bp_data['bpg'] * 100, linewidth=2)
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.set_title('Building Permits Growth (MoM %)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Growth (%)')
    ax4.grid(True, alpha=0.3)
    
    # 5. Returns distribution
    ax5 = fig.add_subplot(gs[2, 2])
    returns = backtest_data['returns'].dropna() * 100
    ax5.hist(returns, bins=50, alpha=0.7, edgecolor='black')
    ax5.axvline(x=returns.mean(), color='red', linestyle='--', 
               label=f'Mean: {returns.mean():.3f}%')
    ax5.set_title('Daily Returns Distribution', fontsize=12, fontweight='bold')
    ax5.set_xlabel('Return (%)')
    ax5.set_ylabel('Frequency')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Model Performance Comparison
    ax6 = fig.add_subplot(gs[3, :])
    model_results_sorted = model_results.sort_values('test_r2', ascending=False)
    ax6.barh(range(len(model_results_sorted)), model_results_sorted['test_r2'])
    ax6.set_yticks(range(len(model_results_sorted)))
    ax6.set_yticklabels(model_results_sorted['ticker'])
    ax6.set_xlabel('Test R² Score')
    ax6.set_title('Model Performance by Ticker', fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('strategy_performance.png', dpi=300, bbox_inches='tight')
    print("   ✅ Saved to strategy_performance.png")
    
    return fig

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("="*70)
    print("BUILDING PERMITS TRADING STRATEGY")
    print("="*70)
    
    # 1. Load Building Permits Data
    bp_data = load_building_permits('building_permits_max.csv')
    
    # 2. Load Stock Data
    start_date = bp_data.index.min()
    end_date = datetime.now()
    prices, returns = load_stock_data(ALL_TICKERS, start_date, end_date)
    
    # 3. Feature Engineering
    bp_features = create_features(bp_data)
    
    # 4. Align data
    aligned_df = align_data_monthly(bp_features, returns)
    
    # 5. Train XGBoost Models
    print("\n" + "="*70)
    print("TRAINING XGBOOST MODELS")
    print("="*70)
    xgb_predictor = BuildingPermitsPredictor(model_type='xgboost')
    xgb_results = xgb_predictor.train_all(aligned_df, ALL_TICKERS)
    
    # 6. Train Linear Regression Models (for comparison)
    print("\n" + "="*70)
    print("TRAINING LINEAR REGRESSION MODELS")
    print("="*70)
    lr_predictor = BuildingPermitsPredictor(model_type='linear')
    lr_results = lr_predictor.train_all(aligned_df, ALL_TICKERS)
    
    # 7. Compare Models
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    comparison = pd.DataFrame({
        'XGBoost_R2': xgb_results.set_index('ticker')['test_r2'],
        'LinearReg_R2': lr_results.set_index('ticker')['test_r2']
    })
    comparison['Difference'] = comparison['XGBoost_R2'] - comparison['LinearReg_R2']
    comparison = comparison.sort_values('Difference', ascending=False)
    print(comparison)
    
    better_xgb = (comparison['Difference'] > 0).sum()
    print(f"\n✅ XGBoost outperforms on {better_xgb}/{len(comparison)} stocks")
    
    # Use XGBoost for strategy (generally better for non-linear relationships)
    predictor = xgb_predictor
    
    # 8. Generate Signals
    signals_df = generate_signals(bp_features, predictor)
    
    # 9. Calculate Positions
    positions = calculate_position_sizes(signals_df, returns, max_vol_allocation=MAX_VOLATILITY_ALLOCATION)
    
    # 10. Backtest
    print("\n" + "="*70)
    print("BACKTESTING STRATEGY")
    print("="*70)
    results, backtest_data = backtest_strategy(positions, returns)
    
    # 11. Visualize
    plot_results(backtest_data, returns, bp_data, xgb_results)
    
    # 12. Save Results
    print("\n💾 Saving results...")
    
    # Save performance metrics
    pd.DataFrame([results]).to_csv('strategy_metrics.csv', index=False)
    print("   ✅ Saved strategy_metrics.csv")
    
    # Save positions
    positions.to_csv('strategy_positions.csv')
    print("   ✅ Saved strategy_positions.csv")
    
    # Save signals
    signals_df.to_csv('strategy_signals.csv')
    print("   ✅ Saved strategy_signals.csv")
    
    # Save model performance
    xgb_results.to_csv('xgboost_performance.csv', index=False)
    lr_results.to_csv('linear_regression_performance.csv', index=False)
    print("   ✅ Saved model performance files")
    
    print("\n" + "="*70)
    print("✅ STRATEGY COMPLETE!")
    print("="*70)
    
    return {
        'bp_data': bp_data,
        'prices': prices,
        'returns': returns,
        'xgb_predictor': xgb_predictor,
        'lr_predictor': lr_predictor,
        'signals': signals_df,
        'positions': positions,
        'backtest': backtest_data,
        'results': results
    }

if __name__ == "__main__":
    strategy_data = main()

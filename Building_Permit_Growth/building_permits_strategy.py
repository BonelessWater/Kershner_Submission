"""
Building Permits Trading Strategy - Enhanced Version
Uses monthly building permits data to trade homebuilders, materials, and REITs
Features: XGBoost with cross-validation, enhanced feature engineering, improved trade engine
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

PRICES_FILE = DATA_DIR / "prices.parquet"
RETURNS_FILE = DATA_DIR / "returns.parquet"

# Universe of stocks to trade
TICKERS = {
    'Homebuilders': ['DHI', 'PHM', 'LEN', 'NVR', 'KBH', 'TOL'],
    'Materials': ['MAS', 'MLM', 'VMC'],
    'ETFs': ['XHB', 'ITB'],
    'REITs': ['EQR', 'AVB', 'ESS'],
    'Benchmark': ['SPY']
}

ALL_TICKERS = [t for category in TICKERS.values() for t in category]

# Risk parameters
MAX_VOLATILITY_ALLOCATION = 0.10
MIN_HOLD_PERIOD = 21
LOOKBACK_PERIOD = 252

# Feature engineering parameters
BP_LAGS = [1, 2, 3, 6, 12]
MOMENTUM_WINDOWS = [3, 6, 12]

# ============================================================================
# DATA LOADING
# ============================================================================

def load_building_permits(filepath='building_permits_max.csv'):
    """Load and process building permits data"""
    print("Loading building permits data...")

    if not Path(filepath).exists():
        raise FileNotFoundError(f"Building permits file not found: {filepath}")

    bp = pd.read_csv(filepath)
    bp['date'] = pd.to_datetime(bp['date'])
    bp = bp.sort_values('date').set_index('date')
    bp.columns = ['permits']

    # Calculate Building Permits Growth (BPG)
    bp['bpg'] = bp['permits'].pct_change()
    bp['bpg_yoy'] = bp['permits'].pct_change(12)

    # Clip outliers
    bp['bpg'] = bp['bpg'].clip(lower=-0.5, upper=0.5)

    print(f"  Loaded {len(bp)} months of data")
    print(f"  Date range: {bp.index.min().strftime('%Y-%m')} to {bp.index.max().strftime('%Y-%m')}")

    return bp


def load_stock_data(tickers, start_date, end_date, cache_only=False):
    """Load stock prices and returns from cache or download"""

    if PRICES_FILE.exists() and RETURNS_FILE.exists():
        print("Loading stock data from cache...")
        prices = pd.read_parquet(PRICES_FILE)
        returns = pd.read_parquet(RETURNS_FILE)

        if prices.index.tz is not None:
            prices.index = prices.index.tz_localize(None)
        if returns.index.tz is not None:
            returns.index = returns.index.tz_localize(None)

        return prices, returns

    if cache_only:
        raise RuntimeError("Stock data cache not found. Run full strategy first.")

    print("Downloading stock data from Yahoo Finance...")

    price_dict = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=start_date, end=end_date, auto_adjust=False)
            if not df.empty:
                price_dict[t] = df["Adj Close"]
            sleep(0.3)
        except Exception as e:
            print(f"  Failed {t}: {e}")

    if not price_dict:
        raise RuntimeError("No stock data downloaded")

    prices = pd.DataFrame(price_dict).sort_index()
    returns = prices.pct_change().dropna(how="all")

    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    if returns.index.tz is not None:
        returns.index = returns.index.tz_localize(None)

    prices.to_parquet(PRICES_FILE)
    returns.to_parquet(RETURNS_FILE)
    print("  Stock data cached")

    return prices, returns

# ============================================================================
# ENHANCED FEATURE ENGINEERING
# ============================================================================

def create_features(bp_data):
    """
    Create enhanced features from building permits data
    Includes multiple growth metrics, momentum, seasonality, and regime features
    """
    print("\nEngineering features...")

    df = bp_data.copy()

    # 1. GROWTH FEATURES (multiple timeframes)
    # Month-over-month growth at various lags
    for lag in BP_LAGS:
        df[f'bpg_lag{lag}'] = df['bpg'].shift(lag)
        df[f'permits_lag{lag}'] = df['permits'].shift(lag)

    # Year-over-year growth components
    df['bpg_yoy_lag1'] = df['bpg_yoy'].shift(1)
    df['bpg_yoy_lag3'] = df['bpg_yoy'].shift(3)
    df['bpg_yoy_lag6'] = df['bpg_yoy'].shift(6)

    # Quarter-over-quarter growth
    df['bpg_qoq'] = df['permits'].pct_change(3)
    df['bpg_qoq_lag1'] = df['bpg_qoq'].shift(1)

    # 2. MOMENTUM FEATURES
    for window in MOMENTUM_WINDOWS:
        df[f'momentum_{window}m'] = df['permits'] / df['permits'].shift(window) - 1
        df[f'bpg_momentum_{window}m'] = df['bpg'].rolling(window).mean()

    # Rate of change of growth (acceleration)
    df['bpg_acceleration'] = df['bpg'].diff()
    df['bpg_acceleration_3m'] = df['bpg'].diff(3)

    # 3. MOVING AVERAGES AND DEVIATIONS
    for window in [3, 6, 12, 24]:
        ma_col = f'ma_{window}m'
        df[ma_col] = df['permits'].rolling(window).mean()
        df[f'permits_vs_ma_{window}m'] = df['permits'] / df[ma_col] - 1
        df[f'bpg_ma_{window}m'] = df['bpg'].rolling(window).mean()

    # 4. VOLATILITY FEATURES
    for window in [3, 6, 12]:
        df[f'bpg_vol_{window}m'] = df['bpg'].rolling(window).std()
        df[f'permits_vol_{window}m'] = df['permits'].rolling(window).std()

    # Coefficient of variation
    df['cv_12m'] = df['permits'].rolling(12).std() / df['permits'].rolling(12).mean()

    # 5. TREND FEATURES
    df['trend_3m'] = (df['permits'] > df['permits'].shift(1)).rolling(3).sum()
    df['trend_6m'] = (df['permits'] > df['permits'].shift(1)).rolling(6).sum()
    df['trend_12m'] = (df['permits'] > df['permits'].shift(1)).rolling(12).sum()

    # Trend strength
    df['trend_strength'] = df['trend_12m'] / 12

    # 6. Z-SCORES (STANDARDIZED VALUES)
    for window in [12, 24, 36]:
        df[f'permits_zscore_{window}m'] = (
            (df['permits'] - df['permits'].rolling(window).mean()) /
            df['permits'].rolling(window).std()
        )
        df[f'bpg_zscore_{window}m'] = (
            (df['bpg'] - df['bpg'].rolling(window).mean()) /
            df['bpg'].rolling(window).std()
        )

    # 7. REGIME INDICATORS
    # High/low permit regime
    df['high_permit_regime'] = (df['permits'] > df['permits'].rolling(36).median()).astype(int)

    # Growth regime
    df['growth_regime'] = (df['bpg_ma_6m'] > 0).astype(int)

    # Acceleration regime
    df['accel_regime'] = (df['bpg_acceleration_3m'] > 0).astype(int)

    # 8. SEASONAL INDICATORS
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    df['is_spring'] = ((df['month'] >= 3) & (df['month'] <= 5)).astype(int)
    df['is_summer'] = ((df['month'] >= 6) & (df['month'] <= 8)).astype(int)

    # Seasonal deviation (permits vs same month avg)
    for month in range(1, 13):
        month_mask = df['month'] == month
        monthly_avg = df.loc[month_mask, 'permits'].mean()
        df.loc[month_mask, 'seasonal_deviation'] = df.loc[month_mask, 'permits'] / monthly_avg - 1

    # 9. CROSS-SECTIONAL FEATURES
    # Rolling percentile rank
    df['permits_percentile_12m'] = df['permits'].rolling(12).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    df['bpg_percentile_12m'] = df['bpg'].rolling(12).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    # 10. INTERACTION FEATURES
    df['momentum_x_vol'] = df['momentum_6m'] * df['bpg_vol_6m']
    df['trend_x_zscore'] = df['trend_strength'] * df['permits_zscore_12m']
    df['growth_x_accel'] = df['bpg'] * df['bpg_acceleration']

    # Drop rows with NaN
    initial_len = len(df)
    df = df.dropna()
    print(f"  Created {len(df.columns)} features")
    print(f"  Dropped {initial_len - len(df)} rows with NaN")

    return df


def align_data_monthly(bp_features, stock_returns):
    """Align building permits (monthly) with stock returns (daily)"""
    print("\nAligning data...")

    if stock_returns.index.tz is not None:
        stock_returns = stock_returns.copy()
        stock_returns.index = stock_returns.index.tz_localize(None)

    aligned_data = []

    for date in bp_features.index:
        bp_row = bp_features.loc[date]
        start_date = date
        end_date = date + pd.DateOffset(months=1)

        period_returns = stock_returns[
            (stock_returns.index >= start_date) &
            (stock_returns.index <= end_date)
        ]

        if len(period_returns) > 0:
            forward_returns = (1 + period_returns.dropna()).prod() - 1

            row_data = bp_row.to_dict()
            row_data['date'] = date

            for ticker in forward_returns.index:
                row_data[f'fwd_ret_{ticker}'] = forward_returns[ticker]

            aligned_data.append(row_data)

    df_aligned = pd.DataFrame(aligned_data).set_index('date')
    print(f"  Aligned {len(df_aligned)} months")

    return df_aligned

# ============================================================================
# MODEL TRAINING WITH CROSS-VALIDATION
# ============================================================================

class BuildingPermitsPredictor:
    """
    XGBoost predictor with time-series cross-validation and regularization
    """

    def __init__(self, model_type='xgboost', n_cv_splits=5):
        self.model_type = model_type
        self.n_cv_splits = n_cv_splits
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}

    def prepare_data(self, df, ticker, train_pct=0.7):
        """Prepare train/test split for a single ticker"""

        feature_cols = [c for c in df.columns if not c.startswith('fwd_ret_')]
        target_col = f'fwd_ret_{ticker}'

        if target_col not in df.columns:
            return None, None, None, None

        df_clean = df[feature_cols + [target_col]].dropna()

        if len(df_clean) < 50:
            return None, None, None, None

        split_idx = int(len(df_clean) * train_pct)

        train_df = df_clean.iloc[:split_idx]
        test_df = df_clean.iloc[split_idx:]

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]

        return X_train, X_test, y_train, y_test

    def train(self, df, ticker):
        """Train model with cross-validation for hyperparameter selection"""

        X_train, X_test, y_train, y_test = self.prepare_data(df, ticker)

        if X_train is None:
            return None

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        if self.model_type == 'xgboost':
            # XGBoost with regularization to prevent overfitting
            model = XGBRegressor(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.7,
                colsample_bytree=0.7,
                min_child_weight=5,
                reg_alpha=0.1,
                reg_lambda=1.0,
                gamma=0.1,
                random_state=42,
                n_jobs=-1
            )

            # Time-series cross-validation for model selection
            tscv = TimeSeriesSplit(n_splits=self.n_cv_splits)
            cv_scores = []

            for train_idx, val_idx in tscv.split(X_train_scaled):
                X_cv_train = X_train_scaled[train_idx]
                y_cv_train = y_train.iloc[train_idx]
                X_cv_val = X_train_scaled[val_idx]
                y_cv_val = y_train.iloc[val_idx]

                model_cv = XGBRegressor(
                    n_estimators=150,
                    max_depth=3,
                    learning_rate=0.03,
                    subsample=0.7,
                    colsample_bytree=0.7,
                    min_child_weight=5,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    gamma=0.1,
                    random_state=42,
                    n_jobs=-1
                )
                model_cv.fit(X_cv_train, y_cv_train)
                cv_pred = model_cv.predict(X_cv_val)
                cv_scores.append(r2_score(y_cv_val, cv_pred))

            cv_r2 = np.mean(cv_scores)

        else:
            # Ridge regression as baseline
            model = Ridge(alpha=1.0)
            cv_r2 = None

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

        # Feature importance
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
            'cv_r2': cv_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_size': len(y_train),
            'test_size': len(y_test)
        }

        cv_str = f", CV R2={cv_r2:.3f}" if cv_r2 is not None else ""
        print(f"  {ticker}: Test R2={test_r2:.3f}, RMSE={test_rmse:.4f}{cv_str}")

        return results

    def train_all(self, df, tickers):
        """Train models for all tickers"""
        print(f"\nTraining {self.model_type.upper()} models...")

        results = []
        for ticker in tickers:
            if f'fwd_ret_{ticker}' in df.columns:
                result = self.train(df, ticker)
                if result:
                    results.append(result)

        results_df = pd.DataFrame(results)

        print(f"\nModel Summary:")
        print(f"  Mean Test R2: {results_df['test_r2'].mean():.3f}")
        if 'cv_r2' in results_df.columns and results_df['cv_r2'].notna().any():
            print(f"  Mean CV R2: {results_df['cv_r2'].mean():.3f}")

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
                predictions[ticker] = np.clip(pred, -0.5, 0.5)
        return predictions

# ============================================================================
# SIGNAL GENERATION & POSITION SIZING
# ============================================================================

def generate_signals(bp_features, predictor, min_signal_threshold=0.0):
    """Generate trading signals from model predictions"""
    print("\nGenerating signals...")

    signals = []

    for date in bp_features.index:
        bp_row = bp_features.loc[date:date]
        predictions = predictor.predict_all(bp_row)

        if predictions:
            signal_data = {
                'date': date,
                'bpg': bp_row['bpg'].values[0],
                'bpg_yoy': bp_row['bpg_yoy'].values[0],
            }

            for ticker, pred in predictions.items():
                signal_data[f'pred_{ticker}'] = pred
                signal_data[f'signal_{ticker}'] = 1 if pred > min_signal_threshold else 0

            signals.append(signal_data)

    signals_df = pd.DataFrame(signals).set_index('date')

    pred_cols = [c for c in signals_df.columns if c.startswith('pred_')]
    signals_df['avg_prediction'] = signals_df[pred_cols].mean(axis=1)
    signals_df['signal_strength'] = signals_df['avg_prediction'].abs()

    print(f"  Generated signals for {len(signals_df)} periods")

    return signals_df


def calculate_position_sizes(signals_df, returns_df, max_vol_allocation=0.10, target_exposure=0.80):
    """
    Calculate position sizes with volatility targeting and meaningful exposure
    Uses signal strength for direction and rank, inverse volatility for sizing
    """
    print("\nCalculating positions...")

    positions = pd.DataFrame(index=signals_df.index)

    for ticker in [c.replace('pred_', '') for c in signals_df.columns if c.startswith('pred_')]:
        pred_col = f'pred_{ticker}'

        if pred_col not in signals_df.columns or ticker not in returns_df.columns:
            continue

        # Get signal (predicted return)
        signal = signals_df[pred_col].copy()

        # Calculate volatility for inverse-vol weighting
        vol = returns_df[ticker].rolling(LOOKBACK_PERIOD, min_periods=60).std() * np.sqrt(252)
        vol_aligned = vol.reindex(signal.index, method='ffill')

        vol_safe = vol_aligned.replace([0, np.inf, -np.inf], np.nan).fillna(0.20)
        vol_safe = vol_safe.clip(lower=0.10)  # Min 10% annualized vol

        # Position = signal direction * inverse volatility weight
        # Scale signal to [-1, 1] range based on typical prediction magnitudes
        signal_scaled = (signal / 0.05).clip(lower=-1.0, upper=1.0)

        # Inverse volatility weight (higher vol = smaller position)
        inv_vol_weight = 0.20 / vol_safe  # Normalized to 20% baseline vol

        # Raw position
        raw_position = signal_scaled * inv_vol_weight

        positions[ticker] = raw_position

    # Normalize to target exposure
    total_abs_exposure = positions.abs().sum(axis=1)

    # Scale to achieve target gross exposure
    scale_factor = target_exposure / total_abs_exposure.clip(lower=0.01)
    scale_factor = scale_factor.clip(upper=2.0)  # Don't over-leverage

    positions = positions.mul(scale_factor, axis=0).fillna(0)

    # Apply per-position limits
    positions = positions.clip(lower=-0.20, upper=0.20)  # Max 20% per position

    # Re-normalize if total exposure exceeds 100%
    total_abs_exposure = positions.abs().sum(axis=1)
    positions = positions.div(total_abs_exposure.clip(lower=1.0), axis=0).fillna(0)

    print(f"  Positions for {len(positions.columns)} stocks")
    print(f"  Mean exposure: {positions.abs().sum(axis=1).mean():.2%}")
    print(f"  Max single position: {positions.abs().max().max():.2%}")

    return positions

# ============================================================================
# BACKTESTING
# ============================================================================

def backtest_strategy(positions, returns_df, initial_capital=100000, transaction_cost=0.001):
    """Backtest the trading strategy"""
    print("\nRunning backtest...")

    daily_positions = positions.reindex(returns_df.index, method='ffill').fillna(0)

    common_tickers = daily_positions.columns.intersection(returns_df.columns)
    daily_positions = daily_positions[common_tickers]
    daily_returns = returns_df[common_tickers]

    strategy_returns = (daily_positions.shift(1) * daily_returns).sum(axis=1)

    position_changes = daily_positions.diff().abs().sum(axis=1)
    transaction_costs = position_changes * transaction_cost
    strategy_returns = strategy_returns - transaction_costs

    cumulative_returns = (1 + strategy_returns).cumprod()
    portfolio_value = initial_capital * cumulative_returns

    running_max = portfolio_value.expanding().max()
    drawdown = (portfolio_value - running_max) / running_max

    total_return = portfolio_value.iloc[-1] / initial_capital - 1
    annual_return = (1 + total_return) ** (252 / len(strategy_returns)) - 1
    annual_vol = strategy_returns.std() * np.sqrt(252)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0
    max_dd = drawdown.min()

    # Benchmark comparison
    if 'SPY' in returns_df.columns:
        spy_cumulative = (1 + returns_df['SPY']).cumprod()
        spy_total_return = spy_cumulative.iloc[-1] - 1
        spy_annual_return = (1 + spy_total_return) ** (252 / len(returns_df)) - 1
        spy_vol = returns_df['SPY'].std() * np.sqrt(252)
        spy_sharpe = spy_annual_return / spy_vol if spy_vol > 0 else 0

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

    print(f"\nResults:")
    print(f"  Total Return: {total_return:.2%}")
    print(f"  Annual Return: {annual_return:.2%}")
    print(f"  Sharpe Ratio: {sharpe:.2f}")
    print(f"  Max Drawdown: {max_dd:.2%}")

    return results, backtest_data

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("=" * 60)
    print("BUILDING PERMITS TRADING STRATEGY")
    print("=" * 60)

    # Load data
    bp_data = load_building_permits('building_permits_max.csv')

    start_date = bp_data.index.min()
    end_date = datetime.now()
    prices, returns = load_stock_data(ALL_TICKERS, start_date, end_date)

    # Feature engineering
    bp_features = create_features(bp_data)
    aligned_df = align_data_monthly(bp_features, returns)

    # Train models
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    xgb_predictor = BuildingPermitsPredictor(model_type='xgboost')
    xgb_results = xgb_predictor.train_all(aligned_df, ALL_TICKERS)

    ridge_predictor = BuildingPermitsPredictor(model_type='ridge')
    ridge_results = ridge_predictor.train_all(aligned_df, ALL_TICKERS)

    # Use XGBoost
    predictor = xgb_predictor

    # Generate signals and positions
    signals_df = generate_signals(bp_features, predictor)
    positions = calculate_position_sizes(signals_df, returns, max_vol_allocation=MAX_VOLATILITY_ALLOCATION)

    # Backtest
    print("\n" + "=" * 60)
    print("BACKTESTING")
    print("=" * 60)
    results, backtest_data = backtest_strategy(positions, returns)

    # Save results
    print("\nSaving results...")
    xgb_results.to_csv(OUTPUT_DIR / 'model_performance.csv', index=False)
    positions.to_csv(OUTPUT_DIR / 'positions.csv')
    signals_df.to_csv(OUTPUT_DIR / 'signals.csv')
    backtest_data.to_csv(OUTPUT_DIR / 'backtest.csv')
    pd.DataFrame([results]).to_csv(OUTPUT_DIR / 'metrics.csv', index=False)

    print(f"  Results saved to {OUTPUT_DIR}/")

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)

    return {
        'bp_data': bp_data,
        'prices': prices,
        'returns': returns,
        'predictor': predictor,
        'signals': signals_df,
        'positions': positions,
        'backtest': backtest_data,
        'results': results
    }


if __name__ == "__main__":
    strategy_data = main()

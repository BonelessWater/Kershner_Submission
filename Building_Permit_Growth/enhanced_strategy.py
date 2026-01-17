"""
Enhanced Building Permits Trading Strategy
Improvements:
1. Additional data sources (mortgage rates, Fed funds, housing data)
2. Feature selection and model blending (XGBoost + Ridge)
3. Technical overlays (MA, RSI, momentum)
4. Regime-based trading (confidence-weighted)
5. Dynamic universe selection (correlation-based)
6. Walk-forward optimization
7. Confidence-weighted position sizing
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
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.feature_selection import SelectFromModel

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

PRICES_FILE = DATA_DIR / "prices.parquet"
RETURNS_FILE = DATA_DIR / "returns.parquet"
MACRO_FILE = DATA_DIR / "macro.parquet"

# Universe
TICKERS = {
    'Homebuilders': ['DHI', 'PHM', 'LEN', 'NVR', 'KBH', 'TOL'],
    'Materials': ['MAS', 'MLM', 'VMC'],
    'ETFs': ['XHB', 'ITB'],
    'REITs': ['EQR', 'AVB', 'ESS'],
    'Benchmark': ['SPY']
}

ALL_TICKERS = [t for category in TICKERS.values() for t in category]

# Strategy parameters
TARGET_EXPOSURE = 0.80
MAX_POSITION = 0.15
MIN_CORRELATION = 0.15  # Minimum correlation to include in universe
LOOKBACK_PERIOD = 252

# ============================================================================
# DATA LOADING
# ============================================================================

def load_building_permits(filepath='building_permits_max.csv'):
    """Load building permits data"""
    print("Loading building permits...")

    bp = pd.read_csv(filepath)
    bp['date'] = pd.to_datetime(bp['date'])
    bp = bp.sort_values('date').set_index('date')
    bp.columns = ['permits']

    bp['bpg'] = bp['permits'].pct_change()
    bp['bpg_yoy'] = bp['permits'].pct_change(12)
    bp['bpg'] = bp['bpg'].clip(lower=-0.5, upper=0.5)

    print(f"  {len(bp)} months: {bp.index.min().strftime('%Y-%m')} to {bp.index.max().strftime('%Y-%m')}")
    return bp


def load_macro_data(start_date, end_date):
    """Load macroeconomic data from FRED via yfinance"""
    print("Loading macro data...")

    if MACRO_FILE.exists():
        print("  Loading from cache...")
        macro = pd.read_parquet(MACRO_FILE)
        if macro.index.tz is not None:
            macro.index = macro.index.tz_localize(None)
        return macro

    macro_data = {}

    # Mortgage rates (30-year fixed)
    print("  Downloading mortgage rates...")
    try:
        # Use Treasury yield as proxy (more reliable via yfinance)
        tnx = yf.Ticker("^TNX")
        rates = tnx.history(start=start_date, end=end_date)['Close']
        macro_data['treasury_10y'] = rates
    except:
        print("    Failed to get treasury rates")

    # VIX for volatility regime
    print("  Downloading VIX...")
    try:
        vix = yf.Ticker("^VIX")
        vix_data = vix.history(start=start_date, end=end_date)['Close']
        macro_data['vix'] = vix_data
    except:
        print("    Failed to get VIX")

    # Create DataFrame
    macro = pd.DataFrame(macro_data)

    if macro.index.tz is not None:
        macro.index = macro.index.tz_localize(None)

    # Forward fill missing values
    macro = macro.ffill().bfill()

    # Save to cache
    macro.to_parquet(MACRO_FILE)
    print(f"  Loaded {len(macro.columns)} macro indicators")

    return macro


def load_stock_data(tickers, start_date, end_date, cache_only=False):
    """Load stock data"""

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
        raise RuntimeError("Cache not found")

    print("Downloading stock data...")

    price_dict = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=start_date, end=end_date, auto_adjust=False)
            if not df.empty:
                price_dict[t] = df["Adj Close"]
            sleep(0.3)
        except Exception as e:
            print(f"  Failed {t}: {e}")

    prices = pd.DataFrame(price_dict).sort_index()
    returns = prices.pct_change().dropna(how="all")

    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    if returns.index.tz is not None:
        returns.index = returns.index.tz_localize(None)

    prices.to_parquet(PRICES_FILE)
    returns.to_parquet(RETURNS_FILE)

    return prices, returns


# ============================================================================
# TECHNICAL INDICATORS
# ============================================================================

def calculate_rsi(prices, period=14):
    """Calculate RSI"""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_technical_features(prices):
    """Calculate technical indicators for each stock"""
    print("Calculating technical features...")

    tech_features = {}

    for ticker in prices.columns:
        p = prices[ticker].dropna()

        tech = pd.DataFrame(index=p.index)

        # Moving averages
        tech[f'{ticker}_ma20'] = p.rolling(20).mean()
        tech[f'{ticker}_ma50'] = p.rolling(50).mean()
        tech[f'{ticker}_ma200'] = p.rolling(200).mean()

        # Price vs MAs
        tech[f'{ticker}_above_ma20'] = (p > tech[f'{ticker}_ma20']).astype(int)
        tech[f'{ticker}_above_ma50'] = (p > tech[f'{ticker}_ma50']).astype(int)
        tech[f'{ticker}_above_ma200'] = (p > tech[f'{ticker}_ma200']).astype(int)

        # RSI
        tech[f'{ticker}_rsi'] = calculate_rsi(p)

        # Momentum
        tech[f'{ticker}_mom_1m'] = p.pct_change(21)
        tech[f'{ticker}_mom_3m'] = p.pct_change(63)
        tech[f'{ticker}_mom_6m'] = p.pct_change(126)

        # Volatility
        tech[f'{ticker}_vol_20d'] = p.pct_change().rolling(20).std() * np.sqrt(252)

        # Trend strength
        tech[f'{ticker}_trend'] = (tech[f'{ticker}_above_ma20'] +
                                   tech[f'{ticker}_above_ma50'] +
                                   tech[f'{ticker}_above_ma200']) / 3

        tech_features[ticker] = tech

    # Combine all
    all_tech = pd.concat(tech_features.values(), axis=1)
    print(f"  Created {len(all_tech.columns)} technical features")

    return all_tech


# ============================================================================
# ENHANCED FEATURE ENGINEERING
# ============================================================================

def create_enhanced_features(bp_data, macro_data=None, prices=None):
    """Create comprehensive feature set"""
    print("\nEngineering enhanced features...")

    df = bp_data.copy()

    # ===== BUILDING PERMITS FEATURES =====

    # Growth at multiple lags
    for lag in [1, 2, 3, 6, 12]:
        df[f'bpg_lag{lag}'] = df['bpg'].shift(lag)
        df[f'permits_lag{lag}'] = df['permits'].shift(lag)

    # YoY components
    df['bpg_yoy_lag1'] = df['bpg_yoy'].shift(1)
    df['bpg_yoy_lag3'] = df['bpg_yoy'].shift(3)

    # QoQ growth
    df['bpg_qoq'] = df['permits'].pct_change(3)

    # Momentum
    for window in [3, 6, 12]:
        df[f'momentum_{window}m'] = df['permits'] / df['permits'].shift(window) - 1
        df[f'bpg_ma_{window}m'] = df['bpg'].rolling(window).mean()

    # Acceleration
    df['bpg_acceleration'] = df['bpg'].diff()
    df['bpg_acceleration_3m'] = df['bpg'].diff(3)

    # Moving averages
    for window in [3, 6, 12, 24]:
        df[f'ma_{window}m'] = df['permits'].rolling(window).mean()
        df[f'permits_vs_ma_{window}m'] = df['permits'] / df[f'ma_{window}m'] - 1

    # Volatility
    for window in [3, 6, 12]:
        df[f'bpg_vol_{window}m'] = df['bpg'].rolling(window).std()

    # Z-scores
    for window in [12, 24]:
        df[f'permits_zscore_{window}m'] = (
            (df['permits'] - df['permits'].rolling(window).mean()) /
            df['permits'].rolling(window).std()
        )

    # Trend features
    df['trend_3m'] = (df['permits'] > df['permits'].shift(1)).rolling(3).sum()
    df['trend_6m'] = (df['permits'] > df['permits'].shift(1)).rolling(6).sum()
    df['trend_12m'] = (df['permits'] > df['permits'].shift(1)).rolling(12).sum()
    df['trend_strength'] = df['trend_12m'] / 12

    # Regime indicators
    df['high_permit_regime'] = (df['permits'] > df['permits'].rolling(36).median()).astype(int)
    df['growth_regime'] = (df['bpg_ma_6m'] > 0).astype(int)
    df['accel_regime'] = (df['bpg_acceleration_3m'] > 0).astype(int)

    # Seasonality
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    df['is_spring'] = ((df['month'] >= 3) & (df['month'] <= 5)).astype(int)

    # ===== MACRO FEATURES =====

    if macro_data is not None and len(macro_data) > 0:
        print("  Adding macro features...")

        # Resample macro to monthly
        macro_monthly = macro_data.resample('MS').last()

        # Align with permits data
        for col in macro_monthly.columns:
            aligned = macro_monthly[col].reindex(df.index, method='ffill')
            df[col] = aligned

            # Add changes
            df[f'{col}_change'] = aligned.pct_change()
            df[f'{col}_ma3m'] = aligned.rolling(3).mean()

    # ===== FILTER SIGNALS =====

    # Bullish filter: multiple conditions must be met
    df['permits_bullish'] = (
        (df['bpg_yoy'] > 0.05) &  # YoY growth > 5%
        (df['momentum_3m'] > 0) &  # Positive 3m momentum
        (df['permits'] > df['ma_12m'])  # Above 12m MA
    ).astype(int)

    # Bearish filter
    df['permits_bearish'] = (
        (df['bpg_yoy'] < -0.05) &
        (df['momentum_3m'] < 0) &
        (df['permits'] < df['ma_12m'])
    ).astype(int)

    # Neutral (neither bullish nor bearish)
    df['permits_neutral'] = 1 - df['permits_bullish'] - df['permits_bearish']
    df['permits_neutral'] = df['permits_neutral'].clip(lower=0)

    # Drop NaN
    initial_len = len(df)
    df = df.dropna()
    print(f"  Created {len(df.columns)} features, dropped {initial_len - len(df)} rows")

    return df


# ============================================================================
# DYNAMIC UNIVERSE SELECTION
# ============================================================================

def select_universe(returns, bp_growth, lookback=36, min_correlation=0.15):
    """Select tickers with meaningful correlation to building permits"""

    # Resample returns to monthly
    monthly_returns = returns.resample('MS').apply(lambda x: (1 + x).prod() - 1)

    # Align with BP growth
    aligned_bp = bp_growth.reindex(monthly_returns.index, method='ffill')

    correlations = {}
    for ticker in monthly_returns.columns:
        if ticker == 'SPY':
            continue

        # Rolling correlation
        combined = pd.DataFrame({
            'returns': monthly_returns[ticker],
            'bp_growth': aligned_bp
        }).dropna()

        if len(combined) >= lookback:
            corr = combined['returns'].corr(combined['bp_growth'])
            correlations[ticker] = corr

    # Select tickers with |correlation| > threshold
    selected = [t for t, c in correlations.items() if abs(c) > min_correlation]

    return selected, correlations


# ============================================================================
# MODEL BLENDING
# ============================================================================

class BlendedPredictor:
    """
    Ensemble model combining XGBoost and Ridge regression
    with automatic feature selection
    """

    def __init__(self, n_features=20, xgb_weight=0.6, ridge_weight=0.4):
        self.n_features = n_features
        self.xgb_weight = xgb_weight
        self.ridge_weight = ridge_weight
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.selected_features = {}
        self.cv_scores = {}

    def select_features(self, X, y, feature_names):
        """Select top features using Lasso with fallback"""
        try:
            lasso = Lasso(alpha=0.001, random_state=42, max_iter=5000)
            lasso.fit(X, y)

            # Get feature importances
            importances = np.abs(lasso.coef_)

            # Select top N features
            n_select = min(self.n_features, len(importances))
            top_indices = np.argsort(importances)[-n_select:]

            # Ensure at least 5 features
            if len(top_indices) < 5:
                top_indices = np.argsort(importances)[-min(5, len(importances)):]

            return top_indices, [feature_names[i] for i in top_indices]
        except:
            # Fallback: use first N features
            n_select = min(self.n_features, X.shape[1])
            return list(range(n_select)), feature_names[:n_select]

    def train(self, df, ticker):
        """Train blended model for a ticker"""

        feature_cols = [c for c in df.columns if not c.startswith('fwd_ret_')]
        target_col = f'fwd_ret_{ticker}'

        if target_col not in df.columns:
            return None

        df_clean = df[feature_cols + [target_col]].dropna()

        if len(df_clean) < 60:
            return None

        # Train/test split (70/30)
        split_idx = int(len(df_clean) * 0.7)
        train_df = df_clean.iloc[:split_idx]
        test_df = df_clean.iloc[split_idx:]

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]

        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Feature selection
        selected_indices, selected_feature_names = self.select_features(
            X_train_scaled, y_train, feature_cols
        )

        X_train_selected = X_train_scaled[:, selected_indices]
        X_test_selected = X_test_scaled[:, selected_indices]

        # XGBoost (conservative settings)
        xgb_model = XGBRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.02,
            subsample=0.6,
            colsample_bytree=0.6,
            min_child_weight=10,
            reg_alpha=0.5,
            reg_lambda=2.0,
            gamma=0.2,
            random_state=42,
            n_jobs=-1
        )

        # Ridge
        ridge_model = Ridge(alpha=1.0)

        # Cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        xgb_cv_scores = []
        ridge_cv_scores = []

        for train_idx, val_idx in tscv.split(X_train_selected):
            X_cv_train = X_train_selected[train_idx]
            y_cv_train = y_train.iloc[train_idx]
            X_cv_val = X_train_selected[val_idx]
            y_cv_val = y_train.iloc[val_idx]

            # XGBoost CV
            xgb_cv = XGBRegressor(
                n_estimators=100, max_depth=2, learning_rate=0.02,
                subsample=0.6, colsample_bytree=0.6, min_child_weight=10,
                reg_alpha=0.5, reg_lambda=2.0, gamma=0.2,
                random_state=42, n_jobs=-1
            )
            xgb_cv.fit(X_cv_train, y_cv_train)
            xgb_pred = xgb_cv.predict(X_cv_val)
            xgb_cv_scores.append(r2_score(y_cv_val, xgb_pred))

            # Ridge CV
            ridge_cv = Ridge(alpha=1.0)
            ridge_cv.fit(X_cv_train, y_cv_train)
            ridge_pred = ridge_cv.predict(X_cv_val)
            ridge_cv_scores.append(r2_score(y_cv_val, ridge_pred))

        cv_r2_xgb = np.mean(xgb_cv_scores)
        cv_r2_ridge = np.mean(ridge_cv_scores)

        # Train final models
        xgb_model.fit(X_train_selected, y_train)
        ridge_model.fit(X_train_selected, y_train)

        # Test predictions
        xgb_pred = xgb_model.predict(X_test_selected)
        ridge_pred = ridge_model.predict(X_test_selected)

        # Blend predictions
        blend_pred = self.xgb_weight * xgb_pred + self.ridge_weight * ridge_pred

        # Metrics
        test_r2 = r2_score(y_test, blend_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, blend_pred))

        # Store
        self.models[ticker] = {'xgb': xgb_model, 'ridge': ridge_model}
        self.scalers[ticker] = scaler
        self.feature_selectors[ticker] = selected_indices
        self.selected_features[ticker] = selected_feature_names
        self.cv_scores[ticker] = (cv_r2_xgb + cv_r2_ridge) / 2

        cv_str = f"CV={self.cv_scores[ticker]:.3f}"
        print(f"  {ticker}: R2={test_r2:.3f}, RMSE={test_rmse:.4f}, {cv_str}, features={len(selected_feature_names)}")

        return {
            'ticker': ticker,
            'test_r2': test_r2,
            'cv_r2': self.cv_scores[ticker],
            'test_rmse': test_rmse,
            'n_features': len(selected_feature_names)
        }

    def train_all(self, df, tickers):
        """Train models for all tickers"""
        print(f"\nTraining blended models...")

        results = []
        for ticker in tickers:
            if f'fwd_ret_{ticker}' in df.columns:
                result = self.train(df, ticker)
                if result:
                    results.append(result)

        results_df = pd.DataFrame(results)
        print(f"\nModel Summary:")
        print(f"  Mean Test R2: {results_df['test_r2'].mean():.3f}")
        print(f"  Mean CV R2: {results_df['cv_r2'].mean():.3f}")

        return results_df

    def predict(self, df, ticker):
        """Generate blended prediction"""
        if ticker not in self.models:
            return None, 0

        feature_cols = [c for c in df.columns if not c.startswith('fwd_ret_')]
        X = df[feature_cols].values.reshape(1, -1)
        X_scaled = self.scalers[ticker].transform(X)

        selected_indices = self.feature_selectors[ticker]
        X_selected = X_scaled[:, selected_indices]

        xgb_pred = self.models[ticker]['xgb'].predict(X_selected)[0]
        ridge_pred = self.models[ticker]['ridge'].predict(X_selected)[0]

        blend_pred = self.xgb_weight * xgb_pred + self.ridge_weight * ridge_pred
        confidence = max(0, self.cv_scores.get(ticker, 0))

        return np.clip(blend_pred, -0.3, 0.3), confidence

    def predict_all(self, df):
        """Generate predictions with confidence scores"""
        predictions = {}
        confidences = {}

        for ticker in self.models.keys():
            pred, conf = self.predict(df, ticker)
            if pred is not None:
                predictions[ticker] = pred
                confidences[ticker] = conf

        return predictions, confidences


# ============================================================================
# REGIME DETECTION
# ============================================================================

def detect_regime(bp_features, macro_data=None, prices=None):
    """Detect market regime for position sizing"""

    latest = bp_features.iloc[-1]

    # Permit regime
    permit_bullish = latest.get('permits_bullish', 0)
    permit_bearish = latest.get('permits_bearish', 0)

    # Volatility regime (if VIX available)
    low_vol = True
    if macro_data is not None and 'vix' in macro_data.columns:
        recent_vix = macro_data['vix'].iloc[-20:].mean()
        low_vol = recent_vix < 25

    # Trend regime (SPY if available)
    trend_up = True
    if prices is not None and 'SPY' in prices.columns:
        spy = prices['SPY'].dropna()
        if len(spy) > 50:
            trend_up = spy.iloc[-1] > spy.rolling(50).mean().iloc[-1]

    # Combine into confidence multiplier
    if permit_bullish and low_vol and trend_up:
        regime = 'high_confidence'
        multiplier = 1.2
    elif permit_bearish or not trend_up:
        regime = 'low_confidence'
        multiplier = 0.5
    else:
        regime = 'neutral'
        multiplier = 0.8

    return regime, multiplier


# ============================================================================
# SIGNAL GENERATION WITH TECHNICAL OVERLAY
# ============================================================================

def generate_enhanced_signals(bp_features, predictor, prices, tech_features):
    """Generate signals combining fundamentals and technicals"""
    print("\nGenerating enhanced signals...")

    signals = []

    for date in bp_features.index:
        bp_row = bp_features.loc[date:date]
        predictions, confidences = predictor.predict_all(bp_row)

        if not predictions:
            continue

        signal_data = {
            'date': date,
            'bpg': bp_row['bpg'].values[0],
            'bpg_yoy': bp_row['bpg_yoy'].values[0],
            'permits_bullish': bp_row['permits_bullish'].values[0],
            'permits_bearish': bp_row['permits_bearish'].values[0],
        }

        # Add predictions and confidences
        for ticker, pred in predictions.items():
            signal_data[f'pred_{ticker}'] = pred
            signal_data[f'conf_{ticker}'] = confidences.get(ticker, 0)

            # Technical overlay: check if technicals confirm
            tech_confirm = 1.0

            # Get technical features for this date
            if tech_features is not None and date in tech_features.index:
                tech_row = tech_features.loc[date]

                # RSI filter
                rsi_col = f'{ticker}_rsi'
                if rsi_col in tech_row.index:
                    rsi = tech_row[rsi_col]
                    if not np.isnan(rsi):
                        if pred > 0 and rsi > 70:  # Overbought
                            tech_confirm *= 0.5
                        elif pred < 0 and rsi < 30:  # Oversold
                            tech_confirm *= 0.5

                # Trend confirmation
                trend_col = f'{ticker}_trend'
                if trend_col in tech_row.index:
                    trend = tech_row[trend_col]
                    if not np.isnan(trend):
                        if pred > 0 and trend < 0.33:  # Weak uptrend
                            tech_confirm *= 0.7
                        elif pred < 0 and trend > 0.67:  # Strong uptrend
                            tech_confirm *= 0.7

            signal_data[f'tech_confirm_{ticker}'] = tech_confirm

        signals.append(signal_data)

    signals_df = pd.DataFrame(signals).set_index('date')

    # Calculate overall signal strength
    pred_cols = [c for c in signals_df.columns if c.startswith('pred_')]
    signals_df['avg_prediction'] = signals_df[pred_cols].mean(axis=1)

    print(f"  Generated signals for {len(signals_df)} periods")

    return signals_df


# ============================================================================
# CONFIDENCE-WEIGHTED POSITION SIZING
# ============================================================================

def calculate_enhanced_positions(signals_df, returns_df, prices_df, bp_features,
                                  macro_data=None, target_exposure=0.80, max_position=0.15):
    """
    Position sizing with:
    - Confidence weighting
    - Technical confirmation
    - Regime adjustment
    - Volatility targeting
    """
    print("\nCalculating enhanced positions...")

    positions = pd.DataFrame(index=signals_df.index)

    for date in signals_df.index:
        row = signals_df.loc[date]

        # Detect regime
        bp_row = bp_features.loc[date:date] if date in bp_features.index else None
        regime, regime_mult = detect_regime(bp_row, macro_data, prices_df)

        date_positions = {}

        for ticker in [c.replace('pred_', '') for c in signals_df.columns if c.startswith('pred_')]:
            pred_col = f'pred_{ticker}'
            conf_col = f'conf_{ticker}'
            tech_col = f'tech_confirm_{ticker}'

            if pred_col not in row.index or ticker not in returns_df.columns:
                continue

            pred = row[pred_col]
            confidence = row.get(conf_col, 0.1)
            tech_confirm = row.get(tech_col, 1.0)

            # Skip if confidence too low
            if confidence < 0.05:
                date_positions[ticker] = 0.0
                continue

            # Calculate volatility
            vol_data = returns_df[ticker].loc[:date].tail(LOOKBACK_PERIOD)
            if len(vol_data) < 60:
                continue

            vol = vol_data.std() * np.sqrt(252)
            vol = max(vol, 0.10)  # Floor at 10%

            # Base position: signal / volatility
            signal_scaled = pred / 0.05  # Scale predictions
            signal_scaled = np.clip(signal_scaled, -1.0, 1.0)

            inv_vol = 0.20 / vol

            # Apply confidence and technical confirmation
            raw_position = signal_scaled * inv_vol * confidence * tech_confirm * regime_mult

            date_positions[ticker] = raw_position

        # Normalize to target exposure
        total_abs = sum(abs(p) for p in date_positions.values())
        if total_abs > 0:
            scale = target_exposure / total_abs
            scale = min(scale, 2.0)  # Don't over-leverage
            date_positions = {k: v * scale for k, v in date_positions.items()}

        # Apply position limits
        date_positions = {k: np.clip(v, -max_position, max_position)
                          for k, v in date_positions.items()}

        for ticker, pos in date_positions.items():
            if ticker not in positions.columns:
                positions[ticker] = 0.0
            positions.loc[date, ticker] = pos

    positions = positions.fillna(0)

    # Final normalization
    total_abs = positions.abs().sum(axis=1)
    positions = positions.div(total_abs.clip(lower=1.0), axis=0).fillna(0)

    print(f"  Mean exposure: {positions.abs().sum(axis=1).mean():.2%}")
    print(f"  Max position: {positions.abs().max().max():.2%}")

    return positions


# ============================================================================
# WALK-FORWARD BACKTEST
# ============================================================================

def walk_forward_backtest(bp_data, prices, returns, macro_data, tech_features,
                          initial_train_years=5, test_years=1, initial_capital=1.0):
    """
    Walk-forward optimization with yearly retraining:
    - Start with initial_train_years of training data
    - Test on the next year
    - Re-train every year with all prior data (expanding window)
    - Output only the test period equity curve
    """
    print("\n" + "=" * 60)
    print("WALK-FORWARD BACKTEST (Yearly Retraining)")
    print("=" * 60)

    # Create features
    bp_features = create_enhanced_features(bp_data, macro_data, prices)

    # Align with returns
    aligned_data = align_data_monthly(bp_features, returns)

    # Get date range
    start_date = aligned_data.index.min()
    end_date = aligned_data.index.max()

    # Initialize
    all_positions = []
    all_model_results = []
    test_period_starts = []

    # Start after initial training period
    train_end = start_date + pd.DateOffset(years=initial_train_years)

    print(f"\nData range: {start_date.strftime('%Y-%m')} to {end_date.strftime('%Y-%m')}")
    print(f"Initial training period: {initial_train_years} years")
    print(f"Test period: {test_years} year(s), retrain yearly")

    while train_end < end_date:
        test_end = min(train_end + pd.DateOffset(years=test_years), end_date)

        print(f"\n--- Training: {start_date.strftime('%Y-%m')} to {train_end.strftime('%Y-%m')} ---")
        print(f"--- Testing:  {train_end.strftime('%Y-%m')} to {test_end.strftime('%Y-%m')} ---")

        # Split data (expanding window for training)
        train_data = aligned_data[aligned_data.index <= train_end]
        test_data = aligned_data[(aligned_data.index > train_end) &
                                  (aligned_data.index <= test_end)]

        if len(train_data) < 36 or len(test_data) < 1:
            train_end = train_end + pd.DateOffset(years=test_years)
            continue

        # Dynamic universe selection
        train_returns = returns[returns.index <= train_end]
        bp_growth = bp_data['bpg'].reindex(train_returns.resample('MS').last().index, method='ffill')

        selected_tickers, correlations = select_universe(
            train_returns, bp_growth,
            lookback=36, min_correlation=MIN_CORRELATION
        )

        if len(selected_tickers) < 3:
            selected_tickers = [t for t in ALL_TICKERS if t != 'SPY'][:6]

        print(f"  Selected universe: {selected_tickers}")

        # Train model (fresh XGBoost + Ridge each year)
        predictor = BlendedPredictor(n_features=15, xgb_weight=0.7, ridge_weight=0.3)
        model_results = predictor.train_all(train_data, selected_tickers)
        all_model_results.append(model_results)

        # Generate signals for test period
        test_features = bp_features[(bp_features.index > train_end) &
                                     (bp_features.index <= test_end)]

        if len(test_features) == 0:
            train_end = train_end + pd.DateOffset(years=test_years)
            continue

        signals = generate_enhanced_signals(test_features, predictor, prices, tech_features)

        # Calculate positions
        test_returns_period = returns[(returns.index > train_end) &
                                       (returns.index <= test_end)]
        test_prices_period = prices[(prices.index > train_end) &
                                     (prices.index <= test_end)]

        positions = calculate_enhanced_positions(
            signals, test_returns_period, test_prices_period, test_features,
            macro_data, target_exposure=TARGET_EXPOSURE, max_position=MAX_POSITION
        )

        all_positions.append(positions)
        test_period_starts.append(train_end)

        # Move forward by 1 year (retrain yearly)
        train_end = train_end + pd.DateOffset(years=test_years)

    # Combine all test positions
    if not all_positions:
        print("No positions generated!")
        return None

    full_positions = pd.concat(all_positions)
    full_positions = full_positions[~full_positions.index.duplicated(keep='last')]

    # Determine the start of the test period (first test_period_start)
    test_start_date = min(test_period_starts) if test_period_starts else None

    # Run backtest on TEST PERIOD ONLY
    print("\n" + "-" * 60)
    print("FINAL BACKTEST (Test Period Only)")
    print("-" * 60)

    # Filter returns to only the test period
    test_period_returns = returns[returns.index > test_start_date]
    results, backtest_data = backtest_strategy(full_positions, test_period_returns, initial_capital)

    # Combine model results
    all_model_df = pd.concat(all_model_results, ignore_index=True)

    return {
        'results': results,
        'backtest_data': backtest_data,
        'positions': full_positions,
        'model_results': all_model_df,
        'test_start_date': test_start_date
    }


def align_data_monthly(bp_features, stock_returns):
    """Align building permits with stock returns"""
    print("Aligning data...")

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


def backtest_strategy(positions, returns_df, initial_capital=100000, transaction_cost=0.001):
    """Run backtest"""
    print("Running backtest...")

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
    n_days = len(strategy_returns)
    annual_return = (1 + total_return) ** (252 / n_days) - 1 if n_days > 0 else 0
    annual_vol = strategy_returns.std() * np.sqrt(252)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0
    max_dd = drawdown.min()

    # Benchmark
    if 'SPY' in returns_df.columns:
        spy_ret = returns_df['SPY'].loc[strategy_returns.index]
        spy_cumulative = (1 + spy_ret).cumprod()
        spy_total = spy_cumulative.iloc[-1] - 1
        spy_annual = (1 + spy_total) ** (252 / len(spy_ret)) - 1 if len(spy_ret) > 0 else 0

        cov = np.cov(strategy_returns.dropna(), spy_ret.dropna())[0, 1]
        var_spy = spy_ret.var()
        beta = cov / var_spy if var_spy > 0 else 0
        alpha = annual_return - (spy_annual * beta)
    else:
        spy_annual = beta = alpha = None

    results = {
        'total_return': total_return,
        'annual_return': annual_return,
        'annual_volatility': annual_vol,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'spy_annual_return': spy_annual,
        'alpha': alpha,
        'beta': beta,
        'win_rate': (strategy_returns > 0).mean(),
        'num_trades': position_changes.sum()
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
    if alpha is not None:
        print(f"  Alpha: {alpha:.2%}")
        print(f"  Beta: {beta:.2f}")

    return results, backtest_data


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("ENHANCED BUILDING PERMITS STRATEGY")
    print("=" * 60)

    # Load data
    bp_data = load_building_permits('building_permits_max.csv')

    start_date = '2000-01-01'
    end_date = datetime.now().strftime('%Y-%m-%d')

    prices, returns = load_stock_data(ALL_TICKERS, start_date, end_date)
    macro_data = load_macro_data(start_date, end_date)
    tech_features = calculate_technical_features(prices)

    # Run walk-forward backtest with yearly retraining
    # - 5 years initial training (2000-2004)
    # - Test starts 2005, retrain every year
    results = walk_forward_backtest(
        bp_data, prices, returns, macro_data, tech_features,
        initial_train_years=5, test_years=1, initial_capital=1.0
    )

    if results is None:
        print("Backtest failed!")
        return None

    # Save results
    print("\nSaving results...")

    # Save detailed backtest data
    results['backtest_data'].to_csv(OUTPUT_DIR / 'enhanced_backtest.csv')
    results['positions'].to_csv(OUTPUT_DIR / 'enhanced_positions.csv')
    results['model_results'].to_csv(OUTPUT_DIR / 'enhanced_model_results.csv')
    pd.DataFrame([results['results']]).to_csv(OUTPUT_DIR / 'enhanced_metrics.csv', index=False)

    # Save strategy.csv in AlgoSystem format (test period only, equity curve)
    # Format: Date as index, Strategy column with portfolio value
    strategy_df = pd.DataFrame({
        'Strategy': results['backtest_data']['portfolio_value']
    })
    strategy_df.index.name = 'Date'
    strategy_df.to_csv(OUTPUT_DIR / 'strategy.csv')

    # Also save to root for easy access
    strategy_df.to_csv('strategy.csv')

    print(f"  Saved to {OUTPUT_DIR}/")
    print(f"  strategy.csv: Test period only ({results['test_start_date'].strftime('%Y-%m')} onwards)")
    print(f"  {len(strategy_df)} days, Final value: {strategy_df['Strategy'].iloc[-1]:.4f}")

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)

    return results


if __name__ == "__main__":
    results = main()

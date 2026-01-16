"""
Natural Gas Trading Strategy
Clean implementation with:
- No look-ahead bias
- Walk-forward optimization
- Ensemble modeling (Ridge + MLP + XGBoost)
- Proper backtesting
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost (optional)
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("XGBoost not installed - using Ridge + MLP only")

OUTPUT_DIR = Path("output")
DATA_DIR = Path("new_data")


# =============================================================================
# DATA LOADING (No Look-Ahead Bias)
# =============================================================================

def load_csv(path, date_col="Applicable For", value_col="Value", new_name=None):
    """Load a CSV file with standard date parsing."""
    df = pd.read_csv(path, parse_dates=[date_col], dayfirst=True)
    if new_name:
        df.rename(columns={date_col: "date", value_col: new_name}, inplace=True)
        df = df[["date", new_name]]
    else:
        df.rename(columns={date_col: "date"}, inplace=True)
    return df


def load_sap_data(path):
    """Load main SAP price data."""
    df = pd.read_csv(
        path,
        parse_dates=["Applicable At", "Applicable For", "Generated Time"],
        dayfirst=True
    )
    df["date"] = df["Applicable For"]
    df["symbol"] = df["Data Item"].apply(lambda x: x.split(",")[0].strip())
    df["close"] = df["Value"]
    df = df[["date", "symbol", "close"]]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.dropna(subset=["close"])
    df = df.sort_values(by=["date", "symbol"])

    # Handle zero values
    df.loc[df["close"] == 0, "close"] = np.nan

    # Interpolate missing values per symbol
    for symbol in df["symbol"].unique():
        mask = df["symbol"] == symbol
        sub = df.loc[mask].copy().sort_values("date").set_index("date")
        sub["close"] = sub["close"].interpolate(method="time")
        df.loc[mask, "close"] = sub.reset_index()["close"].values

    return df


def engineer_target(df):
    """
    Compute next-day percent change as target.
    Uses expanding window quantile clipping to avoid look-ahead bias.
    """
    df = df.copy()
    df["target"] = np.nan

    for symbol in df["symbol"].unique():
        mask = df["symbol"] == symbol
        sub = df.loc[mask].sort_values("date")
        df.loc[mask, "target"] = sub["close"].pct_change().shift(-1)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["close", "target"])
    df = df.sort_values("date").reset_index(drop=True)

    # Expanding window quantile clipping (no look-ahead bias)
    expanding_q01 = df["target"].expanding(min_periods=50).quantile(0.01)
    expanding_q99 = df["target"].expanding(min_periods=50).quantile(0.99)

    for i in range(50, len(df)):
        q_low = expanding_q01.iloc[i-1]
        q_high = expanding_q99.iloc[i-1]
        df.loc[df.index[i], "target"] = np.clip(df.loc[df.index[i], "target"], q_low, q_high)

    # Binary signal
    df["signal"] = (df["target"] > 0).astype(int)

    return df


def add_weather_features(df):
    """
    Add weather features - ONLY forecasts and seasonal normals.
    NO D+1 actual data (that would be look-ahead bias).
    """
    weather_dir = DATA_DIR / "weather"

    # Forecasts (available at prediction time)
    fc_d_minus1 = load_csv(weather_dir / "TemperatureForecastD-1.csv", new_name="temp_fc_d_minus1")
    fc_d = load_csv(weather_dir / "TemperatureForecastD.csv", new_name="temp_fc_d")

    # Seasonal normals (known in advance)
    sn_d_minus1 = load_csv(weather_dir / "TemperatureSeasonalNormalD-1.csv", new_name="temp_sn_d_minus1")
    sn_d = load_csv(weather_dir / "TemperatureSeasonalNormalD.csv", new_name="temp_sn_d")
    sn_d_plus1 = load_csv(weather_dir / "TemperatureSeasonalNormalD+1.csv", new_name="temp_sn_d_plus1")

    # Composite weather forecasts
    cwv_nw = load_csv(weather_dir / "CompositeWeatherVariableForecastLDZ(NW).csv", new_name="cwv_forecast_nw")
    cwv_sc = load_csv(weather_dir / "CompositeWeatherVariableForecastLDZ(SC).csv", new_name="cwv_forecast_sc")
    cwv_se = load_csv(weather_dir / "CompositeWeatherVariableForecastLDZ(SE).csv", new_name="cwv_forecast_se")

    # Weather correction factors
    wcf_nw = load_csv(weather_dir / "WeatherCorrectionFactorForecast(NW).csv", new_name="wcf_nw")
    wcf_sc = load_csv(weather_dir / "WeatherCorrectionFactorForecast(SC).csv", new_name="wcf_sc")
    wcf_se = load_csv(weather_dir / "WeatherCorrectionFactorForecast(SE).csv", new_name="wcf_se")

    # Merge all weather data
    for wdf in [fc_d_minus1, fc_d, sn_d_minus1, sn_d, sn_d_plus1,
                cwv_nw, cwv_sc, cwv_se, wcf_nw, wcf_sc, wcf_se]:
        df = df.merge(wdf, on="date", how="left")

    return df


def add_linepack_features(df):
    """
    Add linepack features - use lagged actual and predictions only.
    NO D+1 actual data.
    """
    linepack_dir = DATA_DIR / "linepack"

    # Closing linepack (lag by 1 day - we only know yesterday's)
    closing_lp = load_csv(linepack_dir / "ClosingLinepackactual.csv", new_name="closing_lp_actual")
    closing_lp["closing_lp_prev"] = closing_lp["closing_lp_actual"].shift(1)
    closing_lp = closing_lp[["date", "closing_lp_prev"]]

    # Opening linepack (today's, available at start of day)
    opening_lp = load_csv(linepack_dir / "Openinglinepackactual.csv", new_name="opening_lp")

    # Predicted closing (forecast, available at prediction time)
    pred_closing_lp = load_csv(linepack_dir / "PredictedClosingLinepack(PCLP1).csv", new_name="pred_closing_lp")

    for ldf in [closing_lp, opening_lp, pred_closing_lp]:
        df = df.merge(ldf, on="date", how="left")

    return df


def add_demand_features(df):
    """
    Add demand features - ONLY forecasts.
    NO D+1 actual demand (that would be look-ahead bias).
    """
    demand_dir = DATA_DIR / "demand"

    # Demand scenarios (forecasts)
    demand_cold = load_csv(demand_dir / "Demand-Cold.csv", new_name="demand_cold")
    demand_warm = load_csv(demand_dir / "Demand-Warm.csv", new_name="demand_warm")

    # Demand forecasts
    demand_conf = load_csv(demand_dir / "DemandForecastConfidenceInterval.csv", new_name="demand_conf_interval")
    demand_nts = load_csv(demand_dir / "DemandForecastNTS.csv", new_name="demand_nts")
    demand_ntssn = load_csv(demand_dir / "DemandNTSSN.csv", new_name="demand_ntssn")

    for ddf in [demand_cold, demand_warm, demand_conf, demand_nts, demand_ntssn]:
        df = df.merge(ddf, on="date", how="left")

    return df


def engineer_features(df, t_ref=65):
    """
    Create derived features from raw data.
    All features use only data available at prediction time.
    """
    # Price features (lagged)
    df["price_lag1"] = df["close"].shift(1)
    df["price_lag2"] = df["close"].shift(2)
    df["price_lag7"] = df["close"].shift(7)

    # Price momentum (lagged)
    df["price_momentum_1d"] = df["close"].pct_change(1).shift(1)
    df["price_momentum_5d"] = df["close"].pct_change(5).shift(1)
    df["price_momentum_20d"] = df["close"].pct_change(20).shift(1)

    # Price volatility (lagged)
    df["price_vol_5d"] = df["close"].pct_change().shift(1).rolling(5).std()
    df["price_vol_20d"] = df["close"].pct_change().shift(1).rolling(20).std()

    # HDD/CDD from temperature forecast
    if "temp_fc_d" in df.columns:
        df["HDD"] = np.clip(t_ref - df["temp_fc_d"], 0, None)
        df["CDD"] = np.clip(df["temp_fc_d"] - t_ref, 0, None)

        # Temperature deviation (forecast vs seasonal normal)
        if "temp_sn_d" in df.columns:
            df["temp_dev_fc"] = df["temp_fc_d"] - df["temp_sn_d"]
        if "temp_fc_d_minus1" in df.columns and "temp_sn_d_minus1" in df.columns:
            df["temp_dev_fc_minus1"] = df["temp_fc_d_minus1"] - df["temp_sn_d_minus1"]

    # Linepack features
    if "opening_lp" in df.columns and "closing_lp_prev" in df.columns:
        df["lp_opening_vs_closing_prev"] = df["opening_lp"] - df["closing_lp_prev"]
    if "pred_closing_lp" in df.columns and "opening_lp" in df.columns:
        df["lp_pred_vs_opening"] = df["pred_closing_lp"] - df["opening_lp"]

    # Demand features
    if "demand_cold" in df.columns and "demand_warm" in df.columns:
        df["demand_diff"] = df["demand_warm"] - df["demand_cold"]
        df["demand_avg"] = (df["demand_warm"] + df["demand_cold"]) / 2
    if "demand_nts" in df.columns and "demand_ntssn" in df.columns:
        df["demand_nts_spread"] = df["demand_nts"] - df["demand_ntssn"]
        df["demand_ratio"] = df["demand_nts"] / df["demand_ntssn"].replace(0, np.nan)

    # Lagged demand features
    if "demand_nts" in df.columns:
        df["demand_lag1"] = df["demand_nts"].shift(1)
        df["demand_lag7"] = df["demand_nts"].shift(7)
        df["demand_momentum"] = df["demand_nts"] - df["demand_nts"].shift(1)

    # Weighted weather severity (forecasts only)
    if all(col in df.columns for col in ["cwv_forecast_nw", "cwv_forecast_sc", "cwv_forecast_se"]):
        df["weather_severity"] = (0.5 * df["cwv_forecast_se"] +
                                  0.3 * df["cwv_forecast_nw"] +
                                  0.2 * df["cwv_forecast_sc"])

    # Calendar features
    df["dow"] = df["date"].dt.weekday
    dow_dummies = pd.get_dummies(df["dow"], prefix="dow")
    df = pd.concat([df, dow_dummies], axis=1)
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)

    # Seasonality
    df["day_of_year"] = df["date"].dt.dayofyear
    df["sin7"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["cos7"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["sin365"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["cos365"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

    return df


def build_feature_matrix(df):
    """Build feature matrix X and target y."""
    df = df.dropna()

    feature_cols = [
        # Price features (lagged)
        "price_lag1", "price_lag2", "price_lag7",
        "price_momentum_1d", "price_momentum_5d", "price_momentum_20d",
        "price_vol_5d", "price_vol_20d",

        # Temperature features
        "HDD", "CDD",
        "temp_fc_d_minus1", "temp_fc_d",
        "temp_sn_d_minus1", "temp_sn_d", "temp_sn_d_plus1",
        "temp_dev_fc_minus1", "temp_dev_fc",

        # Linepack features
        "closing_lp_prev", "opening_lp", "pred_closing_lp",
        "lp_opening_vs_closing_prev", "lp_pred_vs_opening",

        # Weather forecasts
        "cwv_forecast_nw", "cwv_forecast_sc", "cwv_forecast_se",
        "wcf_nw", "wcf_sc", "wcf_se",
        "weather_severity",

        # Demand features
        "demand_cold", "demand_warm",
        "demand_conf_interval", "demand_nts", "demand_ntssn",
        "demand_diff", "demand_avg", "demand_nts_spread", "demand_ratio",
        "demand_lag1", "demand_lag7", "demand_momentum",

        # Calendar
        "is_weekend",
        "sin7", "cos7", "sin365", "cos365",
    ]

    # Add dow dummies
    dow_cols = [c for c in df.columns if c.startswith("dow_")]
    feature_cols.extend(dow_cols)

    # Keep only existing features
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df["signal"]

    return X, y, df


# =============================================================================
# MODELING
# =============================================================================

class EnsemblePredictor:
    """Ensemble of Ridge, MLP, and optionally XGBoost."""

    def __init__(self, use_xgb=True, random_state=42):
        self.use_xgb = use_xgb and HAS_XGBOOST
        self.random_state = random_state
        self.models = {}
        self.scaler = StandardScaler()
        self.weights = {}

    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)

        # Ridge regression
        self.models['ridge'] = Ridge(alpha=1.0, random_state=self.random_state)
        self.models['ridge'].fit(X_scaled, y)

        # MLP
        self.models['mlp'] = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation='tanh',
            max_iter=500,
            random_state=self.random_state,
            solver='adam',
            learning_rate_init=0.01,
            alpha=0.1,
            early_stopping=True,
            validation_fraction=0.1
        )
        self.models['mlp'].fit(X_scaled, y)

        # XGBoost (if available)
        if self.use_xgb:
            self.models['xgb'] = XGBRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbosity=0
            )
            self.models['xgb'].fit(X_scaled, y)

        # Calculate inverse-error weights
        for name, model in self.models.items():
            preds = model.predict(X_scaled)
            err = np.mean(np.abs(y - preds)) + 1e-6
            self.weights[name] = 1 / err

        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}

        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)

        weighted_pred = np.zeros(len(X))
        for name, model in self.models.items():
            pred = model.predict(X_scaled)
            weighted_pred += self.weights[name] * pred

        return weighted_pred

    def predict_proba(self, X):
        """Return probability-like scores."""
        return np.clip(self.predict(X), 0, 1)


# =============================================================================
# RISK MANAGEMENT
# =============================================================================

class RiskManager:
    """
    Risk management system with:
    - Volatility-based position sizing
    - Drawdown-based position reduction
    - Maximum loss limits
    - Signal confidence weighting
    """

    def __init__(
        self,
        target_volatility=0.15,      # Target annual volatility (15%)
        max_position=1.0,            # Maximum position size (100%)
        min_position=0.1,            # Minimum position when signal is active
        vol_lookback=20,             # Days for volatility calculation
        drawdown_threshold=-0.10,    # Start reducing at -10% drawdown
        drawdown_max=-0.25,          # Stop trading at -25% drawdown
        daily_loss_limit=-0.05,      # Max daily loss before reducing exposure
        confidence_threshold=0.5,    # Minimum confidence to trade
        confidence_scale=True,       # Scale position by confidence
    ):
        self.target_volatility = target_volatility
        self.max_position = max_position
        self.min_position = min_position
        self.vol_lookback = vol_lookback
        self.drawdown_threshold = drawdown_threshold
        self.drawdown_max = drawdown_max
        self.daily_loss_limit = daily_loss_limit
        self.confidence_threshold = confidence_threshold
        self.confidence_scale = confidence_scale

    def calculate_volatility_position(self, returns_history):
        """
        Calculate position size based on inverse volatility.
        Target a specific volatility level.
        """
        if len(returns_history) < self.vol_lookback:
            return self.max_position * 0.5  # Conservative when not enough data

        recent_vol = returns_history[-self.vol_lookback:].std() * np.sqrt(252)

        if recent_vol <= 0:
            return self.max_position

        # Target volatility / realized volatility
        vol_scalar = self.target_volatility / recent_vol
        return np.clip(vol_scalar, self.min_position, self.max_position)

    def calculate_drawdown_multiplier(self, current_drawdown):
        """
        Reduce position size based on current drawdown.
        Linear reduction from threshold to max drawdown.
        """
        if current_drawdown >= self.drawdown_threshold:
            return 1.0  # No reduction

        if current_drawdown <= self.drawdown_max:
            return 0.0  # Stop trading

        # Linear interpolation
        dd_range = self.drawdown_threshold - self.drawdown_max
        dd_depth = self.drawdown_threshold - current_drawdown
        multiplier = 1.0 - (dd_depth / dd_range)

        return np.clip(multiplier, 0.0, 1.0)

    def calculate_confidence_multiplier(self, confidence):
        """
        Scale position by signal confidence.
        Higher confidence = larger position.
        """
        if confidence < self.confidence_threshold:
            return 0.0

        if not self.confidence_scale:
            return 1.0

        # Scale from 0.5 to 1.0 based on confidence (0.5 to 1.0)
        conf_range = 1.0 - self.confidence_threshold
        conf_excess = confidence - self.confidence_threshold
        multiplier = 0.5 + 0.5 * (conf_excess / conf_range)

        return np.clip(multiplier, 0.0, 1.0)

    def calculate_position_size(
        self,
        signal,
        confidence,
        returns_history,
        portfolio_value,
        peak_value,
        last_daily_return=0.0
    ):
        """
        Calculate final position size incorporating all risk factors.
        """
        if signal == 0:
            return 0.0

        # Base position from volatility targeting
        vol_position = self.calculate_volatility_position(returns_history)

        # Drawdown adjustment
        current_dd = (portfolio_value - peak_value) / peak_value if peak_value > 0 else 0
        dd_mult = self.calculate_drawdown_multiplier(current_dd)

        # Confidence adjustment
        conf_mult = self.calculate_confidence_multiplier(confidence)

        # Recent loss adjustment
        loss_mult = 1.0
        if last_daily_return < self.daily_loss_limit:
            loss_mult = 0.5  # Reduce by half after big loss

        # Final position
        position = vol_position * dd_mult * conf_mult * loss_mult
        position = np.clip(position, 0.0, self.max_position)

        # Minimum position if we're trading at all
        if position > 0 and position < self.min_position:
            position = self.min_position

        return position


# =============================================================================
# BACKTESTING
# =============================================================================

def backtest_portfolio(df, signals, initial_value=1.0, risk_manager=None):
    """
    Backtest with proper logic and risk management:
    - Use today's signal to invest in tomorrow's return
    - Apply position sizing based on risk parameters
    """
    df = df.sort_values("date").copy()

    # Handle signals - can be Series or array
    if hasattr(signals, 'reindex'):
        signals = signals.reindex(df.index)

    portfolio = [initial_value]
    positions = []
    position_sizes = []
    returns_history = []

    peak_value = initial_value

    for i in range(len(df) - 1):
        # Get signal and confidence
        signal = signals.iloc[i] if hasattr(signals, 'iloc') else signals[i]
        signal = signal if not pd.isna(signal) else 0

        # Get confidence if available
        confidence = df["pred_prob"].iloc[i] if "pred_prob" in df.columns else 0.6

        # Calculate position size
        if risk_manager is not None:
            last_return = returns_history[-1] if returns_history else 0.0
            position_size = risk_manager.calculate_position_size(
                signal=signal,
                confidence=confidence,
                returns_history=np.array(returns_history) if returns_history else np.array([0.0]),
                portfolio_value=portfolio[-1],
                peak_value=peak_value,
                last_daily_return=last_return
            )
        else:
            position_size = float(signal)

        positions.append(signal)
        position_sizes.append(position_size)

        # Calculate return
        if position_size > 0:
            ret = df["target"].iloc[i]
            portfolio_return = position_size * ret
            new_value = portfolio[-1] * (1 + portfolio_return)
        else:
            portfolio_return = 0.0
            new_value = portfolio[-1]

        # Update tracking
        returns_history.append(portfolio_return)
        portfolio.append(new_value)
        peak_value = max(peak_value, new_value)

    # Final day
    positions.append(0)
    position_sizes.append(0)

    df["portfolio"] = portfolio
    df["position"] = positions
    df["position_size"] = position_sizes

    return df


def backtest_portfolio_no_risk(df, signals, initial_value=1.0):
    """
    Simple backtest without risk management for comparison.
    """
    return backtest_portfolio(df, signals, initial_value, risk_manager=None)


def compute_metrics(df):
    """Compute backtest metrics."""
    df = df.sort_values("date").copy()
    df["daily_return"] = df["portfolio"].pct_change()
    returns = df["daily_return"].dropna()

    # Risk-free rate
    rf = 0.045 / 252

    # Sharpe ratio
    excess_returns = returns - rf
    sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0

    # Sortino ratio
    downside = returns[returns < 0]
    downside_std = downside.std() * np.sqrt(252) if len(downside) > 0 else 1e-6
    sortino = (returns.mean() * 252) / downside_std

    # Max drawdown
    cum_max = df["portfolio"].cummax()
    drawdown = (df["portfolio"] - cum_max) / cum_max
    max_dd = drawdown.min()

    # Calmar ratio
    annual_ret = returns.mean() * 252
    calmar = -annual_ret / max_dd if max_dd != 0 else 0

    # R-squared
    log_portfolio = np.log(df["portfolio"])
    time_idx = np.arange(len(log_portfolio))
    X_time = sm.add_constant(time_idx)
    model = sm.OLS(log_portfolio, X_time).fit()
    r2 = model.rsquared

    # Win rate
    trades = df[df["position"] == 1]
    if len(trades) > 0:
        wins = (trades["target"] > 0).sum()
        win_rate = wins / len(trades)
    else:
        win_rate = 0

    return {
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_dd,
        "r2": r2,
        "total_return": df["portfolio"].iloc[-1] / df["portfolio"].iloc[0] - 1,
        "annual_return": annual_ret,
        "win_rate": win_rate,
        "n_trades": int((df["position"] == 1).sum())
    }


def walk_forward_backtest(X, y, df, train_years=3, test_months=6, n_simulations=10, risk_manager=None):
    """
    Walk-forward optimization with multiple random seeds and risk management.
    """
    df = df.sort_values("date").copy()
    dates = df["date"]

    results = []
    all_predictions = []

    # Define walk-forward periods
    min_date = dates.min()
    max_date = dates.max()

    train_days = train_years * 252
    test_days = test_months * 21

    start_idx = train_days

    print(f"\n{'='*60}")
    print("WALK-FORWARD BACKTEST")
    print(f"{'='*60}")
    print(f"Training window: {train_years} years ({train_days} days)")
    print(f"Test window: {test_months} months ({test_days} days)")
    print(f"Simulations per period: {n_simulations}")

    period = 0
    while start_idx + test_days <= len(df):
        period += 1
        train_end = start_idx
        test_end = min(start_idx + test_days, len(df))

        train_idx = list(range(start_idx - train_days, train_end))
        test_idx = list(range(train_end, test_end))

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_test = y.iloc[test_idx]

        train_start_date = dates.iloc[train_idx[0]].strftime('%Y-%m-%d')
        train_end_date = dates.iloc[train_idx[-1]].strftime('%Y-%m-%d')
        test_start_date = dates.iloc[test_idx[0]].strftime('%Y-%m-%d')
        test_end_date = dates.iloc[test_idx[-1]].strftime('%Y-%m-%d')

        print(f"\nPeriod {period}: Train {train_start_date} to {train_end_date}, Test {test_start_date} to {test_end_date}")

        # Run multiple simulations with different random seeds
        period_preds = np.zeros((n_simulations, len(test_idx)))

        for sim in range(n_simulations):
            model = EnsemblePredictor(use_xgb=HAS_XGBOOST, random_state=sim + 1)
            model.fit(X_train, y_train)
            period_preds[sim] = model.predict_proba(X_test)

        # Average predictions across simulations
        avg_preds = period_preds.mean(axis=0)
        signals = (avg_preds > 0.5).astype(int)

        # Store predictions
        for i, idx in enumerate(test_idx):
            all_predictions.append({
                "idx": idx,
                "date": dates.iloc[idx],
                "pred_prob": avg_preds[i],
                "signal": signals[i],
                "actual": y_test.iloc[i]
            })

        # Calculate accuracy for this period
        accuracy = (signals == y_test.values).mean()
        print(f"  Accuracy: {accuracy:.4f}")

        start_idx += test_days

    # Create full predictions DataFrame
    pred_df = pd.DataFrame(all_predictions)

    # Backtest on walk-forward predictions
    test_indices = pred_df["idx"].values
    test_df = df.iloc[test_indices].copy().reset_index(drop=True)
    test_df["signal"] = pred_df["signal"].values
    test_df["pred_prob"] = pred_df["pred_prob"].values

    # Backtest with risk management
    backtest_df = backtest_portfolio(test_df, test_df["signal"], risk_manager=risk_manager)
    metrics = compute_metrics(backtest_df)

    # Also run without risk management for comparison
    backtest_df_no_risk = backtest_portfolio(test_df.copy(), test_df["signal"], risk_manager=None)
    metrics_no_risk = compute_metrics(backtest_df_no_risk)

    return backtest_df, metrics, pred_df, metrics_no_risk


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*60)
    print("NATURAL GAS TRADING STRATEGY")
    print("="*60)

    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1) Load data
    print("\n1. Loading data...")
    sap_path = DATA_DIR / "SAP_target.csv"
    if not sap_path.exists():
        print(f"Error: {sap_path} not found")
        return

    df = load_sap_data(sap_path)
    print(f"   Loaded {len(df)} records")

    # 2) Engineer target
    print("\n2. Engineering target variable...")
    df = engineer_target(df)
    print(f"   After target engineering: {len(df)} records")

    # 3) Add features
    print("\n3. Adding features (no look-ahead bias)...")
    df = add_weather_features(df)
    df = add_linepack_features(df)
    df = add_demand_features(df)
    df = engineer_features(df)

    # 4) Build feature matrix
    print("\n4. Building feature matrix...")
    X, y, df = build_feature_matrix(df)
    print(f"   Feature matrix shape: {X.shape}")
    print(f"   Features: {list(X.columns)}")

    # 5) Create risk manager
    print("\n5. Setting up risk management...")
    risk_manager = RiskManager(
        target_volatility=0.15,      # Target 15% annual volatility
        max_position=1.0,            # Max 100% position
        min_position=0.1,            # Min 10% position when trading
        vol_lookback=20,             # 20-day volatility lookback
        drawdown_threshold=-0.10,    # Start reducing at -10% drawdown
        drawdown_max=-0.20,          # Stop trading at -20% drawdown
        daily_loss_limit=-0.05,      # Reduce after -5% daily loss
        confidence_threshold=0.52,   # Only trade when confidence > 52%
        confidence_scale=True,       # Scale position by confidence
    )
    print("   Risk parameters:")
    print(f"   - Target volatility: {risk_manager.target_volatility:.0%}")
    print(f"   - Drawdown threshold: {risk_manager.drawdown_threshold:.0%}")
    print(f"   - Max drawdown limit: {risk_manager.drawdown_max:.0%}")
    print(f"   - Confidence threshold: {risk_manager.confidence_threshold:.0%}")

    # 6) Run walk-forward backtest
    print("\n6. Running walk-forward backtest...")
    backtest_df, metrics, pred_df, metrics_no_risk = walk_forward_backtest(
        X, y, df,
        train_years=3,
        test_months=6,
        n_simulations=10,
        risk_manager=risk_manager
    )

    # 7) Print results comparison
    print("\n" + "="*60)
    print("RESULTS COMPARISON")
    print("="*60)
    print(f"\n{'Metric':<20} {'With Risk Mgmt':>15} {'No Risk Mgmt':>15} {'Improvement':>12}")
    print("-" * 65)

    metrics_list = [
        ("Total Return", "total_return", True),
        ("Annual Return", "annual_return", True),
        ("Sharpe Ratio", "sharpe", False),
        ("Sortino Ratio", "sortino", False),
        ("Calmar Ratio", "calmar", False),
        ("Max Drawdown", "max_drawdown", True),
        ("R-squared", "r2", False),
        ("Win Rate", "win_rate", True),
    ]

    for label, key, is_pct in metrics_list:
        val_risk = metrics[key]
        val_no_risk = metrics_no_risk[key]

        if is_pct:
            val_risk_str = f"{val_risk:.2%}"
            val_no_risk_str = f"{val_no_risk:.2%}"
        else:
            val_risk_str = f"{val_risk:.2f}"
            val_no_risk_str = f"{val_no_risk:.2f}"

        # Calculate improvement (for drawdown, smaller is better)
        if key == "max_drawdown":
            improvement = val_no_risk - val_risk  # Less negative is better
            imp_str = f"+{improvement:.2%}" if improvement > 0 else f"{improvement:.2%}"
        else:
            if val_no_risk != 0:
                improvement = (val_risk - val_no_risk) / abs(val_no_risk) * 100
                imp_str = f"{improvement:+.1f}%"
            else:
                imp_str = "N/A"

        print(f"{label:<20} {val_risk_str:>15} {val_no_risk_str:>15} {imp_str:>12}")

    print(f"\n{'Trades':<20} {metrics['n_trades']:>15} {metrics_no_risk['n_trades']:>15}")

    # 8) Print average position size
    avg_position = backtest_df["position_size"].mean()
    print(f"\nAverage Position Size: {avg_position:.2%}")

    # 9) Save results
    print("\n7. Saving results...")
    backtest_df.to_csv(OUTPUT_DIR / "backtest_results.csv", index=False)
    pred_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    # Save metrics comparison
    comparison_df = pd.DataFrame({
        "metric": [m[0] for m in metrics_list] + ["n_trades"],
        "with_risk_mgmt": [metrics[m[1]] for m in metrics_list] + [metrics["n_trades"]],
        "no_risk_mgmt": [metrics_no_risk[m[1]] for m in metrics_list] + [metrics_no_risk["n_trades"]]
    })
    comparison_df.to_csv(OUTPUT_DIR / "metrics_comparison.csv", index=False)

    print(f"   Results saved to {OUTPUT_DIR}/")

    return backtest_df, metrics, metrics_no_risk


if __name__ == "__main__":
    backtest_df, metrics, metrics_no_risk = main()

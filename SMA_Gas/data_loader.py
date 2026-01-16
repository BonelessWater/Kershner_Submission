"""
Data Loader for SMA Gas Strategy
FIXED: Removed all look-ahead bias issues
- No D+1 actual data (only forecasts available at prediction time)
- Expanding window quantile clipping
- Proper lagged features
"""

import pandas as pd
import numpy as np
import pandas.tseries.holiday as hol


# =============================================================================
# MAIN SAP DATA LOADER
# =============================================================================

def load_and_clean_sap_data(path):
    """Load main SAP data, parse dates, clean and interpolate close prices."""
    df = pd.read_csv(
        path,
        parse_dates=["Applicable At", "Applicable For", "Generated Time"],
        dayfirst=True
    )

    df["date"] = df["Applicable For"]
    df["symbol"] = df["Data Item"].apply(lambda x: x.split(",")[0].strip())
    df["open"] = df["Value"]
    df["high"] = df["Value"]
    df["low"] = df["Value"]
    df["close"] = df["Value"]
    df = df[["date", "symbol", "open", "high", "low", "close"]]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.sort_values(by=["date", "symbol"])

    # Handle zero values
    df.loc[df["close"] == 0, "close"] = np.nan

    # Interpolate missing values per symbol
    symbols = df["symbol"].unique()
    for symbol in symbols:
        mask = df["symbol"] == symbol
        sub_df = df.loc[mask].copy().sort_values("date")
        sub_df = sub_df.set_index("date")
        sub_df["close"] = sub_df["close"].interpolate(method="time")
        sub_df = sub_df.reset_index()
        df.loc[mask, "close"] = sub_df["close"]

    return df


def engineer_target(df):
    """
    Compute next-day percent change as target (for training labels).
    Create binary signal: 1 if target > 0 (buy), 0 otherwise.

    FIXED: Use expanding window for quantile clipping to avoid look-ahead bias.
    """
    symbols = df["symbol"].unique()
    df["target"] = np.nan

    for symbol in symbols:
        mask = df["symbol"] == symbol
        sub_df = df.loc[mask].sort_values("date")
        # Next-day return as target (shift -1)
        df.loc[mask, "target"] = sub_df["close"].pct_change().shift(-1)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["open", "high", "low", "close", "target"])

    # FIXED: Use expanding window quantile clipping to avoid look-ahead bias
    # Clip based on historical data only (what we would have known at that time)
    df = df.sort_values("date").reset_index(drop=True)

    # Calculate expanding quantiles
    expanding_q01 = df["target"].expanding(min_periods=50).quantile(0.01)
    expanding_q99 = df["target"].expanding(min_periods=50).quantile(0.99)

    # Clip using historical quantiles only
    df["target_clipped"] = df["target"].copy()
    for i in range(len(df)):
        if i >= 50:  # Only clip after we have enough history
            q_low = expanding_q01.iloc[i-1] if i > 0 else expanding_q01.iloc[i]
            q_high = expanding_q99.iloc[i-1] if i > 0 else expanding_q99.iloc[i]
            df.loc[df.index[i], "target_clipped"] = np.clip(
                df.loc[df.index[i], "target"], q_low, q_high
            )

    df["target"] = df["target_clipped"]
    df = df.drop(columns=["target_clipped"])

    # Binary signal for trading
    df["signal"] = (df["target"] > 0).astype(int)

    return df


# =============================================================================
# TEMPERATURE DATA LOADER
# =============================================================================

def load_temperature_file(csv_path, new_col_name):
    """Load a temperature CSV file."""
    tmp = pd.read_csv(csv_path, parse_dates=["Applicable For"], dayfirst=True)
    tmp.rename(columns={"Applicable For": "date", "Value": new_col_name}, inplace=True)
    tmp = tmp[["date", new_col_name]]
    return tmp


def add_temperature_data(df,
                         fc_d_minus1_path,
                         fc_d_path,
                         sn_d_minus1_path,
                         sn_d_path,
                         sn_d_plus1_path):
    """
    Merge temperature data into main DataFrame.

    FIXED: Removed temp_ac_d_plus1 (TemperatureActualD+1) as this is FUTURE data
    that wouldn't be available at prediction time.
    Only using forecasts and seasonal normals (which are known in advance).
    """
    df_fc_minus1 = load_temperature_file(fc_d_minus1_path, "temp_fc_d_minus1")
    df_fc = load_temperature_file(fc_d_path, "temp_fc_d")
    df_sn_minus1 = load_temperature_file(sn_d_minus1_path, "temp_sn_d_minus1")
    df_sn = load_temperature_file(sn_d_path, "temp_sn_d")
    df_sn_plus1 = load_temperature_file(sn_d_plus1_path, "temp_sn_d_plus1")

    df = pd.merge(df, df_fc_minus1, on="date", how="left")
    df = pd.merge(df, df_fc, on="date", how="left")
    df = pd.merge(df, df_sn_minus1, on="date", how="left")
    df = pd.merge(df, df_sn, on="date", how="left")
    df = pd.merge(df, df_sn_plus1, on="date", how="left")

    return df


# =============================================================================
# LINEPACK DATA LOADER
# =============================================================================

def load_linepack_file(csv_path, date_col="Applicable For", value_col="Value", new_name="linepack"):
    """Generic loader for linepack CSV file."""
    lp = pd.read_csv(csv_path, parse_dates=[date_col], dayfirst=True)
    lp.rename(columns={date_col: "date", value_col: new_name}, inplace=True)
    lp = lp[["date", new_name]]
    return lp


def add_linepack_data(df,
                      closing_lp_path,
                      opening_lp_path,
                      predicted_closing_lp_path):
    """
    Merge linepack data into main DataFrame.

    FIXED: Removed linepack_hourly_agg_d_plus1 as this is FUTURE data.
    Only using data available at prediction time.
    """
    closing_lp = load_linepack_file(
        closing_lp_path, date_col="Applicable For",
        value_col="Value", new_name="closing_linepack_actual"
    )
    # Shift closing linepack by 1 day - we only know yesterday's closing at prediction time
    closing_lp["closing_linepack_prev"] = closing_lp["closing_linepack_actual"].shift(1)

    df = pd.merge(df, closing_lp[["date", "closing_linepack_prev"]], on="date", how="left")

    opening_lp = load_linepack_file(
        opening_lp_path, date_col="Applicable For",
        value_col="Value", new_name="opening_linepack_actual"
    )
    df = pd.merge(df, opening_lp, on="date", how="left")

    pred_closing_lp = load_linepack_file(
        predicted_closing_lp_path, date_col="Applicable For",
        value_col="Value", new_name="predicted_closing_linepack"
    )
    df = pd.merge(df, pred_closing_lp, on="date", how="left")

    return df


# =============================================================================
# WEATHER DATA LOADER
# =============================================================================

def add_additional_weather_data(df,
                                forecast_ldz_nw_path, forecast_ldz_sc_path, forecast_ldz_se_path,
                                correction_factor_nw_path, correction_factor_sc_path, correction_factor_se_path):
    """Merge additional weather forecast data."""
    forecast_ldz_nw = pd.read_csv(forecast_ldz_nw_path, parse_dates=['Applicable For'], dayfirst=True)
    forecast_ldz_nw.rename(columns={
        'Applicable For': 'date',
        'Value': 'CompositeWeatherVariableForecastLDZ(NW)'
    }, inplace=True)

    forecast_ldz_sc = pd.read_csv(forecast_ldz_sc_path, parse_dates=['Applicable For'], dayfirst=True)
    forecast_ldz_sc.rename(columns={
        'Applicable For': 'date',
        'Value': 'CompositeWeatherVariableForecastLDZ(SC)'
    }, inplace=True)

    forecast_ldz_se = pd.read_csv(forecast_ldz_se_path, parse_dates=['Applicable For'], dayfirst=True)
    forecast_ldz_se.rename(columns={
        'Applicable For': 'date',
        'Value': 'CompositeWeatherVariableForecastLDZ(SE)'
    }, inplace=True)

    correction_factor_nw = pd.read_csv(correction_factor_nw_path, parse_dates=['Applicable For'], dayfirst=True)
    correction_factor_nw.rename(columns={
        'Applicable For': 'date',
        'Value': 'WeatherCorrectionFactorForecast(NW)'
    }, inplace=True)

    correction_factor_sc = pd.read_csv(correction_factor_sc_path, parse_dates=['Applicable For'], dayfirst=True)
    correction_factor_sc.rename(columns={
        'Applicable For': 'date',
        'Value': 'WeatherCorrectionFactorForecast(SC)'
    }, inplace=True)

    correction_factor_se = pd.read_csv(correction_factor_se_path, parse_dates=['Applicable For'], dayfirst=True)
    correction_factor_se.rename(columns={
        'Applicable For': 'date',
        'Value': 'WeatherCorrectionFactorForecast(SE)'
    }, inplace=True)

    df = df.merge(forecast_ldz_nw[['date', 'CompositeWeatherVariableForecastLDZ(NW)']], on='date', how='left')
    df = df.merge(forecast_ldz_sc[['date', 'CompositeWeatherVariableForecastLDZ(SC)']], on='date', how='left')
    df = df.merge(forecast_ldz_se[['date', 'CompositeWeatherVariableForecastLDZ(SE)']], on='date', how='left')
    df = df.merge(correction_factor_nw[['date', 'WeatherCorrectionFactorForecast(NW)']], on='date', how='left')
    df = df.merge(correction_factor_sc[['date', 'WeatherCorrectionFactorForecast(SC)']], on='date', how='left')
    df = df.merge(correction_factor_se[['date', 'WeatherCorrectionFactorForecast(SE)']], on='date', how='left')

    return df


# =============================================================================
# DEMAND DATA LOADER
# =============================================================================

def load_demand_file(csv_path, new_col_name):
    """Load a demand CSV file."""
    df = pd.read_csv(csv_path, parse_dates=["Applicable For"], dayfirst=True)
    df.rename(columns={"Applicable For": "date", "Value": new_col_name}, inplace=True)
    df = df[["date", new_col_name]]
    return df


def add_demand_data(df,
                    demand_cold_path,
                    demand_warm_path,
                    demand_forecast_confidence_interval_path,
                    demand_forecast_nts_path,
                    demand_ntssn_path):
    """
    Merge demand data into main DataFrame.

    FIXED: Removed demand_actual_ntsd_plus1 as this is FUTURE data.
    Only using forecasts which are available at prediction time.
    """
    df_cold = load_demand_file(demand_cold_path, "demand_cold")
    df_warm = load_demand_file(demand_warm_path, "demand_warm")
    df_conf_int = load_demand_file(demand_forecast_confidence_interval_path, "demand_forecast_confidence_interval")
    df_forecast_nts = load_demand_file(demand_forecast_nts_path, "demand_forecast_nts")
    df_ntssn = load_demand_file(demand_ntssn_path, "demand_ntssn")

    df = pd.merge(df, df_cold, on="date", how="left")
    df = pd.merge(df, df_warm, on="date", how="left")
    df = pd.merge(df, df_conf_int, on="date", how="left")
    df = pd.merge(df, df_forecast_nts, on="date", how="left")
    df = pd.merge(df, df_ntssn, on="date", how="left")

    return df


def add_demand_features(df):
    """
    Create derived features from demand data.

    FIXED: Removed demand_forecast_error (used actual D+1 data).
    Using only features available at prediction time.
    """
    # Difference between warm and cold demand
    df["demand_diff"] = df["demand_warm"] - df["demand_cold"]

    # Average of warm and cold demand
    df["demand_avg"] = df[["demand_warm", "demand_cold"]].mean(axis=1)

    # Spread between forecast NTS and NTSSN (both available at prediction time)
    df["demand_nts_spread"] = df["demand_forecast_nts"] - df["demand_ntssn"]

    # Demand forecast vs seasonal normal ratio
    df["demand_forecast_ratio"] = df["demand_forecast_nts"] / df["demand_ntssn"].replace(0, np.nan)

    # Lagged demand features (using historical forecast data)
    df["demand_forecast_lag1"] = df["demand_forecast_nts"].shift(1)
    df["demand_forecast_lag7"] = df["demand_forecast_nts"].shift(7)

    # Demand momentum
    df["demand_momentum"] = df["demand_forecast_nts"] - df["demand_forecast_nts"].shift(1)

    return df


# =============================================================================
# LDC FEATURE ENGINEERING
# =============================================================================

def add_ldc_features(df, t_ref=65):
    """
    Add LDC features: lagged demand, day-of-week, Fourier terms, holiday indicator,
    temperature-derived features, and linepack features.

    FIXED: Removed temp_dev_fc_plus1 (used actual D+1 temperature).
    All features now use only data available at prediction time.
    """
    # HDD/CDD from temperature forecast (available at prediction time)
    df["HDD"] = np.clip(t_ref - df["temp_fc_d"], 0, None)
    df["CDD"] = np.clip(df["temp_fc_d"] - t_ref, 0, None)

    # Lagged price features (using historical close prices)
    df["price_lag1"] = df["close"].shift(1)
    df["price_lag2"] = df["close"].shift(2)
    df["price_lag7"] = df["close"].shift(7)

    # Price momentum
    df["price_momentum_1d"] = df["close"].pct_change(1).shift(1)
    df["price_momentum_5d"] = df["close"].pct_change(5).shift(1)
    df["price_momentum_20d"] = df["close"].pct_change(20).shift(1)

    # Price volatility (lagged)
    df["price_volatility_5d"] = df["close"].pct_change().shift(1).rolling(5).std()
    df["price_volatility_20d"] = df["close"].pct_change().shift(1).rolling(20).std()

    # Day of week features
    df["dow"] = df["date"].dt.weekday
    dow_dummies = pd.get_dummies(df["dow"], prefix="dow")
    df = pd.concat([df, dow_dummies], axis=1)
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)
    df["friday_startup"] = (df["dow"] == 4).astype(float) * 0.5

    # Fourier terms for seasonality
    df["sin7"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["cos7"] = np.cos(2 * np.pi * df["dow"] / 7)

    # Day of year seasonality
    df["day_of_year"] = df["date"].dt.dayofyear
    df["sin365"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["cos365"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

    # Holiday indicator
    cal = hol.USFederalHolidayCalendar()
    holidays = cal.holidays(start=df["date"].min(), end=df["date"].max())
    df["is_holiday"] = df["date"].isin(holidays).astype(int)

    # Temperature deviation features (forecast vs seasonal normal - both available)
    df["temp_dev_fc_minus1"] = df["temp_fc_d_minus1"] - df["temp_sn_d_minus1"]
    df["temp_dev_fc"] = df["temp_fc_d"] - df["temp_sn_d"]

    # Temperature forecast vs seasonal normal for tomorrow (forecast, not actual)
    df["temp_dev_sn_plus1"] = df["temp_sn_d_plus1"] - df["temp_sn_d"]  # Expected change

    # Linepack features (using lagged actual and predictions)
    df["lp_opening_vs_closing_prev"] = df["opening_linepack_actual"] - df["closing_linepack_prev"]
    df["lp_pred_vs_opening"] = df["predicted_closing_linepack"] - df["opening_linepack_actual"]

    return df


# =============================================================================
# FEATURE MATRIX BUILDER
# =============================================================================

def build_feature_matrix(df):
    """
    Build feature matrix X and target y.

    FIXED: Removed all features that use future data:
    - temp_ac_d_plus1
    - temp_dev_fc_plus1
    - linepack_hourly_agg_d_plus1
    - demand_actual_ntsd_plus1
    - demand_forecast_error
    """
    df = df.dropna()

    feature_cols = [
        # Temperature features (all forecasts or seasonal normals)
        "HDD", "CDD",
        "temp_fc_d_minus1", "temp_fc_d",
        "temp_sn_d_minus1", "temp_sn_d", "temp_sn_d_plus1",
        "temp_dev_fc_minus1", "temp_dev_fc", "temp_dev_sn_plus1",

        # Price features (all lagged)
        "price_lag1", "price_lag2", "price_lag7",
        "price_momentum_1d", "price_momentum_5d", "price_momentum_20d",
        "price_volatility_5d", "price_volatility_20d",

        # Linepack features (lagged actual + predictions)
        "closing_linepack_prev", "opening_linepack_actual",
        "predicted_closing_linepack",
        "lp_opening_vs_closing_prev", "lp_pred_vs_opening",

        # Weather composite forecasts
        "CompositeWeatherVariableForecastLDZ(NW)",
        "CompositeWeatherVariableForecastLDZ(SC)",
        "CompositeWeatherVariableForecastLDZ(SE)",
        "WeatherCorrectionFactorForecast(NW)",
        "WeatherCorrectionFactorForecast(SC)",
        "WeatherCorrectionFactorForecast(SE)",

        # Demand features (forecasts only)
        "demand_cold", "demand_warm",
        "demand_forecast_confidence_interval", "demand_forecast_nts", "demand_ntssn",
        "demand_diff", "demand_avg", "demand_nts_spread", "demand_forecast_ratio",
        "demand_forecast_lag1", "demand_forecast_lag7", "demand_momentum",

        # Calendar features
        "is_weekend", "friday_startup", "is_holiday",
        "sin7", "cos7", "sin365", "cos365",
    ]

    # Add day-of-week dummies
    dow_dummies = [col for col in df.columns if col.startswith("dow_")]
    feature_cols.extend(dow_dummies)

    # Only keep features that exist
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df["signal"]

    return X, y, df

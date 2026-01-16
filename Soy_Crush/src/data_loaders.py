import pandas as pd
from pathlib import Path
from processing.futures_processing import process_data

def load_futures_data(filepath='data/GSM Futures_Mixed.csv', cutoff_date='2020-03-18'):
    """
    Load and filter futures data.
    
    Args:
        filepath (str): Path to the futures data file.
        cutoff_date (str): Date to filter data (keep data after this date).
        
    Returns:
        tuple: Three DataFrames (futures_df, options_df, spreads_df)
    """
    df = pd.read_csv(filepath)
    cleaned_df = process_data(df)
    
    # Filter for dates after the cutoff date
    cutoff = pd.Timestamp(cutoff_date).tz_localize('UTC')
    filtered_df = cleaned_df[cleaned_df['ts_event'] > cutoff]
    
    # Separate futures, options, and spreads data
    futures_df = filtered_df[filtered_df['is_futures']]
    options_df = filtered_df[filtered_df['is_option']]
    spreads_df = filtered_df[filtered_df['is_spread']]
    
    return futures_df, options_df, spreads_df


def load_storage_data():
    """Load all storage-related data files."""
    base_path = Path("data/Storage")
    
    storage_files = {
        "daily_available_injectability": "StorageDailyAvailableInjectabilityD+1_24-12-2018_18-03-2025.csv",
        "daily_aggregated_available_capacity": "StorageDailyAggregatedAvailableCapacityD+1_24-12-2018_18-03-2025.csv",
        "daily_aggregated_inflows": "StorageDailyAggregatedInflowsD+1_24-12-2018_18-03-2025.csv",
        "daily_aggregated_outflows": "StorageDailyAggregatedOutflowsD+1_24-12-2018_18-03-2025.csv",
        "daily_aggregated_stock_level": "StorageDailyAggregatedStocklevelD+1_23-12-2018_18-03-2025.csv",
        "daily_available_deliberability": "StorageDailyAvailableDeliverabilityD+1_24-12-2018_18-03-2025.csv",
        "injection_actual": "StorageInjectionActual_23-12-2018_18-03-2025.csv",
        "withdrawal_actual": "StorageWithdrawalActual_23-12-2018_18-03-2025.csv"
    }
    
    storage_data = {}
    for key, filename in storage_files.items():
        storage_data[key] = pd.read_csv(base_path / filename)
        
    return storage_data


def load_weather_data():
    """Load all weather-related data files."""
    weather_data = {}
    
    # Actual weather data
    base_actual = Path("data/Weather/Actual")
    weather_data["cwv_actual_nw"] = pd.read_csv(base_actual / "CompositeWeatherVariableActualLDZ(NW)D+1_24-12-2018_18-03-2025.csv")
    weather_data["cwv_actual_sc"] = pd.read_csv(base_actual / "CompositeWeatherVariableActualLDZ(SC)D+1_24-12-2018_18-03-2025.csv")
    weather_data["cwv_actual_se"] = pd.read_csv(base_actual / "CompositeWeatherVariableActualLDZ(SE)D+1_24-12-2018_18-03-2025.csv")
    
    # Correction factor data
    base_correction = Path("data/Weather/Correction Factor")
    weather_data["wcf_forecast_nw"] = pd.read_csv(base_correction / 'WeatherCorrectionFactorForecast(NW)_24-12-2018_18-03-2025.csv')
    weather_data["wcf_forecast_sc"] = pd.read_csv(base_correction / 'WeatherCorrectionFactorForecast(SC)_24-12-2018_18-03-2025.csv')
    weather_data["wcf_forecast_se"] = pd.read_csv(base_correction / 'WeatherCorrectionFactorForecast(SE)_24-12-2018_18-03-2025.csv')
    
    # Forecast data
    base_forecast = Path("data/Weather/Forecast")
    weather_data["cwv_forecast_nw"] = pd.read_csv(base_forecast / "CompositeWeatherVariableForecastLDZ(NW)D_24-12-2018_18-03-2025.csv")
    weather_data["cwv_forecast_sc"] = pd.read_csv(base_forecast / "CompositeWeatherVariableForecastLDZ(SC)D_24-12-2018_18-03-2025.csv")
    weather_data["cwv_forecast_se"] = pd.read_csv(base_forecast / "CompositeWeatherVariableForecastLDZ(SE)D_24-12-2018_18-03-2025.csv")
    
    return weather_data


def load_linepack_data():
    """Load all linepack-related data files."""
    base_path = Path("data/Linepack")
    
    linepack_data = {
        "closing_actual": pd.read_csv(base_path / "ClosingLinepackactual_24-12-2018_18-03-2025.csv"),
        "opening_actual": pd.read_csv(base_path / "Openinglinepackactual_24-12-2018_18-03-2025.csv"),
        "hourly_actual_aggregate": pd.read_csv(base_path / 'LinepackHourlyActualAggregateD+1_24-12-2018_18-03-2025.csv'),
        "predicted_closing_pclp1": pd.read_csv(base_path / 'PredictedClosingLinepack(PCLP1)_24-12-2018_18-03-2025.csv')
    }
    
    return linepack_data


def load_demand_data():
    """Load all demand-related data files."""
    base_path = Path("data/Demand")
    
    demand_data = {
        "cold_exclude_ics": pd.read_csv(base_path / "Demand-Cold(excludinginterconnectorandstorage)_24-12-2018_18-03-2025.csv"),
        "warm_exclude_ics": pd.read_csv(base_path / "Demand-Warm(excludinginterconnectorandstorage)_24-12-2018_18-03-2025.csv"),
        "actual_ntsd_plus_one": pd.read_csv(base_path / 'DemandActualNTSD+1(Energy)_24-12-2018_18-03-2025.csv'),
        "forecast_confidence_interval": pd.read_csv(base_path / "DemandForecastConfidenceIntervalD-2_24-12-2018_18-03-2025.csv"),
        "forecast_nts": pd.read_csv(base_path / "DemandForecastNTS_24-12-2018_18-03-2025.csv"),
        "ntssnd": pd.read_csv(base_path / "DemandNTSSND_24-12-2018_18-03-2025.csv")
    }
    
    return demand_data

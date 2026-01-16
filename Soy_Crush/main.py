import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm

# Import our custom modules
from src.data_loaders import (
    load_futures_data,
    load_storage_data,
    load_weather_data,
    load_linepack_data,
    load_demand_data
)
from src.feature_engineering import create_base_features, create_lagged_features
from src.models import train_ols_model, evaluate_model
from src.utils import normalize_storage_data, normalize_feature

def compute_alternative_base_features(storage_data=None, weather_data=None, linepack_data=None, demand_data=None):
    """
    Compute base features from alternative data sources.
    
    Returns:
        dict: A dictionary mapping feature names to pandas Series.
    """
    if storage_data:
        # Storage features (assuming each DataFrame has a 'Value' column)
        daily_stock_level = storage_data['daily_aggregated_stock_level']
        available_capacity = storage_data['daily_aggregated_available_capacity']
        available_injectability = storage_data['daily_available_injectability']
        available_deliverability = storage_data['daily_available_deliberability']
        inflows = storage_data['daily_aggregated_inflows']
        outflows = storage_data['daily_aggregated_outflows']
        injection_actual = storage_data['injection_actual']
        withdrawal_actual = storage_data['withdrawal_actual']

        Storage_Utilization = daily_stock_level['Value'] / available_capacity['Value']
        Storage_Flexibility = (available_injectability['Value'] + available_deliverability['Value']) / available_capacity['Value']
        Net_Storage_Flow = inflows['Value'] - outflows['Value']
        Storage_Flow_Deviation = (injection_actual['Value'] - inflows['Value']) - (withdrawal_actual['Value'] - outflows['Value'])

    if weather_data:
        # Weather features (using forecast and actual weather data)
        cwv_actual_nw = weather_data['cwv_actual_nw']
        cwv_actual_sc = weather_data['cwv_actual_sc']
        cwv_actual_se = weather_data['cwv_actual_se']
        cwv_forecast_nw = weather_data['cwv_forecast_nw']
        cwv_forecast_sc = weather_data['cwv_forecast_sc']
        cwv_forecast_se = weather_data['cwv_forecast_se']
        wcf_forecast_nw = weather_data['wcf_forecast_nw']
        wcf_forecast_sc = weather_data['wcf_forecast_sc']
        wcf_forecast_se = weather_data['wcf_forecast_se']

        Weighted_Weather_Severity = (0.5 * cwv_forecast_se['Value'] +
                                    0.3 * cwv_forecast_nw['Value'] +
                                    0.2 * cwv_forecast_sc['Value'])

        Weather_Forecast_Error = (0.5 * (cwv_actual_se['Value'] - cwv_forecast_se['Value']) +
                                0.3 * (cwv_actual_nw['Value'] - cwv_forecast_nw['Value']) +
                                0.2 * (cwv_actual_sc['Value'] - cwv_forecast_sc['Value']))

        Weather_Correctional_Aggregate = (0.5 * wcf_forecast_se['Value'] +
                                        0.3 * wcf_forecast_nw['Value'] +
                                        0.2 * wcf_forecast_sc['Value'])

    if linepack_data:
        # Linepack features
        closing_linepack = linepack_data['closing_actual']
        opening_linepack = linepack_data['opening_actual']
        predicted_closing_linepack = linepack_data['predicted_closing_pclp1']

        Linepack_Imbalance = closing_linepack['Value'] - opening_linepack['Value']
        Linepack_Forecast_error = closing_linepack['Value'] - predicted_closing_linepack['Value']

    if demand_data:
        # Demand features
        actual_ntsd = demand_data['actual_ntsd_plus_one']
        forecast_nts = demand_data['forecast_nts']
        cold_exclude_ics = demand_data['cold_exclude_ics']
        warm_exclude_ics = demand_data['warm_exclude_ics']
        ntssnd = demand_data['ntssnd']

        Demand_Forecast_error = actual_ntsd['Value'] - forecast_nts['Value']
        Temperature_Sensitivity_Ratio = cold_exclude_ics['Value'] / warm_exclude_ics['Value']
        SND_Demand_Ratio = ntssnd['Value'] / forecast_nts['Value']
        System_Margin = (available_deliverability['Value'] - (forecast_nts['Value'] - ntssnd['Value'])) / forecast_nts['Value']

    Composite_Tightness_Index = (Storage_Utilization + Demand_Forecast_error - Linepack_Imbalance) / 3

    features = {
        'Storage_Utilization': Storage_Utilization,
        'Storage_Flexibility': Storage_Flexibility,
        'Net_Storage_Flow': Net_Storage_Flow,
        'Storage_Flow_Deviation': Storage_Flow_Deviation,
        'Weighted_Weather_Severity': Weighted_Weather_Severity,
        'Weather_Forecast_Error': Weather_Forecast_Error,
        'Weather_Correctional_Aggregate': Weather_Correctional_Aggregate,
        'Linepack_Imbalance': Linepack_Imbalance,
        'Linepack_Forecast_error': Linepack_Forecast_error,
        'Demand_Forecast_error': Demand_Forecast_error,
        'Temperature_Sensitivity_Ratio': Temperature_Sensitivity_Ratio,
        'SND_Demand_Ratio': SND_Demand_Ratio,
        'System_Margin': System_Margin,
        'Composite_Tightness_Index': Composite_Tightness_Index
    }
    return features

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm  # if needed elsewhere
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def rank_features_by_colinearity(X):
    """
    Rank features by colinearity using the maximum absolute correlation with any other feature.

    Args:
        X (pd.DataFrame): DataFrame of features.

    Returns:
        pd.Series: A series where the index is the feature name and the value is the maximum absolute
                   correlation with any other feature, sorted in descending order.
    """
    # Compute the absolute correlation matrix
    corr_matrix = X.corr().abs()
    
    # Replace self-correlation with 0 (so each feature does not get a perfect score for itself)
    np.fill_diagonal(corr_matrix.values, 0)
    
    # For each feature, find the maximum absolute correlation with any other feature
    max_corr = corr_matrix.max()
    
    # Sort the features based on the max correlation (higher means more colinearity)
    ranked_features = max_corr.sort_values(ascending=False)
    
    return ranked_features

# ----------------------------
# Correlation-Based Feature Selection (CBFS)
# ----------------------------
def cbfs_feature_selection(X, y, corr_threshold=0.75):
    """
    Select features based on their absolute correlation with the target (impact)
    and low inter-feature correlation (statistical independence).

    Args:
        X (pd.DataFrame): DataFrame of candidate feature columns.
        y (pd.Series or np.array): Target variable.
        corr_threshold (float): Maximum allowed absolute correlation between selected features.
    
    Returns:
        list: List of selected feature names.
    """
    # Compute absolute correlation of each feature with the target
    target_corr = X.apply(lambda col: abs(np.corrcoef(col, y)[0, 1]))
    
    # Sort features by their correlation with the target (most impactful first)
    features_sorted = target_corr.sort_values(ascending=False).index.tolist()
    
    selected_features = []
    for feature in features_sorted:
        # Check if the feature is sufficiently independent from already selected features
        independent = True
        for sel_feature in selected_features:
            pairwise_corr = abs(np.corrcoef(X[feature], X[sel_feature])[0, 1])
            if pairwise_corr > corr_threshold:
                independent = False
                break
        if independent:
            selected_features.append(feature)
    
    return selected_features

# ----------------------------
# Random Forest Training & Evaluation
# ----------------------------
def run_random_forest(X_train, y_train, X_test, y_test, n_estimators=100, random_state=42):
    """
    Train and evaluate a Random Forest regression model.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target.
        n_estimators (int, optional): Number of trees in the forest. Defaults to 100.
        random_state (int, optional): Random seed for reproducibility. Defaults to 42.
    
    Returns:
        tuple: A tuple containing the trained Random Forest model, a dictionary of evaluation metrics,
               and the model predictions on the test set.
    """
    rf_model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    rf_model.fit(X_train, y_train)
    
    # Generate predictions
    predictions = rf_model.predict(X_test)
    
    # Calculate evaluation metrics
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    
    print("Random Forest Regression Model Evaluation Metrics:")
    print(f"  Mean Squared Error (MSE): {mse:.4f}")
    print(f"  R-squared (R^2): {r2:.4f}")
    print(f"  Mean Absolute Error (MAE): {mae:.4f}\n")
    
    metrics = {'MSE': mse, 'R2': r2, 'MAE': mae}
    return rf_model, metrics, predictions

# ----------------------------
# Main System Pipeline
# ----------------------------
def main():
    # ----------------------------
    # Data Loading & Pre-processing
    # ----------------------------
    print("Loading Futures Data...")
    futures_df, options_df, spreads_df = load_futures_data()
    
    # Sort and compute returns on futures data
    futures_df = futures_df.sort_values('ts_event').reset_index(drop=True)
    futures_df['returns'] = futures_df['close'].pct_change() * 100
    futures_df.dropna(inplace=True)
    print(f"Futures data loaded: {len(futures_df)} records after cleaning.\n")
    
    print("Loading Alternative Data Sources...")
    storage_data = load_storage_data()
    weather_data = load_weather_data()
    linepack_data = load_linepack_data()
    demand_data = load_demand_data()
    print("Alternative data loaded.\n")
    
    # ----------------------------
    # Feature Engineering
    # ----------------------------
    print("Computing Base Features from Alternative Data...")
    base_features_dict = compute_alternative_base_features(storage_data, weather_data, linepack_data, demand_data)
    base_features_df = create_base_features(base_features_dict)
    print("Base features created.\n")
    
    print("Creating Lagged and Rolling Features...")
    all_features_df = create_lagged_features(base_features_df)
    print(f"Total engineered features: {all_features_df.shape[1]}\n")
    
    # ----------------------------
    # Aligning Features & Target Variable
    # ----------------------------
    # For demonstration, we assume that the alternative data features align in time with futures returns.
    n = min(len(futures_df), len(all_features_df))
    features_aligned = all_features_df.iloc[:n].reset_index(drop=True)
    target_aligned = futures_df['returns'].iloc[:n].reset_index(drop=True)

    # Combine and clean
    data = pd.concat([features_aligned, target_aligned.rename('returns')], axis=1)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    features_aligned = data.drop(columns='returns')
    target_aligned = data['returns']

    # ----------------------------
    # Correlation-Based Feature Selection (CBFS)
    # ----------------------------
    print("Performing Correlation-Based Feature Selection (CBFS)...")
    selected_features = cbfs_feature_selection(features_aligned, target_aligned, corr_threshold=0.8)
    print("Selected Features from CBFS:", selected_features, "\n")

    # Use only the selected features for modeling
    features_aligned = features_aligned[selected_features]

    # Rank features by colinearity
    ranked = rank_features_by_colinearity(features_aligned)
    print("Full Feature Colinearity Ranking (higher value indicates more colinearity):")
    print(ranked, "\n")

    # Filter for top 10 least colinear features by sorting in ascending order
    top10_features = ranked.sort_values(ascending=True).head(10).index.tolist()
    print("Top 10 Least Colinear Features:")
    print(top10_features, "\n")

    # Use only the top 10 features for further modeling
    features_aligned = features_aligned[top10_features]

    # Proceed with the train/test split
    split_index = int(0.8 * len(data))
    X_train = features_aligned.iloc[:split_index]
    X_test = features_aligned.iloc[split_index:]
    y_train = target_aligned.iloc[:split_index]
    y_test = target_aligned.iloc[split_index:]

    # ----------------------------
    # Train and Evaluate Random Forest Model
    # ----------------------------
    print("Training Random Forest Regression Model...")
    rf_model, rf_metrics, rf_predictions = run_random_forest(X_train, y_train, X_test, y_test)


    # Plot predicted vs. actual returns for Random Forest
    plt.figure(figsize=(10, 6))
    plt.plot(y_test.values, label='Actual Returns', marker='o')
    plt.plot(rf_predictions, label='Predicted Returns', marker='x')
    plt.xlabel('Test Sample Index')
    plt.ylabel('Returns (%)')
    plt.title('Actual vs. Predicted Futures Returns (Random Forest)')
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

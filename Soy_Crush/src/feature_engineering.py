import pandas as pd

def create_base_features(features_dict):
    """
    Given a dictionary where keys are feature names and values are pd.Series,
    return a DataFrame with each column representing a base feature.
    """
    return pd.DataFrame(features_dict)


def create_lagged_features(base_features_df, lag_periods=[1, 3, 7, 14], rolling_windows=[7, 14, 30],
                           key_features=None):
    """
    Create lagged, rolling, difference, and interaction features based on a DataFrame
    of base features.

    Args:
        base_features_df (pd.DataFrame): DataFrame with each column as a base feature.
        lag_periods (list): List of integer lag periods to create.
        rolling_windows (list): List of window sizes for rolling mean and std.
        key_features (list): List of feature names for which to compute diff features.
            Default key features are provided if None.

    Returns:
        pd.DataFrame: DataFrame containing original and engineered features.
    """
    if key_features is None:
        key_features = [
            'Storage_Utilization', 
            'Weighted_Weather_Severity', 
            'Weather_Forecast_Error', 
            'Linepack_Imbalance', 
            'Demand_Forecast_error', 
            'Composite_Tightness_Index'
        ]

    lagged_features = []
    feature_names = []

    # Include original features and create lag features.
    for feature in base_features_df.columns:
        lagged_features.append(base_features_df[feature])
        feature_names.append(feature)  # Original feature name

        for lag in lag_periods:
            lag_name = f"{feature}_lag_{lag}"
            lagged_feature = base_features_df[feature].shift(lag)
            lagged_features.append(lagged_feature)
            feature_names.append(lag_name)
            print(f"Created {lag_name}")

    # Create rolling window features (mean and std)
    for feature in base_features_df.columns:
        for window in rolling_windows:
            mean_name = f"{feature}_rolling_mean_{window}"
            rolling_mean = base_features_df[feature].rolling(window=window, min_periods=1).mean()
            lagged_features.append(rolling_mean)
            feature_names.append(mean_name)
            print(f"Created {mean_name}")

            std_name = f"{feature}_rolling_std_{window}"
            rolling_std = base_features_df[feature].rolling(window=window, min_periods=1).std()
            lagged_features.append(rolling_std)
            feature_names.append(std_name)
            print(f"Created {std_name}")

    # Create difference features for key features
    for feature in key_features:
        if feature in base_features_df.columns:
            daily_change_name = f"{feature}_daily_change"
            daily_change = base_features_df[feature].diff(1)
            lagged_features.append(daily_change)
            feature_names.append(daily_change_name)
            print(f"Created {daily_change_name}")

            weekly_change_name = f"{feature}_weekly_change"
            weekly_change = base_features_df[feature].diff(7)
            lagged_features.append(weekly_change)
            feature_names.append(weekly_change_name)
            print(f"Created {weekly_change_name}")

    # Create interaction features
    if 'Weighted_Weather_Severity' in base_features_df.columns and 'Demand_Forecast_error' in base_features_df.columns:
        interaction_name = "Weather_Demand_Interaction"
        interaction_feature = base_features_df['Weighted_Weather_Severity'] * base_features_df['Demand_Forecast_error']
        lagged_features.append(interaction_feature)
        feature_names.append(interaction_name)
        print(f"Created {interaction_name}")

    if 'Storage_Utilization' in base_features_df.columns and 'Linepack_Imbalance' in base_features_df.columns:
        interaction_name = "Storage_Linepack_Interaction"
        interaction_feature = base_features_df['Storage_Utilization'] * base_features_df['Linepack_Imbalance']
        lagged_features.append(interaction_feature)
        feature_names.append(interaction_name)
        print(f"Created {interaction_name}")

    all_features_df = pd.concat(lagged_features, axis=1)
    all_features_df.columns = feature_names

    return all_features_df

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import rankdata, norm, boxcox
from sklearn.preprocessing import PowerTransformer

def normalize_storage_data(df, reverse_chronology=False):
    """
    Normalize storage-related data by standardizing date formats,
    removing duplicates, and sorting records.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        reverse_chronology (bool): Whether to sort in reverse chronological order.
        
    Returns:
        pd.DataFrame: Normalized DataFrame.
    """
    df = df.copy()
    print(f"Normalizing data with {len(df)} records")
    
    print("Standardizing date formats...")
    
    def standardize_date(date_str):
        if pd.isna(date_str):
            return np.nan
        try:
            dt = pd.to_datetime(date_str, dayfirst=True)
            # If time information exists
            if len(str(date_str).split()) > 1:
                return dt.strftime('%d/%m/%Y %H:%M:%S')
            else:
                return dt.strftime('%d/%m/%Y')
        except:
            return date_str
    
    date_columns = [col for col in df.columns if any(term in col.lower() for term in 
                   ['date', 'time', 'applicable', 'generated'])]
    
    for col in date_columns:
        df[col] = df[col].apply(standardize_date)
    
    if 'Applicable At' in df.columns:
        df['Applicable At'] = pd.to_datetime(df['Applicable At'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    if 'Applicable For' in df.columns:
        df['Applicable For'] = pd.to_datetime(df['Applicable For'], format='%d/%m/%Y', errors='coerce')
    if 'Generated Time' in df.columns:
        df['Generated Time'] = pd.to_datetime(df['Generated Time'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    
    if 'Value' in df.columns:
        nan_count = df['Value'].isna().sum()
        print(f"Found {nan_count} NaN values in 'Value' column (no interpolation applied)")
    
    print("Checking for duplicates...")
    
    duplicate_check_columns = []
    if 'Applicable At' in df.columns:
        duplicate_check_columns.append('Applicable At')
    if 'Applicable For' in df.columns:
        duplicate_check_columns.append('Applicable For')
    if 'Data Item' in df.columns:
        duplicate_check_columns.append('Data Item')
    
    if duplicate_check_columns:
        duplicates = df.duplicated(subset=duplicate_check_columns, keep=False)
        duplicate_count = duplicates.sum()
        if duplicate_count > 0:
            print(f"Found {duplicate_count} duplicate records based on {', '.join(duplicate_check_columns)}")
            if 'Generated Time' in df.columns:
                print("Keeping most recently generated record for each duplicate set...")
                df = df.sort_values('Generated Time', ascending=False)
                df = df.drop_duplicates(subset=duplicate_check_columns, keep='first')
            else:
                print("Removing duplicate records (keeping first occurrence)...")
                df = df.drop_duplicates(subset=duplicate_check_columns, keep='first')
            print(f"After deduplication: {len(df)} records remain")
        else:
            print("No duplicates found")
    else:
        print("Skipping duplicate check: insufficient columns for reliable duplicate detection")
    
    sort_col = None
    if 'Applicable For' in df.columns:
        sort_col = 'Applicable For'
    elif 'Applicable At' in df.columns:
        sort_col = 'Applicable At'
    
    if sort_col:
        if reverse_chronology:
            print(f"Reversing chronological order based on {sort_col}...")
            df = df.sort_values(sort_col, ascending=False).reset_index(drop=True)
        else:
            print(f"Sorting in chronological order based on {sort_col}...")
            df = df.sort_values(sort_col).reset_index(drop=True)
    
    if 'Applicable At' in df.columns:
        df['Applicable At'] = df['Applicable At'].dt.strftime('%d/%m/%Y %H:%M:%S')
    if 'Applicable For' in df.columns:
        df['Applicable For'] = df['Applicable For'].dt.strftime('%d/%m/%Y')
    if 'Generated Time' in df.columns:
        df['Generated Time'] = df['Generated Time'].dt.strftime('%d/%m/%Y %H:%M:%S')
    
    print("Data normalization complete (no interpolation applied)")
    return df


def normalize_feature(data, plot=True, return_all=False):
    """
    Apply various normalization transformations to a numeric feature,
    compare the transformations via a normality test, and recommend the best one.
    
    Args:
        data (pd.Series, pd.DataFrame, or np.ndarray): Input feature data.
        plot (bool): Whether to plot histograms of the transformations.
        return_all (bool): If True, return a dictionary of all transformations.
        
    Returns:
        pd.Series: The recommended normalized feature (or a dict if return_all is True).
    """
    # Convert input to a Series if needed.
    if isinstance(data, pd.DataFrame):
        if data.shape[1] == 1:
            feature_copy = data.iloc[:, 0].copy()
        else:
            raise ValueError("For DataFrames, only single-column DataFrames are supported")
    elif isinstance(data, pd.Series):
        feature_copy = data.copy()
    elif isinstance(data, np.ndarray):
        if data.ndim == 2:
            if data.shape[0] == 1 or data.shape[1] == 1:
                feature_copy = pd.Series(data.flatten())
            else:
                raise ValueError("For 2D arrays, only arrays with a single row or column are supported")
        else:
            feature_copy = pd.Series(data)
    else:
        try:
            feature_copy = pd.Series(data)
        except Exception as e:
            raise ValueError(f"Could not convert data to Series: {e}")
    
    feature_name = feature_copy.name if feature_copy.name is not None else "feature"
    
    print(f"Original min: {np.nanmin(feature_copy)}, max: {np.nanmax(feature_copy)}")
    print(f"Infinities: {np.sum(np.isinf(feature_copy))}")
    print(f"NaNs: {np.sum(np.isnan(feature_copy))}")
    
    # Replace infinities with NaNs
    feature_clean = np.where(np.isinf(feature_copy), np.nan, feature_copy)
    
    # Clip extreme values based on the IQR rule.
    valid_data = feature_clean[~np.isnan(feature_clean)]
    if len(valid_data) > 0:
        q1, q3 = np.percentile(valid_data, [25, 75])
        iqr = q3 - q1
        upper_bound = q3 + 3 * iqr
        lower_bound = q1 - 3 * iqr
        feature_clean = np.clip(feature_clean, lower_bound, upper_bound)
    
    print(f"After cleaning - min: {np.nanmin(feature_clean)}, max: {np.nanmax(feature_clean)}")
    
    # Log Transformation
    min_val = np.nanmin(feature_clean)
    log_constant = 1.0 if min_val >= 0 else abs(min_val) + 1.0
    log_transformed = np.log(feature_clean + log_constant)
    
    # Yeo-Johnson Transformation
    mask = ~np.isnan(feature_clean)
    valid_data = feature_clean[mask].reshape(-1, 1)
    try:
        pt = PowerTransformer(method='yeo-johnson')
        yj_transformed_valid = pt.fit_transform(valid_data).flatten()
        yj_transformed = np.full_like(feature_clean, np.nan)
        yj_transformed[mask] = yj_transformed_valid
        print(f"Yeo-Johnson lambda: {pt.lambdas_[0]:.4f}")
    except Exception as e:
        print(f"Yeo-Johnson transformation failed: {e}")
        yj_transformed = np.full_like(feature_clean, np.nan)
    
    # Box-Cox Transformation (only for positive values)
    box_transformed = np.full_like(feature_clean, np.nan)
    try:
        pos_mask = (feature_clean > 0) & (~np.isnan(feature_clean))
        if np.sum(pos_mask) > 1:
            pos_data = feature_clean[pos_mask]
            box_transformed_valid, lambda_value = boxcox(pos_data)
            box_transformed[pos_mask] = box_transformed_valid
            print(f"Box-Cox lambda: {lambda_value:.4f}")
        else:
            print("Box-Cox failed: Not enough positive values")
    except Exception as e:
        print(f"Box-Cox transformation failed: {e}")
    
    # Rank-Based Inverse Normal Transformation
    def rank_based_inverse_normal(x):
        mask = ~np.isnan(x)
        result = np.full_like(x, np.nan)
        if np.sum(mask) > 0:
            ranks = rankdata(x[mask]) - 0.5
            result[mask] = norm.ppf(ranks / np.sum(mask))
        return result
    
    rnt_transformed = rank_based_inverse_normal(feature_clean)
    
    if plot:
        plt.figure(figsize=(15, 10))
        plt.subplot(2, 3, 1)
        plt.hist(feature_clean[~np.isnan(feature_clean)], bins=30)
        plt.title('Original Distribution (Cleaned)')
        
        plt.subplot(2, 3, 2)
        plt.hist(log_transformed[~np.isnan(log_transformed)], bins=30)
        plt.title('Log Transformation')
        
        plt.subplot(2, 3, 3)
        plt.hist(yj_transformed[~np.isnan(yj_transformed)], bins=30)
        plt.title('Yeo-Johnson Transformation')
        
        plt.subplot(2, 3, 4)
        plt.hist(box_transformed[~np.isnan(box_transformed)], bins=30)
        plt.title('Box-Cox Transformation')
        
        plt.subplot(2, 3, 5)
        plt.hist(rnt_transformed[~np.isnan(rnt_transformed)], bins=30)
        plt.title('Rank-Based Inverse Normal')
        
        plt.tight_layout()
        plt.show()
    
    transformations = {
        'Original (Cleaned)': feature_clean,
        'Log': log_transformed,
        'Yeo-Johnson': yj_transformed,
        'Box-Cox': box_transformed,
        'Rank-Based': rnt_transformed
    }
    
    results = []
    for name, data_arr in transformations.items():
        clean_arr = data_arr[~np.isnan(data_arr)]
        if len(clean_arr) > 8:
            try:
                test_data = clean_arr[:5000] if len(clean_arr) > 5000 else clean_arr
                stat, p_value = stats.shapiro(test_data)
                skew_val = stats.skew(clean_arr)
                kurtosis_val = stats.kurtosis(clean_arr)
                results.append({
                    'Transformation': name,
                    'Shapiro p-value': p_value,
                    'Skewness': skew_val,
                    'Kurtosis': kurtosis_val,
                    'Mean': np.mean(clean_arr),
                    'Std': np.std(clean_arr)
                })
            except Exception as e:
                results.append({
                    'Transformation': name,
                    'Shapiro p-value': np.nan,
                    'Skewness': np.nan,
                    'Kurtosis': np.nan,
                    'Mean': np.nan,
                    'Std': np.nan
                })
        else:
            results.append({
                'Transformation': name,
                'Shapiro p-value': np.nan,
                'Skewness': np.nan,
                'Kurtosis': np.nan,
                'Mean': np.nan,
                'Std': np.nan
            })
    
    normality_df = pd.DataFrame(results)
    print("\nNormality Test Results (higher p-value = more normal):")
    print(normality_df)
    
    valid_results = normality_df.dropna(subset=['Shapiro p-value'])
    recommended_transform = None
    if len(valid_results) > 0:
        best_idx = valid_results['Shapiro p-value'].idxmax()
        best_transform = valid_results.loc[best_idx]
        recommended_name = best_transform['Transformation']
        print(f"\nRecommended transformation: {recommended_name} (p-value: {best_transform['Shapiro p-value']:.6f})")
        recommended_transform = pd.Series(
            transformations[recommended_name],
            name=f"{feature_name}_{recommended_name.replace(' ', '_').lower()}"
        )
    else:
        print("\nNo valid normality tests - using Rank-based transformation by default")
        recommended_transform = pd.Series(
            transformations['Rank-Based'],
            name=f"{feature_name}_rank_based"
        )
    
    if return_all:
        transformed_series = {}
        for name, data_arr in transformations.items():
            series_name = f"{feature_name}_{name.replace(' ', '_').lower()}"
            transformed_series[name] = pd.Series(data_arr, name=series_name)
        return transformed_series
    else:
        return recommended_transform

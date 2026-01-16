import pandas as pd
import numpy as np
from datetime import datetime

def process_data(df):
    """
    Process the futures data by cleaning, parsing contracts, handling missing values/outliers,
    and creating additional features.
    """
    df = clean_data(df)
    df = parse_contracts(df)
    df = handle_missing_and_outliers(df)
    df = create_features(df)
    
    # Sort the data by event timestamp and symbol
    df = df.sort_values(['ts_event', 'symbol'])
    return df

def clean_data(df):
    """Clean the futures data by converting date columns and numeric values."""
    df = df.copy()
    df['ts_event'] = pd.to_datetime(df['ts_event'])
    
    df['date'] = df['ts_event'].dt.date
    df['year'] = df['ts_event'].dt.year
    df['month'] = df['ts_event'].dt.month
    
    price_cols = ['open', 'high', 'low', 'close']
    for col in price_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df['volume'] = pd.to_numeric(df['volume'], errors='coerce').fillna(0).astype(int)
    return df

def parse_contracts(df):
    """Parse contract information from the 'symbol' column."""
    df['contract_type'] = df['symbol'].apply(lambda x: 'Option' if '-' in x or '.' in x else 'Futures')
    df['contract_code'] = df['symbol'].str.extract(r'GWM\s+([A-Z0-9]+)')
    
    month_codes = {'F': 1, 'G': 2, 'H': 3, 'J': 4, 'K': 5, 'M': 6, 
                   'N': 7, 'Q': 8, 'U': 9, 'V': 10, 'X': 11, 'Z': 12}
    
    def extract_month_year(code):
        if pd.isna(code) or len(code) < 2:
            return pd.NA, pd.NA
        try:
            month_code = code[1]
            month = month_codes.get(month_code, pd.NA)
            year_part = ''.join(filter(str.isdigit, code))
            year = 2000 + int(year_part[-2:]) if year_part else pd.NA
            return month, year
        except Exception:
            return pd.NA, pd.NA
    
    df['contract_month'], df['contract_year'] = zip(*df['contract_code'].apply(extract_month_year))
    
    df['is_spread'] = df['symbol'].str.contains('-')
    df['is_option'] = df['symbol'].str.contains(r'\.')
    df['is_futures'] = ~(df['is_option'] | df['is_spread'])
    return df

def handle_missing_and_outliers(df):
    """Handle missing values and identify outliers in the futures data."""
    df['daily_return'] = df.groupby(['symbol'])['close'].pct_change()
    
    df['return_zscore'] = df.groupby(['symbol'])['daily_return'].transform(
        lambda x: (x - x.mean()) / x.std() if len(x) > 1 else 0
    )
    df['price_outlier'] = np.abs(df['return_zscore']) > 3
    
    # Replace zero volume with NaN for proper handling
    df.loc[df['volume'] == 0, 'volume'] = np.nan
    return df

def create_features(df):
    """Create additional features such as trade flags and days to expiry."""
    df['has_trades'] = ~df[['open', 'high', 'low', 'close']].isna().all(axis=1)
    
    def approx_days_to_expiry(row):
        if pd.isna(row['contract_month']) or pd.isna(row['contract_year']):
            return np.nan
        event_date = row['ts_event'].to_pydatetime().date()
        expiry_date = datetime(int(row['contract_year']), int(row['contract_month']), 15).date()
        return (expiry_date - event_date).days
    
    df['days_to_expiry'] = df.apply(approx_days_to_expiry, axis=1)
    df['front_month'] = df.apply(
        lambda x: (x['days_to_expiry'] > 0 and x['days_to_expiry'] <= 30) if not pd.isna(x['days_to_expiry']) else False,
        axis=1
    )
    return df

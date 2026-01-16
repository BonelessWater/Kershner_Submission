"""
Generate Current Month Trading Signals
Use this script to get trading recommendations for the current month
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from time import sleep
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from building_permits_strategy import (
    load_building_permits, create_features, align_data_monthly,
    BuildingPermitsPredictor, TICKERS, ALL_TICKERS, OUTPUT_DIR
)
from risk_management import RiskManager, create_execution_plan


def generate_current_signals(bp_filepath='building_permits_max.csv', capital=100000):
    """Generate trading signals for the current month based on latest BP data"""

    print("=" * 60)
    print("BUILDING PERMITS TRADING SIGNALS")
    print("=" * 60)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Capital: ${capital:,}")

    # 1. Load building permits data
    print("\n" + "-" * 60)
    print("LOADING DATA")
    print("-" * 60)

    bp_data = load_building_permits(bp_filepath)

    latest_bp = bp_data.iloc[-1]
    latest_date = bp_data.index[-1]

    print(f"\nLatest Building Permits:")
    print(f"  Date: {latest_date.strftime('%Y-%m')}")
    print(f"  Permits: {latest_bp['permits']:.0f}k")
    print(f"  Growth (MoM): {latest_bp['bpg']:.2%}")
    print(f"  Growth (YoY): {latest_bp['bpg_yoy']:.2%}")

    # 2. Create features
    bp_features = create_features(bp_data)
    latest_features = bp_features.iloc[-1:]

    # 3. Load stock data
    print("\n" + "-" * 60)
    print("LOADING STOCK DATA")
    print("-" * 60)

    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)

    prices = {}
    returns = {}

    for ticker in ALL_TICKERS:
        try:
            df = yf.Ticker(ticker).history(start=start_date, end=end_date, auto_adjust=False)
            if len(df) > 0:
                prices[ticker] = df['Adj Close']
                returns[ticker] = df['Adj Close'].pct_change()
            sleep(0.3)
        except Exception as e:
            print(f"  Failed {ticker}: {e}")

    prices_df = pd.DataFrame(prices)
    returns_df = pd.DataFrame(returns)

    if prices_df.index.tz is not None:
        prices_df.index = prices_df.index.tz_localize(None)
    if returns_df.index.tz is not None:
        returns_df.index = returns_df.index.tz_localize(None)

    print(f"  Loaded {len(prices_df.columns)} stocks")

    # 4. Train models
    print("\n" + "-" * 60)
    print("TRAINING MODELS")
    print("-" * 60)

    try:
        hist_start = bp_data.index.min()
        hist_prices = {}
        hist_returns = {}

        for ticker in ALL_TICKERS:
            try:
                df = yf.Ticker(ticker).history(start=hist_start, end=end_date, auto_adjust=False)
                if len(df) > 0:
                    hist_prices[ticker] = df['Adj Close']
                    hist_returns[ticker] = df['Adj Close'].pct_change()
                sleep(0.3)
            except Exception as e:
                pass

        hist_prices_df = pd.DataFrame(hist_prices)
        hist_returns_df = pd.DataFrame(hist_returns)

        if hist_prices_df.index.tz is not None:
            hist_prices_df.index = hist_prices_df.index.tz_localize(None)
        if hist_returns_df.index.tz is not None:
            hist_returns_df.index = hist_returns_df.index.tz_localize(None)

        aligned_df = align_data_monthly(bp_features, hist_returns_df)

        predictor = BuildingPermitsPredictor(model_type='xgboost')
        predictor.train_all(aligned_df, ALL_TICKERS)

    except Exception as e:
        print(f"  Error training models: {e}")
        return None

    # 5. Generate predictions
    print("\n" + "-" * 60)
    print("PREDICTIONS")
    print("-" * 60)

    predictions = predictor.predict_all(latest_features)

    if not predictions:
        print("  No predictions generated")
        return None

    predictions_sorted = sorted(predictions.items(), key=lambda x: x[1], reverse=True)

    print(f"\n{'Ticker':<10} {'Predicted Return':<18} {'Signal':<15} {'Category':<15}")
    print("-" * 60)

    for ticker, pred in predictions_sorted:
        category = ''
        for cat, tickers in TICKERS.items():
            if ticker in tickers:
                category = cat
                break

        signal = "STRONG BUY" if pred > 0.02 else "BUY" if pred > 0 else "SELL"
        print(f"{ticker:<10} {pred:>8.2%}          {signal:<15} {category:<15}")

    # 6. Calculate position sizes
    print("\n" + "-" * 60)
    print("POSITION SIZING")
    print("-" * 60)

    rm = RiskManager(max_vol_allocation=0.10, max_single_position=0.15)
    vols = returns_df.rolling(252, min_periods=60).std().iloc[-1] * np.sqrt(252)

    positions = rm.size_positions_by_signal(predictions, vols)
    positions = rm.apply_volatility_target(positions, returns_df)
    stats = rm.get_portfolio_stats(positions, returns_df)

    print(f"\nPortfolio Statistics:")
    print(f"  Positions: {stats['num_positions']}")
    print(f"  Gross Exposure: {stats['gross_exposure']:.2%}")
    print(f"  Net Exposure: {stats['net_exposure']:.2%}")
    print(f"  Largest Position: {stats['largest_position']:.2%}")

    # 7. Create execution plan
    print("\n" + "-" * 60)
    print("EXECUTION PLAN")
    print("-" * 60)

    trades_df = create_execution_plan(positions, prices_df, capital)

    if len(trades_df) == 0:
        print("  No trades generated")
        return None

    print(f"\n{'Ticker':<8} {'Action':<6} {'Shares':<8} {'Price':<10} {'Amount':<12} {'Weight':<8}")
    print("-" * 60)

    for _, row in trades_df.iterrows():
        print(f"{row['ticker']:<8} {row['action']:<6} {row['shares']:<8.0f} "
              f"${row['price']:<9.2f} ${row['dollar_amount']:<11,.0f} {row['weight']:<8.2%}")

    total_deployed = trades_df['dollar_amount'].abs().sum()
    print("-" * 60)
    print(f"Total Deployed: ${total_deployed:,.0f}")
    print(f"Remaining Cash: ${capital - total_deployed:,.0f}")

    # 8. Risk warnings
    print("\n" + "-" * 60)
    print("RISK WARNINGS")
    print("-" * 60)

    if stats['largest_position'] > 0.20:
        print(f"  High concentration: {stats['largest_position']:.1%}")

    if abs(latest_bp['bpg']) < 0.01:
        print(f"  Weak signal: BP growth only {latest_bp['bpg']:.2%}")

    if latest_bp['bpg'] < -0.10:
        print(f"  Negative trend: BP down {latest_bp['bpg']:.1%}")

    # 9. Save to file
    output_file = OUTPUT_DIR / f"signals_{datetime.now().strftime('%Y%m%d')}.csv"
    trades_df.to_csv(output_file, index=False)
    print(f"\nSaved to: {output_file}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"BP Growth: {latest_bp['bpg']:.2%} MoM | {latest_bp['bpg_yoy']:.2%} YoY")
    market_view = 'BULLISH' if latest_bp['bpg'] > 0.02 else 'NEUTRAL' if latest_bp['bpg'] > -0.02 else 'BEARISH'
    print(f"Market View: {market_view}")

    print("\nTop Picks:")
    for ticker, pred in predictions_sorted[:3]:
        if pred > 0:
            print(f"  {ticker}: {pred:.2%}")

    print("=" * 60)

    return {
        'predictions': predictions,
        'positions': positions,
        'trades': trades_df,
        'stats': stats,
        'latest_bp': latest_bp
    }


if __name__ == "__main__":
    results = generate_current_signals(bp_filepath='building_permits_max.csv', capital=100000)

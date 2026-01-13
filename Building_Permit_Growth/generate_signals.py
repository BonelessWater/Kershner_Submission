"""
Generate Current Month Trading Signals
Use this script to get actual trading recommendations for the current month
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from building_permits_strategy import (
    load_building_permits, create_features, 
    BuildingPermitsPredictor, TICKERS, ALL_TICKERS
)
from risk_management import RiskManager, create_execution_plan

def generate_current_signals(bp_filepath='building_permits_max.csv', 
                            capital=100000):
    """
    Generate trading signals for the current month based on latest BP data
    """
    
    print("="*70)
    print("BUILDING PERMITS TRADING SIGNALS - CURRENT MONTH")
    print("="*70)
    print(f"📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"💰 Portfolio Capital: ${capital:,.0f}\n")
    
    # 1. Load and prepare data
    print("📊 Loading data...")
    bp_data = load_building_permits(bp_filepath)
    
    # Get latest building permits data
    latest_bp = bp_data.iloc[-1]
    latest_date = bp_data.index[-1]
    
    print(f"\n📈 Latest Building Permits Data:")
    print(f"   Date: {latest_date.strftime('%Y-%m')}")
    print(f"   Permits: {latest_bp['permits']:.0f} thousand")
    print(f"   Growth (MoM): {latest_bp['bpg']:.2%}")
    print(f"   Growth (YoY): {latest_bp['bpg_yoy']:.2%}")
    
    # 2. Create features
    bp_features = create_features(bp_data)
    latest_features = bp_features.iloc[-1:]
    
    print(f"\n🔧 Engineered {len(bp_features.columns)} features")
    
    # 3. Load stock data (recent data for volatility calc)
    print("\n📈 Loading stock price data...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)  # 1 year for volatility
    
    prices = {}
    returns = {}
    
    for ticker in ALL_TICKERS:
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if len(df) > 0:
                prices[ticker] = df['Adj Close']
                returns[ticker] = df['Adj Close'].pct_change()
        except:
            pass
    
    prices_df = pd.DataFrame(prices)
    returns_df = pd.DataFrame(returns)
    
    print(f"   ✅ Loaded {len(prices_df.columns)} stocks")
    
    # 4. Load trained models (you need to have run the main strategy first)
    print("\n🤖 Loading trained models...")
    
    try:
        # Try to load pre-trained models
        # (In practice, you'd pickle/save these from the main strategy)
        print("   ⚠️  Running full strategy to train models...")
        print("   (This will take a few minutes...)")
        
        # Load historical data for training
        hist_start = bp_data.index.min()
        hist_prices = {}
        hist_returns = {}
        
        for ticker in ALL_TICKERS:
            try:
                df = yf.download(ticker, start=hist_start, end=end_date, progress=False)
                if len(df) > 0:
                    hist_prices[ticker] = df['Adj Close']
                    hist_returns[ticker] = df['Adj Close'].pct_change()
            except:
                pass
        
        hist_prices_df = pd.DataFrame(hist_prices)
        hist_returns_df = pd.DataFrame(hist_returns)
        
        # Align and train
        from building_permits_strategy import align_data_monthly
        aligned_df = align_data_monthly(bp_features, hist_returns_df)
        
        # Train XGBoost models
        predictor = BuildingPermitsPredictor(model_type='xgboost')
        predictor.train_all(aligned_df, ALL_TICKERS)
        
        print("   ✅ Models trained successfully")
        
    except Exception as e:
        print(f"   ❌ Error loading/training models: {e}")
        return None
    
    # 5. Generate predictions
    print("\n🎯 Generating predictions...")
    
    predictions = predictor.predict_all(latest_features)
    
    if not predictions:
        print("   ❌ No predictions generated")
        return None
    
    print(f"   ✅ Generated predictions for {len(predictions)} stocks\n")
    
    # Sort by predicted return
    predictions_sorted = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    
    print("📊 PREDICTED RETURNS (1-Month Forward):")
    print("-" * 70)
    print(f"{'Ticker':<10} {'Predicted Return':<20} {'Category':<20}")
    print("-" * 70)
    
    for ticker, pred in predictions_sorted:
        # Find category
        category = ''
        for cat, tickers in TICKERS.items():
            if ticker in tickers:
                category = cat
                break
        
        signal = "🟢 STRONG BUY" if pred > 0.02 else "🟡 BUY" if pred > 0 else "🔴 SELL"
        print(f"{ticker:<10} {pred:>8.2%}  {signal:<15} {category:<20}")
    
    # 6. Calculate position sizes
    print("\n💼 CALCULATING POSITION SIZES...")
    
    rm = RiskManager(max_vol_allocation=0.10, max_single_position=0.15)
    
    # Calculate volatilities
    vols = returns_df.rolling(252, min_periods=60).std().iloc[-1] * np.sqrt(252)
    
    # Size positions
    positions = rm.size_positions_by_signal(predictions, vols)
    
    # Apply volatility target
    positions = rm.apply_volatility_target(positions, returns_df)
    
    # Get portfolio stats
    stats = rm.get_portfolio_stats(positions, returns_df)
    
    print("\n📊 PORTFOLIO STATISTICS:")
    print("-" * 70)
    print(f"Number of Positions:    {stats['num_positions']}")
    print(f"Gross Exposure:         {stats['gross_exposure']:.2%}")
    print(f"Net Exposure:           {stats['net_exposure']:.2%}")
    print(f"Long Exposure:          {stats['long_exposure']:.2%}")
    print(f"Short Exposure:         {stats['short_exposure']:.2%}")
    print(f"Largest Position:       {stats['largest_position']:.2%}")
    
    # 7. Create execution plan
    print("\n📋 EXECUTION PLAN:")
    print("=" * 70)
    
    trades_df = create_execution_plan(positions, prices_df, capital)
    
    if len(trades_df) == 0:
        print("No trades generated")
        return None
    
    print(f"\n{'Ticker':<10} {'Action':<8} {'Shares':<10} {'Price':<12} {'Dollar Amount':<15} {'Weight':<10}")
    print("-" * 70)
    
    for _, row in trades_df.iterrows():
        print(f"{row['ticker']:<10} {row['action']:<8} {row['shares']:<10.0f} "
              f"${row['price']:<11.2f} ${row['dollar_amount']:<14,.0f} {row['weight']:<10.2%}")
    
    print("-" * 70)
    print(f"TOTAL DEPLOYED:          ${trades_df['dollar_amount'].abs().sum():,.0f}")
    print(f"REMAINING CASH:          ${capital - trades_df['dollar_amount'].abs().sum():,.0f}")
    
    # 8. Risk warnings
    print("\n⚠️  RISK WARNINGS:")
    print("-" * 70)
    
    # Check for high concentration
    if stats['largest_position'] > 0.20:
        print(f"⚠️  HIGH CONCENTRATION: Largest position is {stats['largest_position']:.1%}")
    
    # Check for high gross exposure
    if stats['gross_exposure'] > 1.5:
        print(f"⚠️  HIGH LEVERAGE: Gross exposure is {stats['gross_exposure']:.1%}")
    
    # Check for BP signal strength
    if abs(latest_bp['bpg']) < 0.01:
        print(f"⚠️  WEAK SIGNAL: Building permits growth is only {latest_bp['bpg']:.2%}")
    
    if latest_bp['bpg'] < -0.10:
        print(f"⚠️  NEGATIVE TREND: Building permits down {latest_bp['bpg']:.1%}")
    
    # 9. Save to file
    output_file = f"trading_signals_{datetime.now().strftime('%Y%m%d')}.csv"
    trades_df.to_csv(output_file, index=False)
    print(f"\n💾 Saved execution plan to: {output_file}")
    
    # Summary for easy copying
    print("\n" + "="*70)
    print("QUICK SUMMARY FOR IMPLEMENTATION")
    print("="*70)
    print(f"\nBuilding Permits: {latest_bp['bpg']:.2%} MoM | {latest_bp['bpg_yoy']:.2%} YoY")
    print(f"Market View: {'🟢 BULLISH' if latest_bp['bpg'] > 0.02 else '🟡 NEUTRAL' if latest_bp['bpg'] > -0.02 else '🔴 BEARISH'}")
    print(f"\nTop 3 Longs:")
    for ticker, pred in predictions_sorted[:3]:
        if pred > 0:
            print(f"  {ticker}: {pred:.2%}")
    
    print(f"\nPosition Count: {stats['num_positions']}")
    print(f"Total Exposure: {stats['gross_exposure']:.1%}")
    print(f"Expected Portfolio Vol: ~{rm.max_vol_allocation:.0%}")
    
    print("\n" + "="*70)
    print("✅ SIGNALS GENERATED SUCCESSFULLY!")
    print("="*70)
    print("\n📌 NEXT STEPS:")
    print("1. Review the execution plan above")
    print("2. Check current market conditions")
    print("3. Verify stock prices are current")
    print("4. Execute trades through your broker")
    print("5. Hold positions for minimum 1 month")
    print("6. Rerun this script when next BP data is released")
    
    return {
        'predictions': predictions,
        'positions': positions,
        'trades': trades_df,
        'stats': stats,
        'latest_bp': latest_bp
    }


if __name__ == "__main__":
    # Run signal generation
    results = generate_current_signals(
        bp_filepath='building_permits_max.csv',
        capital=100000
    )
    
    if results:
        print("\n✅ Done! Check the files generated above.")
    else:
        print("\n❌ Signal generation failed. Check errors above.")

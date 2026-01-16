"""
Backtesting with Train/Test Split
Trains on 2000-2020, Tests on 2021-2025
Improved trade engine with proper execution logic
"""

from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from building_permits_strategy import (
    load_building_permits, create_features, align_data_monthly,
    BuildingPermitsPredictor, load_stock_data, generate_signals,
    calculate_position_sizes, backtest_strategy, ALL_TICKERS,
    MAX_VOLATILITY_ALLOCATION, OUTPUT_DIR, DATA_DIR
)

# ============================================================================
# CONFIGURATION
# ============================================================================

TRAIN_START = '2000-01-01'
TRAIN_END = '2020-12-31'
TEST_START = '2021-01-01'
TEST_END = '2025-12-31'
INITIAL_CAPITAL = 100000

# ============================================================================
# TRADE ENGINE
# ============================================================================

class TradeEngine:
    """
    Improved trade execution engine with:
    - Transaction cost modeling
    - Slippage estimation
    - Position tracking
    - Trade logging
    """

    def __init__(self, initial_capital=100000, transaction_cost=0.001, slippage=0.0005):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.cash = initial_capital
        self.positions = {}
        self.trade_log = []
        self.portfolio_history = []

    def execute_trade(self, ticker, target_weight, current_price, date):
        """Execute a single trade with cost modeling"""
        current_weight = self.positions.get(ticker, 0.0)
        weight_change = target_weight - current_weight

        if abs(weight_change) < 0.001:
            return 0.0

        # Calculate trade value
        portfolio_value = self.get_portfolio_value()
        trade_value = abs(weight_change) * portfolio_value

        # Apply costs
        cost = trade_value * (self.transaction_cost + self.slippage)

        # Log trade
        self.trade_log.append({
            'date': date,
            'ticker': ticker,
            'action': 'BUY' if weight_change > 0 else 'SELL',
            'weight_change': weight_change,
            'trade_value': trade_value,
            'cost': cost,
            'price': current_price
        })

        # Update position
        self.positions[ticker] = target_weight
        self.cash -= cost

        return cost

    def rebalance(self, target_positions, prices, date):
        """Rebalance entire portfolio to target weights"""
        total_cost = 0.0

        for ticker, target_weight in target_positions.items():
            if ticker in prices.index:
                price = prices[ticker]
                if not np.isnan(price):
                    cost = self.execute_trade(ticker, target_weight, price, date)
                    total_cost += cost

        # Close positions not in target
        for ticker in list(self.positions.keys()):
            if ticker not in target_positions:
                if ticker in prices.index:
                    price = prices[ticker]
                    if not np.isnan(price):
                        cost = self.execute_trade(ticker, 0.0, price, date)
                        total_cost += cost

        return total_cost

    def get_portfolio_value(self):
        """Calculate current portfolio value"""
        return self.initial_capital + self.cash - self.initial_capital

    def get_trade_summary(self):
        """Get summary of all trades"""
        if not self.trade_log:
            return pd.DataFrame()

        trades_df = pd.DataFrame(self.trade_log)
        return trades_df


# ============================================================================
# BACKTESTING PIPELINE
# ============================================================================

def run_train_test_backtest():
    """Run complete backtest with train/test split"""

    print("=" * 70)
    print("BUILDING PERMITS STRATEGY - TRAIN/TEST BACKTEST")
    print("=" * 70)
    print(f"\nPeriods:")
    print(f"  Training: {TRAIN_START} to {TRAIN_END}")
    print(f"  Testing:  {TEST_START} to {TEST_END}")
    print(f"  Capital:  ${INITIAL_CAPITAL:,}")

    # 1. Load Data
    print("\n" + "-" * 70)
    print("LOADING DATA")
    print("-" * 70)

    bp_data = load_building_permits('building_permits_max.csv')
    prices, returns = load_stock_data(ALL_TICKERS, TRAIN_START, TEST_END)

    print(f"\nStock data: {prices.index.min().strftime('%Y-%m-%d')} to {prices.index.max().strftime('%Y-%m-%d')}")

    # 2. Feature Engineering
    print("\n" + "-" * 70)
    print("FEATURE ENGINEERING")
    print("-" * 70)

    bp_features = create_features(bp_data)
    aligned_df = align_data_monthly(bp_features, returns)

    # Split data
    train_aligned = aligned_df[(aligned_df.index >= TRAIN_START) & (aligned_df.index <= TRAIN_END)]
    test_aligned = aligned_df[(aligned_df.index >= TEST_START) & (aligned_df.index <= TEST_END)]

    print(f"\nData split:")
    print(f"  Training samples: {len(train_aligned)}")
    print(f"  Testing samples:  {len(test_aligned)}")

    # 3. Train Models
    print("\n" + "-" * 70)
    print("MODEL TRAINING (Training Period Only)")
    print("-" * 70)

    predictor = BuildingPermitsPredictor(model_type='xgboost')
    model_results = predictor.train_all(train_aligned, ALL_TICKERS)

    # 4. Generate Signals
    print("\n" + "-" * 70)
    print("SIGNAL GENERATION")
    print("-" * 70)

    bp_features_full = bp_features[(bp_features.index >= TRAIN_START) & (bp_features.index <= TEST_END)]
    signals_df = generate_signals(bp_features_full, predictor)

    train_signals = signals_df[(signals_df.index >= TRAIN_START) & (signals_df.index <= TRAIN_END)]
    test_signals = signals_df[(signals_df.index >= TEST_START) & (signals_df.index <= TEST_END)]

    print(f"\nSignals:")
    print(f"  Training: {len(train_signals)}")
    print(f"  Testing:  {len(test_signals)}")

    # 5. Calculate Positions
    print("\n" + "-" * 70)
    print("POSITION SIZING")
    print("-" * 70)

    positions_full = calculate_position_sizes(signals_df, returns, max_vol_allocation=MAX_VOLATILITY_ALLOCATION)

    train_positions = positions_full[(positions_full.index >= TRAIN_START) & (positions_full.index <= TRAIN_END)]
    test_positions = positions_full[(positions_full.index >= TEST_START) & (positions_full.index <= TEST_END)]

    # 6. Run Backtests
    print("\n" + "-" * 70)
    print("BACKTESTING")
    print("-" * 70)

    train_returns = returns[(returns.index >= TRAIN_START) & (returns.index <= TRAIN_END)]
    test_returns = returns[(returns.index >= TEST_START) & (returns.index <= TEST_END)]

    print("\nTraining Period (2000-2020):")
    train_results, train_backtest = backtest_strategy(train_positions, train_returns, initial_capital=INITIAL_CAPITAL)

    print("\nTesting Period (2021-2025):")
    test_results, test_backtest = backtest_strategy(test_positions, test_returns, initial_capital=INITIAL_CAPITAL)

    # 7. Performance Comparison
    print("\n" + "=" * 70)
    print("PERFORMANCE COMPARISON")
    print("=" * 70)

    print(f"\n{'Metric':<25} {'Training':<15} {'Testing':<15}")
    print("-" * 55)
    print(f"{'Total Return':<25} {train_results['total_return']:>13.2%}  {test_results['total_return']:>13.2%}")
    print(f"{'Annual Return':<25} {train_results['annual_return']:>13.2%}  {test_results['annual_return']:>13.2%}")
    print(f"{'Annual Volatility':<25} {train_results['annual_volatility']:>13.2%}  {test_results['annual_volatility']:>13.2%}")
    print(f"{'Sharpe Ratio':<25} {train_results['sharpe_ratio']:>13.2f}  {test_results['sharpe_ratio']:>13.2f}")
    print(f"{'Max Drawdown':<25} {train_results['max_drawdown']:>13.2%}  {test_results['max_drawdown']:>13.2%}")
    print(f"{'Win Rate':<25} {train_results['win_rate']:>13.2%}  {test_results['win_rate']:>13.2%}")

    if train_results['alpha'] is not None:
        print(f"{'Alpha':<25} {train_results['alpha']:>13.2%}  {test_results['alpha']:>13.2%}")
        print(f"{'Beta':<25} {train_results['beta']:>13.2f}  {test_results['beta']:>13.2f}")

    # 8. Export Results
    print("\n" + "-" * 70)
    print("EXPORTING RESULTS")
    print("-" * 70)

    export_results(train_backtest, test_backtest, train_positions, test_positions, train_results, test_results, model_results)

    print("\n" + "=" * 70)
    print("BACKTEST COMPLETE")
    print("=" * 70)

    return {
        'train_results': train_results,
        'test_results': test_results,
        'train_backtest': train_backtest,
        'test_backtest': test_backtest,
        'model_results': model_results
    }


def export_results(train_backtest, test_backtest, train_positions, test_positions, train_results, test_results, model_results):
    """Export all results to output directory"""

    # Combine backtests
    full_backtest = pd.concat([train_backtest, test_backtest])
    full_positions = pd.concat([train_positions, test_positions])

    # Reindex positions to match backtest dates
    full_positions_aligned = full_positions.reindex(full_backtest.index, method='ffill').fillna(0)

    # Strategy data for AlgoSystem
    strategy_data = pd.DataFrame({
        'returns': full_backtest['returns'],
        'cumulative_returns': full_backtest['cumulative'],
        'portfolio_value': full_backtest['portfolio_value'],
        'drawdown': full_backtest['drawdown'],
        'num_positions': (full_positions_aligned.abs() > 0.001).sum(axis=1),
        'gross_exposure': full_positions_aligned.abs().sum(axis=1),
        'net_exposure': full_positions_aligned.sum(axis=1)
    }, index=full_backtest.index)

    # Comparison table
    comparison = pd.DataFrame({
        'Training (2000-2020)': train_results,
        'Testing (2021-2025)': test_results
    })

    # Save files
    strategy_data.to_csv(OUTPUT_DIR / 'strategy.csv')
    full_positions.to_csv(OUTPUT_DIR / 'positions.csv')
    comparison.to_csv(OUTPUT_DIR / 'train_test_comparison.csv')
    model_results.to_csv(OUTPUT_DIR / 'model_performance.csv', index=False)

    # Save separate train/test files
    train_backtest.to_csv(OUTPUT_DIR / 'train_backtest.csv')
    test_backtest.to_csv(OUTPUT_DIR / 'test_backtest.csv')
    train_positions.to_csv(OUTPUT_DIR / 'train_positions.csv')
    test_positions.to_csv(OUTPUT_DIR / 'test_positions.csv')

    print(f"  Saved to {OUTPUT_DIR}/:")
    print(f"    - strategy.csv")
    print(f"    - positions.csv")
    print(f"    - train_test_comparison.csv")
    print(f"    - model_performance.csv")
    print(f"    - train_backtest.csv / test_backtest.csv")
    print(f"    - train_positions.csv / test_positions.csv")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    results = run_train_test_backtest()

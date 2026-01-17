"""
Generate AlgoSystem dashboard for Building Permit Growth strategy.
"""

import pandas as pd
from algosystem.api import AlgoSystem


def main():
    # Load the strategy.csv (already in AlgoSystem format from enhanced_strategy.py)
    # Format: Date as index, Strategy column with portfolio value (test period only)
    strategy_data = pd.read_csv('strategy.csv', index_col='Date', parse_dates=True)

    print(f"Loaded strategy.csv with {len(strategy_data)} rows")
    print(f"Date range: {strategy_data.index.min()} to {strategy_data.index.max()}")
    print(f"Starting value: {strategy_data['Strategy'].iloc[0]:.4f}")
    print(f"Ending value: {strategy_data['Strategy'].iloc[-1]:.4f}")

    # Get benchmark data (S&P 500)
    benchmark_data = AlgoSystem.get_benchmark('sp500')

    # Run backtest analysis
    engine = AlgoSystem.run_backtest(strategy_data, benchmark_data)

    # Generate dashboard
    AlgoSystem.generate_dashboard(engine, open_browser=False)

    print("\nDashboard generated successfully!")
    print("Check the 'dashboard' folder for output files.")


if __name__ == '__main__':
    main()

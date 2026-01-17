"""
Generate AlgoSystem dashboard for Soy Crush strategy (UK Natural Gas with Risk Management).
"""

import pandas as pd
from algosystem.api import AlgoSystem


def main():
    # Load the backtest results
    df = pd.read_csv('output/backtest_results.csv', parse_dates=['date'])
    df = df.set_index('date')

    # Create strategy.csv in the required format for algosystem
    # Need: Date as index (YYYY-MM-DD), Strategy column with portfolio value
    # The 'portfolio' column contains the cumulative portfolio value (multiplier)
    # Convert to dollar value starting at $100,000
    initial_value = 1.0
    strategy_data = pd.DataFrame({
        'Strategy': df['portfolio'] * initial_value
    }, index=df.index)

    # Save the formatted strategy.csv
    strategy_data.to_csv('strategy.csv')
    print(f"Created strategy.csv with {len(strategy_data)} rows")
    print(f"Date range: {strategy_data.index.min()} to {strategy_data.index.max()}")
    print(f"Starting value: ${strategy_data['Strategy'].iloc[0]:,.2f}")
    print(f"Ending value: ${strategy_data['Strategy'].iloc[-1]:,.2f}")

    # Reload the formatted data
    strategy_data = pd.read_csv('strategy.csv', index_col=0, parse_dates=True)

    # Get benchmark data (S&P 500)
    benchmark_data = AlgoSystem.get_benchmark('sp500')

    # Run backtest analysis
    engine = AlgoSystem.run_backtest(strategy_data, benchmark_data)

    # Generate dashboard
    AlgoSystem.generate_dashboard(engine, open_browser=True)

    print("\nDashboard generated successfully!")
    print("Check the 'dashboard' folder for output files.")


if __name__ == '__main__':
    main()

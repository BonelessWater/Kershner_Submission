"""
AlgoSystem Integration Script
Analyzes backtest results using AlgoSystem API
"""

import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("output")


def run_algosystem_analysis():
    """Run AlgoSystem analysis on backtest results"""

    print("=" * 60)
    print("ALGOSYSTEM ANALYSIS")
    print("=" * 60)

    # Load strategy data
    print("\nLoading strategy data...")
    strategy_file = OUTPUT_DIR / 'strategy.csv'

    if not strategy_file.exists():
        print(f"  Error: {strategy_file} not found")
        print("  Run 'python run_backtest_algosystem.py' first")
        return None

    strategy_data = pd.read_csv(strategy_file, index_col=0, parse_dates=True)

    print(f"  Loaded {len(strategy_data)} days")
    print(f"  Date range: {strategy_data.index.min().strftime('%Y-%m-%d')} to {strategy_data.index.max().strftime('%Y-%m-%d')}")
    print(f"  Final return: {strategy_data['cumulative_returns'].iloc[-1] - 1:.2%}")

    try:
        from algosystem.api import AlgoSystem

        # Load benchmark
        print("\nLoading benchmark...")
        benchmark_data = AlgoSystem.get_benchmark('sp500')

        # Run backtest
        print("\nRunning AlgoSystem engine...")
        engine = AlgoSystem.run_backtest(strategy_data, benchmark_data)

        # Print results
        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)
        AlgoSystem.print_results(engine, detailed=True)

        # Generate dashboard
        print("\nGenerating dashboard...")
        AlgoSystem.generate_dashboard(engine, open_browser=True)

        # Export
        output_file = OUTPUT_DIR / 'algosystem_results.csv'
        AlgoSystem.export_data(engine, str(output_file))
        print(f"  Saved to {output_file}")

        return engine

    except ImportError:
        print("\nAlgoSystem not installed")
        print("Install with: pip install algosystem")
        return None


if __name__ == "__main__":
    run_algosystem_analysis()

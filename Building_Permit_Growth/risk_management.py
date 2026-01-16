"""
Risk Management & Portfolio Construction Module
Implements volatility targeting, position sizing, and risk controls
"""

import pandas as pd
import numpy as np
from typing import Dict
from pathlib import Path


class RiskManager:
    """
    Portfolio risk management with:
    - Volatility targeting
    - Signal-based position sizing
    - Exposure limits
    """

    def __init__(self, max_vol_allocation=0.10, max_single_position=0.15,
                 min_hold_days=21, lookback_window=252):
        self.max_vol_allocation = max_vol_allocation
        self.max_single_position = max_single_position
        self.min_hold_days = min_hold_days
        self.lookback_window = lookback_window
        self.current_positions = {}
        self.entry_dates = {}

    def calculate_portfolio_volatility(self, positions: pd.Series,
                                       covariance_matrix: pd.DataFrame) -> float:
        """Calculate portfolio volatility: sigma_p = sqrt(w' * Sigma * w)"""
        common_assets = positions.index.intersection(covariance_matrix.index)
        w = positions[common_assets].values
        cov = covariance_matrix.loc[common_assets, common_assets].values
        portfolio_var = w.T @ cov @ w
        return np.sqrt(portfolio_var) * np.sqrt(252)

    def calculate_position_volatilities(self, returns_df: pd.DataFrame) -> pd.Series:
        """Calculate annualized volatility for each position"""
        vols = returns_df.rolling(self.lookback_window, min_periods=60).std() * np.sqrt(252)
        return vols.iloc[-1]

    def size_positions_by_signal(self, signals: Dict[str, float],
                                  volatilities: pd.Series) -> Dict[str, float]:
        """
        Size positions based on signal strength and inverse volatility
        Position_i = (Signal_i / Vol_i) / Sum(|Signal_j| / Vol_j)
        """
        positions = {}

        for ticker, signal in signals.items():
            if ticker not in volatilities.index:
                continue

            vol = volatilities[ticker]
            if vol <= 0 or np.isnan(vol):
                positions[ticker] = 0.0
                continue

            raw_position = signal / vol
            positions[ticker] = raw_position

        # Normalize
        total_abs_exposure = sum(abs(p) for p in positions.values())
        if total_abs_exposure > 0:
            positions = {k: v / total_abs_exposure for k, v in positions.items()}

        # Apply single position limit
        for ticker in positions:
            positions[ticker] = np.clip(positions[ticker],
                                        -self.max_single_position,
                                        self.max_single_position)

        # Renormalize after clipping
        total_abs_exposure = sum(abs(p) for p in positions.values())
        if total_abs_exposure > 1:
            positions = {k: v / total_abs_exposure for k, v in positions.items()}

        return positions

    def apply_volatility_target(self, positions: Dict[str, float],
                                returns_df: pd.DataFrame) -> Dict[str, float]:
        """Scale portfolio to hit volatility target"""
        common_tickers = [t for t in positions.keys() if t in returns_df.columns]
        returns_subset = returns_df[common_tickers].dropna()

        if len(returns_subset) < 60:
            return positions

        cov_matrix = returns_subset.cov() * 252
        pos_series = pd.Series(positions)
        portfolio_vol = self.calculate_portfolio_volatility(pos_series, cov_matrix)

        if portfolio_vol > self.max_vol_allocation:
            scale_factor = self.max_vol_allocation / portfolio_vol
            positions = {k: v * scale_factor for k, v in positions.items()}

        return positions

    def get_portfolio_stats(self, positions: Dict[str, float],
                            returns_df: pd.DataFrame) -> Dict:
        """Calculate portfolio statistics"""
        if not positions:
            return {}

        vols = self.calculate_position_volatilities(returns_df)

        risk_contributions = {}
        for ticker, weight in positions.items():
            if ticker in vols.index:
                risk_contributions[ticker] = abs(weight) * vols[ticker]

        return {
            'num_positions': len([w for w in positions.values() if abs(w) > 0.001]),
            'gross_exposure': sum(abs(w) for w in positions.values()),
            'net_exposure': sum(positions.values()),
            'long_exposure': sum(w for w in positions.values() if w > 0),
            'short_exposure': sum(w for w in positions.values() if w < 0),
            'total_risk': sum(risk_contributions.values()),
            'largest_position': max(abs(w) for w in positions.values()) if positions else 0
        }


class PerformanceMonitor:
    """Monitor strategy performance and generate reports"""

    def __init__(self):
        self.trade_log = []

    def log_trade(self, date, ticker, action, quantity, price, reason):
        """Log a trade execution"""
        self.trade_log.append({
            'date': date,
            'ticker': ticker,
            'action': action,
            'quantity': quantity,
            'price': price,
            'reason': reason
        })

    def calculate_metrics(self, returns: pd.Series) -> Dict:
        """Calculate comprehensive performance metrics"""
        cumulative_return = (1 + returns).prod() - 1
        n_years = len(returns) / 252
        annual_return = (1 + cumulative_return) ** (1 / n_years) - 1 if n_years > 0 else 0
        annual_vol = returns.std() * np.sqrt(252)

        sharpe = annual_return / annual_vol if annual_vol > 0 else 0

        negative_returns = returns[returns < 0]
        downside_dev = negative_returns.std() * np.sqrt(252)
        sortino = annual_return / downside_dev if downside_dev > 0 else 0

        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()

        win_rate = (returns > 0).mean()

        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        profit_factor = gains / losses if losses > 0 else np.inf

        return {
            'total_return': cumulative_return,
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(self.trade_log),
            'avg_return_per_trade': returns.mean(),
        }

    def generate_report(self, returns: pd.Series, positions_df: pd.DataFrame) -> str:
        """Generate text performance report"""
        metrics = self.calculate_metrics(returns)

        report = f"""
{'=' * 60}
STRATEGY PERFORMANCE REPORT
{'=' * 60}

RETURNS
  Total Return:        {metrics['total_return']:>10.2%}
  Annual Return:       {metrics['annual_return']:>10.2%}
  Annual Volatility:   {metrics['annual_volatility']:>10.2%}

RISK-ADJUSTED
  Sharpe Ratio:        {metrics['sharpe_ratio']:>10.2f}
  Sortino Ratio:       {metrics['sortino_ratio']:>10.2f}
  Max Drawdown:        {metrics['max_drawdown']:>10.2%}

TRADING
  Win Rate:            {metrics['win_rate']:>10.2%}
  Profit Factor:       {metrics['profit_factor']:>10.2f}

POSITIONS
  Avg # Positions:     {(positions_df.abs() > 0.001).sum(axis=1).mean():>10.1f}
  Avg Gross Exposure:  {positions_df.abs().sum(axis=1).mean():>10.2%}
{'=' * 60}
"""
        return report


def create_execution_plan(positions: Dict[str, float], prices: pd.DataFrame,
                          capital: float = 100000) -> pd.DataFrame:
    """Create executable trading plan from position weights"""
    current_prices = prices.iloc[-1]
    trades = []

    for ticker, weight in positions.items():
        if abs(weight) < 0.001:
            continue
        if ticker not in current_prices.index:
            continue

        price = current_prices[ticker]
        if np.isnan(price):
            continue

        dollar_amount = capital * weight
        shares = int(dollar_amount / price)

        if shares != 0:
            trades.append({
                'ticker': ticker,
                'weight': weight,
                'price': price,
                'shares': shares,
                'dollar_amount': shares * price,
                'action': 'BUY' if shares > 0 else 'SELL'
            })

    trades_df = pd.DataFrame(trades)
    if len(trades_df) > 0:
        trades_df['abs_dollar'] = trades_df['dollar_amount'].abs()
        trades_df = trades_df.sort_values('abs_dollar', ascending=False)
        trades_df = trades_df.drop('abs_dollar', axis=1)

    return trades_df


if __name__ == "__main__":
    print("Risk Management Module")
    print("Import this module to use in your strategy")

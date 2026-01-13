"""
Risk Management & Portfolio Construction Module
Implements volatility targeting, position sizing, and risk controls
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

class RiskManager:
    """
    Manages portfolio risk through:
    1. Volatility targeting (10% cap)
    2. Signal-based position sizing
    3. Exposure limits
    4. Rebalancing rules
    """
    
    def __init__(self, 
                 max_vol_allocation=0.10,
                 max_single_position=0.15,
                 min_hold_days=21,
                 lookback_window=252):
        
        self.max_vol_allocation = max_vol_allocation
        self.max_single_position = max_single_position
        self.min_hold_days = min_hold_days
        self.lookback_window = lookback_window
        
        self.current_positions = {}
        self.entry_dates = {}
        
    def calculate_portfolio_volatility(self, positions: pd.Series, 
                                       covariance_matrix: pd.DataFrame) -> float:
        """
        Calculate portfolio volatility given positions and covariance matrix
        
        σ_p = sqrt(w' Σ w)
        """
        common_assets = positions.index.intersection(covariance_matrix.index)
        w = positions[common_assets].values
        Σ = covariance_matrix.loc[common_assets, common_assets].values
        
        portfolio_var = w.T @ Σ @ w
        portfolio_vol = np.sqrt(portfolio_var) * np.sqrt(252)  # Annualized
        
        return portfolio_vol
    
    def calculate_position_volatilities(self, returns_df: pd.DataFrame) -> pd.Series:
        """Calculate annualized volatility for each position"""
        vols = returns_df.rolling(self.lookback_window, min_periods=60).std() * np.sqrt(252)
        return vols.iloc[-1]  # Most recent
    
    def size_positions_by_signal(self, 
                                 signals: Dict[str, float],
                                 volatilities: pd.Series) -> Dict[str, float]:
        """
        Size positions based on:
        1. Signal strength (predicted return)
        2. Inverse volatility (risk parity)
        3. Maximum allocation constraints
        
        Position_i = (Signal_i / Vol_i) / Σ(|Signal_j| / Vol_j)
        """
        
        positions = {}
        
        for ticker, signal in signals.items():
            if ticker not in volatilities.index:
                continue
            
            vol = volatilities[ticker]
            
            if vol <= 0 or np.isnan(vol):
                positions[ticker] = 0.0
                continue
            
            # Risk-adjusted position
            # Stronger signals get more weight, adjusted by volatility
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
    
    def apply_volatility_target(self, 
                               positions: Dict[str, float],
                               returns_df: pd.DataFrame) -> Dict[str, float]:
        """
        Scale entire portfolio to hit volatility target
        """
        
        # Calculate covariance matrix
        common_tickers = [t for t in positions.keys() if t in returns_df.columns]
        returns_subset = returns_df[common_tickers].dropna()
        
        if len(returns_subset) < 60:  # Need minimum data
            return positions
        
        cov_matrix = returns_subset.cov() * 252  # Annualized
        
        # Current positions as Series
        pos_series = pd.Series(positions)
        
        # Calculate portfolio vol
        portfolio_vol = self.calculate_portfolio_volatility(pos_series, cov_matrix)
        
        # Scale factor to hit target
        if portfolio_vol > self.max_vol_allocation:
            scale_factor = self.max_vol_allocation / portfolio_vol
            positions = {k: v * scale_factor for k, v in positions.items()}
            print(f"   ⚖️  Scaled positions by {scale_factor:.2f}x to meet vol target")
        
        return positions
    
    def check_minimum_hold(self, ticker: str, current_date: pd.Timestamp) -> bool:
        """Check if minimum holding period has passed"""
        if ticker not in self.entry_dates:
            return True
        
        entry_date = self.entry_dates[ticker]
        days_held = (current_date - entry_date).days
        
        return days_held >= self.min_hold_days
    
    def execute_rebalance(self,
                         target_positions: Dict[str, float],
                         current_date: pd.Timestamp,
                         force_rebalance: bool = False) -> Dict[str, float]:
        """
        Execute rebalancing with minimum hold period constraints
        """
        
        final_positions = {}
        
        for ticker, target_weight in target_positions.items():
            current_weight = self.current_positions.get(ticker, 0.0)
            
            # Check if we can trade this position
            can_trade = force_rebalance or self.check_minimum_hold(ticker, current_date)
            
            if can_trade:
                final_positions[ticker] = target_weight
                
                # Update entry date if opening new position
                if current_weight == 0 and target_weight != 0:
                    self.entry_dates[ticker] = current_date
                
                # Remove entry date if closing position
                elif current_weight != 0 and target_weight == 0:
                    if ticker in self.entry_dates:
                        del self.entry_dates[ticker]
            else:
                # Keep current position
                final_positions[ticker] = current_weight
                print(f"   ⏸️  Holding {ticker} (min hold not met)")
        
        self.current_positions = final_positions
        return final_positions
    
    def get_portfolio_stats(self, 
                           positions: Dict[str, float],
                           returns_df: pd.DataFrame) -> Dict:
        """Calculate portfolio statistics"""
        
        if not positions:
            return {}
        
        pos_series = pd.Series(positions)
        
        # Volatilities
        vols = self.calculate_position_volatilities(returns_df)
        
        # Position-level risk contributions
        risk_contributions = {}
        for ticker, weight in positions.items():
            if ticker in vols.index:
                risk_contributions[ticker] = abs(weight) * vols[ticker]
        
        total_risk = sum(risk_contributions.values())
        
        stats = {
            'num_positions': len([w for w in positions.values() if abs(w) > 0.001]),
            'gross_exposure': sum(abs(w) for w in positions.values()),
            'net_exposure': sum(positions.values()),
            'long_exposure': sum(w for w in positions.values() if w > 0),
            'short_exposure': sum(w for w in positions.values() if w < 0),
            'total_risk': total_risk,
            'risk_contributions': risk_contributions,
            'largest_position': max(abs(w) for w in positions.values()) if positions else 0
        }
        
        return stats


class PerformanceMonitor:
    """
    Monitor strategy performance and generate reports
    """
    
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
        
        # Annualized metrics
        n_years = len(returns) / 252
        annual_return = (1 + cumulative_return) ** (1/n_years) - 1
        annual_vol = returns.std() * np.sqrt(252)
        
        # Risk-adjusted metrics
        sharpe = annual_return / annual_vol if annual_vol > 0 else 0
        
        # Downside metrics
        negative_returns = returns[returns < 0]
        downside_dev = negative_returns.std() * np.sqrt(252)
        sortino = annual_return / downside_dev if downside_dev > 0 else 0
        
        # Drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        win_rate = (returns > 0).mean()
        
        # Profit factor
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        profit_factor = gains / losses if losses > 0 else np.inf
        
        metrics = {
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
        
        return metrics
    
    def generate_report(self, returns: pd.Series, positions_df: pd.DataFrame) -> str:
        """Generate text performance report"""
        
        metrics = self.calculate_metrics(returns)
        
        report = f"""
{'='*70}
STRATEGY PERFORMANCE REPORT
{'='*70}

RETURNS
-------
Total Return:        {metrics['total_return']:>10.2%}
Annual Return:       {metrics['annual_return']:>10.2%}
Annual Volatility:   {metrics['annual_volatility']:>10.2%}

RISK-ADJUSTED
-------------
Sharpe Ratio:        {metrics['sharpe_ratio']:>10.2f}
Sortino Ratio:       {metrics['sortino_ratio']:>10.2f}
Max Drawdown:        {metrics['max_drawdown']:>10.2%}

TRADING
-------
Win Rate:            {metrics['win_rate']:>10.2%}
Profit Factor:       {metrics['profit_factor']:>10.2f}
Total Trades:        {metrics['total_trades']:>10.0f}
Avg Return/Trade:    {metrics['avg_return_per_trade']:>10.4%}

POSITIONS
---------
Avg # Positions:     {(positions_df.abs() > 0.001).sum(axis=1).mean():>10.1f}
Max # Positions:     {(positions_df.abs() > 0.001).sum(axis=1).max():>10.0f}
Avg Gross Exposure:  {positions_df.abs().sum(axis=1).mean():>10.2%}

{'='*70}
"""
        
        return report


def create_execution_plan(positions: Dict[str, float], 
                         prices: pd.DataFrame,
                         capital: float = 100000) -> pd.DataFrame:
    """
    Create executable trading plan from position weights
    """
    
    current_prices = prices.iloc[-1]
    
    trades = []
    for ticker, weight in positions.items():
        if abs(weight) < 0.001:  # Skip tiny positions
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
    trades_df = trades_df.sort_values('dollar_amount', ascending=False, key=abs)
    
    return trades_df


if __name__ == "__main__":
    print("Risk Management Module")
    print("Import this module to use in your strategy")

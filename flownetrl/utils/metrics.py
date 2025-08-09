"""
Performance Metrics for FlowNetRL
性能指标

This module implements various performance metrics for portfolio evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class PerformanceMetrics:
    """
    投资组合性能指标计算器
    
    计算各种投资组合性能指标，包括收益、风险和风险调整收益指标
    """
    
    def __init__(self):
        """初始化性能指标计算器"""
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def calculate_returns(self, portfolio_values: np.ndarray) -> Dict[str, float]:
        """
        计算收益指标
        
        Args:
            portfolio_values: 投资组合价值序列
            
        Returns:
            收益指标字典
        """
        if len(portfolio_values) < 2:
            return {}
        
        # 计算收益率
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # 总收益
        total_return = (portfolio_values[-1] / portfolio_values[0]) - 1
        
        # 年化收益
        n_periods = len(portfolio_values) - 1
        annualized_return = (1 + total_return) ** (252 / n_periods) - 1
        
        # 平均日收益
        mean_daily_return = np.mean(returns)
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'mean_daily_return': mean_daily_return
        }
    
    def calculate_risk_metrics(self, portfolio_values: np.ndarray) -> Dict[str, float]:
        """
        计算风险指标
        
        Args:
            portfolio_values: 投资组合价值序列
            
        Returns:
            风险指标字典
        """
        if len(portfolio_values) < 2:
            return {}
        
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # 波动率
        volatility = np.std(returns)
        annualized_volatility = volatility * np.sqrt(252)
        
        # 最大回撤
        max_drawdown = self._calculate_max_drawdown(portfolio_values)
        
        # VaR和CVaR (5%置信水平)
        var_95 = np.percentile(returns, 5)
        cvar_95 = np.mean(returns[returns <= var_95]) if np.any(returns <= var_95) else var_95
        
        # 下行波动率
        negative_returns = returns[returns < 0]
        downside_volatility = np.std(negative_returns) if len(negative_returns) > 0 else 0.0
        annualized_downside_volatility = downside_volatility * np.sqrt(252)
        
        return {
            'volatility': volatility,
            'annualized_volatility': annualized_volatility,
            'max_drawdown': max_drawdown,
            'var_95': var_95,
            'cvar_95': cvar_95,
            'downside_volatility': downside_volatility,
            'annualized_downside_volatility': annualized_downside_volatility
        }
    
    def calculate_risk_adjusted_returns(self, portfolio_values: np.ndarray,
                                      risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        计算风险调整收益指标
        
        Args:
            portfolio_values: 投资组合价值序列
            risk_free_rate: 无风险利率（年化）
            
        Returns:
            风险调整收益指标字典
        """
        if len(portfolio_values) < 2:
            return {}
        
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # 计算基础指标
        mean_return = np.mean(returns)
        volatility = np.std(returns)
        
        # 年化指标
        annualized_return = mean_return * 252
        annualized_volatility = volatility * np.sqrt(252)
        
        # 夏普比率
        daily_risk_free_rate = risk_free_rate / 252
        excess_returns = returns - daily_risk_free_rate
        sharpe_ratio = np.mean(excess_returns) / (np.std(excess_returns) + 1e-8) * np.sqrt(252)
        
        # 索提诺比率
        negative_returns = returns[returns < daily_risk_free_rate]
        downside_std = np.std(negative_returns) if len(negative_returns) > 0 else 1e-8
        sortino_ratio = np.mean(excess_returns) / downside_std * np.sqrt(252)
        
        # 卡尔马比率
        max_drawdown = self._calculate_max_drawdown(portfolio_values)
        calmar_ratio = annualized_return / (abs(max_drawdown) + 1e-8)
        
        # 信息比率（假设基准收益为0）
        information_ratio = annualized_return / (annualized_volatility + 1e-8)
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'information_ratio': information_ratio
        }
    
    def calculate_trading_metrics(self, weights_history: List[np.ndarray]) -> Dict[str, float]:
        """
        计算交易指标
        
        Args:
            weights_history: 权重历史序列
            
        Returns:
            交易指标字典
        """
        if len(weights_history) < 2:
            return {}
        
        weights_array = np.array(weights_history)
        
        # 换手率
        weight_changes = np.abs(np.diff(weights_array, axis=0))
        turnover_rates = np.sum(weight_changes, axis=1)
        avg_turnover_rate = np.mean(turnover_rates)
        
        # 交易频率
        trading_frequency = np.mean(turnover_rates > 0.01)  # 权重变化超过1%视为交易
        
        # 权重集中度（赫芬达尔指数）
        final_weights = weights_array[-1]
        concentration = np.sum(final_weights ** 2)
        
        # 有效资产数量
        effective_assets = 1 / concentration if concentration > 0 else 0
        
        return {
            'avg_turnover_rate': avg_turnover_rate,
            'trading_frequency': trading_frequency,
            'concentration': concentration,
            'effective_assets': effective_assets
        }
    
    def _calculate_max_drawdown(self, portfolio_values: np.ndarray) -> float:
        """
        计算最大回撤
        
        Args:
            portfolio_values: 投资组合价值序列
            
        Returns:
            最大回撤
        """
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (peak - portfolio_values) / peak
        return np.max(drawdown)
    
    def calculate_comprehensive_metrics(self, portfolio_values: np.ndarray,
                                      weights_history: Optional[List[np.ndarray]] = None,
                                      benchmark_values: Optional[np.ndarray] = None,
                                      risk_free_rate: float = 0.02) -> Dict[str, Any]:
        """
        计算综合性能指标
        
        Args:
            portfolio_values: 投资组合价值序列
            weights_history: 权重历史（可选）
            benchmark_values: 基准价值序列（可选）
            risk_free_rate: 无风险利率
            
        Returns:
            综合指标字典
        """
        metrics = {}
        
        # 收益指标
        metrics['returns'] = self.calculate_returns(portfolio_values)
        
        # 风险指标
        metrics['risk'] = self.calculate_risk_metrics(portfolio_values)
        
        # 风险调整收益指标
        metrics['risk_adjusted'] = self.calculate_risk_adjusted_returns(
            portfolio_values, risk_free_rate
        )
        
        # 交易指标
        if weights_history:
            metrics['trading'] = self.calculate_trading_metrics(weights_history)
        
        # 基准比较
        if benchmark_values is not None:
            metrics['benchmark_comparison'] = self._compare_with_benchmark(
                portfolio_values, benchmark_values
            )
        
        return metrics
    
    def _compare_with_benchmark(self, portfolio_values: np.ndarray,
                               benchmark_values: np.ndarray) -> Dict[str, float]:
        """
        与基准进行比较
        
        Args:
            portfolio_values: 投资组合价值序列
            benchmark_values: 基准价值序列
            
        Returns:
            基准比较指标
        """
        if len(portfolio_values) != len(benchmark_values):
            return {}
        
        portfolio_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        benchmark_returns = np.diff(benchmark_values) / benchmark_values[:-1]
        
        # 超额收益
        excess_returns = portfolio_returns - benchmark_returns
        
        # 跟踪误差
        tracking_error = np.std(excess_returns) * np.sqrt(252)
        
        # 信息比率
        information_ratio = np.mean(excess_returns) / (np.std(excess_returns) + 1e-8) * np.sqrt(252)
        
        # Beta
        covariance = np.cov(portfolio_returns, benchmark_returns)[0, 1]
        benchmark_variance = np.var(benchmark_returns)
        beta = covariance / (benchmark_variance + 1e-8)
        
        # Alpha
        portfolio_total_return = (portfolio_values[-1] / portfolio_values[0]) - 1
        benchmark_total_return = (benchmark_values[-1] / benchmark_values[0]) - 1
        alpha = portfolio_total_return - beta * benchmark_total_return
        
        return {
            'tracking_error': tracking_error,
            'information_ratio': information_ratio,
            'beta': beta,
            'alpha': alpha,
            'excess_return': np.mean(excess_returns) * 252
        }
    
    def generate_performance_report(self, metrics: Dict[str, Any]) -> str:
        """
        生成性能报告
        
        Args:
            metrics: 性能指标字典
            
        Returns:
            格式化的性能报告
        """
        report = []
        report.append("=" * 60)
        report.append("投资组合性能报告")
        report.append("=" * 60)
        
        # 收益指标
        if 'returns' in metrics:
            report.append("\n收益指标:")
            returns = metrics['returns']
            report.append(f"  总收益率: {returns.get('total_return', 0):.2%}")
            report.append(f"  年化收益率: {returns.get('annualized_return', 0):.2%}")
            report.append(f"  平均日收益率: {returns.get('mean_daily_return', 0):.4%}")
        
        # 风险指标
        if 'risk' in metrics:
            report.append("\n风险指标:")
            risk = metrics['risk']
            report.append(f"  年化波动率: {risk.get('annualized_volatility', 0):.2%}")
            report.append(f"  最大回撤: {risk.get('max_drawdown', 0):.2%}")
            report.append(f"  VaR (95%): {risk.get('var_95', 0):.4%}")
            report.append(f"  CVaR (95%): {risk.get('cvar_95', 0):.4%}")
        
        # 风险调整收益指标
        if 'risk_adjusted' in metrics:
            report.append("\n风险调整收益指标:")
            risk_adj = metrics['risk_adjusted']
            report.append(f"  夏普比率: {risk_adj.get('sharpe_ratio', 0):.3f}")
            report.append(f"  索提诺比率: {risk_adj.get('sortino_ratio', 0):.3f}")
            report.append(f"  卡尔马比率: {risk_adj.get('calmar_ratio', 0):.3f}")
        
        # 交易指标
        if 'trading' in metrics:
            report.append("\n交易指标:")
            trading = metrics['trading']
            report.append(f"  平均换手率: {trading.get('avg_turnover_rate', 0):.2%}")
            report.append(f"  交易频率: {trading.get('trading_frequency', 0):.2%}")
            report.append(f"  有效资产数量: {trading.get('effective_assets', 0):.1f}")
        
        # 基准比较
        if 'benchmark_comparison' in metrics:
            report.append("\n基准比较:")
            benchmark = metrics['benchmark_comparison']
            report.append(f"  Alpha: {benchmark.get('alpha', 0):.2%}")
            report.append(f"  Beta: {benchmark.get('beta', 0):.3f}")
            report.append(f"  信息比率: {benchmark.get('information_ratio', 0):.3f}")
            report.append(f"  跟踪误差: {benchmark.get('tracking_error', 0):.2%}")
        
        report.append("=" * 60)
        
        return "\n".join(report)

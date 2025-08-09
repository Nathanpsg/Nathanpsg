"""
Multi-Objective Reward Function for FlowNetRL
多目标奖励函数

This module implements a sophisticated multi-objective reward function that balances
returns, risk, transaction costs, and liquidity constraints.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import logging

from ..core.base import BaseReward

logger = logging.getLogger(__name__)


class MultiObjectiveReward(BaseReward):
    """
    多目标奖励函数
    
    平衡收益、风险、交易成本和流动性约束的综合奖励函数
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化多目标奖励函数
        
        Args:
            config: 奖励函数配置
        """
        super().__init__(config)
        
        # 目标权重参数
        self.alpha = config.get('alpha', 0.4)    # 收益权重
        self.beta = config.get('beta', 0.3)      # 风险权重
        self.gamma = config.get('gamma', 0.2)    # 交易成本权重
        self.delta = config.get('delta', 0.1)    # 流动性权重
        
        # 风险度量配置
        self.risk_measure = config.get('risk_measure', 'volatility')  # volatility, var, cvar
        self.risk_window = config.get('risk_window', 20)
        self.confidence_level = config.get('confidence_level', 0.05)  # VaR/CVaR置信水平
        
        # 交易成本配置
        self.transaction_cost_rate = config.get('transaction_cost', 0.001)
        self.impact_cost_rate = config.get('impact_cost', 0.0005)
        self.slippage_factor = config.get('slippage_factor', 0.0001)
        
        # 流动性惩罚配置
        self.liquidity_penalty_scale = config.get('liquidity_penalty_scale', 1.0)
        
        # 奖励缩放和归一化
        self.reward_scale = config.get('reward_scale', 100.0)
        self.use_reward_normalization = config.get('use_reward_normalization', True)
        
        # 历史数据缓存（用于风险计算）
        self.max_history_length = config.get('max_history_length', 252)  # 一年交易日
        self.returns_history = []
        self.portfolio_values_history = []
        
        # 奖励组件统计
        self.reward_stats = {
            'return_component': [],
            'risk_component': [],
            'cost_component': [],
            'liquidity_component': [],
            'total_reward': []
        }
        
        self.logger.info(f"多目标奖励函数初始化完成，权重: α={self.alpha}, β={self.beta}, γ={self.gamma}, δ={self.delta}")
    
    def calculate(self, state: np.ndarray, action: np.ndarray, 
                  next_state: np.ndarray, info: Dict[str, Any]) -> float:
        """
        计算多目标奖励
        
        Args:
            state: 当前状态
            action: 执行的动作（投资组合权重）
            next_state: 下一状态
            info: 额外信息
            
        Returns:
            综合奖励值
        """
        # 转换为torch张量
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action).float()
        
        # 提取信息
        portfolio_return = info.get('portfolio_return', 0.0)
        portfolio_value = info.get('portfolio_value', 1.0)
        previous_weights = info.get('previous_weights', np.zeros_like(action))
        asset_returns = info.get('asset_returns', np.zeros_like(action))
        liquidity_mask = info.get('liquidity_mask', np.ones_like(action))
        
        if isinstance(previous_weights, np.ndarray):
            previous_weights = torch.from_numpy(previous_weights).float()
        if isinstance(asset_returns, np.ndarray):
            asset_returns = torch.from_numpy(asset_returns).float()
        if isinstance(liquidity_mask, np.ndarray):
            liquidity_mask = torch.from_numpy(liquidity_mask).float()
        
        # 计算各个奖励组件
        return_reward = self._calculate_return_reward(portfolio_return)
        risk_penalty = self._calculate_risk_penalty(portfolio_return, portfolio_value)
        cost_penalty = self._calculate_cost_penalty(action, previous_weights, asset_returns)
        liquidity_penalty = self._calculate_liquidity_penalty(action, liquidity_mask)
        
        # 综合奖励
        total_reward = (
            self.alpha * return_reward -
            self.beta * risk_penalty -
            self.gamma * cost_penalty -
            self.delta * liquidity_penalty
        )

        # 检查并处理NaN值
        if np.isnan(total_reward) or np.isinf(total_reward):
            total_reward = 0.0

        # 应用奖励缩放
        total_reward *= self.reward_scale
        
        # 更新历史数据
        self._update_history(portfolio_return, portfolio_value)
        
        # 记录统计信息
        self._update_stats(return_reward, risk_penalty, cost_penalty, liquidity_penalty, total_reward)
        
        return float(total_reward)
    
    def _calculate_return_reward(self, portfolio_return: float) -> float:
        """
        计算收益奖励
        
        Args:
            portfolio_return: 投资组合收益率
            
        Returns:
            收益奖励
        """
        # 简单的线性收益奖励
        return_reward = portfolio_return
        
        # 可以添加更复杂的收益奖励函数
        # 例如：对数收益、风险调整收益等
        
        return return_reward
    
    def _calculate_risk_penalty(self, portfolio_return: float, portfolio_value: float) -> float:
        """
        计算风险惩罚

        Args:
            portfolio_return: 投资组合收益率
            portfolio_value: 投资组合价值

        Returns:
            风险惩罚
        """
        if len(self.returns_history) < 2:
            return 0.0

        returns_array = np.array(self.returns_history)

        # 检查并处理NaN值
        returns_array = returns_array[~np.isnan(returns_array)]
        if len(returns_array) < 2:
            return 0.0

        if self.risk_measure == 'volatility':
            # 历史波动率
            if len(returns_array) >= 2:
                volatility = np.std(returns_array[-self.risk_window:])
                risk_penalty = volatility if not np.isnan(volatility) else 0.0
            else:
                risk_penalty = 0.0
                
        elif self.risk_measure == 'var':
            # Value at Risk
            if len(returns_array) >= 10:
                var = np.percentile(returns_array[-self.risk_window:], self.confidence_level * 100)
                risk_penalty = -var  # VaR通常为负值，转为正的惩罚
            else:
                risk_penalty = 0.0
                
        elif self.risk_measure == 'cvar':
            # Conditional Value at Risk
            if len(returns_array) >= 10:
                var = np.percentile(returns_array[-self.risk_window:], self.confidence_level * 100)
                tail_returns = returns_array[returns_array <= var]
                if len(tail_returns) > 0:
                    cvar = np.mean(tail_returns)
                    risk_penalty = -cvar
                else:
                    risk_penalty = 0.0
            else:
                risk_penalty = 0.0
        else:
            risk_penalty = 0.0
        
        # 回撤惩罚
        if len(self.portfolio_values_history) >= 2:
            peak_value = max(self.portfolio_values_history[-self.risk_window:])
            current_drawdown = (peak_value - portfolio_value) / peak_value
            if current_drawdown > 0.1:  # 回撤超过10%时额外惩罚
                risk_penalty += current_drawdown * 2
        
        return risk_penalty
    
    def _calculate_cost_penalty(self, current_weights: torch.Tensor,
                               previous_weights: torch.Tensor,
                               asset_returns: torch.Tensor) -> float:
        """
        计算交易成本惩罚

        Args:
            current_weights: 当前权重（包含现金权重）
            previous_weights: 前一期权重（不包含现金权重）
            asset_returns: 资产收益率

        Returns:
            交易成本惩罚
        """
        # 确保维度匹配：只比较资产权重，不包括现金权重
        if len(current_weights) > len(previous_weights):
            # current_weights包含现金权重，取前n个资产权重
            current_asset_weights = current_weights[:-1]
        else:
            current_asset_weights = current_weights

        # 确保previous_weights维度正确
        if len(previous_weights) != len(current_asset_weights):
            # 如果维度仍然不匹配，用零填充或截断
            if len(previous_weights) < len(current_asset_weights):
                padding = torch.zeros(len(current_asset_weights) - len(previous_weights))
                previous_weights = torch.cat([previous_weights, padding])
            else:
                previous_weights = previous_weights[:len(current_asset_weights)]

        # 权重变化
        weight_changes = torch.abs(current_asset_weights - previous_weights)
        
        # 基础交易成本
        transaction_costs = torch.sum(weight_changes) * self.transaction_cost_rate
        
        # 市场冲击成本（与交易量和波动率相关）
        volatility_proxy = torch.abs(asset_returns)

        # 确保asset_returns维度与weight_changes匹配
        if len(volatility_proxy) != len(weight_changes):
            if len(volatility_proxy) < len(weight_changes):
                padding = torch.zeros(len(weight_changes) - len(volatility_proxy))
                volatility_proxy = torch.cat([volatility_proxy, padding])
            else:
                volatility_proxy = volatility_proxy[:len(weight_changes)]

        impact_costs = torch.sum(weight_changes * volatility_proxy) * self.impact_cost_rate
        
        # 滑点成本
        slippage_costs = torch.sum(weight_changes ** 2) * self.slippage_factor
        
        total_cost = transaction_costs + impact_costs + slippage_costs
        
        return float(total_cost)
    
    def _calculate_liquidity_penalty(self, weights: torch.Tensor,
                                   liquidity_mask: torch.Tensor) -> float:
        """
        计算流动性惩罚

        Args:
            weights: 投资组合权重（包含现金权重）
            liquidity_mask: 流动性掩码（不包含现金）

        Returns:
            流动性惩罚
        """
        # 确保维度匹配：只考虑资产权重，不包括现金权重
        if len(weights) > len(liquidity_mask):
            asset_weights = weights[:-1]  # 移除现金权重
        else:
            asset_weights = weights

        # 确保liquidity_mask维度正确
        if len(liquidity_mask) != len(asset_weights):
            if len(liquidity_mask) < len(asset_weights):
                # 用1填充（假设额外资产是流动的）
                padding = torch.ones(len(asset_weights) - len(liquidity_mask))
                liquidity_mask = torch.cat([liquidity_mask, padding])
            else:
                liquidity_mask = liquidity_mask[:len(asset_weights)]

        # 分配给非流动性资产的权重
        illiquid_weights = asset_weights * (1 - liquidity_mask)
        illiquid_allocation = torch.sum(illiquid_weights)
        
        # 流动性惩罚
        liquidity_penalty = illiquid_allocation * self.liquidity_penalty_scale
        
        # 集中度惩罚（避免过度集中在少数流动性资产）
        liquid_weights = asset_weights * liquidity_mask
        if torch.sum(liquidity_mask) > 0:
            # 计算有效资产数量的倒数作为集中度指标
            effective_assets = torch.sum(liquid_weights > 0.01)  # 权重大于1%的资产
            if effective_assets > 0:
                concentration_penalty = 1.0 / effective_assets * 0.1
                liquidity_penalty += concentration_penalty
        
        return float(liquidity_penalty)
    
    def _update_history(self, portfolio_return: float, portfolio_value: float):
        """更新历史数据"""
        self.returns_history.append(portfolio_return)
        self.portfolio_values_history.append(portfolio_value)
        
        # 限制历史数据长度
        if len(self.returns_history) > self.max_history_length:
            self.returns_history.pop(0)
        if len(self.portfolio_values_history) > self.max_history_length:
            self.portfolio_values_history.pop(0)
    
    def _update_stats(self, return_reward: float, risk_penalty: float, 
                     cost_penalty: float, liquidity_penalty: float, total_reward: float):
        """更新奖励统计信息"""
        self.reward_stats['return_component'].append(return_reward)
        self.reward_stats['risk_component'].append(risk_penalty)
        self.reward_stats['cost_component'].append(cost_penalty)
        self.reward_stats['liquidity_component'].append(liquidity_penalty)
        self.reward_stats['total_reward'].append(total_reward)
        
        # 保持统计数据长度
        max_stats_length = 1000
        for key in self.reward_stats:
            if len(self.reward_stats[key]) > max_stats_length:
                self.reward_stats[key].pop(0)
    
    def get_reward_breakdown(self) -> Dict[str, float]:
        """
        获取最近的奖励分解
        
        Returns:
            奖励组件字典
        """
        if not self.reward_stats['total_reward']:
            return {}
        
        return {
            'return_component': self.reward_stats['return_component'][-1] if self.reward_stats['return_component'] else 0.0,
            'risk_component': self.reward_stats['risk_component'][-1] if self.reward_stats['risk_component'] else 0.0,
            'cost_component': self.reward_stats['cost_component'][-1] if self.reward_stats['cost_component'] else 0.0,
            'liquidity_component': self.reward_stats['liquidity_component'][-1] if self.reward_stats['liquidity_component'] else 0.0,
            'total_reward': self.reward_stats['total_reward'][-1] if self.reward_stats['total_reward'] else 0.0
        }
    
    def get_reward_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        获取奖励统计信息
        
        Returns:
            奖励统计字典
        """
        stats = {}
        
        for component, values in self.reward_stats.items():
            if values:
                stats[component] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'count': len(values)
                }
            else:
                stats[component] = {
                    'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0, 'count': 0
                }
        
        return stats
    
    def reset(self):
        """重置奖励函数状态"""
        self.returns_history.clear()
        self.portfolio_values_history.clear()
        
        # 清空统计信息
        for key in self.reward_stats:
            self.reward_stats[key].clear()
        
        self.logger.info("多目标奖励函数状态已重置")
    
    def update_weights(self, alpha: Optional[float] = None, beta: Optional[float] = None,
                      gamma: Optional[float] = None, delta: Optional[float] = None):
        """
        更新目标权重
        
        Args:
            alpha: 收益权重
            beta: 风险权重
            gamma: 交易成本权重
            delta: 流动性权重
        """
        if alpha is not None:
            self.alpha = alpha
        if beta is not None:
            self.beta = beta
        if gamma is not None:
            self.gamma = gamma
        if delta is not None:
            self.delta = delta
        
        # 确保权重和为1
        total_weight = self.alpha + self.beta + self.gamma + self.delta
        if total_weight != 1.0:
            self.logger.warning(f"权重和不为1: {total_weight}，建议调整权重")
        
        self.logger.info(f"目标权重已更新: α={self.alpha}, β={self.beta}, γ={self.gamma}, δ={self.delta}")


class AdaptiveMultiObjectiveReward(MultiObjectiveReward):
    """
    自适应多目标奖励函数
    
    根据市场条件和投资组合表现动态调整目标权重
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化自适应多目标奖励函数
        
        Args:
            config: 配置参数
        """
        super().__init__(config)
        
        # 自适应参数
        self.adaptation_rate = config.get('adaptation_rate', 0.01)
        self.performance_window = config.get('performance_window', 50)
        
        # 目标性能指标
        self.target_sharpe_ratio = config.get('target_sharpe_ratio', 1.0)
        self.target_max_drawdown = config.get('target_max_drawdown', 0.1)
        
        self.logger.info("自适应多目标奖励函数初始化完成")
    
    def calculate(self, state: np.ndarray, action: np.ndarray, 
                  next_state: np.ndarray, info: Dict[str, Any]) -> float:
        """
        计算自适应多目标奖励
        
        Args:
            state: 当前状态
            action: 执行的动作
            next_state: 下一状态
            info: 额外信息
            
        Returns:
            自适应奖励值
        """
        # 调整权重
        self._adapt_weights()
        
        # 计算奖励
        return super().calculate(state, action, next_state, info)
    
    def _adapt_weights(self):
        """根据历史表现自适应调整权重"""
        if len(self.returns_history) < self.performance_window:
            return
        
        recent_returns = np.array(self.returns_history[-self.performance_window:])
        
        # 计算当前性能指标
        current_sharpe = np.mean(recent_returns) / (np.std(recent_returns) + 1e-8) * np.sqrt(252)
        
        # 计算最大回撤
        recent_values = np.array(self.portfolio_values_history[-self.performance_window:])
        peak = np.maximum.accumulate(recent_values)
        drawdown = (peak - recent_values) / peak
        current_max_drawdown = np.max(drawdown)
        
        # 根据性能调整权重
        sharpe_error = self.target_sharpe_ratio - current_sharpe
        drawdown_error = current_max_drawdown - self.target_max_drawdown
        
        # 调整收益和风险权重
        if sharpe_error > 0:  # 夏普比率低于目标，增加收益权重
            self.alpha += self.adaptation_rate * sharpe_error * 0.1
            self.beta -= self.adaptation_rate * sharpe_error * 0.1
        
        if drawdown_error > 0:  # 回撤高于目标，增加风险权重
            self.beta += self.adaptation_rate * drawdown_error
            self.alpha -= self.adaptation_rate * drawdown_error * 0.5
        
        # 确保权重在合理范围内
        self.alpha = np.clip(self.alpha, 0.1, 0.8)
        self.beta = np.clip(self.beta, 0.1, 0.8)
        self.gamma = np.clip(self.gamma, 0.05, 0.5)
        self.delta = np.clip(self.delta, 0.05, 0.5)
        
        # 重新归一化权重
        total_weight = self.alpha + self.beta + self.gamma + self.delta
        if total_weight > 0:
            self.alpha /= total_weight
            self.beta /= total_weight
            self.gamma /= total_weight
            self.delta /= total_weight

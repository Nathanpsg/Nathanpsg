"""
Portfolio Environment for FlowNetRL
投资组合环境

This module implements a reinforcement learning environment for portfolio management
with realistic market dynamics and transaction costs.
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, Any, Optional, Tuple, List
import logging
from gymnasium import spaces

from ..core.base import BaseEnvironment
from ..models.multi_objective_reward import MultiObjectiveReward

logger = logging.getLogger(__name__)


class PortfolioEnvironment(BaseEnvironment):
    """
    投资组合管理环境
    
    模拟真实的投资组合管理场景，包括市场动态、交易成本和风险约束
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化投资组合环境
        
        Args:
            config: 环境配置
        """
        super().__init__(config)
        
        # 环境参数
        self.n_assets = config.get('n_assets', 10)
        self.lookback_window = config.get('lookback_window', 20)
        self.initial_capital = config.get('initial_capital', 1000000)
        self.max_steps = config.get('max_steps', 252)  # 一年交易日
        
        # 交易成本
        self.transaction_cost_rate = config.get('transaction_cost', 0.001)
        self.impact_cost_rate = config.get('impact_cost', 0.0005)
        
        # 风险约束
        self.max_weight = config.get('max_weight', 0.2)  # 单个资产最大权重
        self.min_weight = config.get('min_weight', 0.0)  # 单个资产最小权重
        self.max_turnover = config.get('max_turnover', 2.0)  # 最大换手率
        
        # 数据相关
        self.data = None
        self.feature_columns = []
        self.return_columns = []
        
        # 状态变量
        self.current_step = 0
        self.portfolio_value = self.initial_capital
        self.portfolio_weights = None
        self.cash_weight = 1.0
        self.returns_history = []
        self.portfolio_history = []
        
        # 奖励函数
        self.reward_function = MultiObjectiveReward(config.get('reward', {}))
        
        # 定义观察和动作空间
        self._setup_spaces()
        
        self.logger.info(f"投资组合环境初始化完成，资产数量: {self.n_assets}")
    
    def _setup_spaces(self):
        """设置观察和动作空间"""
        # 观察空间：特征矩阵 + 当前权重 + 投资组合状态
        # 注意：实际维度会在set_data后确定
        feature_dim = self.lookback_window * 10  # 临时值，会在set_data后更新
        portfolio_state_dim = self.n_assets + 3  # 权重 + 现金权重 + 投资组合价值 + 时间步

        obs_dim = feature_dim + portfolio_state_dim
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # 动作空间：投资组合权重（包括现金）
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.n_assets + 1,), dtype=np.float32
        )
    
    def set_data(self, data: pd.DataFrame, feature_columns: List[str], 
                 return_columns: List[str]):
        """
        设置市场数据
        
        Args:
            data: 市场数据
            feature_columns: 特征列名
            return_columns: 收益率列名
        """
        self.data = data.copy()
        self.feature_columns = feature_columns
        self.return_columns = return_columns
        
        # 验证数据
        if len(self.return_columns) != self.n_assets:
            raise ValueError(f"收益率列数量 ({len(self.return_columns)}) 与资产数量 ({self.n_assets}) 不匹配")
        
        self.logger.info(f"市场数据设置完成，数据长度: {len(data)}")

        # 更新观察空间维度
        self._update_observation_space()
    
    def reset(self) -> np.ndarray:
        """
        重置环境
        
        Returns:
            初始观察
        """
        if self.data is None:
            raise ValueError("请先使用set_data方法设置市场数据")
        
        # 重置状态
        self.current_step = self.lookback_window
        self.portfolio_value = self.initial_capital
        self.portfolio_weights = np.zeros(self.n_assets)
        self.cash_weight = 1.0
        self.returns_history.clear()
        self.portfolio_history.clear()
        
        # 重置奖励函数
        self.reward_function.reset()
        
        # 获取初始观察
        observation = self.get_observation()
        
        self.logger.debug(f"环境已重置，初始观察形状: {observation.shape}")
        
        return observation
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行一步
        
        Args:
            action: 动作（投资组合权重）
            
        Returns:
            (下一观察, 奖励, 是否结束, 信息)
        """
        if self.current_step >= len(self.data) - 1:
            return self.get_observation(), 0.0, True, {'reason': 'data_exhausted'}
        
        # 处理动作
        action = self._process_action(action)
        
        # 计算交易成本
        transaction_costs = self._calculate_transaction_costs(action)
        
        # 更新投资组合权重
        previous_weights = self.portfolio_weights.copy()
        self.portfolio_weights = action[:-1]  # 除去现金权重
        self.cash_weight = action[-1]
        
        # 获取当前收益率
        current_returns = self._get_current_returns()
        
        # 计算投资组合收益
        portfolio_return = np.sum(self.portfolio_weights * current_returns)

        # 检查并处理NaN值
        if np.isnan(portfolio_return) or np.isinf(portfolio_return):
            portfolio_return = 0.0
        
        # 更新投资组合价值
        value_multiplier = 1 + portfolio_return - transaction_costs

        # 检查并处理异常值
        if np.isnan(value_multiplier) or np.isinf(value_multiplier) or value_multiplier <= 0:
            value_multiplier = 1.0  # 保持原值

        self.portfolio_value *= value_multiplier
        
        # 记录历史
        self.returns_history.append(portfolio_return)
        self.portfolio_history.append(self.portfolio_value)
        
        # 计算奖励
        state = self.get_observation()
        info = {
            'portfolio_return': portfolio_return,
            'portfolio_value': self.portfolio_value,
            'previous_weights': previous_weights,
            'asset_returns': current_returns,
            'transaction_costs': transaction_costs,
            'step': self.current_step
        }
        
        reward = self.reward_function.calculate(
            state, action, state, info  # 简化版本，实际应该是前一状态
        )
        
        # 移动到下一步
        self.current_step += 1
        
        # 检查是否结束
        done = (
            self.current_step >= len(self.data) - 1 or
            self.current_step >= self.max_steps or
            self.portfolio_value <= 0.1 * self.initial_capital  # 破产保护
        )
        
        # 获取下一观察
        next_observation = self.get_observation()
        
        # 添加额外信息
        info.update({
            'portfolio_weights': self.portfolio_weights.copy(),
            'cash_weight': self.cash_weight,
            'cumulative_return': (self.portfolio_value / self.initial_capital) - 1,
            'reward_breakdown': self.reward_function.get_reward_breakdown()
        })
        
        return next_observation, reward, done, info
    
    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """
        处理和约束动作
        
        Args:
            action: 原始动作
            
        Returns:
            处理后的动作
        """
        # 确保动作为正数
        action = np.maximum(action, 0)
        
        # 归一化使权重和为1
        action_sum = np.sum(action)
        if action_sum > 0:
            action = action / action_sum
        else:
            # 如果所有权重为0，分配给现金
            action = np.zeros_like(action)
            action[-1] = 1.0
        
        # 应用权重约束
        asset_weights = action[:-1]
        cash_weight = action[-1]
        
        # 限制单个资产权重
        asset_weights = np.clip(asset_weights, self.min_weight, self.max_weight)
        
        # 重新归一化
        total_asset_weight = np.sum(asset_weights)
        if total_asset_weight > 1.0:
            asset_weights = asset_weights / total_asset_weight
            cash_weight = 0.0
        else:
            cash_weight = 1.0 - total_asset_weight
        
        # 检查换手率约束
        if hasattr(self, 'portfolio_weights'):
            turnover = np.sum(np.abs(asset_weights - self.portfolio_weights))
            if turnover > self.max_turnover:
                # 如果换手率过高，减少调整幅度
                adjustment_factor = self.max_turnover / turnover
                asset_weights = (
                    self.portfolio_weights + 
                    adjustment_factor * (asset_weights - self.portfolio_weights)
                )
                cash_weight = 1.0 - np.sum(asset_weights)
        
        return np.concatenate([asset_weights, [cash_weight]])
    
    def _calculate_transaction_costs(self, action: np.ndarray) -> float:
        """
        计算交易成本
        
        Args:
            action: 新的投资组合权重
            
        Returns:
            交易成本比例
        """
        if not hasattr(self, 'portfolio_weights'):
            return 0.0
        
        # 计算权重变化
        new_weights = action[:-1]
        weight_changes = np.abs(new_weights - self.portfolio_weights)
        
        # 基础交易成本
        transaction_cost = np.sum(weight_changes) * self.transaction_cost_rate
        
        # 市场冲击成本（与交易量相关）
        impact_cost = np.sum(weight_changes ** 2) * self.impact_cost_rate
        
        return transaction_cost + impact_cost
    
    def _get_current_returns(self) -> np.ndarray:
        """
        获取当前时间步的资产收益率
        
        Returns:
            资产收益率数组
        """
        if self.current_step >= len(self.data):
            return np.zeros(self.n_assets)
        
        current_data = self.data.iloc[self.current_step]
        returns = np.array([current_data[col] for col in self.return_columns])
        
        return returns
    
    def get_observation(self) -> np.ndarray:
        """
        获取当前观察
        
        Returns:
            观察向量
        """
        if self.data is None or self.current_step < self.lookback_window:
            # 返回零观察
            return np.zeros(self.observation_space.shape[0])
        
        # 获取历史特征数据
        start_idx = max(0, self.current_step - self.lookback_window)
        end_idx = self.current_step
        
        historical_data = self.data.iloc[start_idx:end_idx]
        
        # 提取特征
        features = []
        for col in self.feature_columns:
            if col in historical_data.columns:
                feature_values = historical_data[col].values
                # 填充到固定长度
                if len(feature_values) < self.lookback_window:
                    padding = np.zeros(self.lookback_window - len(feature_values))
                    feature_values = np.concatenate([padding, feature_values])
                features.extend(feature_values)
        
        # 如果特征不足，用零填充
        expected_feature_dim = self.lookback_window * len(self.feature_columns)
        while len(features) < expected_feature_dim:
            features.append(0.0)
        
        features = np.array(features[:expected_feature_dim])
        
        # 投资组合状态
        portfolio_state = np.concatenate([
            self.portfolio_weights if hasattr(self, 'portfolio_weights') else np.zeros(self.n_assets),
            [self.cash_weight],
            [self.portfolio_value / self.initial_capital],  # 归一化的投资组合价值
            [self.current_step / self.max_steps]  # 归一化的时间步
        ])
        
        # 合并观察
        observation = np.concatenate([features, portfolio_state])
        
        return observation.astype(np.float32)

    def _update_observation_space(self):
        """更新观察空间维度"""
        # 获取一个示例观察来确定实际维度
        temp_step = self.current_step
        self.current_step = max(self.lookback_window, 1)

        try:
            sample_obs = self.get_observation()
            actual_dim = len(sample_obs)

            # 更新观察空间
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(actual_dim,), dtype=np.float32
            )

            self.logger.info(f"观察空间已更新，维度: {actual_dim}")
        except:
            # 如果获取观察失败，保持原有空间
            pass
        finally:
            self.current_step = temp_step
    
    def get_portfolio_stats(self) -> Dict[str, float]:
        """
        获取投资组合统计信息
        
        Returns:
            统计信息字典
        """
        if not self.returns_history:
            return {}
        
        returns = np.array(self.returns_history)
        
        stats = {
            'total_return': (self.portfolio_value / self.initial_capital) - 1,
            'annualized_return': np.mean(returns) * 252,
            'volatility': np.std(returns) * np.sqrt(252),
            'sharpe_ratio': np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252),
            'max_drawdown': self._calculate_max_drawdown(),
            'total_steps': len(self.returns_history)
        }
        
        return stats
    
    def _calculate_max_drawdown(self) -> float:
        """计算最大回撤"""
        if not self.portfolio_history:
            return 0.0
        
        values = np.array(self.portfolio_history)
        peak = np.maximum.accumulate(values)
        drawdown = (peak - values) / peak
        
        return np.max(drawdown)
    
    def render(self, mode: str = 'human'):
        """
        渲染环境状态
        
        Args:
            mode: 渲染模式
        """
        if mode == 'human':
            stats = self.get_portfolio_stats()
            print(f"Step: {self.current_step}")
            print(f"Portfolio Value: ${self.portfolio_value:,.2f}")
            print(f"Total Return: {stats.get('total_return', 0):.2%}")
            print(f"Portfolio Weights: {self.portfolio_weights}")
            print(f"Cash Weight: {self.cash_weight:.2%}")
            print("-" * 50)

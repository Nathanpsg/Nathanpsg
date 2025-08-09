"""
Liquidity Constrained Portfolio Environment for FlowNetRL
流动性约束投资组合环境

This module extends the basic portfolio environment with dynamic liquidity constraints
and the FlowNetRL framework integration.
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, Any, Optional, Tuple, List
import logging

from .portfolio_env import PortfolioEnvironment
from ..models.transformer_encoder import TransformerEncoder
from ..models.liquidity_mask import LiquidityMask
from ..data.feature_engineer import FeatureEngineer
from ..data.liquidity_calculator import LiquidityCalculator

logger = logging.getLogger(__name__)


class LiquidityConstrainedEnvironment(PortfolioEnvironment):
    """
    流动性约束投资组合环境
    
    集成FlowNetRL框架的完整环境，包括Transformer编码器、流动性掩码和动态约束
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化流动性约束环境
        
        Args:
            config: 环境配置
        """
        super().__init__(config)
        
        # FlowNetRL组件配置
        self.use_transformer = config.get('use_transformer', True)
        self.use_liquidity_mask = config.get('use_liquidity_mask', True)
        self.use_feature_engineering = config.get('use_feature_engineering', True)
        
        # Transformer编码器
        if self.use_transformer:
            transformer_config = config.get('transformer', {})
            transformer_config.update({
                'input_dim': len(self.feature_columns) if hasattr(self, 'feature_columns') else 64,
                'device': config.get('device', 'cpu')
            })
            self.transformer = TransformerEncoder(transformer_config)
        
        # 流动性掩码
        if self.use_liquidity_mask:
            mask_config = config.get('liquidity_mask', {})
            self.liquidity_mask = LiquidityMask(mask_config)
        
        # 特征工程
        if self.use_feature_engineering:
            feature_config = config.get('feature_engineering', {})
            self.feature_engineer = FeatureEngineer(feature_config)
            self.liquidity_calculator = LiquidityCalculator(feature_config)
        
        # 流动性状态
        self.current_liquidity_mask = None
        self.liquidity_indicators = {}
        
        self.logger.info("流动性约束环境初始化完成")
    
    def set_data(self, data: pd.DataFrame, feature_columns: List[str], 
                 return_columns: List[str]):
        """
        设置市场数据并进行特征工程
        
        Args:
            data: 原始市场数据
            feature_columns: 基础特征列名
            return_columns: 收益率列名
        """
        # 应用特征工程
        if self.use_feature_engineering:
            # 拟合特征工程器
            self.feature_engineer.fit(data)
            self.liquidity_calculator.fit(data)
            
            # 生成特征
            enhanced_data = self.feature_engineer.transform(data)
            enhanced_data = self.liquidity_calculator.transform(enhanced_data)
            
            # 更新特征列名
            feature_columns = self.feature_engineer.get_feature_list()
            
            self.logger.info(f"特征工程完成，新增特征: {len(feature_columns)} 个")
        else:
            enhanced_data = data.copy()
        
        # 调用父类方法
        super().set_data(enhanced_data, feature_columns, return_columns)
        
        # 更新Transformer输入维度
        if self.use_transformer:
            self.transformer.input_dim = len(feature_columns)
            # 重新初始化输入投影层
            self.transformer.input_projection = torch.nn.Linear(
                len(feature_columns), self.transformer.d_model
            )
    
    def reset(self) -> np.ndarray:
        """
        重置环境
        
        Returns:
            初始观察
        """
        # 调用父类重置
        observation = super().reset()
        
        # 重置流动性状态
        self.current_liquidity_mask = None
        self.liquidity_indicators.clear()
        
        return observation
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行一步，包含流动性约束
        
        Args:
            action: 动作（投资组合权重）
            
        Returns:
            (下一观察, 奖励, 是否结束, 信息)
        """
        # 更新流动性掩码
        self._update_liquidity_mask()
        
        # 应用流动性约束到动作
        if self.use_liquidity_mask and self.current_liquidity_mask is not None:
            action = self._apply_liquidity_constraints(action)
        
        # 执行父类步骤
        observation, reward, done, info = super().step(action)
        
        # 添加流动性相关信息
        info.update({
            'liquidity_mask': self.current_liquidity_mask,
            'liquidity_indicators': self.liquidity_indicators.copy(),
            'liquidity_ratio': np.mean(self.current_liquidity_mask) if self.current_liquidity_mask is not None else 1.0
        })
        
        return observation, reward, done, info
    
    def _update_liquidity_mask(self):
        """更新流动性掩码"""
        if not self.use_liquidity_mask:
            return
        
        # 获取当前流动性指标
        self._extract_liquidity_indicators()
        
        # 生成流动性掩码
        if self.liquidity_indicators:
            # 转换为张量
            liquidity_tensors = {}
            for key, value in self.liquidity_indicators.items():
                if isinstance(value, (list, np.ndarray)):
                    liquidity_tensors[key] = torch.FloatTensor(value).unsqueeze(0)
                else:
                    liquidity_tensors[key] = torch.FloatTensor([value]).unsqueeze(0)
            
            # 创建虚拟特征张量（用于掩码生成）
            dummy_features = torch.randn(1, self.n_assets, 64)  # batch_size=1
            
            # 生成掩码
            mask, mask_info = self.liquidity_mask(dummy_features, liquidity_tensors)
            self.current_liquidity_mask = mask.squeeze(0).numpy()  # 移除batch维度
            
            self.logger.debug(f"流动性掩码更新，可交易资产比例: {mask_info['liquidity_ratio']:.2%}")
        else:
            # 如果没有流动性指标，允许所有资产交易
            self.current_liquidity_mask = np.ones(self.n_assets)
    
    def _extract_liquidity_indicators(self):
        """从当前数据中提取流动性指标"""
        if self.current_step >= len(self.data):
            return
        
        current_data = self.data.iloc[self.current_step]
        
        # 提取流动性相关指标
        liquidity_columns = [
            'volume', 'dollar_volume', 'amihud_illiq', 'turnover_rate',
            'liquidity_score', 'spread_proxy', 'volatility'
        ]
        
        self.liquidity_indicators.clear()
        
        for col in liquidity_columns:
            if col in current_data.index:
                # 如果是单个值，扩展为所有资产
                value = current_data[col]
                if np.isscalar(value):
                    self.liquidity_indicators[col] = np.full(self.n_assets, value)
                else:
                    self.liquidity_indicators[col] = np.array(value)
            elif f'{col}_mean' in current_data.index:
                # 使用平均值
                value = current_data[f'{col}_mean']
                self.liquidity_indicators[col] = np.full(self.n_assets, value)
        
        # 如果没有找到流动性指标，使用默认值
        if not self.liquidity_indicators:
            self.liquidity_indicators = {
                'volume': np.full(self.n_assets, 1000000),
                'liquidity_score': np.full(self.n_assets, 0.5)
            }
    
    def _apply_liquidity_constraints(self, action: np.ndarray) -> np.ndarray:
        """
        应用流动性约束到动作
        
        Args:
            action: 原始动作
            
        Returns:
            约束后的动作
        """
        if self.current_liquidity_mask is None:
            return action
        
        # 分离资产权重和现金权重
        asset_weights = action[:-1].copy()
        cash_weight = action[-1]
        
        # 应用流动性掩码
        constrained_weights = self.liquidity_mask.apply_mask(
            torch.FloatTensor(asset_weights).unsqueeze(0),
            torch.FloatTensor(self.current_liquidity_mask).unsqueeze(0),
            renormalize=False
        ).squeeze(0).numpy()
        
        # 计算被约束的权重
        constrained_weight_sum = np.sum(constrained_weights)
        original_weight_sum = np.sum(asset_weights)
        
        # 将被约束的权重转移到现金
        if original_weight_sum > 0:
            weight_reduction = original_weight_sum - constrained_weight_sum
            cash_weight += weight_reduction
        
        # 确保权重和为1
        total_weight = constrained_weight_sum + cash_weight
        if total_weight > 0:
            constrained_weights = constrained_weights / total_weight
            cash_weight = cash_weight / total_weight
        
        return np.concatenate([constrained_weights, [cash_weight]])
    
    def get_observation(self) -> np.ndarray:
        """
        获取增强的观察（包含Transformer编码）
        
        Returns:
            观察向量
        """
        if not self.use_transformer:
            return super().get_observation()
        
        # 获取基础观察
        base_observation = super().get_observation()
        
        # 如果数据不足，返回基础观察
        if self.current_step < self.lookback_window:
            return base_observation
        
        # 准备Transformer输入
        start_idx = max(0, self.current_step - self.lookback_window)
        end_idx = self.current_step
        
        historical_data = self.data.iloc[start_idx:end_idx]
        
        # 构建特征矩阵
        feature_matrix = []
        for col in self.feature_columns:
            if col in historical_data.columns:
                values = historical_data[col].values
                # 填充到固定长度
                if len(values) < self.lookback_window:
                    padding = np.zeros(self.lookback_window - len(values))
                    values = np.concatenate([padding, values])
                feature_matrix.append(values)
        
        if not feature_matrix:
            return base_observation
        
        # 转换为张量
        feature_tensor = torch.FloatTensor(feature_matrix).T.unsqueeze(0)  # [1, seq_len, n_features]
        
        # 通过Transformer编码
        with torch.no_grad():
            encoded_features = self.transformer.encode_sequence(feature_tensor)
            encoded_features = encoded_features.squeeze(0).numpy()  # 移除batch维度
        
        # 合并编码特征和投资组合状态
        portfolio_state = np.concatenate([
            self.portfolio_weights if hasattr(self, 'portfolio_weights') else np.zeros(self.n_assets),
            [self.cash_weight],
            [self.portfolio_value / self.initial_capital],
            [self.current_step / self.max_steps]
        ])
        
        # 如果有流动性掩码，添加到观察中（但要确保维度一致）
        if self.current_liquidity_mask is not None and len(self.current_liquidity_mask) == self.n_assets:
            portfolio_state = np.concatenate([portfolio_state, self.current_liquidity_mask])

        enhanced_observation = np.concatenate([encoded_features, portfolio_state])
        
        return enhanced_observation.astype(np.float32)
    
    def get_liquidity_stats(self) -> Dict[str, Any]:
        """
        获取流动性统计信息
        
        Returns:
            流动性统计字典
        """
        if not self.use_liquidity_mask:
            return {}
        
        stats = {
            'current_liquidity_ratio': np.mean(self.current_liquidity_mask) if self.current_liquidity_mask is not None else 1.0,
            'liquidity_indicators': self.liquidity_indicators.copy(),
            'mask_statistics': self.liquidity_mask.get_mask_statistics() if hasattr(self.liquidity_mask, 'get_mask_statistics') else {}
        }
        
        return stats
    
    def get_enhanced_portfolio_stats(self) -> Dict[str, Any]:
        """
        获取增强的投资组合统计信息
        
        Returns:
            增强统计信息字典
        """
        # 获取基础统计
        base_stats = self.get_portfolio_stats()
        
        # 添加流动性统计
        liquidity_stats = self.get_liquidity_stats()
        
        # 添加奖励分解
        reward_stats = self.reward_function.get_reward_statistics()
        
        enhanced_stats = {
            **base_stats,
            'liquidity': liquidity_stats,
            'reward_breakdown': reward_stats
        }
        
        return enhanced_stats
    
    def render(self, mode: str = 'human'):
        """
        渲染增强的环境状态
        
        Args:
            mode: 渲染模式
        """
        if mode == 'human':
            # 调用父类渲染
            super().render(mode)
            
            # 添加流动性信息
            if self.current_liquidity_mask is not None:
                liquidity_ratio = np.mean(self.current_liquidity_mask)
                print(f"Liquidity Ratio: {liquidity_ratio:.2%}")
                print(f"Tradable Assets: {np.sum(self.current_liquidity_mask > 0.5)}/{self.n_assets}")
            
            # 添加奖励分解
            reward_breakdown = self.reward_function.get_reward_breakdown()
            if reward_breakdown:
                print("Reward Breakdown:")
                for component, value in reward_breakdown.items():
                    print(f"  {component}: {value:.4f}")
            
            print("=" * 50)

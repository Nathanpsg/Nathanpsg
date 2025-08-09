"""
Liquidity Mask for FlowNetRL
流动性掩码模块

This module implements the dynamic liquidity masking mechanism that filters out
illiquid stocks based on multiple liquidity criteria.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import logging

from ..core.base import BaseModel

logger = logging.getLogger(__name__)


class LiquidityMask(BaseModel):
    """
    动态流动性掩码
    
    根据多个流动性指标动态生成掩码，过滤掉流动性不足的股票
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化流动性掩码
        
        Args:
            config: 掩码配置
        """
        super().__init__(config)
        
        # 流动性阈值配置
        self.thresholds = {
            'volume_threshold': config.get('volume_threshold', 1000000),
            'amihud_threshold': config.get('amihud_threshold', 0.01),
            'volatility_threshold': config.get('volatility_threshold', 0.05),
            'turnover_threshold': config.get('turnover_threshold', 0.01),
            'liquidity_score_threshold': config.get('liquidity_score_threshold', 0.3)
        }
        
        # 掩码策略
        self.mask_strategy = config.get('mask_strategy', 'hard')  # hard, soft, learned
        self.temperature = config.get('temperature', 1.0)  # 软掩码温度参数
        
        # 特征权重（用于学习型掩码）
        if self.mask_strategy == 'learned':
            self.feature_dim = config.get('feature_dim', 64)
            self.hidden_dim = config.get('hidden_dim', 128)
            
            # 流动性评分网络
            self.liquidity_scorer = nn.Sequential(
                nn.Linear(self.feature_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(self.hidden_dim // 2, 1),
                nn.Sigmoid()
            )
        
        # 掩码统计
        self.mask_stats = {
            'total_masks': 0,
            'avg_liquidity_ratio': 0.0,
            'min_liquidity_ratio': 1.0,
            'max_liquidity_ratio': 0.0
        }
        
        self.logger.info(f"流动性掩码初始化完成，策略: {self.mask_strategy}")
    
    def forward(self, features: torch.Tensor, liquidity_indicators: Optional[Dict[str, torch.Tensor]] = None,
                **kwargs) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        生成流动性掩码
        
        Args:
            features: 输入特征 [batch_size, n_assets, feature_dim]
            liquidity_indicators: 流动性指标字典
            
        Returns:
            (掩码张量, 掩码信息)
        """
        batch_size, n_assets, _ = features.size()
        device = features.device
        
        if self.mask_strategy == 'hard':
            mask, mask_info = self._generate_hard_mask(features, liquidity_indicators)
        elif self.mask_strategy == 'soft':
            mask, mask_info = self._generate_soft_mask(features, liquidity_indicators)
        elif self.mask_strategy == 'learned':
            mask, mask_info = self._generate_learned_mask(features)
        else:
            # 默认不掩码
            mask = torch.ones(batch_size, n_assets, device=device)
            mask_info = {'liquidity_ratio': 1.0, 'masked_assets': 0}
        
        # 更新统计信息
        self._update_stats(mask_info)
        
        return mask, mask_info
    
    def _generate_hard_mask(self, features: torch.Tensor, 
                           liquidity_indicators: Optional[Dict[str, torch.Tensor]] = None
                           ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        生成硬掩码（二进制）
        
        Args:
            features: 输入特征
            liquidity_indicators: 流动性指标
            
        Returns:
            (掩码, 掩码信息)
        """
        batch_size, n_assets, _ = features.size()
        device = features.device
        
        # 初始化掩码为全True
        mask = torch.ones(batch_size, n_assets, device=device, dtype=torch.bool)
        
        if liquidity_indicators is None:
            # 如果没有流动性指标，返回全True掩码
            return mask.float(), {'liquidity_ratio': 1.0, 'masked_assets': 0}
        
        # 应用各种流动性阈值
        criteria_met = []
        
        # 成交量阈值
        if 'volume' in liquidity_indicators:
            volume_mask = liquidity_indicators['volume'] >= self.thresholds['volume_threshold']
            mask &= volume_mask
            criteria_met.append('volume')
        
        # Amihud流动性阈值
        if 'amihud_illiq' in liquidity_indicators:
            amihud_mask = liquidity_indicators['amihud_illiq'] <= self.thresholds['amihud_threshold']
            mask &= amihud_mask
            criteria_met.append('amihud')
        
        # 波动率阈值
        if 'volatility' in liquidity_indicators:
            volatility_mask = liquidity_indicators['volatility'] <= self.thresholds['volatility_threshold']
            mask &= volatility_mask
            criteria_met.append('volatility')
        
        # 换手率阈值
        if 'turnover_rate' in liquidity_indicators:
            turnover_mask = liquidity_indicators['turnover_rate'] >= self.thresholds['turnover_threshold']
            mask &= turnover_mask
            criteria_met.append('turnover')
        
        # 综合流动性得分阈值
        if 'liquidity_score' in liquidity_indicators:
            score_mask = liquidity_indicators['liquidity_score'] >= self.thresholds['liquidity_score_threshold']
            mask &= score_mask
            criteria_met.append('liquidity_score')
        
        # 计算掩码统计
        liquidity_ratio = mask.float().mean().item()
        masked_assets = (mask == 0).sum().item()
        
        mask_info = {
            'liquidity_ratio': liquidity_ratio,
            'masked_assets': masked_assets,
            'criteria_applied': criteria_met,
            'mask_type': 'hard'
        }
        
        return mask.float(), mask_info
    
    def _generate_soft_mask(self, features: torch.Tensor,
                           liquidity_indicators: Optional[Dict[str, torch.Tensor]] = None
                           ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        生成软掩码（连续值）
        
        Args:
            features: 输入特征
            liquidity_indicators: 流动性指标
            
        Returns:
            (掩码, 掩码信息)
        """
        batch_size, n_assets, _ = features.size()
        device = features.device
        
        if liquidity_indicators is None:
            mask = torch.ones(batch_size, n_assets, device=device)
            return mask, {'liquidity_ratio': 1.0, 'masked_assets': 0}
        
        # 计算各个流动性指标的软得分
        scores = []
        
        # 成交量得分
        if 'volume' in liquidity_indicators:
            volume_score = torch.sigmoid(
                (liquidity_indicators['volume'] - self.thresholds['volume_threshold']) / 
                (self.thresholds['volume_threshold'] * 0.1) / self.temperature
            )
            scores.append(volume_score)
        
        # Amihud流动性得分（越小越好）
        if 'amihud_illiq' in liquidity_indicators:
            amihud_score = torch.sigmoid(
                (self.thresholds['amihud_threshold'] - liquidity_indicators['amihud_illiq']) / 
                (self.thresholds['amihud_threshold'] * 0.1) / self.temperature
            )
            scores.append(amihud_score)
        
        # 波动率得分（越小越好）
        if 'volatility' in liquidity_indicators:
            volatility_score = torch.sigmoid(
                (self.thresholds['volatility_threshold'] - liquidity_indicators['volatility']) / 
                (self.thresholds['volatility_threshold'] * 0.1) / self.temperature
            )
            scores.append(volatility_score)
        
        # 换手率得分
        if 'turnover_rate' in liquidity_indicators:
            turnover_score = torch.sigmoid(
                (liquidity_indicators['turnover_rate'] - self.thresholds['turnover_threshold']) / 
                (self.thresholds['turnover_threshold'] * 0.1) / self.temperature
            )
            scores.append(turnover_score)
        
        # 综合流动性得分
        if 'liquidity_score' in liquidity_indicators:
            score = torch.sigmoid(
                (liquidity_indicators['liquidity_score'] - self.thresholds['liquidity_score_threshold']) / 
                0.1 / self.temperature
            )
            scores.append(score)
        
        # 计算综合软掩码
        if scores:
            mask = torch.stack(scores, dim=-1).mean(dim=-1)
        else:
            mask = torch.ones(batch_size, n_assets, device=device)
        
        # 计算等效的流动性比例
        liquidity_ratio = mask.mean().item()
        masked_assets = (mask < 0.5).sum().item()  # 软阈值
        
        mask_info = {
            'liquidity_ratio': liquidity_ratio,
            'masked_assets': masked_assets,
            'mask_type': 'soft',
            'temperature': self.temperature
        }
        
        return mask, mask_info
    
    def _generate_learned_mask(self, features: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        生成学习型掩码
        
        Args:
            features: 输入特征
            
        Returns:
            (掩码, 掩码信息)
        """
        batch_size, n_assets, feature_dim = features.size()
        
        # 通过神经网络预测流动性得分
        liquidity_scores = self.liquidity_scorer(features)  # [batch_size, n_assets, 1]
        liquidity_scores = liquidity_scores.squeeze(-1)  # [batch_size, n_assets]
        
        # 生成软掩码
        mask = liquidity_scores
        
        # 计算统计信息
        liquidity_ratio = mask.mean().item()
        masked_assets = (mask < 0.5).sum().item()
        
        mask_info = {
            'liquidity_ratio': liquidity_ratio,
            'masked_assets': masked_assets,
            'mask_type': 'learned',
            'avg_score': liquidity_scores.mean().item(),
            'min_score': liquidity_scores.min().item(),
            'max_score': liquidity_scores.max().item()
        }
        
        return mask, mask_info
    
    def apply_mask(self, weights: torch.Tensor, mask: torch.Tensor, 
                   renormalize: bool = True) -> torch.Tensor:
        """
        将掩码应用到投资组合权重
        
        Args:
            weights: 原始权重 [batch_size, n_assets]
            mask: 流动性掩码 [batch_size, n_assets]
            renormalize: 是否重新归一化权重
            
        Returns:
            掩码后的权重
        """
        # 应用掩码
        masked_weights = weights * mask
        
        if renormalize:
            # 重新归一化权重
            weight_sum = masked_weights.sum(dim=-1, keepdim=True)
            # 避免除零
            weight_sum = torch.clamp(weight_sum, min=1e-8)
            masked_weights = masked_weights / weight_sum
        
        return masked_weights
    
    def get_liquidity_penalty(self, weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        计算流动性惩罚项
        
        Args:
            weights: 投资组合权重
            mask: 流动性掩码
            
        Returns:
            流动性惩罚
        """
        # 计算分配给非流动性资产的权重比例
        illiquid_weight = weights * (1 - mask)
        penalty = illiquid_weight.sum(dim=-1)
        
        return penalty
    
    def _update_stats(self, mask_info: Dict[str, Any]):
        """更新掩码统计信息"""
        self.mask_stats['total_masks'] += 1
        
        liquidity_ratio = mask_info['liquidity_ratio']
        
        # 更新平均值
        alpha = 0.1  # 指数移动平均的权重
        self.mask_stats['avg_liquidity_ratio'] = (
            alpha * liquidity_ratio + 
            (1 - alpha) * self.mask_stats['avg_liquidity_ratio']
        )
        
        # 更新最小值和最大值
        self.mask_stats['min_liquidity_ratio'] = min(
            self.mask_stats['min_liquidity_ratio'], liquidity_ratio
        )
        self.mask_stats['max_liquidity_ratio'] = max(
            self.mask_stats['max_liquidity_ratio'], liquidity_ratio
        )
    
    def get_mask_statistics(self) -> Dict[str, Any]:
        """获取掩码统计信息"""
        return self.mask_stats.copy()
    
    def set_thresholds(self, new_thresholds: Dict[str, float]):
        """
        更新流动性阈值
        
        Args:
            new_thresholds: 新的阈值字典
        """
        self.thresholds.update(new_thresholds)
        self.logger.info(f"流动性阈值已更新: {new_thresholds}")
    
    def set_temperature(self, temperature: float):
        """
        设置软掩码温度参数
        
        Args:
            temperature: 温度参数
        """
        self.temperature = temperature
        self.logger.info(f"软掩码温度参数设置为: {temperature}")


class AdaptiveLiquidityMask(LiquidityMask):
    """
    自适应流动性掩码
    
    根据市场条件动态调整流动性阈值
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化自适应流动性掩码
        
        Args:
            config: 配置参数
        """
        super().__init__(config)
        
        # 自适应参数
        self.adaptation_rate = config.get('adaptation_rate', 0.01)
        self.target_liquidity_ratio = config.get('target_liquidity_ratio', 0.7)
        self.min_threshold_scale = config.get('min_threshold_scale', 0.1)
        self.max_threshold_scale = config.get('max_threshold_scale', 10.0)
        
        # 阈值缩放因子
        self.threshold_scales = {key: 1.0 for key in self.thresholds.keys()}
        
        self.logger.info("自适应流动性掩码初始化完成")
    
    def forward(self, features: torch.Tensor, liquidity_indicators: Optional[Dict[str, torch.Tensor]] = None,
                **kwargs) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        生成自适应流动性掩码
        
        Args:
            features: 输入特征
            liquidity_indicators: 流动性指标
            
        Returns:
            (掩码, 掩码信息)
        """
        # 调整阈值
        if liquidity_indicators is not None:
            self._adapt_thresholds(liquidity_indicators)
        
        # 生成掩码
        mask, mask_info = super().forward(features, liquidity_indicators, **kwargs)
        
        # 添加自适应信息
        mask_info['threshold_scales'] = self.threshold_scales.copy()
        mask_info['adapted_thresholds'] = {
            key: threshold * self.threshold_scales[key] 
            for key, threshold in self.thresholds.items()
        }
        
        return mask, mask_info
    
    def _adapt_thresholds(self, liquidity_indicators: Dict[str, torch.Tensor]):
        """
        自适应调整阈值
        
        Args:
            liquidity_indicators: 流动性指标
        """
        # 计算当前流动性比例
        current_ratio = self._estimate_liquidity_ratio(liquidity_indicators)
        
        # 计算调整方向
        ratio_error = current_ratio - self.target_liquidity_ratio
        
        # 调整阈值缩放因子
        for key in self.threshold_scales.keys():
            if key in liquidity_indicators:
                # 如果流动性比例太低，放松阈值；如果太高，收紧阈值
                adjustment = -ratio_error * self.adaptation_rate
                
                # 更新缩放因子
                self.threshold_scales[key] *= (1 + adjustment)
                
                # 限制缩放因子范围
                self.threshold_scales[key] = np.clip(
                    self.threshold_scales[key],
                    self.min_threshold_scale,
                    self.max_threshold_scale
                )
    
    def _estimate_liquidity_ratio(self, liquidity_indicators: Dict[str, torch.Tensor]) -> float:
        """
        估计当前流动性比例
        
        Args:
            liquidity_indicators: 流动性指标
            
        Returns:
            估计的流动性比例
        """
        # 使用当前阈值快速估计流动性比例
        mask = torch.ones_like(list(liquidity_indicators.values())[0], dtype=torch.bool)
        
        for key, indicator in liquidity_indicators.items():
            if key in self.thresholds:
                threshold = self.thresholds[key] * self.threshold_scales[key]
                
                if key in ['amihud_illiq', 'volatility']:
                    # 越小越好的指标
                    mask &= indicator <= threshold
                else:
                    # 越大越好的指标
                    mask &= indicator >= threshold
        
        return mask.float().mean().item()

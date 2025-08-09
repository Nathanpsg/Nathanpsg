"""
Liquidity Calculator for FlowNetRL
流动性计算器

This module implements various liquidity metrics and the dynamic liquidity masking
mechanism for the FlowNetRL framework.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
import logging
from ..core.base import BaseDataProcessor

logger = logging.getLogger(__name__)


class LiquidityCalculator(BaseDataProcessor):
    """
    流动性计算器
    
    计算各种流动性指标并生成动态流动性掩码
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化流动性计算器
        
        Args:
            config: 流动性计算配置
        """
        super().__init__(config)
        
        # 基础列配置
        self.price_columns = {
            'open': config.get('open_column', 'open'),
            'high': config.get('high_column', 'high'),
            'low': config.get('low_column', 'low'),
            'close': config.get('close_column', 'close'),
            'volume': config.get('volume_column', 'volume')
        }
        
        # 流动性阈值
        self.thresholds = {
            'volume_threshold': config.get('volume_threshold', 1000000),
            'amihud_threshold': config.get('amihud_threshold', 0.01),
            'volatility_threshold': config.get('volatility_threshold', 0.05),
            'turnover_threshold': config.get('turnover_threshold', 0.01)
        }
        
        # 计算窗口
        self.windows = {
            'short_window': config.get('short_window', 5),
            'medium_window': config.get('medium_window', 20),
            'long_window': config.get('long_window', 60)
        }
        
        # 生成的流动性指标
        self.liquidity_metrics = []
    
    def fit(self, data: pd.DataFrame) -> 'LiquidityCalculator':
        """
        拟合流动性计算器
        
        Args:
            data: 训练数据
            
        Returns:
            自身
        """
        self.logger.info("流动性计算器拟合完成（无需训练）")
        self.is_fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算流动性指标
        
        Args:
            data: 输入数据
            
        Returns:
            包含流动性指标的数据
        """
        self.logger.info(f"开始计算流动性指标，输入数据形状: {data.shape}")
        
        # 复制数据
        data_with_liquidity = data.copy()
        
        # 验证必要列
        self._validate_columns(data_with_liquidity)
        
        # 计算基础流动性指标
        data_with_liquidity = self._calculate_amihud_illiquidity(data_with_liquidity)
        data_with_liquidity = self._calculate_bid_ask_spread_proxy(data_with_liquidity)
        data_with_liquidity = self._calculate_volume_metrics(data_with_liquidity)
        data_with_liquidity = self._calculate_price_impact(data_with_liquidity)
        data_with_liquidity = self._calculate_turnover_metrics(data_with_liquidity)
        
        # 计算综合流动性得分
        data_with_liquidity = self._calculate_liquidity_score(data_with_liquidity)
        
        # 生成流动性掩码
        data_with_liquidity = self._generate_liquidity_mask(data_with_liquidity)
        
        # 清理数据
        data_with_liquidity = self._clean_liquidity_data(data_with_liquidity)
        
        self.logger.info(f"流动性指标计算完成，输出数据形状: {data_with_liquidity.shape}")
        self.logger.info(f"生成流动性指标: {len(self.liquidity_metrics)} 个")
        
        return data_with_liquidity
    
    def _validate_columns(self, data: pd.DataFrame):
        """验证必要的列是否存在"""
        missing_columns = []
        for col_name, col_key in self.price_columns.items():
            if col_key not in data.columns:
                missing_columns.append(col_key)
        
        if missing_columns:
            raise ValueError(f"缺少必要的列: {missing_columns}")
    
    def _calculate_amihud_illiquidity(self, data: pd.DataFrame) -> pd.DataFrame:
        """计算Amihud非流动性指标"""
        close_col = self.price_columns['close']
        volume_col = self.price_columns['volume']
        
        # 日收益率的绝对值
        abs_return = np.abs(np.log(data[close_col] / data[close_col].shift(1)))
        
        # Amihud非流动性比率 (ILLIQ)
        # ILLIQ = |Return| / (Volume * Price)
        data['amihud_illiq'] = abs_return / (data[volume_col] * data[close_col])
        
        # 不同窗口的平均Amihud指标
        for window_name, window_size in self.windows.items():
            data[f'amihud_illiq_{window_name}'] = data['amihud_illiq'].rolling(window=window_size).mean()
        
        # Amihud流动性指标（非流动性的倒数）
        data['amihud_liquidity'] = 1 / (1 + data['amihud_illiq'])
        
        self.liquidity_metrics.extend([
            'amihud_illiq', 'amihud_liquidity',
            'amihud_illiq_short_window', 'amihud_illiq_medium_window', 'amihud_illiq_long_window'
        ])
        
        return data
    
    def _calculate_bid_ask_spread_proxy(self, data: pd.DataFrame) -> pd.DataFrame:
        """计算买卖价差代理指标"""
        high_col = self.price_columns['high']
        low_col = self.price_columns['low']
        close_col = self.price_columns['close']
        
        # 使用高低价差作为买卖价差的代理
        data['spread_proxy'] = (data[high_col] - data[low_col]) / data[close_col]
        
        # 滚动平均价差
        for window_name, window_size in self.windows.items():
            data[f'spread_proxy_{window_name}'] = data['spread_proxy'].rolling(window=window_size).mean()
        
        # Roll's价差估计（基于序列相关性）
        returns = np.log(data[close_col] / data[close_col].shift(1))
        for window_size in [20, 60]:
            # 计算一阶自相关系数
            autocorr = returns.rolling(window=window_size).apply(
                lambda x: np.corrcoef(x[:-1], x[1:])[0, 1] if len(x) > 1 else 0
            )
            # Roll's估计：spread = 2 * sqrt(-autocorr * variance)
            variance = returns.rolling(window=window_size).var()
            data[f'roll_spread_{window_size}d'] = 2 * np.sqrt(np.maximum(-autocorr * variance, 0))
        
        self.liquidity_metrics.extend([
            'spread_proxy', 'spread_proxy_short_window', 'spread_proxy_medium_window', 'spread_proxy_long_window',
            'roll_spread_20d', 'roll_spread_60d'
        ])
        
        return data
    
    def _calculate_volume_metrics(self, data: pd.DataFrame) -> pd.DataFrame:
        """计算成交量相关指标"""
        volume_col = self.price_columns['volume']
        close_col = self.price_columns['close']
        
        # 成交金额
        data['dollar_volume'] = data[volume_col] * data[close_col]
        
        # 相对成交量（与历史平均的比较）
        for window_name, window_size in self.windows.items():
            volume_ma = data[volume_col].rolling(window=window_size).mean()
            data[f'relative_volume_{window_name}'] = data[volume_col] / volume_ma
            
            dollar_volume_ma = data['dollar_volume'].rolling(window=window_size).mean()
            data[f'relative_dollar_volume_{window_name}'] = data['dollar_volume'] / dollar_volume_ma
        
        # 成交量波动率
        volume_returns = np.log(data[volume_col] / data[volume_col].shift(1))
        data['volume_volatility'] = volume_returns.rolling(window=20).std()
        
        # 价量关系指标
        price_change = data[close_col].pct_change()
        volume_change = data[volume_col].pct_change()
        
        # 价量相关性
        for window_size in [10, 20]:
            data[f'price_volume_corr_{window_size}d'] = price_change.rolling(window=window_size).corr(volume_change)
        
        self.liquidity_metrics.extend([
            'dollar_volume', 'volume_volatility',
            'relative_volume_short_window', 'relative_volume_medium_window', 'relative_volume_long_window',
            'relative_dollar_volume_short_window', 'relative_dollar_volume_medium_window', 'relative_dollar_volume_long_window',
            'price_volume_corr_10d', 'price_volume_corr_20d'
        ])
        
        return data
    
    def _calculate_price_impact(self, data: pd.DataFrame) -> pd.DataFrame:
        """计算价格冲击指标"""
        close_col = self.price_columns['close']
        volume_col = self.price_columns['volume']
        
        # 价格变化
        price_change = data[close_col].pct_change()
        
        # Kyle's Lambda（价格冲击系数）
        # 使用滚动回归估计价格变化对成交量的敏感性
        for window_size in [20, 60]:
            # 简化的价格冲击估计：价格变化的标准差 / 成交量的平均值
            price_vol = price_change.rolling(window=window_size).std()
            volume_mean = data[volume_col].rolling(window=window_size).mean()
            data[f'price_impact_{window_size}d'] = price_vol / np.sqrt(volume_mean)
        
        # 价格反转指标（流动性的反向指标）
        # 计算价格在大成交量后的反转程度
        high_volume = data[volume_col] > data[volume_col].rolling(window=20).quantile(0.8)
        data['post_volume_reversal'] = np.where(
            high_volume.shift(1),
            -price_change * price_change.shift(-1),  # 反转程度
            0
        )
        
        self.liquidity_metrics.extend([
            'price_impact_20d', 'price_impact_60d', 'post_volume_reversal'
        ])
        
        return data
    
    def _calculate_turnover_metrics(self, data: pd.DataFrame) -> pd.DataFrame:
        """计算换手率指标"""
        volume_col = self.price_columns['volume']
        
        # 如果有流通股本数据
        if 'shares_outstanding' in data.columns:
            data['turnover_rate'] = data[volume_col] / data['shares_outstanding']
        else:
            # 使用成交量的相对变化作为换手率代理
            volume_ma = data[volume_col].rolling(window=60).mean()
            data['turnover_rate'] = data[volume_col] / volume_ma
        
        # 不同窗口的平均换手率
        for window_name, window_size in self.windows.items():
            data[f'turnover_rate_{window_name}'] = data['turnover_rate'].rolling(window=window_size).mean()
        
        # 换手率波动性
        data['turnover_volatility'] = data['turnover_rate'].rolling(window=20).std()
        
        self.liquidity_metrics.extend([
            'turnover_rate', 'turnover_volatility',
            'turnover_rate_short_window', 'turnover_rate_medium_window', 'turnover_rate_long_window'
        ])
        
        return data
    
    def _calculate_liquidity_score(self, data: pd.DataFrame) -> pd.DataFrame:
        """计算综合流动性得分"""
        # 标准化各个流动性指标
        indicators = {
            'amihud': 1 / (1 + data['amihud_illiq_medium_window']),  # 越小越好，取倒数
            'spread': 1 / (1 + data['spread_proxy_medium_window']),   # 越小越好，取倒数
            'volume': data['relative_volume_medium_window'],          # 越大越好
            'turnover': data['turnover_rate_medium_window']           # 越大越好
        }
        
        # 计算综合得分（等权重）
        liquidity_score = 0
        valid_indicators = 0
        
        for name, indicator in indicators.items():
            if not indicator.isna().all():
                # 标准化到0-1范围
                indicator_norm = (indicator - indicator.min()) / (indicator.max() - indicator.min())
                liquidity_score += indicator_norm.fillna(0)
                valid_indicators += 1
        
        if valid_indicators > 0:
            data['liquidity_score'] = liquidity_score / valid_indicators
        else:
            data['liquidity_score'] = 0.5  # 默认中等流动性
        
        self.liquidity_metrics.append('liquidity_score')
        
        return data
    
    def _generate_liquidity_mask(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成动态流动性掩码"""
        # 初始化掩码为True（可交易）
        mask = pd.Series(True, index=data.index)
        
        # 应用各种流动性阈值
        if 'dollar_volume' in data.columns:
            mask &= data['dollar_volume'] >= self.thresholds['volume_threshold']
        
        if 'amihud_illiq_medium_window' in data.columns:
            mask &= data['amihud_illiq_medium_window'] <= self.thresholds['amihud_threshold']
        
        if 'spread_proxy_medium_window' in data.columns:
            mask &= data['spread_proxy_medium_window'] <= self.thresholds['volatility_threshold']
        
        if 'turnover_rate_medium_window' in data.columns:
            mask &= data['turnover_rate_medium_window'] >= self.thresholds['turnover_threshold']
        
        # 综合流动性得分阈值
        if 'liquidity_score' in data.columns:
            liquidity_threshold = 0.3  # 可配置
            mask &= data['liquidity_score'] >= liquidity_threshold
        
        data['liquidity_mask'] = mask.astype(int)
        
        # 计算流动性统计
        liquidity_ratio = mask.mean()
        self.logger.info(f"流动性掩码生成完成，可交易比例: {liquidity_ratio:.2%}")
        
        self.liquidity_metrics.append('liquidity_mask')
        
        return data
    
    def _clean_liquidity_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """清理流动性数据"""
        # 替换无穷大值
        for metric in self.liquidity_metrics:
            if metric in data.columns:
                data[metric] = data[metric].replace([np.inf, -np.inf], np.nan)
        
        # 前向填充
        data = data.fillna(method='ffill')
        
        # 剩余NaN用合理默认值填充
        defaults = {
            'liquidity_score': 0.5,
            'liquidity_mask': 0,
            'amihud_liquidity': 0.5,
            'turnover_rate': 0.01
        }
        
        for metric, default_value in defaults.items():
            if metric in data.columns:
                data[metric] = data[metric].fillna(default_value)
        
        return data
    
    def get_liquidity_metrics(self) -> List[str]:
        """获取生成的流动性指标列表"""
        return self.liquidity_metrics.copy()
    
    def get_liquidity_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """获取流动性摘要统计"""
        if 'liquidity_mask' not in data.columns:
            return {}
        
        summary = {
            'total_observations': len(data),
            'liquid_observations': data['liquidity_mask'].sum(),
            'liquidity_ratio': data['liquidity_mask'].mean(),
            'avg_liquidity_score': data.get('liquidity_score', pd.Series()).mean(),
            'avg_amihud_illiq': data.get('amihud_illiq', pd.Series()).mean(),
            'avg_turnover_rate': data.get('turnover_rate', pd.Series()).mean()
        }
        
        return summary

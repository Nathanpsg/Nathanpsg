"""
Feature Engineering for FlowNetRL
特征工程模块

This module implements comprehensive feature engineering for stock market data,
including technical indicators, fundamental features, and liquidity metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
import logging

# 尝试导入技术指标库
try:
    import ta
    HAS_TA = True
except ImportError:
    HAS_TA = False
    print("Warning: 'ta' library not found, some technical indicators may not be available")

try:
    import pandas_ta as pta
    HAS_PANDAS_TA = True
except ImportError:
    HAS_PANDAS_TA = False
    print("Warning: 'pandas_ta' library not found, some technical indicators may not be available")

from ..core.base import BaseDataProcessor

logger = logging.getLogger(__name__)


class FeatureEngineer(BaseDataProcessor):
    """
    FlowNetRL特征工程器
    
    负责生成技术指标、基本面特征和流动性指标
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化特征工程器
        
        Args:
            config: 特征工程配置
        """
        super().__init__(config)
        
        # 基础价格列
        self.price_columns = {
            'open': config.get('open_column', 'open'),
            'high': config.get('high_column', 'high'),
            'low': config.get('low_column', 'low'),
            'close': config.get('close_column', 'close'),
            'volume': config.get('volume_column', 'volume')
        }
        
        # 特征配置
        self.features_config = config.get('features', {})
        
        # 生成的特征列表
        self.generated_features = []
    
    def fit(self, data: pd.DataFrame) -> 'FeatureEngineer':
        """
        拟合特征工程器
        
        Args:
            data: 训练数据
            
        Returns:
            自身
        """
        self.logger.info("特征工程器拟合完成（无需训练）")
        self.is_fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成特征
        
        Args:
            data: 输入数据
            
        Returns:
            包含新特征的数据
        """
        self.logger.info(f"开始特征工程，输入数据形状: {data.shape}")
        
        # 复制数据
        data_with_features = data.copy()
        
        # 验证必要列是否存在
        self._validate_columns(data_with_features)
        
        # 生成基础特征
        if self.features_config.get('log_returns', True):
            data_with_features = self._add_log_returns(data_with_features)
        
        if self.features_config.get('volatility', True):
            data_with_features = self._add_volatility_features(data_with_features)
        
        # 生成技术指标
        if self.features_config.get('rsi_period'):
            data_with_features = self._add_rsi(data_with_features)
        
        if self.features_config.get('ma_periods'):
            data_with_features = self._add_moving_averages(data_with_features)
        
        if self.features_config.get('macd_params'):
            data_with_features = self._add_macd(data_with_features)
        
        # 生成流动性特征
        if self.features_config.get('amihud_liquidity', True):
            data_with_features = self._add_amihud_liquidity(data_with_features)
        
        if self.features_config.get('turnover_rate', True):
            data_with_features = self._add_turnover_rate(data_with_features)
        
        # 生成价格特征
        data_with_features = self._add_price_features(data_with_features)
        
        # 处理无穷大和NaN值
        data_with_features = self._clean_features(data_with_features)
        
        self.logger.info(f"特征工程完成，输出数据形状: {data_with_features.shape}")
        self.logger.info(f"新增特征: {len(self.generated_features)} 个")
        
        return data_with_features
    
    def _validate_columns(self, data: pd.DataFrame):
        """验证必要的列是否存在"""
        missing_columns = []
        for col_name, col_key in self.price_columns.items():
            if col_key not in data.columns:
                missing_columns.append(col_key)
        
        if missing_columns:
            raise ValueError(f"缺少必要的列: {missing_columns}")
    
    def _add_log_returns(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加对数收益率特征"""
        close_col = self.price_columns['close']
        
        # 对数收益率
        data['log_return'] = np.log(data[close_col] / data[close_col].shift(1))
        
        # 多期收益率
        for period in [5, 10, 20]:
            data[f'log_return_{period}d'] = np.log(data[close_col] / data[close_col].shift(period))
        
        self.generated_features.extend(['log_return', 'log_return_5d', 'log_return_10d', 'log_return_20d'])
        
        return data
    
    def _add_volatility_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加波动率特征"""
        close_col = self.price_columns['close']
        high_col = self.price_columns['high']
        low_col = self.price_columns['low']
        
        # 历史波动率
        for window in [5, 10, 20]:
            returns = np.log(data[close_col] / data[close_col].shift(1))
            data[f'volatility_{window}d'] = returns.rolling(window=window).std() * np.sqrt(252)
        
        # Garman-Klass波动率估计
        data['gk_volatility'] = np.sqrt(
            np.log(data[high_col] / data[low_col]) ** 2 - 
            (2 * np.log(2) - 1) * np.log(data[close_col] / data[close_col].shift(1)) ** 2
        )
        
        self.generated_features.extend(['volatility_5d', 'volatility_10d', 'volatility_20d', 'gk_volatility'])
        
        return data
    
    def _add_rsi(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加RSI指标"""
        close_col = self.price_columns['close']
        period = self.features_config.get('rsi_period', 14)
        
        if HAS_TA:
            data[f'rsi_{period}'] = ta.momentum.RSIIndicator(data[close_col], window=period).rsi()
        else:
            # 手动计算RSI
            delta = data[close_col].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            data[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        self.generated_features.append(f'rsi_{period}')
        
        return data
    
    def _add_moving_averages(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加移动平均线"""
        close_col = self.price_columns['close']
        periods = self.features_config.get('ma_periods', [5, 10, 20, 50])
        
        for period in periods:
            # 简单移动平均
            data[f'sma_{period}'] = data[close_col].rolling(window=period).mean()
            
            # 指数移动平均
            data[f'ema_{period}'] = data[close_col].ewm(span=period).mean()
            
            # 价格相对于移动平均的比率
            data[f'price_to_sma_{period}'] = data[close_col] / data[f'sma_{period}']
            data[f'price_to_ema_{period}'] = data[close_col] / data[f'ema_{period}']
            
            self.generated_features.extend([
                f'sma_{period}', f'ema_{period}', 
                f'price_to_sma_{period}', f'price_to_ema_{period}'
            ])
        
        return data
    
    def _add_macd(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加MACD指标"""
        close_col = self.price_columns['close']
        params = self.features_config.get('macd_params', [12, 26, 9])
        fast, slow, signal = params
        
        if HAS_TA:
            macd_indicator = ta.trend.MACD(data[close_col], window_fast=fast, window_slow=slow, window_sign=signal)
            data['macd'] = macd_indicator.macd()
            data['macd_signal'] = macd_indicator.macd_signal()
            data['macd_histogram'] = macd_indicator.macd_diff()
        else:
            # 手动计算MACD
            ema_fast = data[close_col].ewm(span=fast).mean()
            ema_slow = data[close_col].ewm(span=slow).mean()
            data['macd'] = ema_fast - ema_slow
            data['macd_signal'] = data['macd'].ewm(span=signal).mean()
            data['macd_histogram'] = data['macd'] - data['macd_signal']
        
        self.generated_features.extend(['macd', 'macd_signal', 'macd_histogram'])
        
        return data
    
    def _add_amihud_liquidity(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加Amihud流动性指标"""
        close_col = self.price_columns['close']
        volume_col = self.price_columns['volume']
        
        # 日收益率的绝对值
        abs_return = np.abs(np.log(data[close_col] / data[close_col].shift(1)))
        
        # Amihud流动性比率 (ILLIQ)
        data['amihud_illiq'] = abs_return / (data[volume_col] * data[close_col])
        
        # 滚动平均Amihud指标
        for window in [5, 20]:
            data[f'amihud_illiq_{window}d'] = data['amihud_illiq'].rolling(window=window).mean()
        
        self.generated_features.extend(['amihud_illiq', 'amihud_illiq_5d', 'amihud_illiq_20d'])
        
        return data
    
    def _add_turnover_rate(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加换手率特征"""
        volume_col = self.price_columns['volume']
        
        # 假设有流通股本数据，如果没有则使用成交量的滚动平均作为代理
        if 'shares_outstanding' in data.columns:
            data['turnover_rate'] = data[volume_col] / data['shares_outstanding']
        else:
            # 使用成交量的相对变化作为换手率代理
            volume_ma = data[volume_col].rolling(window=20).mean()
            data['turnover_rate'] = data[volume_col] / volume_ma
        
        # 滚动平均换手率
        for window in [5, 20]:
            data[f'turnover_rate_{window}d'] = data['turnover_rate'].rolling(window=window).mean()
        
        self.generated_features.extend(['turnover_rate', 'turnover_rate_5d', 'turnover_rate_20d'])
        
        return data
    
    def _add_price_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """添加价格相关特征"""
        open_col = self.price_columns['open']
        high_col = self.price_columns['high']
        low_col = self.price_columns['low']
        close_col = self.price_columns['close']
        
        # 价格位置指标
        data['price_position'] = (data[close_col] - data[low_col]) / (data[high_col] - data[low_col])
        
        # 日内收益率
        data['intraday_return'] = (data[close_col] - data[open_col]) / data[open_col]
        
        # 隔夜收益率
        data['overnight_return'] = (data[open_col] - data[close_col].shift(1)) / data[close_col].shift(1)
        
        # 价格范围
        data['price_range'] = (data[high_col] - data[low_col]) / data[close_col]
        
        # 上影线和下影线
        data['upper_shadow'] = (data[high_col] - np.maximum(data[open_col], data[close_col])) / data[close_col]
        data['lower_shadow'] = (np.minimum(data[open_col], data[close_col]) - data[low_col]) / data[close_col]
        
        self.generated_features.extend([
            'price_position', 'intraday_return', 'overnight_return', 
            'price_range', 'upper_shadow', 'lower_shadow'
        ])
        
        return data
    
    def _clean_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """清理特征数据"""
        # 替换无穷大值
        data = data.replace([np.inf, -np.inf], np.nan)
        
        # 前向填充NaN值
        data = data.fillna(method='ffill')
        
        # 如果还有NaN值，用0填充
        data = data.fillna(0)
        
        return data
    
    def get_feature_list(self) -> List[str]:
        """获取生成的特征列表"""
        return self.generated_features.copy()
    
    def get_feature_groups(self) -> Dict[str, List[str]]:
        """获取特征分组"""
        groups = {
            'returns': [f for f in self.generated_features if 'return' in f],
            'volatility': [f for f in self.generated_features if 'volatility' in f],
            'technical': [f for f in self.generated_features if any(x in f for x in ['rsi', 'macd', 'sma', 'ema'])],
            'liquidity': [f for f in self.generated_features if any(x in f for x in ['amihud', 'turnover'])],
            'price': [f for f in self.generated_features if any(x in f for x in ['position', 'range', 'shadow'])]
        }
        
        return groups

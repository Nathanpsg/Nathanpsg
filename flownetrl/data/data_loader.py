"""
Data Loader for FlowNetRL
数据加载器

This module handles data loading, validation, and preparation for the FlowNetRL framework.
Note: Data acquisition is commented out as users will implement their own data sources.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Union
import logging
from pathlib import Path
import warnings

# 数据获取库（用户需要根据自己的数据源进行修改）
# try:
#     import yfinance as yf
#     HAS_YFINANCE = True
# except ImportError:
#     HAS_YFINANCE = False

# try:
#     import akshare as ak
#     HAS_AKSHARE = True
# except ImportError:
#     HAS_AKSHARE = False

from ..core.base import BaseDataProcessor

logger = logging.getLogger(__name__)


class StockDataLoader(BaseDataProcessor):
    """
    股票数据加载器
    
    负责加载、验证和准备股票市场数据
    注意：数据获取部分需要用户根据自己的数据源进行实现
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化数据加载器
        
        Args:
            config: 数据加载配置
        """
        super().__init__(config)
        
        # 数据源配置
        self.data_source = config.get('source', 'custom')
        self.symbols = config.get('symbols', [])
        self.start_date = config.get('start_date', '2018-01-01')
        self.end_date = config.get('end_date', '2024-12-31')
        
        # 数据列映射
        self.column_mapping = {
            'open': config.get('open_column', 'open'),
            'high': config.get('high_column', 'high'),
            'low': config.get('low_column', 'low'),
            'close': config.get('close_column', 'close'),
            'volume': config.get('volume_column', 'volume'),
            'symbol': config.get('symbol_column', 'symbol'),
            'date': config.get('date_column', 'date')
        }
        
        # 数据验证配置
        self.validation_config = {
            'min_price': config.get('min_price', 0.01),
            'max_price': config.get('max_price', 10000),
            'min_volume': config.get('min_volume', 0),
            'max_volume': config.get('max_volume', 1e12),
            'required_columns': ['open', 'high', 'low', 'close', 'volume']
        }
        
        # 加载的数据
        self.raw_data = None
        self.processed_data = None
    
    def fit(self, data: Optional[pd.DataFrame] = None) -> 'StockDataLoader':
        """
        拟合数据加载器
        
        Args:
            data: 可选的外部数据
            
        Returns:
            自身
        """
        self.logger.info("数据加载器拟合完成（无需训练）")
        self.is_fitted = True
        return self
    
    def transform(self, data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        加载和处理数据
        
        Args:
            data: 可选的外部数据
            
        Returns:
            处理后的数据
        """
        if data is not None:
            # 使用提供的数据
            self.raw_data = data.copy()
            self.logger.info(f"使用提供的数据，形状: {data.shape}")
        else:
            # 加载数据（用户需要实现）
            self.raw_data = self._load_data()
        
        # 验证数据
        self._validate_data()
        
        # 标准化列名
        self.processed_data = self._standardize_columns()
        
        # 数据清洗
        self.processed_data = self._clean_data()
        
        # 排序数据
        self.processed_data = self._sort_data()
        
        self.logger.info(f"数据加载完成，最终形状: {self.processed_data.shape}")
        
        return self.processed_data
    
    def _load_data(self) -> pd.DataFrame:
        """
        加载数据（用户需要根据自己的数据源实现）
        
        Returns:
            原始数据
        """
        self.logger.warning("数据加载功能需要用户自行实现")
        self.logger.info("请根据您的数据源修改此方法")
        
        # 示例：从CSV文件加载数据
        # if self.data_source == 'csv':
        #     return self._load_from_csv()
        # elif self.data_source == 'database':
        #     return self._load_from_database()
        # else:
        #     return self._load_sample_data()
        
        # 返回示例数据结构
        return self._create_sample_data()
    
    def _create_sample_data(self) -> pd.DataFrame:
        """
        创建示例数据结构（用于演示）
        
        Returns:
            示例数据
        """
        self.logger.info("创建示例数据结构")
        
        # 创建日期范围
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='D')
        
        # 如果没有指定股票代码，使用示例代码
        if not self.symbols:
            self.symbols = ['STOCK_A', 'STOCK_B', 'STOCK_C']
        
        data_list = []
        
        for symbol in self.symbols:
            # 生成模拟价格数据
            np.random.seed(hash(symbol) % 2**32)  # 确保每个股票的数据一致
            
            # 初始价格
            initial_price = 100 + np.random.normal(0, 20)
            
            # 生成价格序列（几何布朗运动）
            returns = np.random.normal(0.0005, 0.02, len(dates))  # 日收益率
            prices = initial_price * np.exp(np.cumsum(returns))
            
            # 生成OHLC数据
            for i, (date, close) in enumerate(zip(dates, prices)):
                # 生成开盘价（基于前一日收盘价）
                if i == 0:
                    open_price = close * (1 + np.random.normal(0, 0.01))
                else:
                    open_price = prices[i-1] * (1 + np.random.normal(0, 0.01))
                
                # 生成高低价
                daily_range = abs(np.random.normal(0, 0.015))
                high = max(open_price, close) * (1 + daily_range)
                low = min(open_price, close) * (1 - daily_range)
                
                # 生成成交量
                base_volume = 1000000
                volume = int(base_volume * (1 + np.random.normal(0, 0.5)))
                volume = max(volume, 1000)  # 最小成交量
                
                data_list.append({
                    'date': date,
                    'symbol': symbol,
                    'open': round(open_price, 2),
                    'high': round(high, 2),
                    'low': round(low, 2),
                    'close': round(close, 2),
                    'volume': volume
                })
        
        df = pd.DataFrame(data_list)
        
        self.logger.info(f"创建了 {len(self.symbols)} 个股票的示例数据，共 {len(df)} 条记录")
        
        return df
    
    # 以下是用户可以参考的数据加载方法示例
    
    def _load_from_csv(self, file_path: str) -> pd.DataFrame:
        """
        从CSV文件加载数据（示例方法）
        
        Args:
            file_path: CSV文件路径
            
        Returns:
            加载的数据
        """
        try:
            data = pd.read_csv(file_path)
            self.logger.info(f"从CSV文件加载数据: {file_path}")
            return data
        except Exception as e:
            self.logger.error(f"CSV文件加载失败: {e}")
            raise
    
    def _load_from_yfinance(self) -> pd.DataFrame:
        """
        从Yahoo Finance加载数据（示例方法，需要yfinance库）
        
        Returns:
            加载的数据
        """
        # if not HAS_YFINANCE:
        #     raise ImportError("需要安装yfinance库: pip install yfinance")
        
        # data_list = []
        # 
        # for symbol in self.symbols:
        #     try:
        #         ticker = yf.Ticker(symbol)
        #         hist = ticker.history(start=self.start_date, end=self.end_date)
        #         
        #         if not hist.empty:
        #             hist = hist.reset_index()
        #             hist['symbol'] = symbol
        #             hist.columns = hist.columns.str.lower()
        #             data_list.append(hist)
        #             
        #     except Exception as e:
        #         self.logger.warning(f"加载股票 {symbol} 数据失败: {e}")
        # 
        # if data_list:
        #     return pd.concat(data_list, ignore_index=True)
        # else:
        #     raise ValueError("没有成功加载任何股票数据")
        
        self.logger.warning("yfinance数据加载方法需要用户实现")
        return self._create_sample_data()
    
    def _validate_data(self):
        """验证数据质量"""
        if self.raw_data is None or self.raw_data.empty:
            raise ValueError("数据为空")
        
        self.logger.info(f"开始验证数据，原始数据形状: {self.raw_data.shape}")
        
        # 检查必要列
        missing_columns = []
        for col in self.validation_config['required_columns']:
            mapped_col = self.column_mapping.get(col, col)
            if mapped_col not in self.raw_data.columns:
                missing_columns.append(mapped_col)
        
        if missing_columns:
            raise ValueError(f"缺少必要的列: {missing_columns}")
        
        # 检查数据类型和范围
        numeric_columns = ['open', 'high', 'low', 'close', 'volume']
        for col in numeric_columns:
            mapped_col = self.column_mapping.get(col, col)
            if mapped_col in self.raw_data.columns:
                # 转换为数值类型
                self.raw_data[mapped_col] = pd.to_numeric(self.raw_data[mapped_col], errors='coerce')
                
                # 检查价格范围
                if col in ['open', 'high', 'low', 'close']:
                    invalid_prices = (
                        (self.raw_data[mapped_col] < self.validation_config['min_price']) |
                        (self.raw_data[mapped_col] > self.validation_config['max_price'])
                    )
                    if invalid_prices.any():
                        self.logger.warning(f"发现 {invalid_prices.sum()} 个异常价格值在列 {mapped_col}")
                
                # 检查成交量范围
                if col == 'volume':
                    invalid_volume = (
                        (self.raw_data[mapped_col] < self.validation_config['min_volume']) |
                        (self.raw_data[mapped_col] > self.validation_config['max_volume'])
                    )
                    if invalid_volume.any():
                        self.logger.warning(f"发现 {invalid_volume.sum()} 个异常成交量值")
        
        # 检查OHLC逻辑
        self._validate_ohlc_logic()
        
        self.logger.info("数据验证完成")
    
    def _validate_ohlc_logic(self):
        """验证OHLC数据的逻辑一致性"""
        open_col = self.column_mapping['open']
        high_col = self.column_mapping['high']
        low_col = self.column_mapping['low']
        close_col = self.column_mapping['close']
        
        # 检查 high >= max(open, close) 和 low <= min(open, close)
        invalid_high = self.raw_data[high_col] < np.maximum(self.raw_data[open_col], self.raw_data[close_col])
        invalid_low = self.raw_data[low_col] > np.minimum(self.raw_data[open_col], self.raw_data[close_col])
        
        if invalid_high.any():
            self.logger.warning(f"发现 {invalid_high.sum()} 个无效的最高价")
        
        if invalid_low.any():
            self.logger.warning(f"发现 {invalid_low.sum()} 个无效的最低价")
    
    def _standardize_columns(self) -> pd.DataFrame:
        """标准化列名"""
        data = self.raw_data.copy()
        
        # 重命名列
        rename_mapping = {}
        for standard_name, original_name in self.column_mapping.items():
            if original_name in data.columns and original_name != standard_name:
                rename_mapping[original_name] = standard_name
        
        if rename_mapping:
            data = data.rename(columns=rename_mapping)
            self.logger.info(f"重命名列: {rename_mapping}")
        
        return data
    
    def _clean_data(self) -> pd.DataFrame:
        """清洗数据"""
        data = self.processed_data.copy()
        
        # 删除重复行
        before_count = len(data)
        data = data.drop_duplicates()
        after_count = len(data)
        if before_count != after_count:
            self.logger.info(f"删除了 {before_count - after_count} 个重复行")
        
        # 处理缺失值
        missing_count = data.isnull().sum().sum()
        if missing_count > 0:
            self.logger.info(f"发现 {missing_count} 个缺失值，进行前向填充")
            data = data.fillna(method='ffill')
            data = data.fillna(method='bfill')
        
        # 确保日期列为datetime类型
        if 'date' in data.columns:
            data['date'] = pd.to_datetime(data['date'])
        
        return data
    
    def _sort_data(self) -> pd.DataFrame:
        """排序数据"""
        data = self.processed_data.copy()
        
        # 按日期和股票代码排序
        sort_columns = []
        if 'date' in data.columns:
            sort_columns.append('date')
        if 'symbol' in data.columns:
            sort_columns.append('symbol')
        
        if sort_columns:
            data = data.sort_values(sort_columns).reset_index(drop=True)
            self.logger.info(f"按 {sort_columns} 排序数据")
        
        return data
    
    def get_data_summary(self) -> Dict[str, Any]:
        """获取数据摘要"""
        if self.processed_data is None:
            return {}
        
        summary = {
            'total_records': len(self.processed_data),
            'symbols_count': self.processed_data['symbol'].nunique() if 'symbol' in self.processed_data.columns else 1,
            'date_range': {
                'start': self.processed_data['date'].min() if 'date' in self.processed_data.columns else None,
                'end': self.processed_data['date'].max() if 'date' in self.processed_data.columns else None
            },
            'columns': list(self.processed_data.columns),
            'missing_values': self.processed_data.isnull().sum().to_dict()
        }
        
        return summary
    
    def save_data(self, file_path: str, format: str = 'csv'):
        """
        保存处理后的数据
        
        Args:
            file_path: 保存路径
            format: 保存格式 ('csv', 'parquet', 'pickle')
        """
        if self.processed_data is None:
            raise ValueError("没有可保存的数据")
        
        file_path = Path(file_path)
        
        if format == 'csv':
            self.processed_data.to_csv(file_path, index=False)
        elif format == 'parquet':
            self.processed_data.to_parquet(file_path, index=False)
        elif format == 'pickle':
            self.processed_data.to_pickle(file_path)
        else:
            raise ValueError(f"不支持的格式: {format}")
        
        self.logger.info(f"数据已保存到: {file_path}")
    
    def load_saved_data(self, file_path: str, format: str = 'csv') -> pd.DataFrame:
        """
        加载已保存的数据
        
        Args:
            file_path: 文件路径
            format: 文件格式
            
        Returns:
            加载的数据
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if format == 'csv':
            data = pd.read_csv(file_path)
        elif format == 'parquet':
            data = pd.read_parquet(file_path)
        elif format == 'pickle':
            data = pd.read_pickle(file_path)
        else:
            raise ValueError(f"不支持的格式: {format}")
        
        self.logger.info(f"从文件加载数据: {file_path}")
        return data

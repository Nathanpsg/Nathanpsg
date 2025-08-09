"""
Data Preprocessor for FlowNetRL
数据预处理器

This module handles data cleaning, normalization, and preparation for the FlowNetRL framework.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Union
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
import logging
from ..core.base import BaseDataProcessor

logger = logging.getLogger(__name__)


class DataPreprocessor(BaseDataProcessor):
    """
    FlowNetRL数据预处理器
    
    负责股票数据的清洗、标准化和预处理
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化数据预处理器
        
        Args:
            config: 预处理配置
        """
        super().__init__(config)
        
        # 预处理参数
        self.scaler_type = config.get('scaler_type', 'standard')  # standard, robust, minmax
        self.handle_missing = config.get('handle_missing', 'forward_fill')  # forward_fill, drop, interpolate
        self.outlier_method = config.get('outlier_method', 'iqr')  # iqr, zscore, none
        self.outlier_threshold = config.get('outlier_threshold', 3.0)
        
        # 缩放器
        self.scalers = {}
        self.feature_columns = []
        
        # 统计信息
        self.stats = {}
    
    def fit(self, data: pd.DataFrame) -> 'DataPreprocessor':
        """
        拟合预处理器
        
        Args:
            data: 训练数据
            
        Returns:
            自身
        """
        self.logger.info("开始拟合数据预处理器...")
        
        # 记录特征列
        self.feature_columns = list(data.columns)
        
        # 计算统计信息
        self._calculate_stats(data)
        
        # 处理缺失值
        data_clean = self._handle_missing_values(data.copy())
        
        # 处理异常值
        data_clean = self._handle_outliers(data_clean)
        
        # 拟合缩放器
        self._fit_scalers(data_clean)
        
        self.is_fitted = True
        self.logger.info("数据预处理器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据
        
        Args:
            data: 输入数据
            
        Returns:
            预处理后的数据
        """
        if not self.is_fitted:
            raise ValueError("预处理器尚未拟合，请先调用fit方法")
        
        self.logger.info(f"开始转换数据，形状: {data.shape}")
        
        # 复制数据
        data_transformed = data.copy()
        
        # 确保列顺序一致
        data_transformed = data_transformed.reindex(columns=self.feature_columns, fill_value=0)
        
        # 处理缺失值
        data_transformed = self._handle_missing_values(data_transformed)
        
        # 处理异常值
        data_transformed = self._handle_outliers(data_transformed)
        
        # 应用缩放
        data_transformed = self._apply_scaling(data_transformed)
        
        self.logger.info(f"数据转换完成，输出形状: {data_transformed.shape}")
        
        return data_transformed
    
    def _calculate_stats(self, data: pd.DataFrame):
        """计算数据统计信息"""
        self.stats = {
            'shape': data.shape,
            'missing_ratio': data.isnull().sum() / len(data),
            'mean': data.mean(),
            'std': data.std(),
            'min': data.min(),
            'max': data.max(),
            'q25': data.quantile(0.25),
            'q75': data.quantile(0.75)
        }
        
        self.logger.info(f"数据统计信息计算完成，缺失值比例: {self.stats['missing_ratio'].mean():.4f}")
    
    def _handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """处理缺失值"""
        if self.handle_missing == 'forward_fill':
            # 前向填充
            data = data.fillna(method='ffill')
            # 如果还有缺失值，用0填充
            data = data.fillna(0)
            
        elif self.handle_missing == 'drop':
            # 删除包含缺失值的行
            data = data.dropna()
            
        elif self.handle_missing == 'interpolate':
            # 线性插值
            data = data.interpolate(method='linear')
            data = data.fillna(0)  # 处理边界缺失值
        
        return data
    
    def _handle_outliers(self, data: pd.DataFrame) -> pd.DataFrame:
        """处理异常值"""
        if self.outlier_method == 'none':
            return data
        
        data_clean = data.copy()
        
        for column in data.select_dtypes(include=[np.number]).columns:
            if self.outlier_method == 'iqr':
                # IQR方法
                Q1 = data[column].quantile(0.25)
                Q3 = data[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # 截断异常值
                data_clean[column] = data_clean[column].clip(lower_bound, upper_bound)
                
            elif self.outlier_method == 'zscore':
                # Z-score方法
                mean = data[column].mean()
                std = data[column].std()
                lower_bound = mean - self.outlier_threshold * std
                upper_bound = mean + self.outlier_threshold * std
                
                # 截断异常值
                data_clean[column] = data_clean[column].clip(lower_bound, upper_bound)
        
        return data_clean
    
    def _fit_scalers(self, data: pd.DataFrame):
        """拟合缩放器"""
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            if self.scaler_type == 'standard':
                scaler = StandardScaler()
            elif self.scaler_type == 'robust':
                scaler = RobustScaler()
            elif self.scaler_type == 'minmax':
                scaler = MinMaxScaler()
            else:
                raise ValueError(f"不支持的缩放器类型: {self.scaler_type}")
            
            # 拟合缩放器
            scaler.fit(data[[column]])
            self.scalers[column] = scaler
        
        self.logger.info(f"已拟合 {len(self.scalers)} 个缩放器")
    
    def _apply_scaling(self, data: pd.DataFrame) -> pd.DataFrame:
        """应用缩放"""
        data_scaled = data.copy()
        
        for column, scaler in self.scalers.items():
            if column in data_scaled.columns:
                data_scaled[column] = scaler.transform(data_scaled[[column]]).flatten()
        
        return data_scaled
    
    def inverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        逆转换数据
        
        Args:
            data: 缩放后的数据
            
        Returns:
            原始尺度的数据
        """
        if not self.is_fitted:
            raise ValueError("预处理器尚未拟合")
        
        data_inverse = data.copy()
        
        for column, scaler in self.scalers.items():
            if column in data_inverse.columns:
                data_inverse[column] = scaler.inverse_transform(data_inverse[[column]]).flatten()
        
        return data_inverse
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性（基于方差）
        
        Returns:
            特征重要性字典
        """
        if not self.is_fitted:
            raise ValueError("预处理器尚未拟合")
        
        importance = {}
        for column in self.feature_columns:
            if column in self.stats['std']:
                # 使用标准差作为重要性指标
                importance[column] = float(self.stats['std'][column])
        
        # 归一化
        total = sum(importance.values())
        if total > 0:
            importance = {k: v/total for k, v in importance.items()}
        
        return importance
    
    def get_preprocessing_report(self) -> Dict[str, Any]:
        """
        获取预处理报告
        
        Returns:
            预处理报告
        """
        if not self.is_fitted:
            raise ValueError("预处理器尚未拟合")
        
        report = {
            'config': self.config,
            'feature_count': len(self.feature_columns),
            'feature_columns': self.feature_columns,
            'scaler_count': len(self.scalers),
            'stats': {
                'shape': self.stats['shape'],
                'missing_ratio_mean': float(self.stats['missing_ratio'].mean()),
                'missing_ratio_max': float(self.stats['missing_ratio'].max()),
            },
            'feature_importance': self.get_feature_importance()
        }
        
        return report


class MultiAssetPreprocessor(BaseDataProcessor):
    """
    多资产数据预处理器
    
    专门处理多个股票的面板数据
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化多资产预处理器
        
        Args:
            config: 配置参数
        """
        super().__init__(config)
        
        self.asset_column = config.get('asset_column', 'symbol')
        self.time_column = config.get('time_column', 'date')
        self.preprocessors = {}  # 每个资产的预处理器
        
    def fit(self, data: pd.DataFrame) -> 'MultiAssetPreprocessor':
        """
        拟合多资产预处理器
        
        Args:
            data: 面板数据，包含多个资产
            
        Returns:
            自身
        """
        self.logger.info("开始拟合多资产预处理器...")
        
        # 按资产分组处理
        for asset in data[self.asset_column].unique():
            asset_data = data[data[self.asset_column] == asset].copy()
            
            # 移除资产和时间列
            feature_data = asset_data.drop(columns=[self.asset_column, self.time_column], errors='ignore')
            
            # 为每个资产创建预处理器
            preprocessor = DataPreprocessor(self.config)
            preprocessor.fit(feature_data)
            
            self.preprocessors[asset] = preprocessor
        
        self.is_fitted = True
        self.logger.info(f"多资产预处理器拟合完成，处理了 {len(self.preprocessors)} 个资产")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        转换多资产数据
        
        Args:
            data: 输入面板数据
            
        Returns:
            预处理后的数据
        """
        if not self.is_fitted:
            raise ValueError("多资产预处理器尚未拟合")
        
        transformed_data = []
        
        for asset in data[self.asset_column].unique():
            asset_data = data[data[self.asset_column] == asset].copy()
            
            if asset in self.preprocessors:
                # 提取特征数据
                feature_data = asset_data.drop(columns=[self.asset_column, self.time_column], errors='ignore')
                
                # 应用预处理
                transformed_features = self.preprocessors[asset].transform(feature_data)
                
                # 重新添加资产和时间列
                transformed_features[self.asset_column] = asset
                if self.time_column in asset_data.columns:
                    transformed_features[self.time_column] = asset_data[self.time_column].values
                
                transformed_data.append(transformed_features)
            else:
                self.logger.warning(f"资产 {asset} 未在训练数据中出现，跳过处理")
        
        if transformed_data:
            result = pd.concat(transformed_data, ignore_index=True)
        else:
            result = pd.DataFrame()
        
        return result

"""
Base Classes for FlowNetRL Framework
FlowNetRL框架基础类

This module defines the base classes and interfaces for the FlowNetRL framework.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, Union, List
import numpy as np
import logging

logger = logging.getLogger(__name__)


class BaseModel(nn.Module, ABC):
    """
    基础模型类
    
    所有FlowNetRL模型的基类，提供通用的模型接口
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础模型
        
        Args:
            config: 模型配置
        """
        super().__init__()
        self.config = config
        self.device = torch.device(config.get('device', 'cpu'))
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            **kwargs: 其他参数
            
        Returns:
            输出张量
        """
        pass
    
    def save_checkpoint(self, filepath: str, **kwargs):
        """
        保存模型检查点
        
        Args:
            filepath: 保存路径
            **kwargs: 其他要保存的信息
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            **kwargs
        }
        torch.save(checkpoint, filepath)
        self.logger.info(f"模型检查点已保存到: {filepath}")
    
    def load_checkpoint(self, filepath: str) -> Dict[str, Any]:
        """
        加载模型检查点
        
        Args:
            filepath: 检查点路径
            
        Returns:
            检查点信息
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.logger.info(f"模型检查点已从 {filepath} 加载")
        return checkpoint
    
    def get_num_parameters(self) -> int:
        """获取模型参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def to_device(self, device: Optional[Union[str, torch.device]] = None):
        """移动模型到指定设备"""
        if device is not None:
            self.device = torch.device(device)
        return self.to(self.device)


class BaseAgent(ABC):
    """
    基础智能体类
    
    所有强化学习智能体的基类
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础智能体
        
        Args:
            config: 智能体配置
        """
        self.config = config
        self.device = torch.device(config.get('device', 'cpu'))
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # 训练状态
        self.training_step = 0
        self.episode = 0
    
    @abstractmethod
    def act(self, state: np.ndarray, **kwargs) -> np.ndarray:
        """
        根据状态选择动作
        
        Args:
            state: 环境状态
            **kwargs: 其他参数
            
        Returns:
            选择的动作
        """
        pass
    
    @abstractmethod
    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        更新智能体
        
        Args:
            batch: 训练批次数据
            
        Returns:
            训练指标
        """
        pass
    
    @abstractmethod
    def save(self, filepath: str):
        """
        保存智能体
        
        Args:
            filepath: 保存路径
        """
        pass
    
    @abstractmethod
    def load(self, filepath: str):
        """
        加载智能体
        
        Args:
            filepath: 加载路径
        """
        pass
    
    def set_training_mode(self, training: bool = True):
        """设置训练模式"""
        self.training = training
    
    def reset_episode(self):
        """重置回合"""
        self.episode += 1


class BaseEnvironment(ABC):
    """
    基础环境类
    
    所有强化学习环境的基类
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础环境
        
        Args:
            config: 环境配置
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # 环境状态
        self.current_step = 0
        self.episode_step = 0
        self.done = False
        
        # 状态和动作空间
        self.observation_space = None
        self.action_space = None
    
    @abstractmethod
    def reset(self) -> np.ndarray:
        """
        重置环境
        
        Returns:
            初始状态
        """
        pass
    
    @abstractmethod
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行动作
        
        Args:
            action: 动作
            
        Returns:
            (下一状态, 奖励, 是否结束, 信息)
        """
        pass
    
    @abstractmethod
    def get_observation(self) -> np.ndarray:
        """
        获取当前观察
        
        Returns:
            当前状态观察
        """
        pass
    
    def seed(self, seed: int):
        """设置随机种子"""
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def close(self):
        """关闭环境"""
        pass


class BaseReward(ABC):
    """
    基础奖励函数类
    
    所有奖励函数的基类
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础奖励函数
        
        Args:
            config: 奖励函数配置
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def calculate(self, 
                  state: np.ndarray,
                  action: np.ndarray, 
                  next_state: np.ndarray,
                  info: Dict[str, Any]) -> float:
        """
        计算奖励
        
        Args:
            state: 当前状态
            action: 执行的动作
            next_state: 下一状态
            info: 额外信息
            
        Returns:
            奖励值
        """
        pass
    
    def reset(self):
        """重置奖励函数状态"""
        pass


class BaseDataProcessor(ABC):
    """
    基础数据处理器类
    
    所有数据处理器的基类
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础数据处理器
        
        Args:
            config: 数据处理配置
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, data: Any) -> 'BaseDataProcessor':
        """
        拟合数据处理器
        
        Args:
            data: 训练数据
            
        Returns:
            自身
        """
        pass
    
    @abstractmethod
    def transform(self, data: Any) -> Any:
        """
        转换数据
        
        Args:
            data: 输入数据
            
        Returns:
            转换后的数据
        """
        pass
    
    def fit_transform(self, data: Any) -> Any:
        """
        拟合并转换数据
        
        Args:
            data: 输入数据
            
        Returns:
            转换后的数据
        """
        return self.fit(data).transform(data)
    
    def save(self, filepath: str):
        """
        保存数据处理器
        
        Args:
            filepath: 保存路径
        """
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        self.logger.info(f"数据处理器已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'BaseDataProcessor':
        """
        加载数据处理器
        
        Args:
            filepath: 加载路径
            
        Returns:
            数据处理器实例
        """
        import pickle
        with open(filepath, 'rb') as f:
            processor = pickle.load(f)
        processor.logger.info(f"数据处理器已从 {filepath} 加载")
        return processor


class BaseEvaluator(ABC):
    """
    基础评估器类
    
    所有评估器的基类
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化基础评估器
        
        Args:
            config: 评估配置
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def evaluate(self, 
                 agent: BaseAgent,
                 environment: BaseEnvironment,
                 **kwargs) -> Dict[str, Any]:
        """
        评估智能体性能
        
        Args:
            agent: 智能体
            environment: 环境
            **kwargs: 其他参数
            
        Returns:
            评估结果
        """
        pass
    
    def save_results(self, results: Dict[str, Any], filepath: str):
        """
        保存评估结果
        
        Args:
            results: 评估结果
            filepath: 保存路径
        """
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        self.logger.info(f"评估结果已保存到: {filepath}")


# 工具函数
def set_seed(seed: int):
    """
    设置全局随机种子
    
    Args:
        seed: 随机种子
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "auto") -> torch.device:
    """
    获取计算设备
    
    Args:
        device_str: 设备字符串 ("auto", "cpu", "cuda")
        
    Returns:
        PyTorch设备对象
    """
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    
    logger.info(f"使用设备: {device}")
    return device
